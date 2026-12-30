"""tests/core/kernel/test_config.py — contract tests for memrack_core.kernel.config."""

import dataclasses
import json

import pytest

from memrack_core.kernel.config import (
    CONFIG_SCHEMA,
    Config,
    ConfigError,
    LtmConfig,
    WmConfig,
    default_config,
    known_keys,
    load_config,
    save_config,
    save_patch,
)


def _write_cfg(home, obj):
    d = home / "memrack"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(obj), encoding="utf-8")
    return home


def test_default_config_values():
    cfg = default_config()
    assert cfg.schema == CONFIG_SCHEMA == 1
    assert cfg.log_level == "INFO"
    # 15 ltm Defaults exakt (SPEC §1.4 / design 4.1)
    assert cfg.ltm == LtmConfig(
        enabled_backends=("base-db",), backend=None, auto_enable=False,
        search_top_k=8, fanout_timeout_s=5.0, prefetch_max_chars=4000,
        dock_retention_days=14, embedding_model="nomic-embed-text",
        ollama_host="http://127.0.0.1:11434", embedding_endpoint="ollama",
        embedding_base_url="", embedding_api_key_env="", vec_ingest_roots=(),
        vec_ingest_async=False, vec_backfill_batch=8,
    )
    # 16 wm Defaults exakt
    assert cfg.wm == WmConfig(
        enabled=False, pin_max_score=10, pin_decay_per_turn=1, min_serve_score=3,
        match_threshold=0.5, max_seed_queries=5, budget_tokens=300, max_items=8,
        enter_score=4, keep_score=1, max_snippet_chars=240, hint_max_keywords=8,
        hint_keyword_min_len=2, hint_keyword_max_len=40, recall_budget_s=2.0,
        recall_limit=8,
    )


def test_load_config_missing_file_returns_defaults(tmp_path):
    cfg = load_config(tmp_path)
    assert cfg.path == tmp_path / "memrack" / "config.json"
    assert cfg.warnings == []
    assert cfg.ltm.enabled_backends == ("base-db",)


def test_save_config_roundtrip(tmp_path):
    cfg = default_config()
    cfg.ltm.search_top_k = 16
    cfg.unknown["ltm.foo"] = "bar"
    save_config(tmp_path, cfg)
    back = load_config(tmp_path)
    assert back.ltm.search_top_k == 16
    assert back.unknown.get("ltm.foo") == "bar"


def test_config_file_is_0600_and_json_parses(tmp_path):
    save_config(tmp_path, default_config())
    p = tmp_path / "memrack" / "config.json"
    assert p.stat().st_mode & 0o777 == 0o600
    raw = p.read_text(encoding="utf-8")
    assert raw.endswith("\n")  # abschließender Newline
    data = json.loads(raw)
    assert list(data)[:4] == ["schema", "log_level", "ltm", "wm"]  # Reihenfolge


def test_load_coerces_string_bool_int_float_and_list(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "ltm": {"auto_enable": "true", "search_top_k": "12",
                "fanout_timeout_s": "0.7", "enabled_backends": "base-db,wiki"},
    })
    cfg = load_config(tmp_path)
    assert cfg.ltm.auto_enable is True
    assert cfg.ltm.search_top_k == 12
    assert cfg.ltm.fanout_timeout_s == 0.7
    assert cfg.ltm.enabled_backends == ("base-db", "wiki")


def test_invalid_value_falls_back_to_default_with_warning(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "ltm": {"search_top_k": "abc"}})
    cfg = load_config(tmp_path)
    assert cfg.ltm.search_top_k == 8  # Default
    assert any("search_top_k" in w for w in cfg.warnings)


def test_ranges_clamped_with_warning(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "ltm": {"search_top_k": 999, "fanout_timeout_s": 0},
        "wm": {"match_threshold": 2},
    })
    cfg = load_config(tmp_path)
    assert cfg.ltm.search_top_k == 32
    assert cfg.ltm.fanout_timeout_s == 5.0
    assert cfg.wm.match_threshold == 1.0
    assert cfg.warnings


def test_enabled_backends_drops_invalid_names_with_warning(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "ltm": {"enabled_backends": ["base-db", "../evil", "OK"]}})
    cfg = load_config(tmp_path)
    assert cfg.ltm.enabled_backends == ("base-db",)
    assert any("enabled_backends" in w for w in cfg.warnings)


def test_unknown_keys_preserved_and_reported(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "weird": 1, "ltm": {"foo": "bar"}})
    cfg = load_config(tmp_path)
    assert cfg.unknown.get("weird") == 1
    assert cfg.unknown.get("ltm.foo") == "bar"
    assert any("unknown config key" in w for w in cfg.warnings)
    save_config(tmp_path, cfg)  # unverändert zurückschreiben
    back = load_config(tmp_path)
    assert back.unknown.get("weird") == 1


def test_session_buffer_alias_maps_to_wm_enabled(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "ltm": {"session_buffer": True}})
    cfg = load_config(tmp_path)
    assert cfg.wm.enabled is True
    assert "ltm.session_buffer" not in cfg.unknown  # deprecated Alias, nicht in unknown
    assert any("session_buffer" in w and "deprecated" in w for w in cfg.warnings)


def test_corrupt_json_non_strict_gives_defaults_with_warning(tmp_path):
    (tmp_path / "memrack").mkdir()
    (tmp_path / "memrack" / "config.json").write_text("{not json", encoding="utf-8")
    cfg = load_config(tmp_path)
    assert cfg.ltm.search_top_k == 8
    assert any("config unreadable" in w for w in cfg.warnings)


def test_corrupt_json_strict_raises(tmp_path):
    (tmp_path / "memrack").mkdir()
    (tmp_path / "memrack" / "config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(tmp_path, strict=True)


def test_unknown_schema_version_warns_but_loads(tmp_path):
    _write_cfg(tmp_path, {"schema": 99, "ltm": {"search_top_k": 4}})
    cfg = load_config(tmp_path)
    assert cfg.ltm.search_top_k == 4  # bekannte Felder weiter gelesen
    assert any("schema" in w for w in cfg.warnings)


def test_save_patch_merges_sections_and_keeps_unknown(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "weird": 1, "ltm": {"search_top_k": 4}})
    cfg = save_patch(tmp_path, {"ltm": {"search_top_k": 12}})
    assert cfg.ltm.search_top_k == 12
    assert cfg.unknown.get("weird") == 1  # unknown bleibt erhalten


def test_save_patch_flat_ltm_key_routed_into_ltm(tmp_path):
    cfg = save_patch(tmp_path, {"search_top_k": 12})  # flache Alt-Store-Abkürzung
    assert cfg.ltm.search_top_k == 12


def test_save_patch_invalid_value_raises(tmp_path):
    with pytest.raises(ConfigError):
        save_patch(tmp_path, {"ltm": {"search_top_k": "abc"}})


def test_log_level_validation(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "log_level": "debug"})
    assert load_config(tmp_path).log_level == "DEBUG"
    _write_cfg(tmp_path, {"schema": 1, "log_level": "LOUD"})
    cfg = load_config(tmp_path)
    assert cfg.log_level == "INFO"
    assert any("log_level" in w for w in cfg.warnings)


def test_known_keys_matches_dataclass_fields():
    kk = known_keys()
    assert kk["top"] == ("schema", "log_level")
    assert kk["ltm"] == tuple(f.name for f in dataclasses.fields(LtmConfig))
    assert kk["wm"] == tuple(f.name for f in dataclasses.fields(WmConfig))


# --- review r1 regressions ----------------------------------------------------


def test_unknown_literal_dotted_key_does_not_shadow_known_schema(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "schema.foo": 1})
    cfg = load_config(tmp_path)
    assert cfg.schema == 1
    assert cfg.unknown.get("schema.foo") == 1
    save_config(tmp_path, cfg)
    back = load_config(tmp_path)
    assert back.schema == 1
    assert back.unknown.get("schema.foo") == 1
    patched = save_patch(tmp_path, {"ltm": {"search_top_k": 4}})
    assert patched.schema == 1
    assert patched.ltm.search_top_k == 4
    assert load_config(tmp_path).schema == 1


def test_unknown_literal_dotted_and_nested_keys_both_preserved(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "foo.bar": 1, "foo": {"bar": 2}})
    cfg = load_config(tmp_path)
    assert len(cfg.unknown) == 2
    assert set(cfg.unknown.values()) == {1, 2}
    save_config(tmp_path, cfg)
    data = json.loads((tmp_path / "memrack" / "config.json").read_text(encoding="utf-8"))
    assert data["foo.bar"] == 1
    assert data["foo"]["bar"] == 2
    back = load_config(tmp_path)
    assert set(back.unknown.values()) == {1, 2}


def test_save_patch_deep_merges_unknown_objects(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "ltm": {"foo": {"a": 1, "b": 2}}})
    cfg = save_patch(tmp_path, {"ltm": {"foo": {"a": 3}}})
    assert cfg.unknown.get("ltm.foo.a") == 3
    assert cfg.unknown.get("ltm.foo.b") == 2
    back = load_config(tmp_path)
    assert back.unknown.get("ltm.foo.a") == 3
    assert back.unknown.get("ltm.foo.b") == 2


def test_non_finite_values_fallback_warning_and_strict_error(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "ltm": {"fanout_timeout_s": float("nan")},
        "wm": {"match_threshold": "inf"},
    })
    cfg = load_config(tmp_path)
    assert cfg.ltm.fanout_timeout_s == 5.0
    assert cfg.wm.match_threshold == 0.5
    assert any("fanout_timeout_s" in w for w in cfg.warnings)
    assert any("match_threshold" in w for w in cfg.warnings)
    with pytest.raises(ConfigError):
        load_config(tmp_path, strict=True)
    save_config(tmp_path, cfg)
    raw = (tmp_path / "memrack" / "config.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    json.loads(raw)
    _write_cfg(tmp_path, {"schema": 1, "ltm": {"fanout_timeout_s": float("nan")}})
    with pytest.raises(ConfigError):
        load_config(tmp_path, strict=True)
    with pytest.raises(ConfigError):
        save_patch(tmp_path, {"wm": {"match_threshold": float("inf")}})


def test_invalid_utf8_config_falls_back_and_strict_raises(tmp_path):
    (tmp_path / "memrack").mkdir()
    (tmp_path / "memrack" / "config.json").write_bytes(b"\xff\xfe{")
    cfg = load_config(tmp_path)
    assert cfg.ltm.search_top_k == 8
    assert any("config unreadable" in w for w in cfg.warnings)
    with pytest.raises(ConfigError):
        load_config(tmp_path, strict=True)


def test_huge_json_int_for_float_field_falls_back_and_strict_raises(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "ltm": {"fanout_timeout_s": 10**400}})
    cfg = load_config(tmp_path)
    assert cfg.ltm.fanout_timeout_s == 5.0
    assert any("fanout_timeout_s" in w for w in cfg.warnings)
    with pytest.raises(ConfigError):
        load_config(tmp_path, strict=True)

def test_unknown_non_finite_values_strict_raises_and_nonstrict_drops(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "future": float("inf"), "ltm": {"fine": 1}})
    with pytest.raises(ConfigError):
        load_config(tmp_path, strict=True)
    cfg = load_config(tmp_path)
    assert "future" not in cfg.unknown
    assert cfg.unknown.get("ltm.fine") == 1
    assert any("non-finite" in w for w in cfg.warnings)
    patched = save_patch(tmp_path, {"ltm": {"search_top_k": 9}})
    assert patched.ltm.search_top_k == 9


def test_to_json_collision_reports_collision_not_non_finite():
    cfg = Config()
    cfg.unknown["schema"] = 5
    with pytest.raises(ConfigError) as ei:
        cfg.to_json()
    assert "collides" in str(ei.value)
    assert "non-finite" not in str(ei.value)


# --- wm.recall_backends -------------------------------------------------------

DEFAULT_RECALL_BACKENDS = {
    "base-db": {"queue": 5, "cooldown_s": 0},
    "state-episodic": {"queue": 2, "cooldown_s": 10},
    "wiki": {"queue": 1, "cooldown_s": 5},
    "vec": {"queue": 2, "cooldown_s": 30},
    "default": {"queue": 1, "cooldown_s": 10},
}


def test_recall_backends_default_table_exact():
    cfg = default_config()
    assert cfg.wm.recall_backends == DEFAULT_RECALL_BACKENDS
    assert isinstance(cfg.wm.recall_backends["base-db"]["queue"], int)
    assert isinstance(cfg.wm.recall_backends["vec"]["cooldown_s"], float)
    # every new WmConfig gets its own copy of the table (shared state would leak)
    other = WmConfig()
    cfg.wm.recall_backends["wiki"]["queue"] = 9
    assert other.recall_backends["wiki"]["queue"] == 1


def test_recall_backends_roundtrip_through_save_and_load(tmp_path):
    cfg = default_config()
    cfg.wm.recall_backends["wiki"] = {"queue": 3, "cooldown_s": 7.5}
    save_config(tmp_path, cfg)
    data = json.loads((tmp_path / "memrack" / "config.json").read_text(encoding="utf-8"))
    assert data["wm"]["recall_backends"]["wiki"] == {"queue": 3, "cooldown_s": 7.5}
    back = load_config(tmp_path)
    assert back.warnings == []
    assert back.wm.recall_backends == cfg.wm.recall_backends
    assert back.as_dict()["wm"]["recall_backends"] == cfg.wm.recall_backends
    # recall_backends is a known wm field, not an unknown key
    assert not any("recall_backends" in key for key in back.unknown)


def test_recall_backends_partial_override_keeps_other_defaults(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "wm": {"recall_backends": {"wiki": {"queue": "2", "cooldown_s": "1.5"}}},
    })
    cfg = load_config(tmp_path)
    assert cfg.warnings == []
    table = cfg.wm.recall_backends
    assert table["wiki"] == {"queue": 2, "cooldown_s": 1.5}
    assert table["base-db"] == {"queue": 5, "cooldown_s": 0.0}
    assert table["state-episodic"] == {"queue": 2, "cooldown_s": 10.0}
    assert table["vec"] == {"queue": 2, "cooldown_s": 30.0}
    assert table["default"] == {"queue": 1, "cooldown_s": 10.0}


def test_recall_backends_custom_backend_and_partial_entry(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "wm": {"recall_backends": {"custom": {"queue": 4}, "default": {"cooldown_s": 3}}},
    })
    cfg = load_config(tmp_path)
    table = cfg.wm.recall_backends
    # missing cooldown_s falls back to the `default` entry (unknown backend template)
    assert table["custom"] == {"queue": 4, "cooldown_s": 10.0}
    assert table["default"] == {"queue": 1, "cooldown_s": 3.0}


def test_recall_backends_queue_accepts_bounds(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "wm": {"recall_backends": {"base-db": {"queue": 0}, "wiki": {"queue": 32}}},
    })
    cfg = load_config(tmp_path)
    assert cfg.warnings == []
    assert cfg.wm.recall_backends["base-db"]["queue"] == 0
    assert cfg.wm.recall_backends["wiki"]["queue"] == 32


def test_recall_backends_invalid_queue_falls_back_to_default_with_warning(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "wm": {"recall_backends": {
            "base-db": {"queue": "abc"},
            "wiki": {"queue": 33},
            "vec": {"queue": -1},
            "custom": {"queue": 99},
        }},
    })
    cfg = load_config(tmp_path)
    table = cfg.wm.recall_backends
    assert table["base-db"]["queue"] == 5
    assert table["wiki"]["queue"] == 1
    assert table["vec"]["queue"] == 2
    assert table["custom"]["queue"] == 1  # unknown backend falls back to `default`
    warnings = [w for w in cfg.warnings if "recall_backends" in w]
    assert len(warnings) == 4
    assert all("queue" in w for w in warnings)


def test_recall_backends_invalid_cooldown_falls_back_to_default_with_warning(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "wm": {"recall_backends": {
            "state-episodic": {"cooldown_s": "soon"},
            "wiki": {"cooldown_s": 3601},
            "vec": {"cooldown_s": float("nan")},
        }},
    })
    cfg = load_config(tmp_path)
    table = cfg.wm.recall_backends
    assert table["state-episodic"]["cooldown_s"] == 10.0
    assert table["wiki"]["cooldown_s"] == 5.0
    assert table["vec"]["cooldown_s"] == 30.0
    assert len([w for w in cfg.warnings if "cooldown_s" in w]) == 3
    assert cfg.wm.recall_backends["wiki"]["queue"] == 1  # untouched sibling kept


def test_recall_backends_drops_invalid_backend_name_with_warning(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "wm": {"recall_backends": {"../evil": {"queue": 1}, "OK": {"queue": 2}}},
    })
    cfg = load_config(tmp_path)
    table = cfg.wm.recall_backends
    assert "../evil" not in table
    assert "OK" not in table  # safe_name is lowercase-only
    assert table == DEFAULT_RECALL_BACKENDS
    assert len([w for w in cfg.warnings if "recall_backends" in w]) == 2


def test_recall_backends_ignores_unknown_entry_key_with_warning(tmp_path):
    _write_cfg(tmp_path, {
        "schema": 1,
        "wm": {"recall_backends": {"wiki": {"queue": 2, "burst": 4}}},
    })
    cfg = load_config(tmp_path)
    assert cfg.wm.recall_backends["wiki"] == {"queue": 2, "cooldown_s": 5.0}
    assert any("burst" in w for w in cfg.warnings)


def test_recall_backends_non_mapping_entry_and_section_fallback(tmp_path):
    _write_cfg(tmp_path, {"schema": 1, "wm": {"recall_backends": {"wiki": 5}}})
    cfg = load_config(tmp_path)
    assert cfg.wm.recall_backends["wiki"] == {"queue": 1, "cooldown_s": 5.0}
    assert any("recall_backends.wiki" in w for w in cfg.warnings)
    _write_cfg(tmp_path, {"schema": 1, "wm": {"recall_backends": "nope"}})
    cfg = load_config(tmp_path)
    assert cfg.wm.recall_backends == DEFAULT_RECALL_BACKENDS
    assert any("recall_backends" in w for w in cfg.warnings)


def test_recall_backends_strict_raises_for_every_invalid_form(tmp_path):
    bad_sections = [
        "nope",
        {"../evil": {"queue": 1}},
        {"wiki": 5},
        {"wiki": {"queue": "abc"}},
        {"wiki": {"queue": 33}},
        {"wiki": {"queue": 0, "cooldown_s": -0.5}},
        {"wiki": {"cooldown_s": 3601}},
        {"wiki": {"queue": 1, "burst": 4}},
    ]
    for bad in bad_sections:
        _write_cfg(tmp_path, {"schema": 1, "wm": {"recall_backends": bad}})
        with pytest.raises(ConfigError):
            load_config(tmp_path, strict=True)


def test_recall_backends_save_patch_deep_merges_into_the_table(tmp_path):
    cfg = save_patch(tmp_path, {"wm": {"recall_backends": {"wiki": {"queue": 4}}}})
    assert cfg.wm.recall_backends["wiki"] == {"queue": 4, "cooldown_s": 5.0}
    assert cfg.wm.recall_backends["vec"] == {"queue": 2, "cooldown_s": 30.0}
    back = load_config(tmp_path)
    assert back.wm.recall_backends == cfg.wm.recall_backends
    with pytest.raises(ConfigError):
        save_patch(tmp_path, {"wm": {"recall_backends": {"wiki": {"queue": 99}}}})
