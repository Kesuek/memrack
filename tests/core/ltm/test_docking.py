"""tests/core/ltm/test_docking.py — contract tests for the docking machine (L4)."""

import datetime as _dt

import yaml

from memrack_core.ltm import docking as D


CAP = 64


def _schema(name):
    return {
        "type": "function",
        "function": {"name": name, "description": "d", "parameters": {}},
    }


class FakeProvider:
    plugin_version = "9.9.9"

    def __init__(self, name="fakesvc", tools=None, available=True):
        self.name = name
        self._tools = [_schema("fake_1"), _schema("fake_2")] if tools is None else tools
        self._available = available

    def is_available(self):
        return self._available

    def initialize(self, session_id="", **kwargs):
        return None

    def get_tool_schemas(self):
        return list(self._tools)

    def handle_tool_call(self, tool_name, args, **kwargs):
        return '{"tool": "%s"}' % tool_name

    def system_prompt_block(self):
        return "FAKE-PROVIDER-BLOCK"

    def prefetch(self, query, *, session_id=""):
        return "FAKE-RECALL"

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        return None

    def on_memory_write(self, action, target, content, metadata=None, *, session_id=""):
        return {"status": "stored"}

    def on_session_end(self, messages, *, session_id=""):
        return None

    def shutdown(self):
        return None


class FakePrefetchOnly(FakeProvider):
    def __init__(self, name="quietprov"):
        super().__init__(name=name, tools=[])


class FakeColliding(FakeProvider):
    def get_tool_schemas(self):
        return [_schema("fake_1"), _schema("fake_1")]


class _Hub:
    def __init__(self, dirs=(), entries=()):
        self.dirs = set(dirs)
        self.entries = set(entries)

    def find_provider_dir(self, name):
        return ("/hub/%s" % name) if name in self.dirs else None

    def find_provider_entry_point(self, name):
        return ({"entry": name} if name in self.entries else None)


def _offer(name, version="9.9.9"):
    return {"name": name, "source": "user", "version": version, "dir": None, "active": False}


def _loader_of(provider):
    return lambda: provider


def _dock_dir(home):
    return home / "plugins" / "memrack" / "backends.d"


def _write_card(home, name, card):
    dock = _dock_dir(home)
    dock.mkdir(parents=True, exist_ok=True)
    (dock / name).write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _review(home, name, best_for="human text", limits="human limits"):
    card_path = _dock_dir(home) / ("%s.yaml" % name)
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    card["draft"] = False
    card["best_for"] = best_for
    card["limits"] = limits
    card_path.write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return card_path


def _flag_ts(days_ago, now=None):
    base = now or _dt.datetime.now(_dt.timezone.utc)
    ts = base - _dt.timedelta(days=days_ago)
    return ts.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def _dock_one(home, name="fakesvc", provider=None, **kwargs):
    fake = provider or FakeProvider(name)
    out = D.dock(name, probe=True, loader=_loader_of(fake),
                 offers=[_offer(name)], hermes_home=str(home), **kwargs)
    assert out.get("status") == "draft-docked", out
    return fake


# ── probe ────────────────────────────────────────────────────────────────────


def test_probe_classifies_per_provider(tmp_path):
    toolish = D.probe("toolish", loader=_loader_of(FakeProvider("toolish")),
                      hermes_home=str(tmp_path))
    quiet = D.probe("quietprov", loader=_loader_of(FakePrefetchOnly()),
                    hermes_home=str(tmp_path))
    assert quiet["classification"] == "prefetch-only"
    assert toolish["classification"] == "query-capable"
    assert toolish["abc_occupied"] is True
    assert "probed_at" in toolish["evidence"]
    assert toolish["provider_version"] == "9.9.9"


def test_probe_mirrors_tool_names_bounded_and_deterministic(tmp_path):
    fake = FakeProvider("fakesvc")
    first = D.probe("fakesvc", loader=_loader_of(fake), hermes_home=str(tmp_path))
    second = D.probe("fakesvc", loader=_loader_of(fake), hermes_home=str(tmp_path))
    assert first["mirror_tools"] == second["mirror_tools"]
    assert first["mirror_tools"] == [
        {"tool": "fake_1", "effective": "memrack__fakesvc__fake_1"},
        {"tool": "fake_2", "effective": "memrack__fakesvc__fake_2"},
    ]

    long_tool = "x" * 80
    long_provider = FakeProvider("longprov", tools=[_schema(long_tool)])
    report = D.probe("longprov", loader=_loader_of(long_provider), hermes_home=str(tmp_path))
    effective = report["mirror_tools"][0]["effective"]
    assert len(effective) <= CAP
    assert effective.startswith("mr__")
    other = D.probe("otherprov", loader=_loader_of(long_provider),
                    hermes_home=str(tmp_path))
    assert other["mirror_tools"][0]["effective"] != effective


def test_probe_without_loader_refused_fail_closed(tmp_path):
    out = D.probe("ghost", loader=None, hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert out["abc_occupied"] is False
    assert out["gap"]
    assert out["mirror_tools"] == []


def test_probe_loader_raising_refused_fail_closed(tmp_path):
    def broken():
        raise RuntimeError("provider exploded in isolation")

    out = D.probe("broken", loader=broken, hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert "instantiation failed" in out["gap"]
    assert "RuntimeError" in out["gap"]


def test_probe_missing_instance_refused(tmp_path):
    out = D.probe("missing", loader=lambda: None, hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert "not loadable" in out["gap"] or "not installed" in out["gap"]


def test_probe_non_provider_object_refused(tmp_path):
    class NotAProvider:
        name = "nope"

    out = D.probe("nope", loader=lambda: NotAProvider(), hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert out["abc_occupied"] is False
    assert "no dockable memory provider" in out["gap"] or "missing" in out["gap"]


def test_probe_mirror_collision_refused_fail_closed(tmp_path):
    out = D.probe("collider", loader=_loader_of(FakeColliding("collider")),
                  hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert "collision" in (out.get("error") or "").lower()
    assert out["mirror_tools"] == []


def test_probe_reports_unavailable_provider(tmp_path):
    out = D.probe("shy", loader=_loader_of(FakeProvider("shy", available=False)),
                  hermes_home=str(tmp_path))
    assert out["available"] is False
    refused = D.dock("shy", probe=True, loader=_loader_of(FakeProvider("shy", available=False)),
                     offers=[_offer("shy")], hermes_home=str(tmp_path))
    assert refused["refused"] is True
    assert "unavailable" in refused["gap"]


# ── dock name law / shim detection ───────────────────────────────────────────


def test_resolve_dock_path_name_law(tmp_path):
    good = D.resolve_dock_path("base-db", hermes_home=str(tmp_path))
    assert good == _dock_dir(tmp_path.resolve()) / "base-db.yaml"
    parked = D.resolve_dock_path("base-db", hermes_home=str(tmp_path), parked=True)
    assert parked.name == "disabled-base-db.yaml"
    shim = D.resolve_dock_path("base-db", hermes_home=str(tmp_path), suffix=".py")
    assert shim.name == "base-db.py"
    for bad in ("../escape", "a/b", "Upper", "", "  ", "na.me"):
        try:
            D.resolve_dock_path(bad, hermes_home=str(tmp_path))
        except D.DockNameError:
            pass
        else:
            raise AssertionError("accepted invalid dock name %r" % bad)


def test_resolve_dock_path_refuses_symlink_escape(tmp_path):
    dock = _dock_dir(tmp_path)
    dock.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.yaml"
    outside.write_text("name: outside\n", encoding="utf-8")
    (dock / "evil.yaml").symlink_to(outside)
    try:
        D.resolve_dock_path("evil", hermes_home=str(tmp_path))
    except D.DockNameError as exc:
        assert "containment" in str(exc)
    else:
        raise AssertionError("symlinked card outside the dock dir was accepted")


def test_is_generated_shim_marker_detection(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    assert D.is_generated_shim(dock / "fakesvc.py") is True
    (dock / "user.py").write_text("def export_backend():\n    return None\n", encoding="utf-8")
    assert D.is_generated_shim(dock / "user.py") is False
    assert D.is_generated_shim(dock / "missing.py") is False


def test_write_draft_card_adapter_hooks_injectable(tmp_path):
    fake = FakeProvider("fakesvc")
    report = D.probe("fakesvc", loader=_loader_of(fake), hermes_home=str(tmp_path))
    written = D.write_draft_card(
        "fakesvc", report, hermes_home=str(tmp_path),
        adapter_module="my_adapter", adapter_path="/opt/adapter.py",
    )
    shim_text = (tmp_path / "plugins" / "memrack" / "backends.d" / "fakesvc.py").read_text(
        encoding="utf-8"
    )
    assert "my_adapter" in shim_text and "/opt/adapter.py" in shim_text
    assert written["card"]["draft"] is True
    assert D.DEFAULT_ADAPTER_MODULE
    plain = D.write_draft_card("fakesvc", report, hermes_home=str(tmp_path))
    shim_default = (tmp_path / "plugins" / "memrack" / "backends.d" / "fakesvc.py").read_text(
        encoding="utf-8"
    )
    assert D.DEFAULT_ADAPTER_MODULE in shim_default
    assert plain["shim"].endswith("fakesvc.py")


# ── dock dispatcher ──────────────────────────────────────────────────────────


def test_dock_offer_only_never_docks(tmp_path):
    fake = FakeProvider("fakesvc")
    out = D.dock("fakesvc", probe=False, loader=_loader_of(fake),
                 offers=[_offer("fakesvc")], hermes_home=str(tmp_path))
    assert out.get("status") == "offered"
    assert out.get("offer")
    assert not (_dock_dir(tmp_path) / "fakesvc.yaml").exists()


def test_dock_probe_writes_draft_card_and_shim(tmp_path):
    fake = _dock_one(tmp_path)
    dock = _dock_dir(tmp_path.resolve())
    card_path = dock / "fakesvc.yaml"
    shim_path = dock / "fakesvc.py"
    assert card_path.is_file() and shim_path.is_file()
    assert (card_path.stat().st_mode & 0o777) == 0o600
    assert (shim_path.stat().st_mode & 0o777) == 0o600
    assert (dock.stat().st_mode & 0o777) == 0o700
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    assert card["draft"] is True
    assert card["name"] == card["provider"] == "fakesvc"
    assert card["module"] == "fakesvc.py"
    assert (dock / card["module"]).is_file()
    assert isinstance(card["search"], list)
    assert card["best_for"].strip().upper().startswith("PLACEHOLDER")
    assert card["limits"].strip().upper().startswith("PLACEHOLDER")
    assert card["evidence"]["probed_at"]
    assert card["evidence"]["provider_version"] == fake.plugin_version
    assert card["mirror_tools"]["fake_1"] == "memrack__fakesvc__fake_1"
    assert D.is_generated_shim(shim_path) is True


def test_dock_refuses_unknown_provider(tmp_path):
    out = D.dock("ghost", probe=True, offers=[_offer("fakesvc")],
                 hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert "not an installed" in out["gap"]
    assert not (_dock_dir(tmp_path) / "ghost.yaml").exists()


def test_dock_refuses_active_provider(tmp_path):
    offer = _offer("fakesvc")
    offer["active"] = True
    out = D.dock("fakesvc", probe=True, offers=[offer], hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert "active" in out["gap"]


def test_dock_refuses_invalid_name(tmp_path):
    out = D.dock("../evil", probe=True, hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert out.get("error")


def test_dock_probe_refuses_broken_provider_without_card(tmp_path):
    def broken():
        raise RuntimeError("boom")

    out = D.dock("fakesvc", probe=True, loader=broken, offers=[_offer("fakesvc")],
                 hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert out.get("gap")
    assert not (_dock_dir(tmp_path) / "fakesvc.yaml").exists()
    assert not (_dock_dir(tmp_path) / "fakesvc.py").exists()


def test_dock_refuses_overwriting_reviewed_card(tmp_path):
    _dock_one(tmp_path)
    card_path = _review(tmp_path, "fakesvc")
    before = card_path.read_bytes()
    out = D.dock("fakesvc", probe=True, loader=_loader_of(FakeProvider("fakesvc")),
                 offers=[_offer("fakesvc")], hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert "REVIEWED" in out["gap"]
    assert card_path.read_bytes() == before


def test_dock_refuses_unreadable_card(tmp_path):
    _dock_one(tmp_path)
    card_path = _dock_dir(tmp_path) / "fakesvc.yaml"
    card_path.write_text("name: [unclosed\n", encoding="utf-8")
    out = D.dock("fakesvc", probe=True, loader=_loader_of(FakeProvider("fakesvc")),
                 offers=[_offer("fakesvc")], hermes_home=str(tmp_path))
    assert out["refused"] is True
    assert "unreadable card" in out["gap"]


def test_dock_list_and_show(tmp_path):
    _dock_one(tmp_path)
    listing = D.dock_list(offers=[_offer("fakesvc"), _offer("otheroffer")],
                          hermes_home=str(tmp_path))
    assert [o["name"] for o in listing["offers"]] == ["otheroffer"]
    rows = listing["cards"]
    assert len(rows) == 1
    row = rows[0]
    assert row["provider"] == "fakesvc"
    assert row["draft"] is True
    assert row["module"] == "fakesvc.py"
    assert row["mirror_tools"]["fake_1"] == "memrack__fakesvc__fake_1"
    shown = D.dock_show("fakesvc", hermes_home=str(tmp_path))
    assert shown["provider"] == "fakesvc"
    assert shown["draft"] is True
    assert shown["file"] == "fakesvc.yaml"
    assert shown["mirror_tools"]["fake_1"] == "memrack__fakesvc__fake_1"
    missing = D.dock_show("nosuch", hermes_home=str(tmp_path))
    assert missing["error"] == "no card on file"
    bad = D.dock_show("../evil", hermes_home=str(tmp_path))
    assert "error" in bad


def test_dock_remove_removes_card_and_generated_shim(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    out = D.dock_remove("fakesvc", hermes_home=str(tmp_path))
    assert out["removed"] is True
    assert out["removed_shims"] == ["fakesvc.py"]
    assert not (dock / "fakesvc.yaml").exists()
    assert not (dock / "fakesvc.py").exists()
    again = D.dock_remove("fakesvc", hermes_home=str(tmp_path))
    assert again["removed"] is False
    assert not again.get("error")


def test_dock_remove_keeps_user_owned_module(tmp_path):
    dock = _dock_dir(tmp_path)
    dock.mkdir(parents=True, exist_ok=True)
    (dock / "user_mod.py").write_text(
        "def export_backend():\n    return None\n", encoding="utf-8"
    )
    _write_card(tmp_path, "usersvc.yaml", {"name": "usersvc", "module": "user_mod.py"})
    out = D.dock_remove("usersvc", hermes_home=str(tmp_path))
    assert out["removed"] is True
    assert (dock / "user_mod.py").exists()
    kept = {entry["file"]: entry["reason"] for entry in out["kept_shims"]}
    assert "user_mod.py" in kept
    assert "not machine-generated" in kept["user_mod.py"]


def test_dock_remove_rejects_outside_symlink_shim(tmp_path):
    dock = _dock_dir(tmp_path)
    dock.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.py"
    outside.write_text('"""Auto-generated by the memrack docking machine\n', encoding="utf-8")
    (dock / "linksvc.py").symlink_to(outside)
    _write_card(tmp_path, "linksvc.yaml", {"name": "linksvc", "module": "linksvc.py"})
    out = D.dock_remove("linksvc", hermes_home=str(tmp_path))
    assert out["removed"] is True
    assert outside.exists()
    kept = {entry["file"]: entry["reason"] for entry in out["kept_shims"]}
    assert "containment" in kept["linksvc.py"]


def test_dock_remove_removes_parked_card_variant(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    (dock / "fakesvc.yaml").rename(dock / "disabled-fakesvc.yaml")
    out = D.dock_remove("fakesvc", hermes_home=str(tmp_path))
    assert out["removed"] is True
    assert not (dock / "disabled-fakesvc.yaml").exists()


# ── drift recheck ────────────────────────────────────────────────────────────


def test_drift_recheck_same_version_no_churn(tmp_path):
    _dock_one(tmp_path)
    card_path = _dock_dir(tmp_path) / "fakesvc.yaml"
    before = card_path.read_bytes()
    out = D.drift_recheck("fakesvc", loader=_loader_of(FakeProvider("fakesvc")),
                          hermes_home=str(tmp_path))
    assert out["drifted"] is False
    assert "same version" in out["note"]
    assert card_path.read_bytes() == before


def test_drift_recheck_version_change_appends_revision(tmp_path):
    _dock_one(tmp_path)
    updated = FakeProvider("fakesvc")
    updated.plugin_version = "10.0.0"
    out = D.drift_recheck("fakesvc", loader=_loader_of(updated), hermes_home=str(tmp_path))
    assert out["drifted"] is True and out["revised"] is True
    assert out["from_version"] == "9.9.9" and out["to_version"] == "10.0.0"
    card = yaml.safe_load((_dock_dir(tmp_path) / "fakesvc.yaml").read_text(encoding="utf-8"))
    assert len(card["revisions"]) == 1
    assert card["revisions"][0]["from_version"] == "9.9.9"
    assert card["revisions"][0]["to_version"] == "10.0.0"
    assert card["evidence"]["provider_version"] == "10.0.0"
    again = D.drift_recheck("fakesvc", loader=_loader_of(updated), hermes_home=str(tmp_path))
    assert again["drifted"] is False
    card2 = yaml.safe_load((_dock_dir(tmp_path) / "fakesvc.yaml").read_text(encoding="utf-8"))
    assert len(card2["revisions"]) == 1


def test_drift_recheck_no_card(tmp_path):
    out = D.drift_recheck("fakesvc", loader=_loader_of(FakeProvider("fakesvc")),
                          hermes_home=str(tmp_path))
    assert out["drifted"] is False
    assert "no card on file" in out["error"]


def test_drift_recheck_provider_gone_keeps_card(tmp_path):
    _dock_one(tmp_path)
    card_path = _dock_dir(tmp_path) / "fakesvc.yaml"
    before = card_path.read_bytes()
    out = D.drift_recheck("fakesvc", loader=lambda: None, hermes_home=str(tmp_path))
    assert out["drifted"] is False
    assert "fail-closed" in out["error"]
    assert card_path.read_bytes() == before
    no_loader = D.drift_recheck("fakesvc", loader=None, hermes_home=str(tmp_path))
    assert no_loader["drifted"] is False
    assert "loader" in no_loader["error"]


# ── uninstall grace + retention ──────────────────────────────────────────────


def test_uninstall_probe_install_loss_vs_present():
    gone = D.uninstall_probe("svc", hub=_Hub(), loader=lambda: None)
    assert gone["installed"] is False
    present = D.uninstall_probe("svc", hub=_Hub(dirs=["svc"]), loader=lambda: None)
    assert present["installed"] is True
    entry = D.uninstall_probe("svc", hub=_Hub(entries=["svc"]), loader=lambda: None)
    assert entry["installed"] is True
    live = D.uninstall_probe("svc", hub=_Hub(), loader=lambda: FakeProvider("svc"))
    assert live["installed"] is True
    unknown = D.uninstall_probe("svc", hub=None, loader=lambda: FakeProvider("svc"))
    assert unknown["installed"] is None


def test_grace_gate_keys_on_machine_docked_cards_only():
    assert D._grace_gate({"name": "x", "evidence": {"probed_at": "t"}, "revisions": []}) is True
    assert D._grace_gate({"name": "x", "revisions": [{"from_version": "1"}]}) is True
    assert D._grace_gate({"name": "x", "module": "svc.py"}) is False
    assert D._grace_gate({}) is False


def test_grace_note_wording():
    never = D.grace_note(-1)
    assert "uninstalled — parked" in never and "indefinitely" in never
    immediate = D.grace_note(0)
    assert "removed at this initialize" in immediate
    note = D.grace_note(14, now=_dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc))
    assert "kept until 2026-01-15" in note


def test_retention_days_and_age_helpers():
    assert D._retention_days(None) == 14
    assert D._retention_days("") == 14
    assert D._retention_days("garbage") == 14
    assert D._retention_days(True) == 14
    assert D._retention_days(0) == 0
    assert D._retention_days(-3) == -1
    assert D._retention_days("30") == 30
    assert D._age_days("not-a-clock") is None


def test_dock_refresh_parks_uninstalled_provider(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    shim_before = (dock / "fakesvc.py").read_text(encoding="utf-8")
    out = D.dock("fakesvc", refresh=True, loader=lambda: None, hub=_Hub(),
                 hermes_home=str(tmp_path))
    assert out["status"] == "uninstalled-parked", out
    assert not (dock / "fakesvc.yaml").exists()
    parked = yaml.safe_load((dock / "disabled-fakesvc.yaml").read_text(encoding="utf-8"))
    assert parked["uninstalled_at"]
    assert "uninstalled — parked" in parked["uninstall_note"]
    assert "until" in parked["uninstall_note"]
    assert (dock / "fakesvc.py").read_text(encoding="utf-8") == shim_before
    again = D.dock("fakesvc", refresh=True, loader=lambda: None, hub=_Hub(),
                   hermes_home=str(tmp_path))
    parked_before = (dock / "disabled-fakesvc.yaml").read_bytes()
    assert again["status"] == "still-uninstalled", again
    assert again["days_left"] is not None and again["days_left"] > 0
    third = D.dock("fakesvc", refresh=True, loader=lambda: None, hub=_Hub(),
                   hermes_home=str(tmp_path))
    assert third["status"] == "still-uninstalled"
    assert (dock / "disabled-fakesvc.yaml").read_bytes() == parked_before


def test_dock_refresh_restores_reinstalled_flagged_card(tmp_path):
    _dock_one(tmp_path)
    D.dock("fakesvc", refresh=True, loader=lambda: None, hub=_Hub(),
           hermes_home=str(tmp_path))
    dock = _dock_dir(tmp_path)
    parked_before = yaml.safe_load(
        (dock / "disabled-fakesvc.yaml").read_text(encoding="utf-8")
    )
    out = D.dock("fakesvc", refresh=True, loader=_loader_of(FakeProvider("fakesvc")),
                 hub=_Hub(dirs=["fakesvc"]), hermes_home=str(tmp_path))
    assert out["status"] == "restored-from-uninstall", out
    assert (dock / "fakesvc.yaml").exists()
    assert not (dock / "disabled-fakesvc.yaml").exists()
    card = yaml.safe_load((dock / "fakesvc.yaml").read_text(encoding="utf-8"))
    assert "uninstalled_at" not in card
    assert "uninstall_note" not in card
    assert card["best_for"] == parked_before["best_for"]


def test_dock_refresh_leaves_explicit_park_untouched(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    (dock / "fakesvc.yaml").rename(dock / "disabled-fakesvc.yaml")
    out = D.dock("fakesvc", refresh=True, loader=_loader_of(FakeProvider("fakesvc")),
                 hub=_Hub(dirs=["fakesvc"]), hermes_home=str(tmp_path))
    assert out["status"] == "parked-untouched", out
    assert (dock / "disabled-fakesvc.yaml").exists()


def test_dock_refresh_unflags_reinstalled_active_card(tmp_path):
    _dock_one(tmp_path)
    card_path = _dock_dir(tmp_path) / "fakesvc.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    card["uninstalled_at"] = _flag_ts(1)
    card["uninstall_note"] = "kept until later"
    card_path.write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    out = D.dock("fakesvc", refresh=True, loader=_loader_of(FakeProvider("fakesvc")),
                 hub=_Hub(dirs=["fakesvc"]), hermes_home=str(tmp_path))
    assert out["status"] == "installed-again", out
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    assert "uninstalled_at" not in card and "uninstall_note" not in card


def test_retention_cleanup_removes_expired_card_and_shim_with_backup(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    (dock / "fakesvc.yaml").rename(dock / "disabled-fakesvc.yaml")
    card_path = dock / "disabled-fakesvc.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    card["uninstalled_at"] = _flag_ts(15)
    card["uninstall_note"] = "kept until yesterday"
    card_path.write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report = D.retention_cleanup(str(tmp_path))
    assert len(report) == 1
    entry = report[0]
    assert entry["provider"] == "fakesvc"
    assert entry["note"] == "removed card fakesvc after retention"
    assert not card_path.exists()
    assert not (dock / "fakesvc.py").exists()
    backups = tmp_path / "plugin-data" / "memrack" / "removed-cards"
    names = sorted(p.name for p in backups.iterdir())
    assert any(n.endswith("disabled-fakesvc.yaml") for n in names), names
    assert any(n.endswith("fakesvc.py") for n in names), names


def test_retention_cleanup_zero_removes_immediately(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    (dock / "fakesvc.yaml").rename(dock / "disabled-fakesvc.yaml")
    card_path = dock / "disabled-fakesvc.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    card["uninstalled_at"] = _flag_ts(0)
    card_path.write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    report = D.retention_cleanup(str(tmp_path), retention_days=0)
    assert [r["provider"] for r in report] == ["fakesvc"]
    assert not card_path.exists()


def test_retention_cleanup_minus_one_never_removes(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    (dock / "fakesvc.yaml").rename(dock / "disabled-fakesvc.yaml")
    card_path = dock / "disabled-fakesvc.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    card["uninstalled_at"] = _flag_ts(100)
    card_path.write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert D.retention_cleanup(str(tmp_path), retention_days=-1) == []
    assert card_path.exists()
    assert not (tmp_path / "plugin-data" / "memrack" / "removed-cards").exists()


def test_retention_cleanup_garbage_default_and_corrupt_clock(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    (dock / "fakesvc.yaml").rename(dock / "disabled-fakesvc.yaml")
    card_path = dock / "disabled-fakesvc.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    card["uninstalled_at"] = _flag_ts(10)
    card_path.write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert D.retention_cleanup(str(tmp_path), retention_days="garbage") == []
    assert card_path.exists()
    card["uninstalled_at"] = "not-a-clock"
    card_path.write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    assert D.retention_cleanup(str(tmp_path)) == []
    assert card_path.exists()


def test_uninstalled_cards_status_scan(tmp_path):
    _dock_one(tmp_path)
    dock = _dock_dir(tmp_path)
    (dock / "fakesvc.yaml").rename(dock / "disabled-fakesvc.yaml")
    card_path = dock / "disabled-fakesvc.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    card["uninstalled_at"] = _flag_ts(2)
    card["uninstall_note"] = "kept until soon"
    card_path.write_text(yaml.dump(card, allow_unicode=True, sort_keys=False), encoding="utf-8")
    rows = D.uninstalled_cards(str(tmp_path))
    assert len(rows) == 1
    row = rows[0]
    assert row["backend"] == "fakesvc"
    assert row["card"] == "disabled-fakesvc.yaml"
    assert row["state"] == "parked"
    assert row["note"] == "kept until soon"
    assert row["days_left"] is not None and row["days_left"] > 0
    indefinite = D.uninstalled_cards(str(tmp_path), retention_days=-1)
    assert indefinite[0]["days_left"] is None


def test_flag_and_unflag_card(tmp_path):
    dock = _dock_dir(tmp_path)
    dock.mkdir(parents=True, exist_ok=True)
    card_path = dock / "svc.yaml"
    card_path.write_text(yaml.dump({"name": "svc", "module": "svc.py"}), encoding="utf-8")
    flagged = D.flag_card(card_path, note="kept until later")
    assert flagged["card"] == "svc.yaml"
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    assert card["uninstalled_at"] and card["uninstall_note"] == "kept until later"
    cleared = D.unflag_card(card_path)
    assert cleared["flag_cleared"] is True
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    assert "uninstalled_at" not in card and "uninstall_note" not in card
    missing = D.flag_card(dock / "absent.yaml", note="x")
    assert "error" in missing
    assert not (dock / "absent.yaml").exists()


def test_docking_module_imports_no_host_plugin_package():
    import ast
    from pathlib import Path

    from memrack_core.ltm import docking as module

    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    tops = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            tops.add(node.module.split(".")[0])
    assert "plugins" not in tops
    assert "agent" not in tops
    assert "hermes_cli" not in tops
