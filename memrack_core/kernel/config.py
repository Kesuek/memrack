"""config.py — one config truth (JSON at <home>/memrack/config.json): defaults, validation, atomic save."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

from . import paths
from .log import get_logger

CONFIG_SCHEMA: int = 1
LOG_LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
MAX_UNKNOWN: int = 64

# wm.recall_backends: per-backend bounded queue + cooldown after a finished search.
RECALL_QUEUE_MAX: int = 32
RECALL_COOLDOWN_MAX_S: float = 3600.0
RECALL_ENTRY_KEYS: tuple[str, ...] = ("queue", "cooldown_s")
DEFAULT_RECALL_BACKENDS: dict[str, dict[str, Any]] = {
    "base-db": {"queue": 5, "cooldown_s": 0.0},
    "state-episodic": {"queue": 2, "cooldown_s": 10.0},
    "wiki": {"queue": 1, "cooldown_s": 5.0},
    "vec": {"queue": 2, "cooldown_s": 30.0},
    "default": {"queue": 1, "cooldown_s": 10.0},
}

_LOG = get_logger("kernel.config")

_TRUE_WORDS: tuple[str, ...] = ("true", "1", "yes", "on")
_FALSE_WORDS: tuple[str, ...] = ("false", "0", "no", "off")
_MAX_UNKNOWN_WARNINGS = 10


class ConfigError(ValueError):
    """Fehler beim strikten Laden/Schreiben der Config."""


class _InvalidValue(Exception):
    """Interne Marke: Wert ist nicht koerzierbar."""


def _default_recall_backends() -> dict[str, dict[str, Any]]:
    """Fresh copy of the default `wm.recall_backends` table (never shared between configs)."""
    return {name: dict(entry) for name, entry in DEFAULT_RECALL_BACKENDS.items()}


@dataclass
class LtmConfig:
    enabled_backends: tuple[str, ...] = ("base-db",)
    backend: str | None = None
    auto_enable: bool = False
    search_top_k: int = 8
    fanout_timeout_s: float = 5.0
    prefetch_max_chars: int = 4000
    dock_retention_days: int = 14
    embedding_model: str = "nomic-embed-text"
    ollama_host: str = "http://127.0.0.1:11434"
    embedding_endpoint: str = "ollama"
    embedding_base_url: str = ""
    embedding_api_key_env: str = ""
    vec_ingest_roots: tuple[str, ...] = ()
    vec_ingest_async: bool = False
    vec_backfill_batch: int = 8


@dataclass
class WmConfig:
    enabled: bool = False
    pin_max_score: int = 10
    pin_decay_per_turn: int = 1
    min_serve_score: int = 3
    match_threshold: float = 0.5
    max_seed_queries: int = 5
    budget_tokens: int = 300
    max_items: int = 8
    enter_score: int = 4
    keep_score: int = 1
    max_snippet_chars: int = 240
    hint_max_keywords: int = 8
    hint_keyword_min_len: int = 2
    hint_keyword_max_len: int = 40
    recall_budget_s: float = 2.0
    recall_limit: int = 8
    recall_backends: dict[str, dict[str, Any]] = field(
        default_factory=_default_recall_backends
    )


@dataclass
class Config:
    path: Path | None = None
    schema: int = CONFIG_SCHEMA
    log_level: str = "INFO"
    ltm: LtmConfig = field(default_factory=LtmConfig)
    wm: WmConfig = field(default_factory=WmConfig)
    unknown: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema": self.schema,
            "log_level": self.log_level,
            "ltm": _section_to_dict(self.ltm),
            "wm": _section_to_dict(self.wm),
        }
        for key in sorted(self.unknown):
            _place_unknown(data, key, _json_value(self.unknown[key]))
        return data

    def to_json(self) -> str:
        data = self.as_dict()
        try:
            text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        except ValueError as exc:
            raise ConfigError(f"config contains a non-finite number: {exc}") from exc
        return text + "\n"


def default_config() -> Config:
    return Config()


def known_keys() -> dict[str, tuple[str, ...]]:
    return {
        "top": ("schema", "log_level"),
        "ltm": tuple(f.name for f in fields(LtmConfig)),
        "wm": tuple(f.name for f in fields(WmConfig)),
    }


def load_config(home: str | Path, *, strict: bool = False) -> Config:
    sp = paths.scope_paths(home)
    config_file = sp.config_file
    try:
        raw = paths.read_text(config_file)
    except paths.PathLawError as exc:
        if strict:
            raise ConfigError(f"config unreadable ({exc})") from exc
        cfg = Config(path=config_file)
        cfg.warnings.append(f"config unreadable ({exc}) — defaults used")
        return cfg
    if raw is None:
        return Config(path=config_file)
    try:
        data = json.loads(raw)
    except ValueError as exc:
        if strict:
            raise ConfigError(f"config unreadable ({exc})") from exc
        cfg = Config(path=config_file)
        cfg.warnings.append(f"config unreadable ({exc}) — defaults used")
        return cfg
    if not isinstance(data, dict):
        reason = f"root is {type(data).__name__}, expected object"
        if strict:
            raise ConfigError(f"config unreadable ({reason})")
        cfg = Config(path=config_file)
        cfg.warnings.append(f"config unreadable ({reason}) — defaults used")
        return cfg
    return _parse_config_dict(data, config_file, strict=strict)


def save_config(home: str | Path, cfg: Config) -> Path:
    sp = paths.scope_paths(home)
    paths.atomic_write_text(sp.config_file, cfg.to_json(), mode=0o600)
    return sp.config_file


def save_patch(home: str | Path, patch: Mapping[str, Any]) -> Config:
    if not isinstance(patch, Mapping):
        raise ConfigError(f"patch must be a mapping, got {type(patch).__name__}")
    cfg = load_config(home)
    merged = cfg.as_dict()
    kk = known_keys()
    for key, value in patch.items():
        if key in ("ltm", "wm"):
            if not isinstance(value, Mapping):
                raise ConfigError(f"{key}: patch must be an object, got {type(value).__name__}")
            section = merged.get(key)
            if not isinstance(section, dict):
                section = {}
                merged[key] = section
            _deep_merge(section, value)
        elif key in kk["top"]:
            merged[key] = value
        elif key in kk["ltm"]:
            merged["ltm"][key] = value
        elif key in kk["wm"]:
            merged["wm"][key] = value
        else:
            existing = merged.get(key)
            if isinstance(value, Mapping) and isinstance(existing, dict):
                _deep_merge(existing, value)
            elif isinstance(value, Mapping):
                merged[key] = _deep_merge({}, value)
            else:
                merged[key] = value
    new_cfg = _parse_config_dict(merged, cfg.path, strict=True)
    save_config(home, new_cfg)
    return new_cfg


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    for key, value in patch.items():
        if isinstance(value, Mapping):
            existing = base.get(key)
            if isinstance(existing, dict):
                _deep_merge(existing, value)
            else:
                base[key] = _deep_merge({}, value)
        else:
            base[key] = value
    return base


# --- parsing and validation ---------------------------------------------------


def _parse_config_dict(data: Mapping[str, Any], path: Path | None, *, strict: bool = False) -> Config:
    cfg = Config(path=path)
    warnings = cfg.warnings

    if "schema" in data:
        raw = data["schema"]
        try:
            schema = _coerce_int(raw)
        except _InvalidValue:
            if strict:
                raise ConfigError(f"schema: invalid value {raw!r}") from None
            warnings.append(f"schema: invalid value {raw!r} (default {CONFIG_SCHEMA} used)")
            schema = CONFIG_SCHEMA
        cfg.schema = schema
        if schema != CONFIG_SCHEMA:
            warnings.append(
                f"schema: config schema {schema} (expected {CONFIG_SCHEMA}) — reading known fields"
            )

    if "log_level" in data:
        raw = data["log_level"]
        level = raw.strip().upper() if isinstance(raw, str) else ""
        if level in LOG_LEVELS:
            cfg.log_level = level
        else:
            if strict:
                raise ConfigError(f"log_level: invalid value {raw!r}") from None
            warnings.append(f"log_level: invalid value {raw!r} (default 'INFO' used)")

    ltm_data = _section_data(data, "ltm", warnings, strict)
    wm_data = _section_data(data, "wm", warnings, strict)

    alias_value: bool | None = None
    if "session_buffer" in ltm_data:
        raw_alias = ltm_data["session_buffer"]
        warnings.append("ltm.session_buffer is deprecated; use wm.enabled")
        try:
            alias_value = _coerce_bool(raw_alias)
        except _InvalidValue:
            if strict:
                raise ConfigError(f"ltm.session_buffer: invalid value {raw_alias!r}") from None
            warnings.append(f"ltm.session_buffer: invalid value {raw_alias!r} (ignored)")
            alias_value = None
    if alias_value is not None and "enabled" not in wm_data:
        wm_data = dict(wm_data)
        wm_data["enabled"] = alias_value

    ltm = _build_section(
        LtmConfig, "ltm", ltm_data, warnings, strict=strict, skip=("session_buffer",)
    )
    _clamp_ltm(ltm, warnings, strict)
    wm = _build_section(WmConfig, "wm", wm_data, warnings, strict=strict)
    _clamp_wm(wm, warnings, strict)

    cfg.ltm = ltm
    cfg.wm = wm
    _collect_unknown(data, ltm_data, wm_data, cfg, strict=strict)
    return cfg


def _section_data(
    data: Mapping[str, Any], key: str, warnings: list[str], strict: bool
) -> dict[str, Any]:
    if key not in data:
        return {}
    raw = data[key]
    if isinstance(raw, Mapping):
        return dict(raw)
    if strict:
        raise ConfigError(f"{key}: must be an object, got {type(raw).__name__}")
    warnings.append(f"{key}: invalid value {raw!r} (defaults used)")
    return {}


def _build_section(
    cls: type,
    prefix: str,
    data: Mapping[str, Any],
    warnings: list[str],
    *,
    strict: bool,
    skip: tuple[str, ...] = (),
) -> Any:
    section = cls()
    for f in fields(cls):
        name = f.name
        if name in skip or name not in data:
            continue
        raw = data[name]
        dotted = f"{prefix}.{name}"
        if name == "recall_backends":
            setattr(section, name, _coerce_recall_backends(raw, dotted, warnings, strict))
            continue
        default = f.default
        if name == "backend":
            setattr(section, name, _coerce_optional_name(raw, dotted, warnings, strict))
            continue
        try:
            if isinstance(default, bool):
                value: Any = _coerce_bool(raw)
            elif isinstance(default, int):
                value = _coerce_int(raw)
            elif isinstance(default, float):
                value = _coerce_float(raw)
            elif isinstance(default, tuple):
                value = _coerce_str_tuple(raw)
            elif isinstance(default, str):
                value = _coerce_str(raw)
            else:
                raise _InvalidValue
        except _InvalidValue:
            if strict:
                raise ConfigError(f"{dotted}: invalid value {raw!r}") from None
            warnings.append(f"{dotted}: invalid value {raw!r} (default {default!r} used)")
            continue
        if dotted == "ltm.enabled_backends":
            kept: list[str] = []
            for item in value:
                try:
                    kept.append(paths.safe_name(item, what="backend"))
                except paths.InvalidNameError:
                    if strict:
                        raise ConfigError(f"{dotted}: invalid name {item!r}") from None
                    warnings.append(f"{dotted}: dropped invalid name {item!r}")
            value = tuple(kept)
        setattr(section, name, value)
    return section


def _coerce_optional_name(
    raw: Any, dotted: str, warnings: list[str], strict: bool
) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            return paths.safe_name(text, what="backend")
        except paths.InvalidNameError:
            pass
    if strict:
        raise ConfigError(f"{dotted}: invalid name {raw!r}")
    warnings.append(f"{dotted}: invalid name {raw!r} (default None used)")
    return None


def _coerce_recall_backends(
    raw: Any, dotted: str, warnings: list[str], strict: bool
) -> dict[str, dict[str, Any]]:
    """Validate `wm.recall_backends` against the default table.

    Entries override the matching default entry; entries not listed keep their default.
    Unknown backend names are dropped (fail-closed in strict mode), invalid queue/cooldown
    values fall back to the effective default for that backend (the `default` entry for
    backends without a default row), unknown entry keys are ignored with a warning.
    """
    table = _default_recall_backends()
    if not isinstance(raw, Mapping):
        if strict:
            raise ConfigError(f"{dotted}: must be an object, got {type(raw).__name__}")
        warnings.append(f"{dotted}: invalid value {raw!r} (defaults used)")
        return table
    for key, entry in raw.items():
        try:
            name = paths.safe_name(key, what="backend")
        except paths.InvalidNameError:
            if strict:
                raise ConfigError(f"{dotted}: invalid backend name {key!r}") from None
            warnings.append(f"{dotted}: dropped invalid backend name {key!r}")
            continue
        base = table.get(name, table["default"])
        if not isinstance(entry, Mapping):
            if strict:
                raise ConfigError(
                    f"{dotted}.{name}: must be an object, got {type(entry).__name__}"
                )
            warnings.append(f"{dotted}.{name}: invalid value {entry!r} (default {base!r} used)")
            table[name] = dict(base)
            continue
        merged = dict(base)
        for sub_key, value in entry.items():
            if sub_key not in RECALL_ENTRY_KEYS:
                if strict:
                    raise ConfigError(f"{dotted}.{name}: unknown key {sub_key!r}")
                warnings.append(f"{dotted}.{name}: unknown key {sub_key!r} (ignored)")
                continue
            if sub_key == "queue":
                merged["queue"] = _coerce_recall_queue(
                    value, f"{dotted}.{name}.queue", base["queue"], warnings, strict
                )
            else:
                merged["cooldown_s"] = _coerce_recall_cooldown(
                    value, f"{dotted}.{name}.cooldown_s", base["cooldown_s"], warnings, strict
                )
        table[name] = merged
    return table


def _coerce_recall_queue(
    raw: Any, dotted: str, default: int, warnings: list[str], strict: bool
) -> int:
    try:
        value = _coerce_int(raw)
    except _InvalidValue:
        if strict:
            raise ConfigError(f"{dotted}: invalid value {raw!r}") from None
        warnings.append(f"{dotted}: invalid value {raw!r} (default {default!r} used)")
        return default
    if value < 0 or value > RECALL_QUEUE_MAX:
        if strict:
            raise ConfigError(f"{dotted}: value {value!r} out of range [0, {RECALL_QUEUE_MAX}]")
        warnings.append(
            f"{dotted}: value {value!r} out of range [0, {RECALL_QUEUE_MAX}] "
            f"(default {default!r} used)"
        )
        return default
    return value


def _coerce_recall_cooldown(
    raw: Any, dotted: str, default: float, warnings: list[str], strict: bool
) -> float:
    try:
        value = _coerce_float(raw)
    except _InvalidValue:
        if strict:
            raise ConfigError(f"{dotted}: invalid value {raw!r}") from None
        warnings.append(f"{dotted}: invalid value {raw!r} (default {default!r} used)")
        return default
    if value < 0.0 or value > RECALL_COOLDOWN_MAX_S:
        if strict:
            raise ConfigError(
                f"{dotted}: value {value!r} out of range [0.0, {RECALL_COOLDOWN_MAX_S}]"
            )
        warnings.append(
            f"{dotted}: value {value!r} out of range [0.0, {RECALL_COOLDOWN_MAX_S}] "
            f"(default {default!r} used)"
        )
        return default
    return value


def _clamp_ltm(ltm: LtmConfig, warnings: list[str], strict: bool) -> None:
    _clamp_field(ltm, "ltm", "search_top_k", 1, 32, warnings, strict)
    if ltm.fanout_timeout_s <= 0:
        if strict:
            raise ConfigError(f"ltm.fanout_timeout_s: value {ltm.fanout_timeout_s!r} must be > 0")
        warnings.append(
            f"ltm.fanout_timeout_s: value {ltm.fanout_timeout_s!r} must be > 0 "
            f"(default {LtmConfig.fanout_timeout_s!r} used)"
        )
        ltm.fanout_timeout_s = LtmConfig.fanout_timeout_s
    _clamp_field(ltm, "ltm", "prefetch_max_chars", 0, None, warnings, strict)
    _clamp_field(ltm, "ltm", "dock_retention_days", -1, None, warnings, strict)
    _clamp_field(ltm, "ltm", "vec_backfill_batch", 1, None, warnings, strict)


def _clamp_wm(wm: WmConfig, warnings: list[str], strict: bool) -> None:
    _clamp_field(wm, "wm", "pin_max_score", 1, None, warnings, strict)
    _clamp_field(wm, "wm", "pin_decay_per_turn", 1, None, warnings, strict)
    _clamp_field(wm, "wm", "budget_tokens", 0, None, warnings, strict)
    _clamp_field(wm, "wm", "max_items", 0, None, warnings, strict)
    _clamp_field(wm, "wm", "recall_limit", 1, 32, warnings, strict)
    _clamp_field(wm, "wm", "match_threshold", 0.0, 1.0, warnings, strict)
    _clamp_relative(wm, "wm", "enter_score", "pin_max_score", warnings, strict)
    _clamp_relative(wm, "wm", "keep_score", "enter_score", warnings, strict)
    _clamp_relative(wm, "wm", "min_serve_score", "pin_max_score", warnings, strict)


def _clamp_field(
    section: Any,
    prefix: str,
    name: str,
    lo: int | float | None,
    hi: int | float | None,
    warnings: list[str],
    strict: bool,
) -> None:
    value = getattr(section, name)
    new = value
    if lo is not None and new < lo:
        new = lo
    if hi is not None and new > hi:
        new = hi
    if new == value:
        return
    if strict:
        raise ConfigError(f"{prefix}.{name}: value {value!r} out of range [{lo}, {hi}]")
    warnings.append(f"{prefix}.{name}: clamped {value!r} to {new!r}")
    setattr(section, name, new)


def _clamp_relative(
    section: Any,
    prefix: str,
    name: str,
    limit_name: str,
    warnings: list[str],
    strict: bool,
) -> None:
    value = getattr(section, name)
    limit = getattr(section, limit_name)
    if value <= limit:
        return
    if strict:
        raise ConfigError(
            f"{prefix}.{name}: value {value!r} exceeds {prefix}.{limit_name} ({limit!r})"
        )
    warnings.append(f"{prefix}.{name}: clamped {value!r} to {prefix}.{limit_name} ({limit!r})")
    setattr(section, name, limit)


def _collect_unknown(
    data: Mapping[str, Any],
    ltm_data: Mapping[str, Any],
    wm_data: Mapping[str, Any],
    cfg: Config,
    *,
    strict: bool = False,
) -> None:
    kk = known_keys()
    top_known = set(kk["top"]) | {"ltm", "wm"}
    entries: list[tuple[str, Any]] = []
    for key, value in data.items():
        if key in top_known:
            continue
        if isinstance(value, Mapping):
            _flatten(_escape_unknown_segment(key), value, entries)
        else:
            # A literal top-level key starting with a known scalar field name cannot be a
            # nested unknown path (schema/log_level are scalars), so keep it readable.
            if _literal_top_unknown_key(key):
                path = key
            else:
                path = _escape_unknown_segment(key)
            entries.append((path, value))
    for section, section_data in (("ltm", ltm_data), ("wm", wm_data)):
        known = set(kk[section])
        for key, value in section_data.items():
            if key in known:
                continue
            if section == "ltm" and key == "session_buffer":
                continue
            prefix = f"{section}.{_escape_unknown_segment(key)}"
            if isinstance(value, Mapping):
                _flatten(prefix, value, entries)
            else:
                entries.append((prefix, value))
    total = len(entries)
    unknown: dict[str, Any] = {}
    reported = 0
    for dotted, value in entries[:MAX_UNKNOWN]:
        if not _is_finite_json(value):
            if strict:
                raise ConfigError(f"unknown config key {dotted!r}: non-finite number")
            cfg.warnings.append(f"unknown config key {dotted!r}: non-finite number (dropped)")
            continue
        unknown[dotted] = value
        if reported < _MAX_UNKNOWN_WARNINGS:
            cfg.warnings.append(f"unknown config key {dotted} (preserved)")
            reported += 1
    if total > _MAX_UNKNOWN_WARNINGS:
        cfg.warnings.append(
            f"unknown config keys: {total - _MAX_UNKNOWN_WARNINGS} further keys preserved silently"
        )
    if total > MAX_UNKNOWN:
        cfg.warnings.append(
            f"unknown config keys: {total - MAX_UNKNOWN} dropped (limit {MAX_UNKNOWN})"
        )
    cfg.unknown = unknown


def _escape_unknown_segment(segment: Any) -> str:
    text = str(segment)
    return text.replace("\\", "\\\\").replace(".", "\\.")


def _literal_top_unknown_key(key: str) -> bool:
    return key.startswith("schema.") or key.startswith("log_level.")


def _split_unknown_path(dotted: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    index = 0
    length = len(dotted)
    while index < length:
        char = dotted[index]
        if char == "\\":
            if index + 1 < length:
                buf.append(dotted[index + 1])
                index += 2
            else:
                buf.append("\\")
                index += 1
        elif char == ".":
            parts.append("".join(buf))
            buf = []
            index += 1
        else:
            buf.append(char)
            index += 1
    parts.append("".join(buf))
    return parts


def _flatten(prefix: str, value: Mapping[str, Any], out: list[tuple[str, Any]]) -> None:
    if not value:
        out.append((prefix, {}))
        return
    for key, item in value.items():
        dotted = f"{prefix}.{_escape_unknown_segment(key)}"
        if isinstance(item, Mapping):
            _flatten(dotted, item, out)
        else:
            out.append((dotted, item))


# --- JSON backing forms -------------------------------------------------------


def _is_finite_json(value: Any) -> bool:
    """True when ``value`` can be written with ``json.dumps(..., allow_nan=False)``."""
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_is_finite_json(item) for item in value)
    if isinstance(value, Mapping):
        return all(_is_finite_json(item) for item in value.values())
    return True


def _json_value(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def _section_to_dict(section: Any) -> dict[str, Any]:
    return {f.name: _json_value(getattr(section, f.name)) for f in fields(section)}


def _place_unknown(data: dict[str, Any], dotted: str, value: Any) -> None:
    if _literal_top_unknown_key(dotted):
        parts = [dotted]
    else:
        parts = _split_unknown_path(dotted)
    node: dict[str, Any] = data
    for part in parts[:-1]:
        if part in node:
            child = node[part]
            if not isinstance(child, dict):
                raise ConfigError(
                    f"unknown config key {dotted!r} collides with known field {part!r}"
                )
        else:
            child = {}
            node[part] = child
        node = child
    last = parts[-1]
    if last in node:
        raise ConfigError(f"unknown config key {dotted!r} collides with existing key {last!r}")
    node[last] = value


# --- coercion helpers ---------------------------------------------------------


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        word = value.strip().lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
    raise _InvalidValue


def _coerce_int(value: Any) -> int:
    if isinstance(value, bool):
        raise _InvalidValue
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise _InvalidValue
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except (ValueError, OverflowError):
            raise _InvalidValue from None
    raise _InvalidValue


def _coerce_float(value: Any) -> float:
    if isinstance(value, bool):
        raise _InvalidValue
    if isinstance(value, (int, float)):
        try:
            result = float(value)
        except (OverflowError, ValueError):
            raise _InvalidValue from None
    elif isinstance(value, str):
        try:
            result = float(value.strip())
        except (ValueError, OverflowError):
            raise _InvalidValue from None
    else:
        raise _InvalidValue
    if not math.isfinite(result):
        raise _InvalidValue
    return result


def _coerce_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    raise _InvalidValue


def _coerce_str_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        items: list[Any] = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        raise _InvalidValue
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise _InvalidValue
        text = item.strip()
        if text:
            out.append(text)
    return tuple(out)
