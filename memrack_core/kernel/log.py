"""log.py — logger name/level conventions; L0 installs no handlers and never prints."""

from __future__ import annotations

import logging
import re

ROOT_NAME: str = "memrack"
LEVELS: dict[str, int] = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}
LOGGER_NAME_RE: str = r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$"

_NAME_RE = re.compile(LOGGER_NAME_RE)


def logger_name(name: str = "") -> str:
    raw = name.strip() if isinstance(name, str) else ""
    if not raw or raw == ROOT_NAME:
        return ROOT_NAME
    if raw.startswith(ROOT_NAME + "."):
        raw = raw[len(ROOT_NAME) + 1 :]
    elif raw.startswith(ROOT_NAME + "_"):
        raw = raw[len(ROOT_NAME) + 1 :]
    if not raw or _NAME_RE.fullmatch(raw) is None:
        raise ValueError(f"invalid logger name {name!r}")
    return f"{ROOT_NAME}.{raw}"


def get_logger(name: str = "") -> logging.Logger:
    return logging.getLogger(logger_name(name))


def apply_log_level(level: str | int, *, logger: str = ROOT_NAME) -> int:
    if isinstance(level, bool):
        raise ValueError(f"invalid log level {level!r}")
    if isinstance(level, int):
        value = level
    elif isinstance(level, str):
        key = level.strip().upper()
        if key not in LEVELS:
            raise ValueError(f"invalid log level {level!r}")
        value = LEVELS[key]
    else:
        raise ValueError(f"invalid log level {level!r}")
    logging.getLogger(logger_name(logger) if logger else ROOT_NAME).setLevel(value)
    return value
