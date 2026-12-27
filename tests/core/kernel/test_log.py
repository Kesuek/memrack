"""tests/core/kernel/test_log.py — contract tests for memrack_core.kernel.log."""

import logging

import pytest

from memrack_core.kernel.log import (
    LEVELS,
    ROOT_NAME,
    apply_log_level,
    get_logger,
    logger_name,
)


def test_get_logger_namespace():
    assert get_logger("kernel.config").name == "memrack.kernel.config"
    assert get_logger().name == "memrack"
    assert logger_name("kernel.config") == "memrack.kernel.config"
    assert logger_name() == "memrack"


def test_get_logger_strips_prefix():
    assert get_logger("memrack.ltm.x").name == "memrack.ltm.x"
    assert get_logger("memrack_ltm").name == "memrack.ltm"


def test_get_logger_rejects_bad_names():
    for bad in ("Ltm.X", "a b", "ltm..x", ".ltm", "ltm."):
        with pytest.raises(ValueError):
            get_logger(bad)


def test_get_logger_installs_no_handlers():
    lg = get_logger("kernel.events")
    assert lg.handlers == []  # L0 installiert keinen Handler (F15)
    assert lg.propagate is True


def test_apply_log_level():
    root = logging.getLogger(ROOT_NAME)
    old = root.level
    try:
        assert apply_log_level("DEBUG") == LEVELS["DEBUG"] == 10
        assert root.level == 10
        assert apply_log_level(30) == 30
        assert root.level == 30
        with pytest.raises(ValueError):
            apply_log_level("LOUD")
    finally:
        root.setLevel(old)