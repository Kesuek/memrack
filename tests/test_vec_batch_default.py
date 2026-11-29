"""Unit tests: vec embed batch default (2026-11-29 CPU-SSE4.2 reality).

batch32 starb live an der Länge (llama-server SSE4.2 CPU-Backend: ~13 s pro
542-Token-Task → batch32 ≈ 7 min/request, jeder Client-Timeout frisst den
Ingest). Der Default ist jetzt 8; `vec_backfill_batch` bleibt der Override.
"""
import importlib.util
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("memrack", _ROOT / "__init__.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
sys.modules["memrack"] = mr

VEC = importlib.util.spec_from_file_location(
    "memrack_backends_vec", pathlib.Path(_ROOT / "backends" / "vec.py"))
vec = importlib.util.module_from_spec(VEC)
VEC.loader.exec_module(vec)


def _init(provider_config=None):
    e = vec.VecBackend()
    e.initialize(session_id="t", hermes_home="/tmp/memrack-batch-test",
                 provider_config=dict(provider_config or {}))
    return e


def test_default_batch_is_8():
    e = _init({})
    assert e._batch == 8


def test_config_override_still_works():
    e = _init({"vec_backfill_batch": 3})
    assert e._batch == 3
