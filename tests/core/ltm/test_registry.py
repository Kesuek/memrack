"""tests/core/ltm/test_registry.py — contract tests for backend discovery (L4)."""

from memrack_core.ltm.registry import discover_backends

_SEARCH = '    def search(self, query, mode, k, session_id=""):\n        return []\n'

_FAKE_SRC = '''
from memrack_core.ltm.sdk import MemrackBackend


class Fake(MemrackBackend):
    name = %r
    best_for = "facts"
    limits = "small"
    search_modes = %r
    built_in = %r

    def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
        self.home = hermes_home

%s

def export_backend():
    return Fake()
'''

_NO_EXPORT_SRC = '''
class Broken:
    name = "broken"
'''


def _module(path, name, modes=("fts",), built_in=True, search=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        _FAKE_SRC % (name, tuple(modes), built_in, _SEARCH if search else ""),
        encoding="utf-8",
    )
    return path


def _dock(home):
    dock = home / "plugins" / "memrack" / "backends.d"
    dock.mkdir(parents=True, exist_ok=True)
    return dock


def _manifest(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_discover_returns_tuple_and_loads_builtin(tmp_path):
    builtins = tmp_path / "builtins"
    _module(builtins / "alpha.py", "alpha")
    result = discover_backends(str(tmp_path), builtin_dir=builtins)
    assert isinstance(result, tuple) and len(result) == 2
    backends, errors = result
    assert sorted(backends) == ["alpha"]
    assert errors == []
    assert backends["alpha"].name == "alpha"
    assert backends["alpha"].built_in is True


def test_discover_loads_docked_manifest_and_sets_markers(tmp_path):
    dock = _dock(tmp_path)
    _module(dock / "beta_mod.py", "beta", built_in=True)
    _manifest(
        dock / "beta.yaml",
        "name: beta\nmodule: beta_mod.py\nbest_for: docked\n",
    )
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert errors == []
    assert sorted(backends) == ["beta"]
    beta = backends["beta"]
    assert beta.built_in is False
    assert beta.docked_file is True
    assert beta.manifest["best_for"] == "docked"
    assert beta.manifest_file == "beta.yaml"


def test_discover_disabled_prefix_is_parked_without_error(tmp_path):
    dock = _dock(tmp_path)
    _module(dock / "parked_mod.py", "parked")
    _manifest(dock / "disabled-parked.yaml", "name: parked\nmodule: parked_mod.py\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert backends == {}
    assert errors == []


def test_discover_underscore_library_modules_are_skipped(tmp_path):
    dock = _dock(tmp_path)
    (dock / "_catalog_proxy.py").write_text(
        "SHARED = True\n", encoding="utf-8"
    )
    builtins = tmp_path / "builtins"
    builtins.mkdir()
    (builtins / "_library.py").write_text("SHARED = True\n", encoding="utf-8")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=builtins)
    assert backends == {}
    assert errors == []


def test_discover_manifest_module_not_double_loaded(tmp_path):
    dock = _dock(tmp_path)
    _module(dock / "gamma_mod.py", "gamma")
    _manifest(dock / "gamma.yaml", "name: gamma\nmodule: gamma_mod.py\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert errors == []
    assert list(backends) == ["gamma"]


def test_discover_yaml_and_yml_manifests_supported(tmp_path):
    dock = _dock(tmp_path)
    _module(dock / "delta_mod.py", "delta")
    _manifest(dock / "delta.yml", "name: delta\nmodule: delta_mod.py\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert errors == []
    assert "delta" in backends


def test_discover_manifest_name_mismatch_is_error(tmp_path):
    dock = _dock(tmp_path)
    _module(dock / "mismatch_mod.py", "actual")
    _manifest(dock / "mismatch.yaml", "name: wanted\nmodule: mismatch_mod.py\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert backends == {}
    assert len(errors) == 1
    assert errors[0]["file"] == "mismatch.yaml"
    assert "names backend" in errors[0]["error"]


def test_discover_manifest_missing_module_is_error(tmp_path):
    dock = _dock(tmp_path)
    _manifest(dock / "broken.yaml", "name: broken\nmodule: missing_mod.py\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert backends == {}
    assert errors and "missing module" in errors[0]["error"]


def test_discover_manifest_search_claim_without_search_method_is_error(tmp_path):
    dock = _dock(tmp_path)
    _module(dock / "liar_mod.py", "liar", modes=("fts",), search=False)
    _manifest(dock / "liar.yaml", "name: liar\nmodule: liar_mod.py\nsearch: [fts]\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert backends == {}
    assert errors and "claims search" in errors[0]["error"]


def test_discover_manifest_without_name_or_module_is_error(tmp_path):
    dock = _dock(tmp_path)
    _manifest(dock / "noname.yaml", "module: x.py\n")
    _manifest(dock / "nomodule.yaml", "name: nomodule\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert backends == {}
    files = {e["file"] for e in errors}
    assert files == {"noname.yaml", "nomodule.yaml"}


def test_discover_manifest_not_a_mapping_is_error(tmp_path):
    dock = _dock(tmp_path)
    _manifest(dock / "list.yaml", "- one\n- two\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert backends == {}
    assert errors and errors[0]["file"] == "list.yaml"


def test_discover_broken_module_is_skipped_and_reported(tmp_path):
    builtins = tmp_path / "builtins"
    builtins.mkdir()
    (builtins / "broken.py").write_text(_NO_EXPORT_SRC, encoding="utf-8")
    _module(builtins / "good.py", "good")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=builtins)
    assert sorted(backends) == ["good"]
    assert len(errors) == 1
    assert errors[0]["file"] == "broken.py"
    assert "export_backend" in errors[0]["error"]


def test_discover_module_missing_hooks_is_error(tmp_path):
    builtins = tmp_path / "builtins"
    builtins.mkdir()
    (builtins / "shallow.py").write_text(
        "class Shallow:\n"
        "    name = 'shallow'\n"
        "def export_backend():\n"
        "    return Shallow()\n",
        encoding="utf-8",
    )
    backends, errors = discover_backends(str(tmp_path), builtin_dir=builtins)
    assert backends == {}
    assert errors and "initialize" in errors[0]["error"]


def test_discover_orphan_generated_shim_reported_not_loaded(tmp_path):
    dock = _dock(tmp_path)
    (dock / "ghost.py").write_text(
        '"""Auto-generated by the memrack docking machine (card ghost).\n\n'
        'import importlib\n'
        'def export_backend():\n'
        '    class Ghost:\n'
        '        name = "ghost"\n'
        '        def initialize(self, **kw):\n'
        '            return None\n'
        '    return Ghost()\n',
        encoding="utf-8",
    )
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert backends == {}
    assert len(errors) == 1
    assert "orphan generated dock shim" in errors[0]["error"]


def test_discover_user_module_dropin_still_loads(tmp_path):
    dock = _dock(tmp_path)
    _module(dock / "legacy.py", "legacy")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert errors == []
    assert "legacy" in backends
    assert backends["legacy"].docked_file is True


def test_discover_duplicate_backend_name_is_error(tmp_path):
    dock = _dock(tmp_path)
    _module(dock / "one_mod.py", "same")
    _module(dock / "two_mod.py", "same")
    _manifest(dock / "one.yaml", "name: same\nmodule: one_mod.py\n")
    _manifest(dock / "two.yaml", "name: same\nmodule: two_mod.py\n")
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert list(backends) == ["same"]
    assert len(errors) == 1
    assert "duplicate backend name" in errors[0]["error"]


def test_discover_enabled_builtins_gate_parks_unlisted(tmp_path):
    builtins = tmp_path / "builtins"
    _module(builtins / "alpha.py", "alpha")
    _module(builtins / "beta.py", "beta")
    dock = _dock(tmp_path)
    _module(dock / "docked_mod.py", "docked")
    _manifest(dock / "docked.yaml", "name: docked\nmodule: docked_mod.py\n")
    backends, errors = discover_backends(
        str(tmp_path), builtin_dir=builtins, enabled_builtins=["alpha"]
    )
    assert errors == []
    assert sorted(backends) == ["alpha", "docked"]


def test_discover_default_builtin_dir_finds_base_db(tmp_path):
    backends, errors = discover_backends(str(tmp_path))
    assert "base-db" in backends
    assert errors == []
    assert backends["base-db"].name == "base-db"
    assert backends["base-db"].built_in is True


def test_discover_docked_yaml_with_absolute_module_path(tmp_path):
    dock = _dock(tmp_path)
    module = _module(tmp_path / "elsewhere" / "omega_mod.py", "omega")
    _manifest(dock / "omega.yaml", "name: omega\nmodule: %s\n" % module)
    backends, errors = discover_backends(str(tmp_path), builtin_dir=tmp_path / "none")
    assert errors == []
    assert "omega" in backends
