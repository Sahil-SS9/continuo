"""Lane w19-g1fresh (BCK-007, AUD-050, IMG-100): Continuo on a fresh machine.

Measured on a fresh bench home (base 576677d1): Hermes' package manager builds the plugin's dependency
environment (numpy, librosa, soundfile) in the background ~100 s AFTER the first boot, and a running
process never switches environments (Hermes docs, package-management.md "New environment requires
restart"). On that first boot ``plugin_api.py`` died at import on ``generation/audio_stems.py``'s
top-level ``import numpy``, so EVERY Continuo route was down, not only Audio.

These tests run the dashboard API in a child interpreter where the declared plugin dependencies cannot
be imported, exactly the fresh-boot process.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import sys
import textwrap
import pytest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
API = REPO / "backend" / "film-suite" / "dashboard" / "plugin_api.py"

_CHILD = textwrap.dedent(
    r"""
    import importlib.abc, importlib.util, json, sys
    sys.path.extend(json.loads(sys.argv[2]))
    BLOCKED = {"numpy", "librosa", "soundfile"}

    class _Fresh(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    for mod in [m for m in sys.modules if m.split(".")[0] in BLOCKED]:
        del sys.modules[mod]
    sys.meta_path.insert(0, _Fresh())
    out = {}
    try:
        spec = importlib.util.spec_from_file_location("hermes_dashboard_plugin_film_suite", sys.argv[1])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        # red10: even where Hermes' own loader would call the packages installed, the plugin never asks it (a private
        # Hermes API; the catalog forbids it): the fact stays 'missing'.
        import hermes_cli.plugins_loader as loader
        loader.installed_in_selected_environment = lambda missing: True
        paths = sorted({getattr(r, "path", "") for r in mod.router.routes})
        out = {"ok": True, "routes": len(paths), "paths": paths}
        stems = sys.modules.get(mod._lazy_module.own_name("film_suite_audio_stems"))
        out["stems_has_api"] = bool(stems is not None and hasattr(stems, "SPLITS"))
        try:
            from fastapi.testclient import TestClient
            from fastapi import FastAPI
            app = FastAPI(); app.include_router(mod.router)
            client = TestClient(app)
            out["deps"] = client.get("/dependencies").json() if "/dependencies" in paths else None
        except Exception as exc:  # noqa: BLE001
            out["deps_error"] = repr(exc)
        try:
            out["music_text"] = mod._music_error(ModuleNotFoundError("No module named 'numpy'", name="numpy"))
            try:
                try:
                    import numpy  # noqa: F401  (blocked: the fresh-boot import)
                except ModuleNotFoundError as inner:
                    raise mod._ImageFilmCompositionError("image_state_unavailable") from inner
            except mod._ImageFilmCompositionError as exc:
                out["image_answer"] = mod._image_film_error_response(exc)
        except Exception as exc:  # noqa: BLE001
            out["deps_error"] = repr(exc)
    except BaseException as exc:  # noqa: BLE001
        out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    print("RESULT " + json.dumps(out))
    """
)


def _fresh_child() -> dict:
    env = {k: v for k, v in os.environ.items()}
    env.pop("PYTHONPATH", None)
    env.pop("NODE_PATH", None)
    env.pop("NODE_OPTIONS", None)
    # A fresh boot has no dependency environment yet: never inherit the suite's HERMES_HOME, which an earlier test
    # (catalog validate) may have given a selected PM environment without the plugin's packages (owner, run 173b).
    fresh = tempfile.mkdtemp(prefix="w19fresh-")
    env["HERMES_HOME"] = os.path.join(fresh, "hermes")
    for key in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "TMPDIR", "TEMP", "TMP"):
        env[key] = fresh
    env["HERMES_DISABLE_LAZY_INSTALLS"] = "1"  # a probe of the first boot must never start installing
    done = subprocess.run([sys.executable, "-c", _CHILD, str(API), json.dumps([p for p in sys.path if p])], capture_output=True, text=True,
                          timeout=600, env=env, cwd=str(REPO))
    line = next((l for l in done.stdout.splitlines() if l.startswith("RESULT ")), None)
    assert line is not None, done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(line[len("RESULT "):])


_RESULT: dict | None = None


def _result() -> dict:
    global _RESULT
    if _RESULT is None:
        _RESULT = _fresh_child()
    return _RESULT


def test_dashboard_api_imports_without_plugin_dependencies():
    """BCK-007/AUD-050: the whole API must mount on the first boot, before PM published numpy."""
    result = _result()
    assert result["ok"], result
    assert "/projects/image-producer/import" in result["paths"]
    assert "/music/open" in result["paths"]
    assert "/audio/stems/start" in result["paths"] or any(p.startswith("/audio/stems") for p in result["paths"])


def test_stems_module_is_complete_after_a_fresh_import():
    """The half-imported stems module must never stay in sys.modules (later calls died with AttributeError)."""
    result = _result()
    assert result["ok"], result
    assert result["stems_has_api"] is True


def test_dependencies_route_names_the_preparing_state():
    """The page and the agent read one fact: which declared modules are missing and whether a restart helps."""
    result = _result()
    assert result["ok"], result
    deps = result.get("deps")
    assert isinstance(deps, dict), result
    assert deps["state"] == "missing", deps
    assert set(deps["missing"]) >= {"numpy"}, deps
    assert deps["ready"] is False


def test_audio_and_image_name_the_preparing_state_not_the_module():
    """AUD-050/IMG-100: on the fresh boot the page reads a calm named state, never 'numpy not installed'."""
    result = _result()
    assert result["ok"], result
    assert result.get("music_text") == "Audio analysis needs librosa and soundfile, which this Hermes has not set up. Hermes Desktop sets up plugin packages when it starts.", result
    assert result.get("image_answer") == {"error": {"code": "image_dependency_missing", "message": "Picture import needs Python packages that this Hermes has not set up. Hermes Desktop sets up plugin packages when it starts."}}, result


# red10 (lead decision): one state 'missing' whose sentence also covers the restart case; the private Hermes API
# hermes_cli.plugins_loader.installed_in_selected_environment (scripts/check-catalog.py private_imports) is never asked.
@pytest.mark.parametrize("selected", [True, False])
def test_missing_is_one_state_whatever_hermes_would_report(monkeypatch, selected):
    from unittest import mock
    from tests.backend.helpers import load_repository_plugin_api
    import hermes_cli.plugins_loader as loader
    api = load_repository_plugin_api()
    monkeypatch.setattr(api, "_declared_plugin_requirements", lambda: ["librosa>=0.10", "soundfile>=0.12"])
    monkeypatch.setattr(api, "_module_importable", lambda name: False)
    with mock.patch.object(loader, "installed_in_selected_environment", create=True, return_value=selected) as check:
        assert api._film_suite_dependencies() == {"ready": False, "state": "missing", "missing": ["librosa", "soundfile"]}
        assert api._music_error(ModuleNotFoundError(name="librosa")) == "Audio analysis needs librosa and soundfile, which this Hermes has not set up. Hermes Desktop sets up plugin packages when it starts."
        check.assert_not_called()


def test_dependency_facts_import_no_hermes_internals():
    import ast
    source = REPO / "backend" / "film-suite" / "dashboard" / "routes" / "shared" / "dependencies_1.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    names += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert [n for n in names if n.split(".")[0] in {"hermes_cli", "hermes_constants", "tools", "agent", "gateway"}] == []
    texts = _dependency_texts()
    assert set(texts) == {("audio", "missing"), ("image", "missing")}, texts


def _dependency_texts():
    from tests.backend.helpers import load_repository_plugin_api
    return dict(load_repository_plugin_api()._DEPENDENCY_TEXTS)


def test_unknown_hermes_falls_back_to_missing(monkeypatch):
    from tests.backend.helpers import load_repository_plugin_api
    import hermes_cli.plugins_loader as loader
    api = load_repository_plugin_api()
    monkeypatch.setattr(api, "_declared_plugin_requirements", lambda: ["librosa>=0.10"])
    monkeypatch.setattr(api, "_module_importable", lambda name: False)
    monkeypatch.delattr(loader, "installed_in_selected_environment", raising=False)
    assert api._film_suite_dependencies() == {"ready": False, "state": "missing", "missing": ["librosa"]}
    assert api._music_error(ModuleNotFoundError(name="librosa")) == "Audio analysis needs librosa and soundfile, which this Hermes has not set up. Hermes Desktop sets up plugin packages when it starts."


def test_picture_dependency_facts_are_neutral_in_ui():
    from tests.backend.helpers import node_executable
    node = node_executable()
    assert node
    source = REPO / "desktop" / "film-suite" / "src" / "shared" / "api" / "dependencies.js"
    code = """import fs from 'node:fs';
const src = fs.readFileSync(process.argv[1], 'utf8');
const m = await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));
for (const text of [
  'Picture import needs Python packages that this Hermes has not set up. Hermes Desktop sets up plugin packages when it starts.'
]) if (!m.dependencyWaiting(text)) { console.error(text); process.exit(1) }
if (m.dependencyWaiting('Picture import failed')) process.exit(2);
"""
    done = subprocess.run([node, "--input-type=module", "-e", code, str(source)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_dependencies_ready_in_a_complete_environment():
    """The same fact reads ready where every declared module imports (this test process has them)."""
    from tests.backend.helpers import load_repository_plugin_api  # noqa: PLC0415
    api = load_repository_plugin_api()
    assert api._film_suite_dependencies() == {"ready": True, "state": "ready", "missing": []}
    assert api._dependency_fact("numpy") is None
    assert api._music_error(ModuleNotFoundError("No module named 'numba'", name="numba")) == "numba not installed"
