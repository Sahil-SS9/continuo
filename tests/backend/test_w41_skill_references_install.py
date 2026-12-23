"""Lane w41-skills item 2: the local installer ships every skill's reference files, and Hermes serves them.

* scripts/verify-baseline.py lists each file under backend/film-suite/skills/<name>/references/ as a baseline source
  (live path plugins/film-suite/skills/<name>/references/<file>), so scripts/install-local.py copies it.
* Installed into a temp Hermes home, every reference file is present and byte-equal to the repository file.
* Hermes' own loader and serving code (discover_plugins + tools.skills_tool.skill_view, through
  scripts/catalog_real_load.py in a child process with an empty HERMES_HOME) returns
  skill_view('film-suite:image-prompts', 'references/ref-qwen-image.md') with the file's text, and lists every
  reference in linked_files.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.backend.helpers import hermes_agent_root
from unittest import mock

import pytest

from tests.backend.helpers import repository_root
from tests.backend.test_routes_package_install import load_script

ROOT = repository_root()
SKILLS = ROOT / "backend" / "film-suite" / "skills"
HERMES = hermes_agent_root()  # HERMES_AGENT_ROOT, else <LOCALAPPDATA>/hermes/hermes-agent (tests/backend/helpers.py)


def _references() -> list[Path]:
    return sorted(p for p in SKILLS.glob("*/references/**/*") if p.is_file())


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("w41ref")
    baseline = tmp / "baseline.json"
    baseline.write_bytes((ROOT / "docs/references/baseline.json").read_bytes())
    sources = load_script("verify-baseline").refresh_baseline(repository_root=ROOT, baseline_path=baseline)["sources"]
    home = tmp / "home"
    installer = load_script("install-local")
    # Git cleanliness is a publication precondition, not the copy under test.
    with mock.patch.object(installer, "_git_dirty", return_value=False):
        installer.install_local(repository_root=ROOT, hermes_home=home, baseline_path=baseline)
    return home, sources, tmp


def test_the_repository_ships_reference_files():
    names = {p.relative_to(SKILLS).as_posix() for p in _references()}
    assert len(names) == 20, sorted(names)
    assert "continuo/references/camera-craft.md" in names
    assert "image-prompts/references/ref-qwen-image.md" in names


def test_every_reference_is_a_baseline_source(installed):
    _home, sources, _tmp = installed
    by_path = {entry["repository_path"]: entry for entry in sources.values()}
    for reference in _references():
        relative = reference.relative_to(SKILLS).as_posix()
        entry = by_path.get(f"backend/film-suite/skills/{relative}")
        assert entry, relative
        assert entry["live_path_relative_to_hermes_home"] == f"plugins/film-suite/skills/{relative}"
        assert len(entry["sha256"]) == 64


def test_every_reference_is_installed_byte_equal(installed):
    home, _sources, _tmp = installed
    for reference in _references():
        relative = reference.relative_to(SKILLS).as_posix()
        live = home / "plugins" / "film-suite" / "skills" / relative
        assert live.is_file(), relative
        assert live.read_bytes() == reference.read_bytes(), relative


def test_hermes_serves_a_reference_of_the_installed_plugin(installed):
    home, _sources, tmp = installed
    probe_home = tmp / "probe"
    (probe_home / "la").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "HERMES_SCRATCH_DIR")}
    env.update({"HERMES_HOME": str(probe_home / "h"), "LOCALAPPDATA": str(probe_home / "la"),
                "HERMES_DISABLE_LAZY_INSTALLS": "1", "PYTHONDONTWRITEBYTECODE": "1", "HERMES_AGENT_ROOT": str(HERMES)})
    python = HERMES / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run = subprocess.run([str(python if python.is_file() else sys.executable), str(ROOT / "scripts" / "catalog_real_load.py"),
                          str(home / "plugins" / "film-suite"), str(HERMES)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=900)
    line = next((l for l in run.stdout.splitlines() if l.startswith("REAL-LOAD ")), None)
    assert line, run.stdout[-2000:] + run.stderr[-4000:]
    result = json.loads(line[len("REAL-LOAD "):])
    assert run.returncode == 0 and result["ok"], result
    qwen = result["references"].get("image-prompts/references/ref-qwen-image.md")
    assert qwen == {"success": True, "listed": True, "matches_file": True}, result["references"]
    assert sorted(result["references"]) == sorted(p.relative_to(SKILLS).as_posix() for p in _references())
