"""w21-pkg item 1 (BCK-209, P0): the built catalog tree loads in a REAL Hermes and serves its bundled skill.

Reference: the review's real-context probe (codex2-submission.md finding 1: ``register(ctx)`` raised FileNotFoundError
for skills/continuo/SKILL.md because ``scripts/build-catalog.py`` never copied ``skills/``; ``hermes plugins validate``
stubs ``register_skill``, so its green never tested this). ``scripts/catalog_real_load.py`` installs the tree into an
empty HERMES_HOME, enables it in config.yaml, runs Hermes' ``discover_plugins()`` (real PluginManager + PluginContext)
and ``skill_view("film-suite:continuo")``. The negative case removes SKILL.md from a copy and must fail.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from tests.backend.helpers import hermes_agent_root

import pytest

ROOT = Path(__file__).resolve().parents[2]
HERMES = hermes_agent_root()  # HERMES_AGENT_ROOT, else <LOCALAPPDATA>/hermes/hermes-agent (tests/backend/helpers.py)
PROBE = ROOT / "scripts" / "catalog_real_load.py"


def _clean_env(home: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "HERMES_SCRATCH_DIR")}
    (home / "la").mkdir(parents=True)
    env.update({"HERMES_HOME": str(home / "h"), "LOCALAPPDATA": str(home / "la"), "HERMES_DISABLE_LAZY_INSTALLS": "1",
                "PYTHONDONTWRITEBYTECODE": "1", "HERMES_AGENT_ROOT": str(HERMES)})
    return env


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    out = tmp_path_factory.mktemp("w21pkg") / "catalog"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HERMES_AGENT_ROOT": str(HERMES)}
    env.pop("PYTHONPATH", None)
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "build-catalog.py"), "--out", str(out), "--no-private-list"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=900)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-4000:]
    return out


def _real_load(tree: Path, home: Path) -> tuple[int, dict]:
    python = HERMES / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run = subprocess.run([str(python if python.is_file() else sys.executable), str(PROBE), str(tree), str(HERMES)],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", env=_clean_env(home), timeout=900)
    line = next((l for l in run.stdout.splitlines() if l.startswith("REAL-LOAD ")), None)
    assert line, run.stdout[-2000:] + run.stderr[-4000:]
    return run.returncode, json.loads(line[len("REAL-LOAD "):])


def test_tree_ships_the_skill(tree):
    skill = tree / "skills" / "continuo" / "SKILL.md"
    assert skill.is_file()
    assert skill.read_bytes() == (ROOT / "backend" / "film-suite" / "skills" / "continuo" / "SKILL.md").read_bytes()


def test_real_hermes_loads_the_tree_and_serves_the_skill(tree, tmp_path):
    code, result = _real_load(tree, tmp_path)
    assert code == 0 and result["ok"], result
    assert result["plugin_enabled"] and result["plugin_error"] is None and result["tools"] > 150, result
    # w39-skill, w41-skills: the package ships five skills; every one is served with its file text, and every
    # reference file is served by skill_view('film-suite:<skill>', 'references/<file>') and listed in linked_files.
    assert result["skills"] == ["continuo", "image-prompts", "music-prompts", "video-prompts", "voice-prompts"], result
    assert result["bundled"] == result["skills"] and all(v["matches_file"] for v in result["views"].values()), result
    assert result["skill_view"]["success"] and result["skill_view"]["name"] == "film-suite:continuo", result
    references = sorted(p.relative_to(tree / "skills").as_posix() for p in (tree / "skills").glob("*/references/*")
                        if p.is_file())
    assert "continuo/references/camera-craft.md" in references
    assert len(references) == 20 and sorted(result["references"]) == references, result["references"]
    assert all(v == {"success": True, "listed": True, "matches_file": True} for v in result["references"].values())


def test_tree_without_the_skill_fails_the_real_load(tree, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(tree, broken)
    (broken / "skills" / "continuo" / "SKILL.md").unlink()
    code, result = _real_load(broken, tmp_path / "home")
    assert code == 1 and not result["ok"], result
    assert not result["plugin_enabled"] and "SKILL.md not found" in (result["plugin_error"] or ""), result
    assert not result["skill_view"]["success"], result


def test_check_catalog_runs_the_real_load(tree, tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(tree, broken)
    (broken / "skills" / "continuo" / "SKILL.md").unlink()
    report = tmp_path / "check.json"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "check-catalog.py"), str(broken), "--hermes-root", str(HERMES),
                          "--json", str(report)], capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env=env, timeout=1200)
    assert run.returncode == 1, run.stdout[-3000:]
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["real_load"]["ok"] is False and "SKILL.md not found" in data["real_load"]["plugin_error"], data["real_load"]
    assert "FAIL real load" in run.stdout and "CATALOG CHECK FAIL" in run.stdout

@pytest.mark.parametrize("skill", ["video-prompts", "image-prompts", "voice-prompts", "music-prompts"])
def test_tree_without_a_prompt_skill_fails_the_real_load(tree, tmp_path, skill):
    """w39-skill: each bundled prompt skill is registered by register(); a tree missing one cannot load."""
    broken = tmp_path / "broken"
    shutil.copytree(tree, broken)
    (broken / "skills" / skill / "SKILL.md").unlink()
    code, result = _real_load(broken, tmp_path / "home")
    assert code == 1 and not result["ok"], result
    assert not result["plugin_enabled"] and "SKILL.md not found" in (result["plugin_error"] or ""), result


def test_built_skills_carry_no_private_marker(tree):
    """w39-skill: nothing private in what the catalog publishes (paths, e-mail, the artist's private names)."""
    from tests.backend.test_w39_prompt_skills import private_hits
    skills = sorted((tree / "skills").glob("*/SKILL.md"))
    assert [p.parent.name for p in skills] == ["continuo", "image-prompts", "music-prompts", "video-prompts",
                                               "voice-prompts"], skills
    files = sorted(p for p in (tree / "skills").rglob("*") if p.is_file())
    # Five SKILL.md files plus twenty references, each byte-equal to the repository file.
    assert [p.name for p in files].count("SKILL.md") == 5 and len(files) == 5 + 20, files
    assert all(p.name == "SKILL.md" or p.parent.name == "references" for p in files), files
    for p in files:
        relative = p.relative_to(tree / "skills")
        assert p.read_bytes() == (ROOT / "backend" / "film-suite" / "skills" / relative).read_bytes(), relative
    hits = {p.relative_to(tree / "skills").as_posix(): private_hits(p.read_text(encoding="utf-8")) for p in files}
    assert not any(hits.values()), hits

def test_built_main_skill_has_the_file_rule_and_keeps_the_folder_rule(tree):
    """w39-skill item 7: the published skill says a named FILE is copied into the project's media folder and a FOLDER
    stays the artist's to approve."""
    consent = (tree / "skills" / "continuo" / "SKILL.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    consent = " ".join(consent[consent.index("## Consent"):].split())
    assert "Never approve a folder" in consent and "A folder is always the artist's to approve." in consent
    assert "A file the artist names in chat is the artist's choice: copy that one file" in consent
    assert "`media/`" in consent and "say where you put it" in consent
    for rule in ("Never ask the artist to move files by hand", "never pick a file the artist did not name",
                 "never copy a whole folder"):
        assert rule in consent, rule
