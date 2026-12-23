"""Lane w39-skill, w41-skills: the package ships four prompt skills and routes the agent to them.

* register(ctx) registers continuo, video-prompts, image-prompts, voice-prompts and music-prompts, each with a SKILL.md
  under skills/<name>/ whose frontmatter name equals the registered name and whose description starts with "Use when"
  (<= 120 chars).
* A prompt skill folder holds SKILL.md (< 18 000 bytes) and optionally references/*.md (each < 30 000 bytes), nothing
  else; every skill_view('film-suite:<skill>', '<file>') pointer in any shipped skill file resolves to a real file of
  that skill, and every reference file is pointed at from its SKILL.md.
* Every continuo_* tool and every workflow target id a prompt skill names exists.
* The fixed strings an agent copies are the product's own: the I2VA line equals the one the server writes
  (h3_conditioning.camera_prompt), the camera moves equal h3_conditioning.CAMERA_MOVES, the fill template equals
  image_edit_contract.instruction.
* The main skill and every prompt-taking tool description name the matching skill; the main skill keeps its rules.
* No private marker in any shipped skill (paths, e-mail, the artist's private names).
* The checker fails on a planted private marker and a planted unknown target.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path

import pytest

from tests.backend.helpers import load_repository_plugin_api, repository_root
from tests.backend.test_agent_route_tools import load_tools

ROOT = repository_root()
SKILLS = ROOT / "backend" / "film-suite" / "skills"
GENERATION = ROOT / "backend" / "film-suite" / "dashboard" / "generation"
NAME = re.compile(r"continuo_[a-z0-9_]+\*?")
# w41-skills: voice and music target families added (omnivoice, drama3, sa3, yue2, foundation1).
TARGET = re.compile(r"`((?:minimax-h3|krea2|qwen-image|flux[23]-klein|moss-image|anima|ideogram4|p-h3-image|"
                    r"omnivoice|drama3|sa3-small|yue2|foundation1|ace-music)[a-z0-9.\-]*)`")
PROMPT_SKILLS = ("video-prompts", "image-prompts", "voice-prompts", "music-prompts")
ALL_SKILLS = ("continuo", *PROMPT_SKILLS)
POINTER = re.compile(r"skill_view\(\s*['\"]film-suite:([a-z0-9-]+)['\"]\s*(?:,\s*['\"]([^'\"]+)['\"])?\s*\)")
# Private markers: machine paths, e-mail and job ids here; the names that exist only in the artist's private skills and
# projects are in the maintainer's hashed list (CONTINUO_PRIVATE_GUARD_LIST: sha256 of each lower-cased word), never here.
PRIVATE = re.compile(r"C:[/\\]|[A-Za-z]:\\\\|AppData|/Users/|[\w.+-]+@[\w-]+\.[\w.]+|imgjob_[0-9a-f]{6}", re.I)


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def registered():
    load_repository_plugin_api()
    spec = importlib.util.spec_from_file_location(
        "film_suite_w39_skill_test", ROOT / "backend" / "film-suite" / "__init__.py",
        submodule_search_locations=[str(ROOT / "backend" / "film-suite")])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tools: dict[str, dict] = {}
    skills: dict[str, dict] = {}

    class Ctx:
        def register_tool(self, **kwargs):
            tools[kwargs["name"]] = kwargs

        def register_skill(self, name, path, description="", frontmatter=None):
            assert name not in skills, f"skill {name} registered twice"
            skills[name] = {"path": Path(path), "description": description}

    module.register(Ctx())
    return tools, skills


def _text(name: str) -> str:
    return (SKILLS / name / "SKILL.md").read_text(encoding="utf-8")


def unknown_targets(text: str) -> list[str]:
    known = {p.name for p in (ROOT / "workflows").iterdir() if p.is_dir()}
    # w41-skills: a versioned target over a pinned graph (minimax-h3-t2v-sampling-v2 runs the minimax-h3-t2v folder) has
    # no folder of its own; it exists when the generation registry registers the id as a string literal.
    known |= set(re.findall(r'"((?:minimax-h3|krea2|qwen-image|flux[23]-klein|moss-image|anima|ideogram4|p-h3-image)'
                            r'[a-z0-9.\-]*)"', (GENERATION / "registry.py").read_text(encoding="utf-8")))
    return sorted({t for t in TARGET.findall(text) if t not in known and not t.endswith("-")})


def _hashed_words() -> list[dict]:
    raw = os.environ.get("CONTINUO_PRIVATE_GUARD_LIST")
    return json.loads(Path(raw).read_text(encoding="utf-8")).get("entries", []) if raw and Path(raw).is_file() else []


def private_hits(text: str, entries: list[dict] | None = None) -> list[str]:
    hits = {m.group(0) for m in PRIVATE.finditer(text)}
    entries = _hashed_words() if entries is None else entries
    low = text.lower()
    for e in entries:
        n = e["len"]
        for at in range(len(low) - n + 1):
            if low[at] == e["head"] and hashlib.sha256(low[at:at + n].encode()).hexdigest() == e["sha256"]:
                hits.add("private word " + e["sha256"][:12])
                break
    return sorted(hits)


def _shipped_files() -> list[Path]:
    return sorted(p for p in SKILLS.rglob("*") if p.is_file())


def dangling_pointers(text: str) -> list[str]:
    bad = []
    for skill, file_path in POINTER.findall(text):
        folder = SKILLS / skill
        target = folder / (file_path or "SKILL.md")
        if ".." in Path(file_path).parts or not (folder / "SKILL.md").is_file() or not target.is_file():
            bad.append(f"{skill}:{file_path}")
    return bad


def test_five_skills_are_registered(registered):
    _tools, skills = registered
    assert sorted(skills) == ["continuo", "image-prompts", "music-prompts", "video-prompts", "voice-prompts"], sorted(skills)
    assert sorted(p.name for p in SKILLS.iterdir()) == sorted(skills), "every skill folder is registered"
    for name, entry in skills.items():
        assert entry["path"] == (SKILLS / name / "SKILL.md") or entry["path"].resolve() == (SKILLS / name / "SKILL.md").resolve()
        assert entry["path"].is_file()
        front = entry["path"].read_text(encoding="utf-8").split("---", 2)[1]
        assert re.search(rf"^name: {re.escape(name)}\s*$", front, re.M), name
        description = re.search(r'^description: "(.*)"\s*$', front, re.M).group(1)
        assert description == entry["description"], (name, description, entry["description"])
        assert description.startswith("Use when") and len(description) <= 120, description


@pytest.mark.parametrize("name", PROMPT_SKILLS)
def test_prompt_skill_holds_its_file_and_small_references(name):
    """w41-skills: a prompt skill ships SKILL.md plus references/*.md that Hermes serves from the same folder
    (skill_view('film-suite:<name>', 'references/<file>')); nothing else, every file size-capped."""
    folder = SKILLS / name
    assert (folder / "SKILL.md").stat().st_size < 18_000
    others = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                    if p.is_file() and p != folder / "SKILL.md")
    for relative in others:
        assert re.fullmatch(r"references/[a-z0-9][a-z0-9.\-]*\.md", relative), relative
        assert (folder / relative).stat().st_size < 30_000, relative
    assert all(p.is_file() or p.name == "references" for p in folder.iterdir()), sorted(p.name for p in folder.iterdir())
    pointed = {f for s, f in POINTER.findall(_text(name)) if s == name and f}
    assert set(others) <= pointed, sorted(set(others) - pointed)


def test_the_main_skill_stays_small_with_only_its_camera_reference():
    folder = SKILLS / "continuo"
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")) == [
        "SKILL.md", "references", "references/camera-craft.md"]
    assert (folder / "SKILL.md").stat().st_size < 10_000
    assert (folder / "references/camera-craft.md").stat().st_size < 30_000


@pytest.mark.parametrize("name", ("continuo", "image-prompts", "video-prompts"))
def test_camera_entry_points_link_to_the_shared_reference(name):
    assert ("continuo", "references/camera-craft.md") in POINTER.findall(_text(name))


@pytest.mark.parametrize("path", _shipped_files(), ids=lambda p: p.relative_to(SKILLS).as_posix())
def test_every_skill_view_pointer_resolves(path):
    text = path.read_text(encoding="utf-8")
    assert not dangling_pointers(text), dangling_pointers(text)


@pytest.mark.parametrize("name", PROMPT_SKILLS)
def test_named_tools_and_targets_exist(registered, name):
    tools = set(registered[0])
    text = _text(name)
    bad = [t for t in NAME.findall(text) if not (any(n.startswith(t[:-1]) for n in tools) if t.endswith("*") else t in tools)]
    assert not bad, bad
    assert not unknown_targets(text), unknown_targets(text)
    assert TARGET.findall(text), "the skill names the targets it covers"


def test_video_skill_copies_the_product_strings():
    h3 = _module("w39_h3c", GENERATION / "h3_conditioning.py")
    text = _text("video-prompts")
    line = h3.camera_prompt({"prompt": "[Shot 1] x", "camera": {"move": "push_in", "amplitude": "large", "speed": "slow"},
                             "keyframes": [{"frame": 0}]}).split("\n")[0]
    assert line in text, line
    for move in h3.CAMERA_MOVES:
        assert move in text, move
    for seconds, shown in ((4, "4.46"), (5, "5.17"), (6, "6.58"), (8, "8.00"), (10, "10.12")):
        assert f"{h3.effective_frames(seconds) / 24:.2f}" == shown and f"{seconds} s = {shown}" in text
    for field in ("integrated_multimodal_description:", "overall_soundscape:", "non_diegetic_music:", "subject_definitions:",
                  "summary:", "retention_analysis:", "detailed_description:"):
        assert field in text, field
    for marker in ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference", "fully_copy",
                   "partially_copy"):
        assert marker in text, marker


def test_image_skill_copies_the_product_strings():
    text = _text("image-prompts")
    contract = (GENERATION / "image_edit_contract.py").read_text(encoding="utf-8")
    assert 'f"Fill the grey area with {prompt}. Keep everything else in the picture exactly the same."' in contract
    assert '"Fill the grey area with {prompt}. Keep everything else ..."' in text
    assert 'f"Redraw the whole picture as {prompt}.' in contract and '"Redraw the whole picture as {prompt}. ..."' in text
    assert 'f"Relight the photo with {prompt}.' in contract and '"Relight the photo with {prompt}. ..."' in text
    ph3 = (GENERATION / "p_h3_image_workflow_adapter.py").read_text(encoding="utf-8")
    assert 'f"<Picture {index + 1}> is the {ref[\'role\']} reference."' in ph3 and "is the <role> reference." in text
    qwen = (GENERATION / "qwen_image_workflow_adapter.py").read_text(encoding="utf-8")
    assert "<image{index + 1}>" in qwen and "`<image1>` is the target" in text
    for key in ("high_level_description", "style_description", "compositional_deconstruction", "art_style", "bbox"):
        assert key in text, key


def test_h3_image_reference_names_its_target():
    """w47-q1 (HER-093): the MiniMax-H3-Image reference names the target it covers."""
    text = (SKILLS / "image-prompts" / "references" / "ref-h3-image.md").read_text(encoding="utf-8")
    assert "`minimax-h3-image-create-v1`" in text


def test_main_skill_routes_and_keeps_its_rules():
    text = _text("continuo")
    for skill in PROMPT_SKILLS:
        assert f"film-suite:{skill}" in text, skill
    assert re.search(r"read once, change once, check once", text, re.I)
    assert re.search(r"never (?:report|say|claim)[^.\n]*done[^.\n]*receipt", text, re.I)
    assert "continuo_suite_state" in text.split("## ", 2)[1]


@pytest.mark.parametrize("tool,skill", [
    ("continuo_video_submit", "film-suite:video-prompts"),
    ("continuo_image_submit", "film-suite:image-prompts"),
    ("continuo_image_workflow_submit", "film-suite:image-prompts"),
    ("continuo_image_edit", "film-suite:image-prompts"),
    ("continuo_voice_generate", "film-suite:voice-prompts"),
    ("continuo_voice_state_write", "film-suite:voice-prompts"),
    ("continuo_music_gen_generate", "film-suite:music-prompts"),
])
def test_prompt_tools_name_the_skill(tool, skill):
    rows = {name: description for name, _m, _p, description in load_tools().ROUTE_TOOLS}
    assert rows[tool].startswith(f"Load the skill {skill} before writing"), rows[tool][:200]


def test_music_tool_says_what_the_server_adds_and_the_foundation_range():
    """w41-skills (F29): SA3's server prefix and Foundation-1's trained BPM range and Dry rule are in the tool text."""
    text = {name: description for name, _m, _p, description in load_tools().ROUTE_TOOLS}["continuo_music_gen_generate"]
    sa3, foundation = text.split("SA3:", 1)[1].split("YuE2:", 1)[0], text.split("Foundation-1:", 1)[1]
    assert "the server adds TrackType, VocalType, key and BPM" in sa3, sa3
    assert "BPM 100-150 is the trained range" in foundation and "fx words are not sent on Dry" in foundation, foundation


def test_image_action_names_the_skill(registered):
    description = registered[0]["continuo_image_action"]["schema"]["description"]
    assert "set_manual_prompt {text} (switches to manual; load the skill film-suite:image-prompts before writing it)" in description


@pytest.mark.parametrize("path", _shipped_files(), ids=lambda p: p.relative_to(SKILLS).as_posix())
def test_no_private_marker(path):
    """Every shipped skill file: the five SKILL.md and every reference."""
    text = path.read_text(encoding="utf-8")
    assert not private_hits(text), private_hits(text)


def _unwired_loras() -> list[str]:
    source = (ROOT / "scripts" / "build-catalog.py").read_text(encoding="utf-8")
    block = re.search(r"^UNWIRED_LORAS = \((.*?)\)\s*$", source, re.M | re.S).group(1)
    return re.findall(r'"([^"]+)"', block)


@pytest.mark.parametrize("path", _shipped_files(), ids=lambda p: p.relative_to(SKILLS).as_posix())
def test_no_unwired_lora_name(path):
    """w41-skills: the catalog build refuses a published file that names a LoRA no shipped workflow loads
    (build-catalog.py UNWIRED_LORAS, preset_findings); caught here on the repository file first."""
    names = _unwired_loras()
    assert len(names) >= 5, names
    text = path.read_text(encoding="utf-8").lower()
    assert not [n for n in names if n.lower() in text]


def test_private_marker_covers_every_skill_and_reference():
    files = {p.relative_to(SKILLS).as_posix() for p in _shipped_files()}
    assert {f"{name}/SKILL.md" for name in ALL_SKILLS} <= files
    assert sum(1 for f in files if "/references/" in f) == 20, sorted(files)


def test_checkers_catch_planted_faults():
    assert private_hits("see C:/Users/artist and the file", entries=[]) == ["C:/"]
    stand_in = {"sha256": hashlib.sha256(b"zebra-quartz").hexdigest(), "len": 12, "head": "z"}
    assert private_hits("the Zebra-Quartz file", entries=[stand_in]) == ["private word " + stand_in["sha256"][:12]]
    assert private_hits("mail a@b.io") == ["a@b.io"]
    assert unknown_targets("use `minimax-h3-ghost-v9`") == ["minimax-h3-ghost-v9"]
    assert unknown_targets("use `minimax-h3-frames-v1`") == []
    assert unknown_targets("use `minimax-h3-t2v-sampling-v2`") == []
    assert unknown_targets("use `minimax-h3-t2v-sampling-v9`") == ["minimax-h3-t2v-sampling-v9"]
    assert unknown_targets("use `omnivoice-ghost-v1` or `sa3-small-music-v1`") == ["omnivoice-ghost-v1"]
    assert dangling_pointers("skill_view('film-suite:image-prompts', 'references/ref-ghost.md')") == [
        "image-prompts:references/ref-ghost.md"]
    assert dangling_pointers("skill_view('film-suite:ghost-prompts')") == ["ghost-prompts:"]
    assert dangling_pointers("skill_view('film-suite:image-prompts', 'references/../SKILL.md')") == [
        "image-prompts:references/../SKILL.md"]
    assert dangling_pointers("skill_view('film-suite:image-prompts', 'references/ref-qwen-image.md')") == []


def test_install_baseline_ships_every_skill(tmp_path):
    """verify-baseline.py lists each skills/<name>/SKILL.md beside __init__.py, so the local installer copies it."""
    module = _module("w39_verify_baseline", ROOT / "scripts" / "verify-baseline.py")
    target = tmp_path / "baseline.json"
    target.write_bytes((ROOT / "docs" / "references" / "baseline.json").read_bytes())
    sources = module.refresh_baseline(repository_root=ROOT, baseline_path=target)["sources"]
    for name in ALL_SKILLS:
        entry = sources.get("skill_" + name.replace("-", "_"))
        assert entry and entry["repository_path"] == f"backend/film-suite/skills/{name}/SKILL.md", (name, entry)
        assert entry["live_path_relative_to_hermes_home"] == f"plugins/film-suite/skills/{name}/SKILL.md"
        assert len(entry["sha256"]) == 64


def test_continuo_routes_delivery_and_engine_questions_through_tools():
    text = " ".join(_text("continuo").split())
    delivery = text.split("## Deliver ", 1)[-1].split("## ", 1)[0]
    assert "`continuo_timeline_export_check`" in delivery and "preflight" in delivery
    assert "`continuo_timeline_qc`" in delivery and "this project at this revision" in delivery
    assert "offer an export" in delivery and "do not start one" in delivery
    assert delivery.index("`continuo_timeline_export_queue`") < delivery.index("`continuo_timeline_export_reveal`")
    assert "finished job" in delivery and "shell" in delivery
    health = text.split("## Consent ", 1)[1].split("The artist picks", 1)[0]
    assert health.index("`continuo_settings_read`") < health.index("`continuo_settings_test`") < health.index("`continuo_target_health`")
    assert "never probe in the shell" in health
