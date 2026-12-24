"""Two copies of Continuo in one process. Hermes serves several profiles from one process and loads the plugin of each,
and an update loads the new files beside the old ones. Every copy runs its own code: before this, the second one kept
the parts that the first had loaded under a fixed name, and a newer cut on an older kernel answered HTTP 500."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.backend.helpers import ffmpeg_path, hermes_agent_root, repository_root

PLUGIN = repository_root() / "backend" / "film-suite"
FFMPEG = ffmpeg_path()

LOAD = '''
import asyncio, importlib.util, json, sys, types
from pathlib import Path
def facade(folder, name):
    spec = importlib.util.spec_from_file_location(name, Path(folder) / "dashboard" / "plugin_api.py")
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def parts(api):
    """Every module of ``api`` that loads on first use, by what it is."""
    out = {"timeline " + n: api._timeline_module(n) for n in ("document", "schema", "ops", "resolver", "words")}
    out.update({"script " + n: api._script_module(n) for n in ("ops", "store")})
    out.update({"planning": api._planning_module("shot_plan"), "export": api._timeline_export_package(),
                "control": api._control_package(), "chain": api.studio_core.ProjectStore._chain_module(),
                "review": api._review_module(), "qc": api._qc_module(), "scene": api._scene_engine(), "camera": api._camera_flow(),
                "steps": api._video_steps_module(), "owner": api._take_owner_module(), "stems": api._audio_stems_module,
                "effects": api._audio_effects_module, "song map": api._song_map_module, "voice": api._voice_store_module,
                "music": api._music_gen_targets})
    return out
'''


def _run(tmp_path, code, *args):
    env = {**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONDONTWRITEBYTECODE": "1", "FILM_SUITE_COMFY_NO_PROBE": "1",
           "HERMES_HOME": str(tmp_path / "home"), "LOCALAPPDATA": str(tmp_path / "local"), "PYTHONPATH": str(hermes_agent_root())}
    done = subprocess.run([sys.executable, "-c", LOAD + code, *map(str, args)], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.fixture
def earlier(tmp_path):
    """An earlier release in another folder: its cut has no place jobs yet, and its verbs take no reserved places."""
    folder = tmp_path / "earlier" / "film-suite"
    shutil.copytree(PLUGIN, folder, ignore=shutil.ignore_patterns("__pycache__", "samples", "tests"))
    shutil.copytree(repository_root() / "workflows", tmp_path / "workflows")
    (folder / "dashboard" / "timeline" / "place_jobs.py").unlink()
    ops = folder / "dashboard" / "timeline" / "ops.py"
    text = ops.read_text(encoding="utf-8")
    assert "def apply_ops(" in text
    ops.write_text(text + "\n\n_apply_ops = apply_ops\n\n\ndef apply_ops(state, ops):\n    return _apply_ops(state, ops)\n", encoding="utf-8")
    return folder


def test_a_copy_loaded_second_uses_nothing_of_the_first(tmp_path, earlier):
    held = _run(tmp_path, '''
first, second = (facade(folder, name) for folder, name in zip(sys.argv[1:], ("copy_one", "copy_two")))
one, two = parts(first), parts(second)
again = parts(first)
print(json.dumps({key: [one[key].__file__, two[key].__file__, again[key] is one[key], parts(second)[key] is two[key]] for key in one}))
''', earlier, PLUGIN)
    assert len(held) >= 20
    for key, (one, two, first_kept, second_kept) in held.items():
        assert Path(one).is_relative_to(earlier) and Path(two).is_relative_to(PLUGIN), (key, one, two)
        assert first_kept and second_kept, key  # a module may hold running work: nobody loads his own twice


@pytest.mark.skipif(not FFMPEG.is_file(), reason="ffmpeg is required")
def test_the_cut_answers_while_an_earlier_release_is_loaded(tmp_path, earlier):
    answers = _run(tmp_path, '''
earlier, plugin, work = sys.argv[1:]
facade(earlier, "copy_one")._timeline_module("document")
spec = importlib.util.spec_from_file_location("agent_tools_under_test", Path(plugin) / "agent_tools.py")
tools = importlib.util.module_from_spec(spec); spec.loader.exec_module(tools)
handlers, out = tools.handlers_for(), {}
def call(key, tool, **args):
    out[key] = json.loads(asyncio.run(handlers[tool](args)))
    return out[key].get("data") or {}
ref = {"project_id": call("sample", "continuo_project_sample", parent=work)["project"]["project_id"]}
cut = call("read", "continuo_timeline_read", project_ref=ref)
clips = [i["id"] for i in cut["state"]["timelines"][0]["tracks"][0]["items"]]
revision = cut["revision"]
for key, op in (("swap", {"op": "move", "clips": clips[:1], "to_index": 1}),
                ("trim", {"op": "trim", "clip": clips[0], "edge": "out", "delta": -12}),
                ("marker", {"op": "add_marker", "frame": 24, "name": "Here"})):
    revision = call(key, "continuo_timeline_apply", project_ref=ref, expected_revision=revision, ops=[op]).get("revision")
print(json.dumps({key: [a.get("http_status"), a["ok"], a.get("error")] for key, a in out.items()}))
''', earlier, PLUGIN, tmp_path / "work")
    assert answers == {key: [200, True, None] for key in ("sample", "read", "swap", "trim", "marker")}


def test_an_update_in_the_same_folder_runs_its_new_files(tmp_path, earlier):
    done = _run(tmp_path, '''
folder, plugin = map(Path, sys.argv[1:])
one = parts(facade(folder, "before_the_update"))
for relative in ("dashboard/timeline/place_jobs.py", "dashboard/timeline/ops.py"):
    (folder / relative).write_bytes((plugin / relative).read_bytes())
manifest = folder / "plugin.yaml"
manifest.write_text(manifest.read_text(encoding="utf-8").replace("version: ", "version: 9."), encoding="utf-8")
api = facade(folder, "after_the_update")
two = parts(api)
print(json.dumps({"same": [key for key in one if two[key] is one[key]], "jobs": api._timeline_module("place_jobs").SCHEMA}))
''', earlier, PLUGIN)
    assert done["same"] == [] and done["jobs"]


def _helper(folder: Path):
    spec = importlib.util.spec_from_file_location("test_copy_helper", folder / "lazy_module.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_name_belongs_to_one_folder_and_one_release(tmp_path):
    source = (PLUGIN / "dashboard" / "lazy_module.py").read_bytes()
    folders = [tmp_path / name / "dashboard" for name in ("one", "two")]
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / "lazy_module.py").write_bytes(source)
        (folder.parent / "plugin.yaml").write_text("version: 1\n", encoding="utf-8")
    one, two = (_helper(folder).own_name("part") for folder in folders)
    assert one != two and one == _helper(folders[0]).own_name("part")
    (folders[0].parent / "plugin.yaml").write_text("version: 2\n", encoding="utf-8")
    assert _helper(folders[0]).own_name("part") not in (one, two)
