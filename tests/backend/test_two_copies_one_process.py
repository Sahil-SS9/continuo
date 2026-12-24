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
    package = api._image_contract_module().__package__
    out.update({"generation " + n: importlib.import_module(package + "." + n)
                for n in ("image_contract", "krea2_render_spec", "image_job_store", "comfy_endpoint", "open_takes")})
    composition = api._image_film_composition_module
    out.update({"studio core": api.studio_core, "music core": api.music_core, "composition": composition,
                "profile lock": sys.modules[composition.ReceiptKeyEnrollment.__module__].path_boundary,
                "binding contract": sys.modules[composition.FilmBindingStore.__module__],
                "h3 table": api._h3c_module.H3_MP, "h3 samplers": api._h3c_module.H3_SAMPLING})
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


def test_the_plain_names_stay_free_for_earlier_releases(tmp_path):
    """A release up to 1.2.14 takes the module it finds under a plain name for its own, whoever loaded it."""
    left = _run(tmp_path, '''
parts(facade(sys.argv[1], "copy_one"))
plain = ("generation", "studio_core", "music_core", "take_owner", "audio_stems", "audio_effects", "song_map", "voice_store",
         "voice_runner", "voice_targets", "music_gen_runner", "music_gen_targets", "scene_engine", "camera_flow", "video_steps")
print(json.dumps([n for n in sys.modules if n.split(".")[0] in {"film_suite_" + p for p in plain}]))
''', PLUGIN)
    assert left == []


def test_each_profile_keeps_its_backend_while_the_other_is_used(tmp_path, earlier):
    """A backend holds running work in memory: a stem separation was lost as soon as the other profile called a tool."""
    seen = _run(tmp_path, '''
def tools(folder, name):
    spec = importlib.util.spec_from_file_location(name, Path(folder) / "agent_tools.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module
one, two = tools(sys.argv[1], "tools_one"), tools(sys.argv[2], "tools_two")
first, second = one.backend_api(), two.backend_api()
first._AUDIO_STEMS_JOBS["stems_1"] = {"state": "running"}
print(json.dumps({"kept": [one.backend_api() is first, two.backend_api() is second, one.backend_api() is first],
                  "apart": first is not second, "work": list(one.backend_api()._AUDIO_STEMS_JOBS)}))
''', earlier, PLUGIN)
    assert seen == {"kept": [True, True, True], "apart": True, "work": ["stems_1"]}


def test_a_follower_of_one_copy_does_not_end_the_other_copys(tmp_path, earlier):
    """Each profile has its own ledger, so each copy follows its own; a reload of the same copy finds the running one."""
    seen = _run(tmp_path, '''
def states(api): return api._IMAGE_FOLLOW, api._vt_state(), api._vq_tomb_watch_state()
one, two = facade(sys.argv[1], "copy_one"), facade(sys.argv[2], "copy_two")
again = facade(sys.argv[1], "copy_one_reloaded")
print(json.dumps({"apart": [a is not b for a, b in zip(states(one), states(two))],
                  "same": [a is b for a, b in zip(states(one), states(again))],
                  "claims": one._vq_claims_here() is two._vq_claims_here(), "client": one._comfy_endpoint_module._STATE is two._comfy_endpoint_module._STATE}))
''', earlier, PLUGIN)
    assert seen == {"apart": [True] * 3, "same": [True] * 3, "claims": True, "client": True}


@pytest.mark.parametrize("starter", ["line", "step", "settle"])
def test_background_work_on_takes_keeps_the_profile(tmp_path, starter):
    """One Hermes process serves several profiles, and a thread starts without the caller's: the waiting line looked for
    a take's project in the profile of the process, did not find it and ended the take."""
    seen = _run(tmp_path, '''
import contextvars, threading
import hermes_constants
api, asked = facade(sys.argv[1], "one_copy"), sys.argv[2]
name, seen, done = contextvars.ContextVar("name", default="nothing"), [], threading.Event()
def look():
    seen.extend([Path(hermes_constants.get_hermes_home()).name, name.get()]); done.set()
async def step(): look()
def work():
    name.set("of the request"); hermes_constants.set_hermes_home_override(sys.argv[3])
    if asked == "line": api._take_wake(threading.Lock(), {"active": False}, [], look, "test")
    elif asked == "step":
        api._vq_step = step; api._vq_run_step()
    else: api._vq_run(step(), 30)
contextvars.Context().run(work)
assert done.wait(30)
print(json.dumps(seen))
''', PLUGIN, starter, tmp_path / "second-profile")
    assert seen == ["second-profile", "nothing"]


def test_the_backend_from_before_an_update_does_not_serve_the_new_tools(tmp_path, earlier):
    seen = _run(tmp_path, '''
folder = Path(sys.argv[1])
def tools(name):
    spec = importlib.util.spec_from_file_location(name, folder / "agent_tools.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module
before = tools("before").backend_api()
same = tools("again").backend_api()
manifest = folder / "plugin.yaml"
manifest.write_text(manifest.read_text(encoding="utf-8").replace("version: ", "version: 9."), encoding="utf-8")
after = tools("after").backend_api()
print(json.dumps({"same release": same is before, "next release": after is before}))
''', earlier)
    assert seen == {"same release": True, "next release": False}


def test_an_update_in_the_same_folder_runs_its_new_files(tmp_path, earlier):
    done = _run(tmp_path, '''
folder, plugin = map(Path, sys.argv[1:])
one = parts(facade(folder, "before_the_update"))
for relative in ("dashboard/timeline/place_jobs.py", "dashboard/timeline/ops.py"):
    (folder / relative).write_bytes((plugin / relative).read_bytes())
for table in ("h3_megapixels.py", "h3_samplers.py"):
    with (folder / "dashboard" / "generation" / table).open("a", encoding="utf-8") as file:
        file.write("\\n# the next release\\n")
manifest = folder / "plugin.yaml"
manifest.write_text(manifest.read_text(encoding="utf-8").replace("version: ", "version: 9."), encoding="utf-8")
api = facade(folder, "after_the_update")
two = parts(api)
print(json.dumps({"same": [key for key in one if two[key] is one[key]], "jobs": api._timeline_module("place_jobs").SCHEMA}))
''', earlier, PLUGIN)
    assert done["same"] == [] and done["jobs"]


def test_first_project_defaults_load_safely_on_two_threads(tmp_path, earlier):
    seen = _run(tmp_path, '''
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from importlib.machinery import SourceFileLoader
from threading import Event

one, two = (facade(folder, name) for folder, name in zip(sys.argv[1:], ("copy_one", "copy_two")))
one, two = (sys.modules[api.studio_core.ProjectStore.__module__] for api in (one, two))
first_ready, second_called, release = Event(), Event(), Event()
loaded = []
exec_module = SourceFileLoader.exec_module
def pause(loader, module):
    exec_module(loader, module)
    if module.__name__.startswith("film_suite_project_store_generation") and module.__name__.endswith(".contract"):
        loaded.append(module.__name__)
        if len(loaded) == 1:
            first_ready.set()
            assert release.wait(10)
SourceFileLoader.exec_module = pause

def second():
    second_called.set()
    return two._default_generation_target()

with ThreadPoolExecutor(max_workers=2) as threads:
    first = threads.submit(one._default_generation_target)
    try:
        assert first_ready.wait(5)
        other = threads.submit(second)
        assert second_called.wait(5)
        try:
            other.result(timeout=1)
        except TimeoutError:
            pass
    finally:
        release.set()
    defaults = [first.result(timeout=5), other.result(timeout=5)]
print(json.dumps({"providers": [target[0] for target in defaults], "own": len(set(loaded)),
                  "removed": all(name not in sys.modules for name in loaded)}))
''', earlier, PLUGIN)
    assert seen == {"providers": ["comfyui-local"] * 2, "own": 2, "removed": True}


def test_the_image_root_uses_its_own_generation_package_through_a_path_alias(tmp_path, earlier):
    seen = _run(tmp_path, '''
folder = Path(sys.argv[1])
old = facade(folder, "older")
manifest = folder / "plugin.yaml"
with manifest.open("a", encoding="utf-8") as file:
    file.write("\\n# next release\\n")
new = facade(folder / "dashboard" / "..", "newer")
root = new._image_film_composition_module
chosen = root._generation_package_name()
sys.modules.pop(new._GENERATION_PACKAGE_NAME)
try:
    root._generation_component("krea2_create_adapter", "Krea2CreateAdapter")
except ImportError:
    refused = True
else:
    refused = False
print(json.dumps({"own": chosen == new._GENERATION_PACKAGE_NAME,
                  "not_old": chosen != old._GENERATION_PACKAGE_NAME, "refused": refused}))
''', earlier)
    assert seen == {"own": True, "not_old": True, "refused": True}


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
