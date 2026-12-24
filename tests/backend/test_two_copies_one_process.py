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


def test_a_backend_opened_for_one_profile_never_answers_with_its_jobs_to_another(tmp_path):
    seen = _run(tmp_path, '''
import hashlib
import httpx
from fastapi import FastAPI, HTTPException
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

folder, home_a, home_b = map(Path, sys.argv[1:])
def tools(name):
    spec = importlib.util.spec_from_file_location(name, folder / "agent_tools.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module
body = {"schema": "studio.jobs-list/1", "owner_scope": "film_owner:scratch"}
job_id = "studio:" + "a" * 32
call_id = "fixture-take"
async def exercise():
    token = set_hermes_home_override(home_a)
    try:
        entry = tools("tools_one")
        api = entry.backend_api()
        store = api._comfy_store()
        payload = json.dumps({"schema": "studio.generation-request/1", "provider_id": "comfyui-local",
                              "target_id": "minimax-h3-t2v", "client_request_id": call_id, "args": {}, "approved_roots": []})
        store.create_or_get_v4(studio_job_id=job_id, client_request_id=call_id, provider_id="comfyui-local",
                               target_id="minimax-h3-t2v", project_id=None, request_json=payload,
                               request_hash=hashlib.sha256(payload.encode()).hexdigest(), destination_identity="b" * 64,
                               requested_basename="fixture.mp4")
        store.finish_submit_without_job(studio_job_id=job_id, expected_project_id=None,
                                        terminal_status="failed", reason_code="submission_unknown")
        app = FastAPI()
        app.include_router(api.router, prefix="/plugin")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            own = await client.post("/plugin/jobs/list", json=body)
            assert own.status_code == 200 and job_id in own.text, own.text
            alias = set_hermes_home_override(home_a.parent / ".." / home_a.parent.name / home_a.name)
            try:
                own_alias = await client.post("/plugin/jobs/list", json=body)
                assert own_alias.status_code == 200 and job_id in own_alias.text, own_alias.text
            finally:
                reset_hermes_home_override(alias)
            foreign = set_hermes_home_override(home_b)
            try:
                hand = await client.post("/plugin/jobs/list", json=body)
                tool = tools("tools_two").handlers_for()["continuo_jobs_list"]
                agent = json.loads(await tool(body))
                try:
                    api._comfy_store()
                except HTTPException as exc:
                    store_code = exc.detail["code"]
                else:
                    store_code = None
            finally:
                reset_hermes_home_override(foreign)
            again = await client.post("/plugin/jobs/list", json=body)
            assert again.status_code == 200 and job_id in again.text
        return {"hand": [hand.status_code, hand.json().get("detail", {}).get("code")],
                "agent": [agent["http_status"], agent.get("data", {}).get("detail", {}).get("code")],
                "private": job_id in hand.text or job_id in json.dumps(agent), "store": store_code}
    finally:
        reset_hermes_home_override(token)
print(json.dumps(asyncio.run(exercise())))
''', PLUGIN, tmp_path / "profile-a", tmp_path / "profile-b")
    assert seen == {"hand": [409, "backend_profile_mismatch"], "agent": [409, "backend_profile_mismatch"],
                    "private": False, "store": "backend_profile_mismatch"}


def test_background_watchers_share_a_ledger_and_follow_separate_profiles(tmp_path, earlier):
    seen = _run(tmp_path, '''
import threading
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

folder, other_folder, home_a, home_b = map(Path, sys.argv[1:])
first = facade(folder, "tool_backend")
mounted = facade(folder, "dashboard")
other = facade(other_folder, "other_profile")
old_video = sys.modules.setdefault("_film_suite_video_line_state", types.ModuleType("_film_suite_video_line_state"))
old_picture = sys.modules.setdefault("_film_suite_image_follower", types.ModuleType("_film_suite_image_follower"))
legacy = object()
old_video.take_watch = old_video.tomb_watch = old_picture.state = legacy

kinds = ("image", "take", "tomb")
def prepare(api):
    started = {kind: threading.Event() for kind in kinds}
    threads, homes = {}, {}
    def seen(kind):
        threads[kind] = threading.current_thread()
        homes[kind] = Path(get_hermes_home())
        started[kind].set()
    def image(stop, home):
        seen("image")
        stop.wait(10)
    def take(store):
        seen("take")
        return None  # a temporarily unreadable ledger keeps the watcher alive
    def tomb():
        seen("tomb")
        return True
    api._comfy_job_store = object()
    api._image_follow_loop = image
    api._vt_open, api._vq_tombs_live = take, tomb
    api._VT_LOOK_SECONDS = api._VQ_TOMB_WATCH_SECONDS = 60
    return started, threads, homes

def in_profile(api, home, *, stop=False):
    token = set_hermes_home_override(home)
    try:
        if stop:
            api._vq_stop(timeout=1)
        else:
            api._image_follow_start()
            api._vt_watch_start()
            api._vq_tomb_watch_start()
            return api._vt_watcher(), api._vq_tomb_watcher()
    finally:
        reset_hermes_home_override(token)

first_start, first_threads, first_homes = prepare(first)
mounted_start, _, _ = prepare(mounted)
other_start, other_threads, other_homes = prepare(other)
try:
    original = in_profile(first, home_a)
    assert all(first_start[k].wait(2) for k in kinds)
    mirror = in_profile(mounted, home_a)
    in_profile(other, home_b)
    assert all(other_start[k].wait(2) for k in kinds)
    distinct_profile = all(t.is_alive() for t in (*first_threads.values(), *other_threads.values()))
    manifest = folder / "plugin.yaml"
    with manifest.open("a", encoding="utf-8") as file:
        file.write("\\n# next release\\n")
    new = facade(folder, "updated_dashboard")
    new_start, new_threads, new_homes = prepare(new)
    try:
        switched = in_profile(new, home_a)
        assert all(new_start[k].wait(2) for k in kinds)
        for thread in first_threads.values():
            thread.join(0.5)
        retired = not any(t.is_alive() for t in first_threads.values())
        # The old facade may still get a late wake or unload callback.
        late = in_profile(first, home_a)
        in_profile(first, home_a, stop=True)
        same_workers = all(x is y for x, y in zip(late, switched))
        print(json.dumps({
            "shared": mirror == original and not any(e.is_set() for e in mounted_start.values()),
            "handoff": switched != original and retired,
            "old_cannot_retire_new": same_workers and all(t.is_alive() for t in new_threads.values()),
            "apart": distinct_profile and all(t.is_alive() for t in other_threads.values()),
            "homes": set(first_homes.values()) == set(new_homes.values()) == {home_a} and set(other_homes.values()) == {home_b},
            "legacy": old_video.take_watch is old_video.tomb_watch is old_picture.state is legacy,
            "claims": first._vq_claims_here() is other._vq_claims_here(),
            "client": first._comfy_endpoint_module._STATE is other._comfy_endpoint_module._STATE,
        }))
    finally:
        in_profile(new, home_a, stop=True)
finally:
    for api, home in ((first, home_a), (mounted, home_a), (other, home_b)):
        in_profile(api, home, stop=True)
''', earlier, PLUGIN, tmp_path / "profile-a", tmp_path / "profile-b")
    assert seen == dict.fromkeys(("shared", "handoff", "old_cannot_retire_new", "apart", "homes", "legacy", "claims", "client"), True)


def test_collectors_download_a_ready_picture_once_per_ledger(tmp_path, earlier):
    seen = _run(tmp_path, '''
first, second = (facade(folder, name) for folder, name in zip(sys.argv[1:3], ("copy_one", "copy_two")))
ledger = Path(sys.argv[3])
job = {"state": "ready", "provider": {"prompt_id": "prompt", "target_id": "test"}, "context_basis": {},
       "capability_manifest_sha256": "test", "api_graph_sha256": "test", "request_snapshot_sha256": "test"}
class Ledger:
    def __init__(self, path): self.path = path
    def get_job(self, _): return dict(job)

def publish(*_args, **_kwargs):
    job["state"] = "published"
    return dict(job)

async def collect():
    arrived, both, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    count = 0
    async def fetch(_):
        nonlocal count
        count += 1
        arrived.set()
        if count == 2:
            both.set()
        await release.wait()
        return b"test picture"
    ingestor = types.SimpleNamespace(ingest_and_publish=publish)
    collectors = [importlib.import_module(api._GENERATION_PACKAGE_NAME + ".image_collect").ImageResultCollector(
        job_store=Ledger(path), ingestor=ingestor, fetch=fetch)
        for api, path in ((first, ledger), (second, ledger.parent / ".." / ledger.parent.name / ledger.name))]
    descriptor = {"filename": "picture.png", "subfolder": "", "type": "temp"}
    a = asyncio.create_task(collectors[0].collect("picture", descriptor))
    await asyncio.wait_for(arrived.wait(), 2)
    b = asyncio.create_task(collectors[1].collect("picture", descriptor))
    try:
        await asyncio.wait_for(both.wait(), 0.25)
    except TimeoutError:
        pass
    release.set()
    rows = await asyncio.wait_for(asyncio.gather(a, b), 2)
    return {"fetches": count, "states": [row["state"] for row in rows]}
print(json.dumps(asyncio.run(collect())))
''', earlier, PLUGIN, tmp_path / "ledger.sqlite3")
    assert seen == {"fetches": 1, "states": ["published", "published"]}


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
