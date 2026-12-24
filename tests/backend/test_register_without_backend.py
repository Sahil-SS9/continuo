"""Hermes loads a plugin (import and register()) under one deadline and drops all its tools when it passes. register()
therefore imports no backend: the route tools' schemas come from a generated file, a take a restart left is told from
its stores, and the backend loads on the first tool call or on a thread that nobody waits for."""
from __future__ import annotations

import asyncio
import contextvars
import importlib.util
import json
import os
import subprocess
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import pytest
from fastapi import FastAPI

from tests.backend.helpers import hermes_agent_root, load_repository_plugin_api, repository_root, own_name
from tests.backend.test_w46_queue_video_line import LineFixture, _entry

PLUGIN = repository_root() / "backend" / "film-suite"
# A process as Hermes' own is: nothing of Continuo loaded, one profile home, a context that records.
FRESH = '''
import importlib.util, json, sys, threading, types
from pathlib import Path
plugin, home = Path(sys.argv[1]), sys.argv[2]
try:
    import hermes_constants
except ImportError:
    hermes_constants = sys.modules["hermes_constants"] = types.ModuleType("hermes_constants")
hermes_constants.get_hermes_home = lambda: Path(home)
class Context:
    def __init__(self): self.tools = {}
    def register_tool(self, **entry): self.tools[entry["name"]] = entry
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def facades(): return sorted(name for name, module in list(sys.modules.items()) if str(getattr(module, "__file__", None)).endswith("plugin_api.py"))
agent, ctx = load("fresh_film_suite", plugin / "__init__.py"), Context()
'''


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tools():
    return _load("test_register_agent_tools", PLUGIN / "agent_tools.py")


def _fresh(code, home, *, hermes=False):
    env = {**os.environ, "PYTHONWARNINGS": "ignore", "HERMES_HOME": str(home),
           "FILM_SUITE_COMFY_URL": "http://127.0.0.1:9",  # a closed port: nothing here reaches this machine's ComfyUI
           "PYTHONPATH": str(hermes_agent_root()) if hermes else ""}
    run = subprocess.run([sys.executable, "-c", FRESH + code, str(PLUGIN), str(home)], capture_output=True, text=True,
                         encoding="utf-8", errors="replace", env=env, timeout=300)
    assert run.returncode == 0, run.stderr[-3000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


def test_register_loads_no_backend_and_registers_every_tool(tmp_path):
    seen = _fresh('''
agent.register(ctx)
print(json.dumps({"facades": facades(), "threads": [t.name for t in threading.enumerate() if t.name.startswith("fs-")],
                  "schemas": {name: entry["schema"] for name, entry in ctx.tools.items() if entry["toolset"] == "continuo"},
                  "others": len([entry for entry in ctx.tools.values() if entry["toolset"] != "continuo"])}))
''', tmp_path, hermes=hermes_agent_root().is_dir())  # needs no Hermes; with one, a backend load would succeed and show
    tools = _tools()
    assert seen["facades"] == [] and seen["threads"] == []
    assert seen["schemas"] == tools.shipped_schemas()
    assert list(seen["schemas"]) == [name for name, *_ in tools.ROUTE_TOOLS]
    assert seen["others"] == 11  # the Music, Image and frame tools


COUNT_LOADS = '''
import asyncio
loads, make = [], importlib.util.module_from_spec
def counting(spec):
    loads.append(spec.name)
    return make(spec)
def projects(context): return json.loads(asyncio.run(context.tools["continuo_projects_list"]["handler"]({})))["ok"]
def together(**calls):
    start, got = threading.Barrier(len(calls)), {}
    def one(name, work):
        start.wait()
        got[name] = work()
    threads = [threading.Thread(target=one, args=call) for call in calls.items()]
    [thread.start() for thread in threads]; [thread.join() for thread in threads]
    return got
agent.register(ctx)
'''


def test_the_first_tool_call_loads_the_backend_once_for_every_tool(tmp_path):
    """A route tool and a Music or Image tool (which reach the backend through _route_api) called at the same moment."""
    seen = _fresh(COUNT_LOADS + '''
before = facades()
importlib.util.module_from_spec = counting
got = together(route=lambda: projects(ctx), other=lambda: agent._route_api().__name__)
print(json.dumps({"before": before, "after": facades(), "got": got, "loads": loads.count(agent._route_tools()._BACKEND_NAME)}))
''', tmp_path, hermes=True)
    name = own_name("film_suite_agent_backend_api")
    assert seen == {"before": [], "after": [name], "got": {"route": True, "other": name}, "loads": 1}


def test_two_copies_of_the_plugin_load_the_backend_once(tmp_path):
    """Hermes loads the plugin once per profile, and again on a forced reload: each load is a module of its own."""
    seen = _fresh(COUNT_LOADS + '''
second, other = load("fresh_film_suite_again", plugin / "__init__.py"), Context()
second.register(other)
importlib.util.module_from_spec = counting
got = together(first=lambda: projects(ctx), second=lambda: projects(other))
print(json.dumps({"got": got, "loads": loads.count(agent._route_tools()._BACKEND_NAME)}))
''', tmp_path, hermes=True)
    assert seen == {"got": {"first": True, "second": True}, "loads": 1}


def test_a_tool_call_that_loads_the_backend_does_not_hold_up_its_loop():
    tools, api = _tools(), types.SimpleNamespace(router=FastAPI().router)
    order, begun, other_ran = [], threading.Event(), threading.Event()

    def slow():
        begun.set()
        order.append("loaded" if other_ran.wait(30) else "nobody else had a turn")
        return api

    async def both():
        call = asyncio.ensure_future(tools.handlers_for()["continuo_projects_list"]({}))
        while not begun.is_set():
            await asyncio.sleep(.01)
        order.append("another tool's turn")
        other_ran.set()
        await call
    with mock.patch.object(tools, "backend_api", side_effect=slow):
        asyncio.run(both())
    assert order == ["another tool's turn", "loaded"]


def test_a_load_that_hangs_does_not_hold_every_tool_for_good(caplog):
    tools, held, done = _tools(), threading.Event(), threading.Event()

    def hang():
        with tools._LOAD_LOCK:
            held.set()
            done.wait(30)
    thread = threading.Thread(target=hang)
    thread.start()
    try:
        assert held.wait(10)
        with mock.patch.object(tools, "_LOAD_WAIT_SECONDS", .2):
            answer = json.loads(asyncio.run(tools.handlers_for()["continuo_projects_list"]({})))
    finally:
        done.set()
        thread.join(30)
    assert answer["error"]["code"] == "agent_backend_unavailable" and "has not ended" in caplog.text


def test_a_backend_already_loaded_gives_the_schemas_of_its_own_models():
    """After an update on disk the process may keep the earlier backend: its tools take what that one takes."""
    tools, ctx, earlier = _tools(), mock.Mock(), object()
    own = {name: {"name": name, "description": "", "parameters": {"own": name}} for name, *_ in tools.ROUTE_TOOLS}
    with mock.patch.object(tools, "_loaded_facade", return_value=earlier), \
         mock.patch.object(tools, "schemas_for", return_value=own) as asked:
        tools.register_route_tools(ctx)
    asked.assert_called_once_with(earlier)
    assert {call.kwargs["name"]: call.kwargs["schema"] for call in ctx.register_tool.call_args_list} == own


def test_the_shipped_schemas_are_the_backends_own():
    """The text, not the parsed value: the model reads the properties in this order."""
    script = _load("test_build_tool_schemas", repository_root() / "scripts" / "build-tool-schemas.py")
    made = script.render(_tools().schemas_for(load_repository_plugin_api()))
    assert script.TARGET.read_text(encoding="utf-8") == made, "run python scripts/build-tool-schemas.py"


def test_a_route_tool_without_a_shipped_schema_is_named(tmp_path):
    tools = _tools()
    parameters = json.loads(tools._SCHEMAS_PATH.read_text(encoding="utf-8"))
    del parameters["continuo_video_submit"]
    behind = tmp_path / "agent_tool_schemas.v1.json"
    behind.write_text(json.dumps(parameters), encoding="utf-8")
    with mock.patch.object(tools, "_SCHEMAS_PATH", behind), mock.patch.object(tools, "_loaded_facade", return_value=None), \
         pytest.raises(RuntimeError, match="behind the route tools: no schema for continuo_video_submit"):
        tools.register_route_tools(mock.Mock())


def test_a_backend_that_does_not_load_names_the_error_and_its_place_in_the_log(tmp_path, caplog):
    tools = _tools()
    broken = tmp_path / "plugin_api.py"
    broken.write_text("raise ImportError('no such package here')\n", encoding="utf-8")
    with mock.patch.object(tools, "_API_PATH", broken), mock.patch.object(tools, "_plugin_root", tmp_path.resolve()), \
         pytest.raises(ImportError):
        tools.backend_api()
    assert "backend load ImportError plugin_api.py:1" in caplog.text
    assert "no such package here" not in caplog.text  # as for a tool's failure: never the exception's own text
    assert own_name("film_suite_agent_backend_api") not in sys.modules


# --- A take a restart left ---------------------------------------------------------------------------------------------

def _store_with_a_waiting_take(folder):
    import sqlite3
    folder.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(folder / "video-line.sqlite3")
    connection.execute("CREATE TABLE video_line (state TEXT, cancel_requested INTEGER)")
    connection.execute("CREATE TABLE take_tombstones (stopped_at REAL)")
    connection.execute("INSERT INTO video_line VALUES ('waiting', 0)")
    connection.commit()
    connection.close()
    return folder


def test_a_left_take_resumes_on_a_thread_registration_does_not_wait_for(tmp_path):
    tools, profile = _tools(), contextvars.ContextVar("profile", default=None)
    slow, resumed, seen = threading.Event(), threading.Event(), []
    backend = types.SimpleNamespace(_vq_on_startup=lambda: (seen.append(profile.get()), resumed.set()))
    with mock.patch.object(tools, "_loaded_facade", return_value=None), \
         mock.patch.object(tools, "backend_api", side_effect=lambda: (slow.wait(30), backend)[1]) as load:
        tools.resume_open_takes(tmp_path / "never-written")
        assert load.call_count == 0
        token = profile.set("this profile")
        try:
            tools.resume_open_takes(_store_with_a_waiting_take(tmp_path / "left"))  # returns while the backend still loads
        finally:
            profile.reset(token)
        assert not resumed.is_set()
        slow.set()
        assert resumed.wait(30) and seen == ["this profile"]


def test_a_loaded_backend_is_asked_whatever_the_stores_hold(tmp_path):
    tools, asked = _tools(), []
    loaded = types.SimpleNamespace(_vq_on_startup=lambda: asked.append(threading.current_thread()))
    with mock.patch.object(tools, "_loaded_facade", return_value=loaded):
        tools.resume_open_takes(tmp_path)
    assert asked == [threading.current_thread()]


class LeftTakes(LineFixture):
    """open_takes.left() answers what the backend's own start would look for, for every kind of take left behind."""

    def setUp(self) -> None:
        super().setUp()
        self.look = _load("test_open_takes", PLUGIN / "dashboard" / "generation" / "open_takes.py")
        self.folder = Path(self.temp_dir.name) / "stores"
        self.store = self.api._comfy_job_store_module.JobStore(self.folder / self.look.LEDGER)
        self.addCleanup(self.store.close)
        self.api._comfy_job_store = self.store

    def test_registration_in_a_new_process_resumes_it(self) -> None:
        """The whole way: the store in the profile's home, register(), the backend on its thread, its watcher at work."""
        home = Path(self.temp_dir.name) / "home"
        store = self.api._comfy_job_store_module.JobStore(home / "plugin-data" / "film-suite" / self.look.LEDGER)
        self.addCleanup(store.close)
        self.api._comfy_job_store = store
        self.api._vq_tomb_write("cr-late", _entry(1)["studio_job_id"])
        self.api._vq_stop()
        seen = _fresh('''
import time
agent.register(ctx)
until, names = time.monotonic() + 120, []
while "fs-video-tombs" not in names and time.monotonic() < until:
    time.sleep(.05)
    names = [thread.name for thread in threading.enumerate()]
print(json.dumps({"tools": len(ctx.tools) > 200, "watching": "fs-video-tombs" in names}), flush=True)
import os; os._exit(0)
''', home, hermes=True)
        self.assertEqual(seen, {"tools": True, "watching": True})

    def assert_left(self, expected: bool) -> None:
        answer = self.look.left(self.folder)  # first: the backend's own look makes missing tables
        backend = bool(self.api._vq_has_work() or self.api._vq_tomb_maybe() or self.api._vt_open(self.store))
        self.assertEqual((answer, backend), (expected, expected))

    def test_the_line(self) -> None:
        self.assertFalse(self.look.left(self.folder / "never-written"))
        self.assert_left(False)
        job = _entry(1)["studio_job_id"]
        self.api._vq_admit(_entry(1))
        self.assert_left(True)  # waiting
        self.api._vq_claim("1:1")
        self.assert_left(True)  # being started
        self.api._vq_finish(job, "failed", "path_refused", "The output folder is gone")
        self.assert_left(False)  # and no take was ever given up here: that table is not made yet
        for asked, left in ((1, True), (3, True), (2, False)):  # a cancel asked for, being settled, settled
            self.api._vq_write("UPDATE video_line SET cancel_requested = ? WHERE studio_job_id = ?", (asked, job))
            self.assert_left(left)

    def test_a_given_up_take_whose_late_copy_is_looked_for(self) -> None:
        self.addCleanup(self.api._vq_stop)
        self.api._vq_tomb_write("cr-late", _entry(1)["studio_job_id"])
        self.assert_left(True)
        self.api._vq_tomb_stopped("cr-late", "comfy-p-1")
        self.assert_left(False)

    def test_a_kind_of_rest_it_does_not_know_yet_counts(self) -> None:
        import sqlite3
        self.api._vq_admit(_entry(1))
        self.api._vq_remove(_entry(1)["studio_job_id"])
        connection = sqlite3.connect(self.folder / self.look.LINE)
        self.addCleanup(connection.close)
        connection.execute("CREATE TABLE later_kind (what TEXT)")
        connection.commit()
        self.assertFalse(self.look.left(self.folder))
        connection.execute("INSERT INTO later_kind VALUES ('still to do')")
        connection.commit()
        self.assertTrue(self.look.left(self.folder))

    def test_a_job_ended_here_whose_engine_was_gone(self) -> None:
        self.addCleanup(self.api._vq_stop)
        self.api._vq_ended_keep("http://127.0.0.1:9", "comfy-p-1")
        self.assert_left(True)
        self.api._vq_tomb_exec("DELETE FROM engine_tombstones", ())
        self.assert_left(False)

    def test_an_open_take_of_the_ledger(self) -> None:
        from tests.backend.test_w46_queue_video_line import _ARGS
        with mock.patch.object(self.api, "_vt_watch_start"):
            answer = asyncio.run(self.api.submit(self.api.SubmitRequest(
                schema="studio.generation-request/1", provider_id="comfyui-local", target_id="minimax-h3-t2v",
                args=_ARGS, client_request_id="cr-open")))
        job = answer["details"]["id"]
        self.assert_left(True)
        row = self.store.get_scoped(studio_job_id=job, expected_project_id=None, field_present=True)
        self.store.transition_scoped(studio_job_id=job, expected_project_id=None, allowed_from=(row.state,),
                                     new_status="failed", reason_code="execution_failed")
        self.assert_left(False)

    def test_a_store_it_cannot_read_leaves_the_decision_to_the_backend(self) -> None:
        (self.folder / self.look.LINE).write_bytes(b"not a database, long enough to be refused as one" * 40)
        self.assertTrue(self.look.left(self.folder))


del LineFixture  # borrowed, not collected here
