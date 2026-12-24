"""Lane w47-q2: Continuo unloads ComfyUI models after its own work has gone idle.

generation/engine_idle.py records every Continuo /prompt (note_engine_use) and, in one lazy daemon watcher per process,
POSTs /free {unload_models, free_memory} once when: Continuo used ComfyUI since the last unload, the setting
unload_after_minutes is > 0, ComfyUI's queue is empty, and the newest history entry finished at least that many minutes
ago (execution_success timestamp; unreadable = no unload). Every test drives the logic through round_once with an
injected clock and fake HTTP answers; nothing here reaches 8188 or 8000 and no real watcher thread is started.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import threading
import types

import httpx
import pytest
import yaml
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name

ROOT = repository_root()
GEN = ROOT / "backend" / "film-suite" / "dashboard" / "generation"
NOW_MS = 1_800_000_000_000
MINUTE_MS = 60_000


@pytest.fixture()
def idle():
    spec = importlib.util.spec_from_file_location("w47_q2_engine_idle", GEN / "engine_idle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.reset()
    yield module
    module.reset()


def _history(finished_ms, kind="execution_success"):
    return {"p1": {"status": {"status_str": "success", "completed": True, "messages": [
        ["execution_start", {"prompt_id": "p1", "timestamp": finished_ms - 5000}],
        [kind, {"prompt_id": "p1", "timestamp": finished_ms}]]}}}


class _Engine:
    """Fake answers: GET /queue, GET /history?max_items=1, POST /free (recorded)."""

    def __init__(self, *, running=(), pending=(), history=None, fail=None):
        self.queue = {"queue_running": list(running), "queue_pending": list(pending)}
        self.history = _history(NOW_MS - 11 * MINUTE_MS) if history is None else history
        self.fail = fail
        self.gets, self.posts = [], []

    def get(self, path):
        self.gets.append(path)
        if self.fail == "get":
            raise OSError("no answer")
        if path == "/queue":
            return self.queue
        if path == "/history?max_items=1":
            if self.fail == "json":
                raise ValueError("bad JSON")
            return self.history
        raise AssertionError(path)

    def post(self, path, body):
        if self.fail == "post":
            raise OSError("no answer")
        self.posts.append((path, body))


def _round(idle, engine, minutes=10, now_ms=NOW_MS):
    return idle.round_once(get=engine.get, post=engine.post, now_ms=now_ms, minutes=minutes)


def _mark(idle):
    """note_engine_use without a watcher (the test session switch is on)."""
    idle.note_engine_use()
    assert idle.used() is True


def test_unloads_exactly_once_when_everything_holds(idle):
    _mark(idle)
    engine = _Engine()
    assert _round(idle, engine) == "unloaded"
    assert engine.posts == [("/free", {"unload_models": True, "free_memory": True})]
    assert idle.used() is False
    assert _round(idle, engine) == "unused"  # the mark is cleared: no second unload
    assert len(engine.posts) == 1


@pytest.mark.parametrize("running, pending", [(["x"], []), ([], ["y"]), (["x"], ["y"])])
def test_not_while_the_queue_has_work(idle, running, pending):
    _mark(idle)
    engine = _Engine(running=running, pending=pending)
    assert _round(idle, engine) == "busy"
    assert engine.posts == [] and idle.used() is True


def test_not_when_the_newest_history_entry_is_younger_than_the_limit(idle):
    _mark(idle)
    engine = _Engine(history=_history(NOW_MS - 9 * MINUTE_MS))  # the artist's own work, 9 minutes ago
    assert _round(idle, engine) == "recent"
    assert engine.posts == [] and idle.used() is True
    assert _round(idle, engine, now_ms=NOW_MS + 2 * MINUTE_MS) == "unloaded"  # later: 11 minutes


def test_the_limit_follows_the_setting(idle):
    _mark(idle)
    engine = _Engine(history=_history(NOW_MS - 5 * MINUTE_MS))
    assert _round(idle, engine, minutes=10) == "recent"
    assert _round(idle, engine, minutes=5) == "unloaded"


def test_not_when_continuo_did_not_use_comfyui(idle):
    engine = _Engine()
    assert _round(idle, engine) == "unused"
    assert engine.posts == [] and engine.gets == []  # nothing is even asked


@pytest.mark.parametrize("minutes", [0, None, -1, 1441, "10", True, 2.5])
def test_not_when_the_setting_is_zero_or_unusable(idle, minutes):
    _mark(idle)
    engine = _Engine()
    assert _round(idle, engine, minutes=minutes) == "off"
    assert engine.posts == [] and idle.used() is True


@pytest.mark.parametrize("history", [
    {},  # empty history
    {"p1": {"status": {"messages": []}}},
    {"p1": {"status": {"messages": [["execution_start", {"timestamp": NOW_MS - 20 * MINUTE_MS}]]}}},
    {"p1": {"status": {"messages": [["execution_success", {"timestamp": "yesterday"}]]}}},
    {"p1": {"status": {"messages": [["execution_success", {"timestamp": True}]]}}},
    {"p1": {"status": {"messages": [["execution_success", {}]]}}},
    {"p1": {"status": "odd"}},
    {"p1": "odd"},
    ["not", "a", "dict"],
    _history(NOW_MS + 20 * MINUTE_MS),  # in the future: no age to read
])
def test_not_when_the_history_time_is_unreadable(idle, history):
    _mark(idle)
    engine = _Engine(history=history)
    assert _round(idle, engine) in ("unreadable", "recent")
    assert engine.posts == [] and idle.used() is True


@pytest.mark.parametrize("kind", ["execution_error", "execution_interrupted"])
def test_a_failed_or_interrupted_last_job_counts_as_finished(idle, kind):
    """w47-q2 owner: one failed job must not keep the models loaded until the next successful one."""
    _mark(idle)
    engine = _Engine(history=_history(NOW_MS - 20 * MINUTE_MS, kind=kind))
    assert _round(idle, engine) == "unloaded"
    engine = _Engine(history=_history(NOW_MS - 2 * MINUTE_MS, kind=kind))
    _mark(idle)
    assert _round(idle, engine) == "recent"


def test_an_unreadable_queue_answer_does_not_unload(idle):
    _mark(idle)
    engine = _Engine()
    engine.queue = {"oops": 1}
    assert _round(idle, engine) == "unreadable"
    assert engine.posts == []


@pytest.mark.parametrize("fail", ["get", "json", "post"])
def test_an_http_error_leaves_the_state_unchanged_and_does_not_raise(idle, fail):
    _mark(idle)
    engine = _Engine(fail=fail)
    assert _round(idle, engine) == "error"
    assert idle.used() is True
    engine.fail = None
    assert _round(idle, engine) == "unloaded"  # the next round looks again


def test_a_use_during_the_round_keeps_the_mark(idle):
    _mark(idle)
    engine = _Engine()
    original = engine.post

    def post(path, body):
        idle.note_engine_use()  # Continuo queued again while /free was on its way
        original(path, body)
    engine.post = post
    assert _round(idle, engine) == "unloaded"
    assert idle.used() is True  # its own new work is watched again


def test_one_watcher_per_process(idle):
    started = []

    class _Thread:
        def __init__(self, target=None, name=None, daemon=None):
            started.append((name, daemon))

        def start(self):
            pass

    calls = [threading.Thread(target=lambda: idle.ensure_watcher(factory=_Thread)) for _ in range(16)]
    for call in calls:
        call.start()
    for call in calls:
        call.join()
    assert len(started) == 1 and started[0][1] is True
    assert idle.ensure_watcher(factory=_Thread) is False
    # every copy of the module (loaded by path elsewhere) shares the one holder
    spec = importlib.util.spec_from_file_location("w47_q2_engine_idle_copy", GEN / "engine_idle.py")
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    assert copy.ensure_watcher(factory=_Thread) is False and len(started) == 1


def test_the_watcher_stops_after_the_unload_and_a_new_use_starts_it_again(idle):
    started = []

    class _Thread:
        def __init__(self, target=None, name=None, daemon=None):
            started.append(target)

        def start(self):
            pass

    _mark(idle)
    assert idle.ensure_watcher(factory=_Thread) is True
    engine = _Engine()
    assert idle.watch_step(get=engine.get, post=engine.post, now_ms=NOW_MS, minutes=10) is False  # unloaded: stop
    assert idle.ensure_watcher(factory=_Thread) is True and len(started) == 2
    _mark(idle)
    assert idle.watch_step(get=engine.get, post=engine.post, now_ms=NOW_MS, minutes=10) is False
    _mark(idle)
    engine.queue["queue_running"] = ["x"]
    idle.ensure_watcher(factory=_Thread)
    assert idle.watch_step(get=engine.get, post=engine.post, now_ms=NOW_MS, minutes=10) is True  # busy: keep looking


def test_no_watcher_in_tests_or_without_hermes(idle, monkeypatch):
    assert idle.watch_allowed() is False  # the test session switch (comfy_endpoint.NO_PROBE_ENV) is on
    idle.note_engine_use()
    assert idle.watcher_running() is False
    monkeypatch.delenv("FILM_SUITE_COMFY_NO_PROBE", raising=False)
    monkeypatch.setattr(idle.importlib.util, "find_spec", lambda name: None)  # no Hermes in this process
    assert idle.watch_allowed() is False


def test_minutes_setting_reads_default_and_range(idle, monkeypatch):
    monkeypatch.setattr(idle._endpoint, "plugin_setting", lambda key: None)
    assert idle.minutes_setting() == 10
    for saved, expected in ((0, 0), (5, 5), (1440, 1440), (1441, None), (-1, None), ("5", None), (True, None)):
        monkeypatch.setattr(idle._endpoint, "plugin_setting", lambda key, saved=saved: saved)
        assert idle.minutes_setting() == expected, saved


def test_the_engine_address_is_the_configured_one(idle):
    text = (GEN / "engine_idle.py").read_text(encoding="utf-8")
    assert "8188" not in text and "127.0.0.1" not in text and "comfy_origin()" in text
    assert len(text.splitlines()) <= 200


def test_every_prompt_call_site_notes_the_use():
    sites = {
        "generation/comfyui_client.py": '"/prompt"',
        "timeline_export/rife_comfy.py": '"/prompt"',
        "music_gen/runner.py": '"/prompt"',
        "voice/runner.py": '"/prompt"',
    }
    for relative, needle in sites.items():
        text = (ROOT / "backend" / "film-suite" / "dashboard" / relative).read_text(encoding="utf-8")
        at = text.index(needle)
        assert "note_engine_use()" in text[at:at + 600], relative


def test_comfyui_client_submit_notes_the_use(idle, monkeypatch):
    import importlib
    api = load_repository_plugin_api()  # noqa: F841 - the generation package on sys.path
    package = api._GENERATION_PACKAGE_NAME if hasattr(api, "_GENERATION_PACKAGE_NAME") else None
    client_module = importlib.import_module((package or own_name("film_suite_generation")) + ".comfyui_client")
    holder = sys.modules["film_suite_engine_idle_state"]
    holder.used = False

    async def fake_request(self, method, path, body=None, **kwargs):
        assert (method, path) == ("POST", "/prompt")
        return {"prompt_id": "abc"}
    monkeypatch.setattr(client_module.ComfyUIClient, "_request", fake_request)
    client = client_module.ComfyUIClient.__new__(client_module.ComfyUIClient)
    assert asyncio.run(client.submit({"1": {}})) == {"prompt_id": "abc"}
    assert holder.used is True


# --- the setting -------------------------------------------------------------------------------------------------

@pytest.fixture()
def home(tmp_path, monkeypatch):
    target = tmp_path / "hermes-home"
    target.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(target))
    monkeypatch.setenv("FILM_SUITE_COMFY_NO_PROBE", "settings")
    for name in ("FILM_SUITE_COMFY_URL", "FILM_SUITE_COMFY_ROOT", "FILM_SUITE_COMFY_MODELS"):
        monkeypatch.delenv(name, raising=False)
    return target


@pytest.fixture()
def api(home, monkeypatch):
    from tests.backend.helpers import add_hermes_agent_to_sys_path
    add_hermes_agent_to_sys_path()
    from hermes_cli.plugins_state import _plugin_relative_segments, save_plugin_setting
    door = types.ModuleType("film_suite_settings_door")
    door.set_config = lambda key, value: save_plugin_setting("film-suite", _plugin_relative_segments(key), value)
    monkeypatch.setitem(sys.modules, "film_suite_settings_door", door)
    module = load_repository_plugin_api()
    endpoint = module._comfy_endpoint_module
    saved = endpoint._STATE.candidates
    endpoint._STATE.candidates = ("http://127.0.0.1:9",)
    endpoint.forget()
    yield module
    endpoint._STATE.candidates = saved
    endpoint.forget()


def _page(api, method, path, body=None):
    app = FastAPI()
    app.include_router(api.router)

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            return await client.request(method, path, json=body, params={"profile": "default"})
    response = asyncio.run(go())
    return response.status_code, response.json()


def _tools():
    spec = importlib.util.spec_from_file_location("w47_q2_agent_tools", ROOT / "backend" / "film-suite" / "agent_tools.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _agent(api, name, args=None):
    return json.loads(asyncio.run(_tools().handlers_for(api)[name](args or {})))


def _saved(home):
    data = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}
    return data["plugins"]["entries"]["film-suite"]["settings"]["unload_after_minutes"]


def test_the_manifest_declares_the_minutes():
    schema = yaml.safe_load((ROOT / "backend" / "film-suite" / "plugin.yaml").read_text(encoding="utf-8"))["config_schema"]
    assert schema["unload_after_minutes"] == {
        "type": "int", "default": 10, "label": "Free graphics memory after",
        "description": "Minutes after Continuo's last job; 0 = never. Your own ComfyUI work keeps its models while you work."}


def test_read_default_is_ten(api, home):
    status, data = _page(api, "GET", "/settings")
    assert status == 200
    assert data["settings"]["unload_after_minutes"] == {"key": "unload_after_minutes", "value": 10, "default": 10, "reason": None}


def test_write_five_is_saved_and_read_back(api, home):
    status, data = _page(api, "PUT", "/settings", {"unload_after_minutes": 5})
    assert status == 200, data
    assert data["written"] == ["unload_after_minutes"] and _saved(home) == 5
    assert data["settings"]["unload_after_minutes"]["value"] == 5
    status, data = _page(api, "PUT", "/settings", {"unload_after_minutes": 0})
    assert status == 200 and _saved(home) == 0 and data["settings"]["unload_after_minutes"]["value"] == 0


@pytest.mark.parametrize("bad", [-1, 2000, "x", "5", True, 2.5])
def test_write_out_of_range_or_not_a_number_is_refused(api, home, bad):
    status, data = _page(api, "PUT", "/settings", {"unload_after_minutes": bad})
    assert status == 422, data
    assert data["error"] == {"code": "settings_minutes", "message": "Minutes from 0 to 1440 (0 = never)"}
    assert not (home / "config.yaml").exists() or "unload_after_minutes" not in (home / "config.yaml").read_text(encoding="utf-8")


def test_hermes_may_write_the_minutes(api, home):
    result = _agent(api, "continuo_settings_write", {"unload_after_minutes": 20})
    assert result["ok"] is True, result
    assert _saved(home) == 20
    result = _agent(api, "continuo_settings_read")
    assert result["data"]["settings"]["unload_after_minutes"]["value"] == 20


def test_a_saved_unusable_value_is_a_fact_and_never_unloads(api, home):
    from hermes_cli.plugins_state import save_plugin_setting
    save_plugin_setting("film-suite", ("unload_after_minutes",), "soon")
    _status, data = _page(api, "GET", "/settings")
    field = data["settings"]["unload_after_minutes"]
    assert field["value"] is None and field["reason"] == "The saved minutes are not a whole number from 0 to 1440"


def test_the_tools_name_the_key():
    descriptions = {name: text for name, _m, _p, text in _tools().ROUTE_TOOLS}
    assert "unload_after_minutes" in descriptions["continuo_settings_read"]
    assert "unload_after_minutes" in descriptions["continuo_settings_write"]


def test_the_page_has_one_plain_minutes_row():
    text = (ROOT / "desktop" / "film-suite" / "src" / "settings" / "engine-settings-page.js").read_text(encoding="utf-8")
    assert "'Free graphics memory after'" in text and "'Minutes · 0 = never'" in text
    assert "continuo-settings-row-unload_after_minutes" in text
    assert "body: { unload_after_minutes:" in text
