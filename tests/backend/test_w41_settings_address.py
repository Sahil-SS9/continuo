"""Lane w41-settings item 1 (BCK-231): the ComfyUI address is a declared plugin setting.

Order: FILM_SUITE_COMFY_URL (the override), else ``plugins.entries.film-suite.settings.comfy_url``, else the local
probe (8188, then 8000). The setting goes through the same trust rule; an invalid one is a stated fact. A saved change
reaches the next request without a restart. Every test runs on its own temporary Hermes home (never the artist's);
the setting is written with Hermes' own writer (``save_plugin_setting``), the one the Desktop form and the agent use.
No test reaches 127.0.0.1:8188 or :8000 (conftest blocks both); the fake engine runs on a free loopback port.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "backend" / "film-suite" / "dashboard" / "generation"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Fake(BaseHTTPRequestHandler):
    hits: list[str] = []

    def do_GET(self):  # noqa: N802
        type(self).hits.append(self.path)
        if self.path == "/system_stats":
            body = json.dumps({"system": {"comfyui_version": "0.3.99-fake"}, "devices": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        pass


def _serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture()
def engines():
    """Two fake engines on free loopback ports (a change of address moves between them)."""
    first, a = _serve()
    second, b = _serve()
    _Fake.hits = []
    try:
        yield a, b
    finally:
        for server in (first, second):
            server.shutdown()
            server.server_close()


@pytest.fixture()
def home(tmp_path, monkeypatch):
    """A temporary Hermes home of this test only; the variable is unset."""
    target = tmp_path / "hermes-home"
    target.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(target))
    monkeypatch.setenv("FILM_SUITE_COMFY_NO_PROBE", "settings")  # this test's own home: the setting may be read
    monkeypatch.delenv("FILM_SUITE_COMFY_URL", raising=False)
    return target


@pytest.fixture()
def ep():
    module = _load("film_suite_comfy_endpoint", GEN / "comfy_endpoint.py")
    saved = (module._STATE.candidates, module._STATE.blocked)
    module.forget()
    yield module
    module._STATE.candidates, module._STATE.blocked = saved
    module.forget()


def _save(value) -> None:
    from hermes_cli.plugins_state import save_plugin_setting
    save_plugin_setting("film-suite", ("comfy_url",), value)


def test_the_manifest_declares_the_address_setting():
    text = (ROOT / "backend" / "film-suite" / "plugin.yaml").read_text(encoding="utf-8")
    from hermes_cli.plugins_settings import plugin_settings_fields  # noqa: F401 - Hermes renders the form from this
    import yaml
    schema = yaml.safe_load(text)["config_schema"]
    assert list(schema) == ["comfy_url", "comfy_root", "comfy_models", "unload_after_minutes"][: len(schema)]
    assert schema["comfy_url"]["type"] == "str" and schema["comfy_url"]["default"] == ""
    assert "prompts and pictures" in schema["comfy_url"]["description"]


def test_setting_set_and_variable_unset_is_the_address(ep, home, engines):
    a, _b = engines
    ep._STATE.candidates = ("http://127.0.0.1:9",)
    _save(a)
    assert ep.origin_source() == "setting"
    assert ep.comfy_origin() == a
    assert ep.tried_labels() == [a.split("//")[1]]
    assert ep.engine_state() == {"reachable": True, "address": a.split("//")[1], "tried": [a.split("//")[1]], "reason": None}
    assert ep.comfy_ws_url("x") == "ws://" + a.split("//")[1] + "/ws?clientId=x"


def test_the_variable_wins_over_the_setting(ep, home, engines, monkeypatch):
    a, b = engines
    _save(a)
    monkeypatch.setenv("FILM_SUITE_COMFY_URL", b)
    assert ep.origin_source() == "variable"
    assert ep.comfy_origin() == b


@pytest.mark.parametrize("bad", ["http://user:pw@127.0.0.1:8000", "http://127.0.0.1:8000/api", "http://127.0.0.1",
                                 "file:///c:/x", "127.0.0.1:8000", 8188, True, ["http://127.0.0.1:8000"]])
def test_an_invalid_setting_is_a_fact_never_another_host(ep, home, engines, bad):
    a, _b = engines
    ep._STATE.candidates = (a,)  # a local engine answers: the invalid setting must not fall back to it
    _save(bad)
    with pytest.raises(ValueError):
        ep.comfy_origin()
    state = ep.engine_state()
    assert state == {"reachable": False, "address": None, "tried": [],
                     "reason": "The ComfyUI address setting is not a valid address"}
    assert "/system_stats" not in _Fake.hits


def test_a_change_takes_effect_without_a_restart(ep, home, engines):
    """The SAME module, the same long-lived client and preview hub: the next request uses the saved address."""
    a, b = engines
    ep._STATE.candidates = ("http://127.0.0.1:9",)
    before = set(sys.modules)
    sys.path.insert(0, str(ROOT / "backend" / "film-suite"))
    try:
        from dashboard.generation import comfyui_client, comfyui_preview
        _save(a)
        client = comfyui_client.ComfyUIClient()  # kept for the process, as the image result collector keeps it
        hub = comfyui_preview.PreviewHub()
        assert client.origin == a and hub.url.startswith("ws://" + a.split("//")[1] + "/ws")
        assert asyncio.run(client.system_stats())["system"]["comfyui_version"] == "0.3.99-fake"
        _save(b)
        assert ep.comfy_origin() == b
        assert client.origin == b and hub.url.startswith("ws://" + b.split("//")[1] + "/ws")
        _save("")
        assert ep.origin_source() == "local" and client.origin == "http://127.0.0.1:9"
    finally:
        sys.path.remove(str(ROOT / "backend" / "film-suite"))
        for name in set(sys.modules) - before:
            if name == "dashboard" or name.startswith("dashboard."):
                sys.modules.pop(name, None)


def test_a_running_preview_reader_moves_to_the_saved_address(ep, home, engines):
    a, b = engines
    opened: list[str] = []

    class _Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def send(self, _message):
            return None

        def __aiter__(self):
            return self

        async def __anext__(self):
            await asyncio.sleep(3600)

    hub_module = _load("film_suite_comfyui_preview_w41_settings", GEN / "comfyui_preview.py")

    async def reader_opened(count):
        # The reader has a thread of its own. After files that load a lot, one garbage collection alone can hold it for
        # 0.3 s, so a short fixed wait is not enough. The short wait at the end sees a connection too many.
        for _ in range(1000):
            if len(opened) >= count:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)

    async def scenario():
        _save(a)
        hub = hub_module.PreviewHub(connect=lambda url: (opened.append(url), _Socket())[1], backoff=(0.01,))
        hub.ensure_started()
        await reader_opened(1)
        first = hub._task
        hub.ensure_started()  # same address: the reader stays
        assert hub._task is first
        _save(b)
        hub.ensure_started()  # the next watched prompt: the reader follows the saved address
        await reader_opened(2)
        assert hub._task is not first
        await hub.stop()

    asyncio.run(scenario())
    assert [u.split("/ws")[0] for u in opened] == ["ws://" + a.split("//")[1], "ws://" + b.split("//")[1]]


def test_nothing_set_is_todays_behaviour(ep, home):
    """An empty Hermes home and no variable: the same answers as before the setting existed."""
    ep._STATE.candidates = ("http://127.0.0.1:9", "http://127.0.0.1:7")
    assert ep.plugin_setting("comfy_url") is None and ep.setting_text() == ""
    assert ep.configured_origin() is None and ep.origin_source() == "local"
    assert ep.engine_state() == {"reachable": False, "address": "127.0.0.1:9", "tried": ["127.0.0.1:9", "127.0.0.1:7"],
                                 "reason": "No ComfyUI answers at 127.0.0.1:9 or 127.0.0.1:7"}
    _save("")  # an empty setting is the same as none
    assert ep.configured_origin() is None and ep.origin_source() == "local"


def test_the_test_session_never_reads_the_artists_config(ep, monkeypatch):
    """Without a Hermes home of its own the test session reads no setting (the artist's config.yaml stays unread)."""
    monkeypatch.delenv("HERMES_HOME", raising=False)
    with mock.patch("hermes_cli.config.load_config_readonly", side_effect=AssertionError("artist's config read")):
        assert ep.plugin_setting("comfy_url") is None


def test_no_engine_child_process_reads_the_address():
    """The address is read only in the backend process: no engine runner (a child process with the minimal
    environment) loads comfy_endpoint or talks to ComfyUI itself; the parent checks the queue for it."""
    dash = ROOT / "backend" / "film-suite" / "dashboard"
    runners = sorted(p for p in dash.rglob("*.py") if re.search(r"(_runner|_run)\.py$", p.name))
    assert len(runners) >= 6, runners
    for path in runners:
        text = path.read_text(encoding="utf-8")
        assert "comfy_endpoint" not in text and "comfy_origin" not in text and "8188" not in text, path.name
