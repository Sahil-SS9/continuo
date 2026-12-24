"""Live preview (masterplan 2.2): websocket hub + POST /image/preview.

A fake ComfyUI websocket server on a loopback port sends real-format binary
preview frames (8-byte header) and progress JSON.  No real ComfyUI, no
prompt is ever queued.
"""
from __future__ import annotations

import asyncio
import base64
import importlib
import importlib.util
import io
import json
import secrets
import struct
import subprocess
import sys
import threading
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI
from PIL import Image
from websockets.asyncio.server import serve

from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name

SCHEMA = "studio.image-producer-operation/1"
SCRATCH = "film_owner:scratch"


def _module():
    path = repository_root() / "backend" / "film-suite" / "dashboard" / "generation" / "comfyui_preview.py"
    spec = importlib.util.spec_from_file_location("pkg2_test_comfyui_preview", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _jpeg(width: int, height: int, colour=(200, 40, 40)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(out, format="JPEG")
    return out.getvalue()


def preview_frame(image: bytes, fmt: int = 1) -> bytes:
    """ComfyUI send_image: >I event(1) + >I format(1 JPEG / 2 PNG) + bytes."""
    return struct.pack(">I", 1) + struct.pack(">I", fmt) + image


def preview_frame_with_metadata(image: bytes, prompt_id: str, node: str = "38") -> bytes:
    meta = json.dumps({"node_id": node, "prompt_id": prompt_id, "image_type": "image/jpeg"}).encode()
    return struct.pack(">I", 4) + struct.pack(">I", len(meta)) + meta + image


def progress(prompt_id: str, value: int, maximum: int, node: str = "38") -> str:
    return json.dumps({"type": "progress", "data": {"value": value, "max": maximum, "prompt_id": prompt_id, "node": node}})


class FakeComfy:
    """Loopback websocket server; records the clientId and hello it received."""

    def __init__(self) -> None:
        self.paths: list[str] = []
        self.hellos: list[dict] = []
        self.script: list = []
        self.sent = asyncio.Event()
        self.close_after_script = False

    async def handler(self, ws) -> None:
        self.paths.append(ws.request.path)
        self.hellos.append(json.loads(await ws.recv()))
        await ws.send(json.dumps({"type": "status", "data": {"status": {}, "sid": "x"}}))
        for message in self.script:
            await ws.send(message)
        self.sent.set()
        if self.close_after_script:
            return
        await ws.wait_closed()

    async def __aenter__(self):
        self.server = await serve(self.handler, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        await self.server.wait_closed()


class PreviewHubTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.m = _module()

    def test_client_id_matches_the_adapter_submission_id(self) -> None:
        adapter = importlib.import_module("tests.backend.test_krea2_create_adapter")
        adapter._load_package()
        mod = importlib.import_module(f"{adapter._PACKAGE_NAME}.krea2_create_adapter")
        self.assertEqual(mod.LIVE_PREVIEW_CLIENT_ID, self.m.PREVIEW_CLIENT_ID)
        # BCK-249 (lane l130-relcmd): the id is this process's own, filmsuite-image-preview-<16 hex>, where it was
        # the bare prefix for every process (a second Continuo on the same ComfyUI took the first one's frames).
        self.assertRegex(self.m.PREVIEW_CLIENT_ID, r"^filmsuite-image-preview-[0-9a-f]{16}$")
        self.assertEqual(self.m.DEFAULT_URL, "ws://127.0.0.1:8188/ws?clientId=" + self.m.PREVIEW_CLIENT_ID)

    def test_parse_binary_real_headers(self) -> None:
        jpeg = _jpeg(32, 32)
        self.assertEqual(self.m.parse_binary(preview_frame(jpeg)), (1, "image/jpeg", jpeg, None))
        self.assertEqual(self.m.parse_binary(preview_frame(b"png", 2))[1], "image/png")
        self.assertEqual(self.m.parse_binary(preview_frame_with_metadata(jpeg, "p1")), (4, "image/jpeg", jpeg, "p1"))
        for bad in (b"", b"\x00\x00\x00\x01", preview_frame(b"x", 9), struct.pack(">I", 3) + b"text....",
                    struct.pack(">I", 4) + struct.pack(">I", 999) + b"{}"):
            self.assertIsNone(self.m.parse_binary(bad))

    async def test_own_prompt_frames_and_progress_from_a_fake_server(self) -> None:
        own, foreign = "own-" + secrets.token_hex(4), "artist-" + secrets.token_hex(4)
        big = _jpeg(1024, 640)
        async with FakeComfy() as server:
            server.script = [
                progress(foreign, 3, 30), preview_frame(_jpeg(64, 64, (0, 0, 255))),  # artist's run: ignored
                json.dumps({"type": "execution_start", "data": {"prompt_id": own}}),
                progress(own, 2, 8), preview_frame(_jpeg(64, 64)),
                progress(own, 5, 8), preview_frame(big),
            ]
            hub = self.m.PreviewHub(f"ws://127.0.0.1:{server.port}/ws?clientId={self.m.PREVIEW_CLIENT_ID}")
            hub.watch(own)
            hub.ensure_started()
            hub.ensure_started()  # idempotent: still one connection
            await asyncio.wait_for(server.sent.wait(), 5)
            for _ in range(50):
                if hub.snapshot(own)["step"] == 5 and hub.snapshot(own)["frame_seq"] == 2:
                    break
                await asyncio.sleep(0.02)
            snap = hub.snapshot(own)
            self.assertEqual((snap["state"], snap["step"], snap["steps"], snap["node"]), ("running", 5, 8, "38"))
            self.assertEqual(snap["frame_seq"], 2)
            self.assertTrue(snap["updated_at"].endswith("Z"))
            url = await hub.data_url(own)
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))
            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
                self.assertLessEqual(max(image.size), 512)
                self.assertEqual(image.size, (512, 320))
            self.assertIsNone(hub._entries.get(foreign))  # never stored
            self.assertEqual(hub.size(), 1)
            self.assertEqual(server.paths, [f"/ws?clientId={self.m.PREVIEW_CLIENT_ID}"])
            self.assertEqual(server.hellos, [{"type": "feature_flags", "data": {"supports_preview_metadata": True}}])
            await hub.stop()

    async def test_completion_drops_the_frame_and_metadata_frames_route_by_prompt(self) -> None:
        own = "own-" + secrets.token_hex(4)
        hub = self.m.PreviewHub("ws://unused")
        hub.watch(own)
        hub.handle(progress("someone-else", 1, 4))
        hub.handle(preview_frame_with_metadata(_jpeg(16, 16), own))  # metadata names the prompt
        self.assertEqual(hub.snapshot(own)["frame_seq"], 1)
        hub.handle(json.dumps({"type": "executing", "data": {"node": None, "prompt_id": own}}))
        self.assertEqual(hub.snapshot(own)["state"], "done")
        self.assertIsNone(await hub.data_url(own))
        hub.handle(preview_frame_with_metadata(_jpeg(16, 16), own))  # late frame after completion
        self.assertIsNone(hub._entries[own].frame)

    async def test_no_preview_when_sampling_advances_without_frames(self) -> None:
        own = "own-" + secrets.token_hex(4)
        hub = self.m.PreviewHub("ws://unused")
        hub.watch(own)
        hub.handle(progress(own, 0, 8))
        self.assertEqual(hub.snapshot(own)["state"], "running")
        hub.handle(progress(own, 3, 8))
        self.assertEqual(hub.snapshot(own)["state"], "no_preview")
        hub.handle(json.dumps({"type": "execution_error", "data": {"prompt_id": own}}))
        self.assertEqual(hub.snapshot(own)["state"], "error")

    async def test_memory_is_bounded_and_entries_expire(self) -> None:
        now = [0.0]
        hub = self.m.PreviewHub("ws://unused", clock=lambda: now[0])
        for index in range(self.m.MAX_WATCHED + 10):
            hub.watch(f"p{index}")
        self.assertEqual(hub.size(), self.m.MAX_WATCHED)
        self.assertNotIn("p0", hub._entries)
        hub.handle(progress(f"p{self.m.MAX_WATCHED + 9}", 1, 2))
        now[0] = self.m.EXPIRE_SECONDS + 1
        self.assertEqual(hub.snapshot("p41")["state"], "connecting")
        self.assertEqual(hub.size(), 0)
        hub.handle(preview_frame(b"\xff" * (self.m.MAX_FRAME_BYTES + 1)))  # oversize: dropped
        self.assertEqual(hub.size(), 0)

    async def test_reconnects_with_backoff_and_never_blocks(self) -> None:
        own = "own-" + secrets.token_hex(4)
        async with FakeComfy() as server:
            server.close_after_script = True
            server.script = [progress(own, 1, 4)]
            hub = self.m.PreviewHub(f"ws://127.0.0.1:{server.port}/ws?clientId=x", backoff=(0.05,))
            hub.watch(own)
            hub.ensure_started()
            for _ in range(100):
                if hub.connects >= 3:
                    break
                await asyncio.sleep(0.02)
            self.assertGreaterEqual(hub.connects, 3)
            self.assertEqual(hub.snapshot(own)["step"], 1)
            await hub.stop()

    async def test_reader_concurrent_starts_stop_and_restart(self) -> None:
        async with FakeComfy() as server:
            hub = self.m.PreviewHub(f"ws://127.0.0.1:{server.port}/ws?clientId=x")
            self.addAsyncCleanup(hub.stop)
            before = set(threading.enumerate())
            await asyncio.gather(*(asyncio.to_thread(hub.ensure_started) for _ in range(8)))
            await asyncio.wait_for(server.sent.wait(), 3)
            readers = [thread for thread in set(threading.enumerate()) - before if thread.name == "filmsuite-comfyui-preview"]
            self.assertEqual(len(readers), 1)
            self.assertTrue(readers[0].daemon)
            self.assertEqual(len(server.paths), 1)
            await hub.stop()
            self.assertFalse(readers[0].is_alive())
            server.sent.clear()
            hub.ensure_started()
            await asyncio.wait_for(server.sent.wait(), 3)
            self.assertEqual(len(server.paths), 2)
            await hub.stop()

    async def test_reader_does_not_hold_a_short_lived_process_open(self) -> None:
        async with FakeComfy() as server:
            script = """
import asyncio, atexit, importlib.util, sys
spec = importlib.util.spec_from_file_location('preview', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
hub = module.PreviewHub(sys.argv[2])
atexit.register(hub.close)
async def tool():
    hub.ensure_started()
    while not hub.connected:
        await asyncio.sleep(.01)
asyncio.run(asyncio.wait_for(tool(), 3))
"""
            result = await asyncio.to_thread(
                subprocess.run, [sys.executable, "-B", "-c", script, str(Path(self.m.__file__)),
                                 f"ws://127.0.0.1:{server.port}/ws?clientId=x"],
                capture_output=True, text=True, timeout=8)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            self.assertEqual(len(server.paths), 1)

    async def test_comfyui_off_is_connecting_not_an_error(self) -> None:
        hub = self.m.PreviewHub("ws://127.0.0.1:9/ws?clientId=x", backoff=(0.05,))
        hub.watch("p")
        hub.ensure_started()
        await asyncio.sleep(0.2)
        self.assertEqual(hub.snapshot("p")["state"], "connecting")
        await hub.stop()

    def test_stuck_reader_has_a_bounded_join_and_cannot_restart(self) -> None:
        hub = self.m.PreviewHub("ws://unused")
        stuck = mock.Mock()
        stuck.is_alive.return_value = True
        hub._thread = stuck
        hub.close()
        self.assertLessEqual(stuck.join.call_args.kwargs["timeout"], 3)
        self.assertTrue(hub._stopping)
        hub.ensure_started()
        self.assertIs(hub._thread, stuck)

    def test_encode_without_pillow_returns_small_raw_only(self) -> None:
        with mock.patch.dict("sys.modules", {"PIL": None}):
            small = self.m.encode_data_url(b"\xff\xd8tiny", "image/jpeg")
            self.assertEqual(small, "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8tiny").decode())
            self.assertIsNone(self.m.encode_data_url(b"x" * (self.m.RAW_FALLBACK_MAX_BYTES + 1), "image/jpeg"))


class PreviewRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name) / "hermes-home"
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        adapter_module = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        for target, name in ((self.api, "_active_hermes_home"), (composition, "_active_hermes_home")):
            patch = mock.patch.object(target, name, return_value=home)
            patch.start(); self.addCleanup(patch.stop)
        self.calls: list[dict] = []
        self.poll_kind = "running"
        test = self

        class Client:
            async def submit(self, graph, *, client_id=None, extra_data=None):
                test.calls.append({"client_id": client_id, "extra_data": extra_data})
                return {"prompt_id": "prompt-" + secrets.token_hex(6)}

        async def fake_poll(adapter_self, provider_prompt_id, **kwargs):
            return adapter_module.PollOutcome(test.poll_kind, test.poll_kind)

        original_init = adapter_module.Krea2CreateAdapter.__init__

        def init(adapter_self, client, **kwargs):
            original_init(adapter_self, Client(), **kwargs)

        for target, name, value in ((adapter_module.Krea2CreateAdapter, "__init__", init),
                                    (adapter_module.Krea2CreateAdapter, "poll", fake_poll)):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)
        self.hub = _module().PreviewHub("ws://unused")
        self.hub.ensure_started = lambda: None  # route test: frames are fed by hand
        patch = mock.patch.object(self.api, "_IMAGE_PREVIEW_HUB", self.hub)
        patch.start(); self.addCleanup(patch.stop)
        self.root = composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        project_dir = Path(tmp.name) / "project"; project_dir.mkdir()
        created = self.root._project_store.create_project(project_dir, "Owner")
        self.project_scope = "film_owner:" + created["project"]["project_id"]
        self.root.open_project(project_dir, expected_project_id=created["project"]["project_id"])
        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    def post(self, path: str, body: dict):
        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=30) as c:
                return await c.post(path, json=body)
        return asyncio.run(call())

    def preview(self, job_id: str, scope: str = SCRATCH):
        return self.post("/image/preview", {"schema": SCHEMA, "kind": "image_producer_preview",
                                            "owner_scope": scope, "image_producer_job_id": job_id})

    def submit(self, scope: str = SCRATCH) -> tuple[str, str]:
        body = self.post("/projects/image-producer/submit", {
            "schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": scope,
            "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a red apple",
            "seed": 1, "width": 1024, "height": 1024}).json()
        self.assertNotIn("error", body, body)
        job = self.api._image_operations_handoff(self.root, scope).producer_jobs().get_job(body["image_producer_job_id"])
        return body["image_producer_job_id"], job["provider"]["prompt_id"]

    def test_submission_uses_the_preview_client_id_and_latent2rgb(self) -> None:
        self.submit()
        # BCK-249 (lane l130-relcmd): the process's own reader id, where it was the bare prefix for every process.
        self.assertEqual(self.calls[-1]["client_id"], self.api._comfyui_preview_module.PREVIEW_CLIENT_ID)
        self.assertRegex(self.calls[-1]["client_id"], r"^filmsuite-image-preview-[0-9a-f]{16}$")
        self.assertEqual(self.calls[-1]["extra_data"]["preview_method"], "latent2rgb")
        self.assertEqual(set(self.calls[-1]["extra_data"]), {"studio", "preview_method"})

    def test_preview_returns_latest_frame_and_progress_as_json(self) -> None:
        job_id, prompt_id = self.submit()
        self.assertIn(prompt_id, self.hub._entries)  # submit watched its own prompt
        first = self.preview(job_id).json()
        self.assertEqual(set(first), {"schema", "kind", "owner_scope", "image_producer_job_id", "state",
                                      "step", "steps", "data_url", "updated_at"})
        self.assertEqual(first["data_url"], None)
        self.assertEqual(first["state"], "connecting")  # hub not connected: honest
        self.hub.connected = True
        self.assertEqual(self.preview(job_id).json()["state"], "queued")
        self.hub.handle(progress(prompt_id, 4, 8))
        self.hub.handle(preview_frame(_jpeg(768, 1024)))
        body = self.preview(job_id).json()
        self.assertEqual((body["state"], body["step"], body["steps"]), ("running", 4, 8))
        self.assertTrue(body["data_url"].startswith("data:image/jpeg;base64,"))
        with Image.open(io.BytesIO(base64.b64decode(body["data_url"].split(",", 1)[1]))) as image:
            self.assertEqual(image.size, (384, 512))
        self.assertIsNotNone(body["updated_at"])

    def test_foreign_scope_and_unknown_job_answer_404(self) -> None:
        job_id, _prompt = self.submit(self.project_scope)
        self.assertEqual(self.preview(job_id).status_code, 404)  # scratch is another scope
        self.assertEqual(self.preview("imgjob_" + "0" * 32).status_code, 404)
        self.assertEqual(self.preview(job_id, self.project_scope).status_code, 200)

    def test_rejects_extra_fields_and_caller_prompt_ids(self) -> None:
        job_id, prompt_id = self.submit()
        response = self.post("/image/preview", {"schema": SCHEMA, "kind": "image_producer_preview",
                                                "owner_scope": SCRATCH, "image_producer_job_id": job_id,
                                                "prompt_id": prompt_id})
        self.assertEqual(response.status_code, 422)

    def test_no_preview_and_terminal_states_are_honest(self) -> None:
        job_id, prompt_id = self.submit()
        self.hub.handle(progress(prompt_id, 3, 8))
        self.assertEqual(self.preview(job_id).json()["state"], "no_preview")
        handoff = self.api._image_operations_handoff(self.root, SCRATCH)
        handoff.producer_jobs().transition(job_id, "running")
        handoff.producer_jobs().transition(job_id, "failed", reason="execution_failed")
        body = self.preview(job_id).json()
        self.assertEqual((body["state"], body["data_url"]), ("error", None))


if __name__ == "__main__":
    unittest.main()
