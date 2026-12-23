"""R2 part B: live step preview like KJNodes' Model Preview Override.

- workflow: ModelPreviewOverrideKJ is inserted between the model chain and
  the sampler only when ComfyUI registers it; the rest of the submitted graph
  is byte-identical to the graph without it (Turbo, Raw, LoRAs, v2 files).
- relay: a fake websocket server feeds recorded 'kj_preview_override' and
  'progress' frames; the hub keeps the last picture + small arrays, bounded,
  reconnects, and reports ComfyUI down honestly.
- route: GET /image/preview/live contract (fields, rev/ETag, 404/422).
"""
from __future__ import annotations

import asyncio
import base64
import copy
import importlib
import io
import json
import secrets
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI
from PIL import Image
from websockets.asyncio.server import serve

from tests.backend import test_comfyui_preview as base
from tests.backend import test_krea2_create_adapter as adapter_tests
from tests.backend.helpers import load_repository_plugin_api

SCHEMA = "studio.image-producer-operation/1"
SCRATCH = "film_owner:scratch"


def _jpeg_b64(width: int = 48, height: int = 32, colour=(30, 140, 220)) -> str:
    out = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(out, format="JPEG", quality=80)
    return base64.b64encode(out.getvalue()).decode("ascii")


def kj_init(total: int = 4, node: str = "500") -> str:
    sigmas = [round(1.0 - i / total, 4) for i in range(total + 1)]
    return json.dumps({"type": "kj_preview_override", "data": {"node_id": node, "step": 0, "total": total,
                                                              "sigma": sigmas[0], "sigmas": sigmas, "image": _jpeg_b64(), "w": 48, "h": 32}})


def kj_step(step: int, total: int = 4, node: str = "500", step_ms: float = 3170.0) -> str:
    return json.dumps({"type": "kj_preview_override", "data": {
        "node_id": node, "image": _jpeg_b64(colour=(step * 40 % 255, 90, 60)), "mime": "image/jpeg", "w": 768, "h": 512,
        "step": step, "total": total, "sigma": round(1.0 - (step - 1) / total, 4), "sigmas": None,
        "delta": round(0.5 / step, 4), "step_ms": step_ms if step > 1 else None, "avg_step_ms": step_ms if step > 1 else None,
        "fps": None, "audio": False, "audio_spec": None}})


def _event(kind, prompt, **data):
    return json.dumps({"type": kind, "data": {"prompt_id": prompt, **data}})


class _ScriptSocket:
    def __init__(self, messages):
        self.messages = messages
        self.delivered = threading.Event()
        self.close = threading.Event()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def send(self, message):
        pass

    async def __aiter__(self):
        for message in self.messages:
            yield message
        self.delivered.set()
        while not self.close.is_set():
            await asyncio.sleep(.005)


class EarlyPreviewTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, messages, *, own=True, clock=None, **limits):
        mod = base._module()
        for key, value in limits.items():
            setattr(mod, key, value)
        socket = _ScriptSocket(messages)
        client = mod.PREVIEW_CLIENT_ID if own else "another-client"
        hub = mod.PreviewHub(f"ws://unused/ws?clientId={client}", connect=lambda _: socket,
                             **({"clock": clock} if clock else {}))
        self.addAsyncCleanup(hub.stop)
        hub.ensure_started()
        self.assertTrue(await asyncio.to_thread(socket.delivered.wait, 2))
        return hub, socket

    async def test_cached_render_replays_measured_frames_in_order_for_exact_prompt(self):
        hub, _ = await self.start([
            kj_init(1),  # no prompt context yet
            _event("execution_start", "own"), kj_init(2), kj_step(1, 2),
            _event("execution_start", "unwatched"), kj_init(7),
            _event("executing", "own", node="38"), kj_step(2, 2),
            _event("execution_success", "own"), kj_init(9),
        ])
        self.assertIsNone(hub.history("own"))
        self.assertIsNone(hub.history("unwatched"))
        hub.watch("different")
        self.assertIsNone(hub.history("different"))
        hub.watch("own")
        history = hub.history("own")
        self.assertIsNotNone(history)
        self.assertEqual(history["sigmas"], [1, .5, 0])
        self.assertEqual([frame["step"] for frame in history["frames"]], [0, 1, 2])
        self.assertTrue(history["done"])
        self.assertIsNone(hub.live("own")["image_b64"])
        hub.watch("own")
        self.assertEqual(hub.history("own"), history)

    async def test_other_client_cannot_buffer_even_with_the_same_prompt_id(self):
        hub, _ = await self.start([_event("execution_start", "own"), kj_init(2)], own=False)
        hub.watch("own")
        self.assertIsNone(hub.history("own"))

    async def test_explicit_foreign_client_cannot_supply_a_prompt_context_or_frame(self):
        frame = json.loads(kj_init(2))
        frame["data"]["client_id"] = "foreign"
        hub, _ = await self.start([
            _event("execution_start", "own", client_id="foreign"), kj_init(2),
            _event("execution_start", "own"), json.dumps(frame),
        ])
        hub.watch("own")
        self.assertIsNone(hub.history("own"))

    async def test_early_buffer_evicts_by_count_and_bytes(self):
        frame = kj_init(2)
        for limits in ({"EARLY_MAX_EVENTS": 2}, {"EARLY_MAX_BYTES": 2 * len(frame.encode())}):
            with self.subTest(limits=limits):
                hub, _ = await self.start([m for pid in ("a", "b", "c")
                                           for m in (_event("execution_start", pid), frame)], **limits)
                hub.watch("a")
                hub.watch("b")
                hub.watch("c")
                self.assertIsNone(hub.history("a"))
                self.assertIsNotNone(hub.history("b"))
                self.assertIsNotNone(hub.history("c"))

    async def test_replacing_the_socket_cannot_replay_its_predecessors_buffer(self):
        mod = base._module()
        closing, closed = threading.Event(), threading.Event()

        class SlowClose(_ScriptSocket):
            async def __aexit__(self, *exc):
                closing.set()
                while not closed.is_set():
                    await asyncio.sleep(.005)

        old = SlowClose([_event("execution_start", "old-prompt"), kj_init(1)])
        new = _ScriptSocket([_event("execution_start", "new-prompt"), kj_init(2)])
        query = f"/ws?clientId={mod.PREVIEW_CLIENT_ID}"
        hub = mod.PreviewHub("ws://first" + query, connect=lambda url: old if "first" in url else new)
        self.addAsyncCleanup(hub.stop)
        hub.ensure_started()
        try:
            self.assertTrue(await asyncio.to_thread(old.delivered.wait, 2))
            hub._url = "ws://second" + query
            hub.ensure_started()
            self.assertTrue(await asyncio.to_thread(closing.wait, 2))
            self.assertFalse(new.delivered.is_set())  # no second reader while the old socket closes
            hub.watch("old-prompt")
            self.assertIsNone(hub.history("old-prompt"))
        finally:
            closed.set()
        self.assertTrue(await asyncio.to_thread(new.delivered.wait, 2))
        hub.watch("new-prompt")
        self.assertEqual(hub.history("new-prompt")["sigmas"], [1, .5, 0])

    async def test_idle_early_buffer_expires_and_disconnected_buffer_is_discarded(self):
        for disconnect in (False, True):
            with self.subTest(disconnect=disconnect):
                now = [0.0]
                hub, socket = await self.start([_event("execution_start", "own"), kj_init(2)], clock=lambda: now[0])
                if disconnect:
                    socket.close.set()
                    for _ in range(100):
                        if not hub.connected:
                            break
                        await asyncio.sleep(.01)
                    self.assertFalse(hub.connected)
                else:
                    now[0] += 60
                hub.watch("own")
                self.assertIsNone(hub.history("own"))


class InsertionTests(unittest.IsolatedAsyncioTestCase):
    """The node goes in only when present; nothing else in the graph moves."""

    @classmethod
    def setUpClass(cls) -> None:
        adapter_tests._load_package()
        cls.contract = importlib.import_module(f"{adapter_tests._PACKAGE_NAME}.image_contract")
        cls.mod = importlib.import_module(f"{adapter_tests._PACKAGE_NAME}.krea2_create_adapter")
        cls.spec_mod = importlib.import_module(f"{adapter_tests._PACKAGE_NAME}.krea2_render_spec")

    def setUp(self) -> None:
        self.mod._preview_probe.update({"until": 0.0, "present": None})
        self.mod._PREVIEW_NODES.clear()
        self.client = adapter_tests.FakeKreaClient()
        self.object_info_calls: list[str] = []
        self.present = True

        async def object_info(class_type):
            self.object_info_calls.append(class_type)
            if self.present is None:
                raise OSError("ComfyUI is off")
            return {class_type: {"input": {}}} if self.present else {}
        self.client.object_info = object_info

    def snapshot(self, render_spec=None) -> dict:
        basis = adapter_tests.Krea2CreateAdapterTests.basis(None)
        return self.contract.build_snapshot("artist prompt", 7, 1024, 1024, basis,
                                            {"mode": "current", "owner_token": "owner-token", "expected_revision": 0},
                                            **({"render_spec": render_spec} if render_spec is not None else {}))

    async def submit(self, adapter, snapshot, n=1):
        return await adapter.submit(image_producer_job_id="imgjob_" + f"{n:032x}", request_snapshot=snapshot, client_request_id=f"attempt-{n}")

    def specs(self):
        v1 = {"schema": "studio.krea2-render-spec/1", "profile": "turbo", "steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple",
              "negative": "", "seed": 7, "width": 1024, "height": 1024, "batch_size": 1, "loras": []}
        raw = {**v1, "profile": "raw", "steps": 40, "cfg": 3.5, "negative": "blurry"}
        return {"legacy": None, "turbo-v1": v1, "raw-v1": raw}

    async def test_present_inserts_one_node_and_the_rest_is_byte_identical(self) -> None:
        for name, spec in self.specs().items():
            with self.subTest(spec=name):
                try:
                    snap = self.snapshot(spec)
                except Exception as exc:  # a spec this checkout's validator cannot take (file missing on disk)
                    self.skipTest(f"{name}: {exc}")
                plain = self.mod.Krea2CreateAdapter(adapter_tests.FakeKreaClient())
                await self.submit(plain, snap, 1)
                baseline = plain.client.submit_calls[-1]["graph"]
                adapter = self.mod.Krea2CreateAdapter(self.client, kj_preview=True)
                outcome = await self.submit(adapter, snap, 2)
                self.assertEqual(outcome.kind, "accepted")
                sent = copy.deepcopy(self.client.submit_calls[-1]["graph"])
                node = sent.pop("500")
                self.assertEqual(node, {"class_type": "ModelPreviewOverrideKJ", "inputs": {
                    "model": baseline["38"]["inputs"]["model"], "max_resolution": 768, "jpeg_quality": 80,
                    "suppress_default_preview": True, "preview_frames": 1, "preview_fps": 12}})
                self.assertEqual(sent["38"]["inputs"]["model"], ["500", 0])
                sent["38"]["inputs"]["model"] = baseline["38"]["inputs"]["model"]
                self.assertEqual(json.dumps(sent, sort_keys=True).encode(), json.dumps(baseline, sort_keys=True).encode())
                self.assertEqual(self.mod.live_preview_node(outcome.provider_prompt_id), "500")
                # Submission metadata and client id are unchanged by the node.
                self.assertEqual(self.client.submit_calls[-1]["extra_data"]["studio"]["api_graph_sha256"], plain.client.submit_calls[-1]["extra_data"]["studio"]["api_graph_sha256"])

    async def test_lora_chain_feeds_the_preview_node(self) -> None:
        graph = {"38": {"class_type": "KSampler", "inputs": {"model": ["403", 0], "seed": 1}}, "403": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["289", 0]}}}
        out = self.mod.insert_live_preview(graph)
        self.assertEqual(out["500"]["inputs"]["model"], ["403", 0])
        self.assertEqual(out["38"]["inputs"]["model"], ["500", 0])
        self.assertEqual(graph["38"]["inputs"]["model"], ["403", 0])  # input not mutated
        with self.assertRaises(self.mod.Krea2AdapterError):
            self.mod.insert_live_preview({**graph, "500": {}})

    async def test_absent_or_unreachable_node_leaves_the_graph_exactly_as_before(self) -> None:
        for present in (False, None):
            with self.subTest(present=present):
                self.mod._preview_probe.update({"until": 0.0, "present": None})
                self.present = present
                plain = self.mod.Krea2CreateAdapter(adapter_tests.FakeKreaClient())
                await self.submit(plain, self.snapshot(), 3)
                adapter = self.mod.Krea2CreateAdapter(self.client, kj_preview=True)
                outcome = await self.submit(adapter, self.snapshot(), 4)
                self.assertEqual(outcome.kind, "accepted")
                self.assertEqual(json.dumps(self.client.submit_calls[-1]["graph"]).encode(), json.dumps(plain.client.submit_calls[-1]["graph"]).encode())
                self.assertIsNone(self.mod.live_preview_node(outcome.provider_prompt_id))
                self.assertTrue(self.mod.live_preview_known(outcome.provider_prompt_id))
                self.assertIs(self.mod.live_preview_probe_state(), False)

    async def test_probe_is_get_only_and_cached(self) -> None:
        adapter = self.mod.Krea2CreateAdapter(self.client, kj_preview=True)
        for n in range(3):
            await self.submit(adapter, self.snapshot(), 10 + n)
        self.assertEqual(self.object_info_calls, ["ModelPreviewOverrideKJ"])
        self.assertEqual(len(self.client.submit_calls), 3)

    async def test_default_adapter_never_probes(self) -> None:
        adapter = self.mod.Krea2CreateAdapter(self.client)
        await self.submit(adapter, self.snapshot(), 20)
        self.assertEqual(self.object_info_calls, [])
        self.assertNotIn("500", self.client.submit_calls[-1]["graph"])

    def test_node_id_matches_the_relay(self) -> None:
        self.assertEqual(self.mod.LIVE_PREVIEW_NODE_ID, base._module().KJ_NODE_ID)

    def test_remembered_prompts_are_bounded(self) -> None:
        for i in range(self.mod._PREVIEW_NODES_MAX + 20):
            self.mod._remember_preview_node(f"p{i}", "500")
        self.assertEqual(len(self.mod._PREVIEW_NODES), self.mod._PREVIEW_NODES_MAX)
        self.assertIsNone(self.mod.live_preview_node("p0"))


class RelayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.m = base._module()

    async def test_kj_frames_and_progress_from_a_fake_server(self) -> None:
        own, foreign = "own-" + secrets.token_hex(4), "artist-" + secrets.token_hex(4)
        async with base.FakeComfy() as server:
            server.script = [
                json.dumps({"type": "execution_start", "data": {"prompt_id": foreign}}), kj_step(1, node="17"),  # artist's own run
                json.dumps({"type": "execution_start", "data": {"prompt_id": own}}),
                kj_init(4), base.progress(own, 1, 4), kj_step(1), base.progress(own, 2, 4), kj_step(2),
                base.progress(own, 3, 4), kj_step(3),
                kj_step(3, node="999"),  # a node we did not insert: ignored
            ]
            hub = self.m.PreviewHub(f"ws://127.0.0.1:{server.port}/ws?clientId={self.m.PREVIEW_CLIENT_ID}")
            hub.watch(own)
            hub.ensure_started()
            await asyncio.wait_for(server.sent.wait(), 5)
            for _ in range(100):
                if hub.live(own)["step"] == 3:
                    break
                await asyncio.sleep(0.02)
            live = hub.live(own)
            self.assertEqual((live["source"], live["step"], live["total"], live["w"], live["h"]), ("kj", 3, 4, 768, 512))
            self.assertEqual(live["sigmas"], [1.0, 0.75, 0.5, 0.25, 0.0])
            self.assertEqual(live["deltas"], [0.5, 0.25, 0.1667])
            self.assertEqual(live["step_times"], [None, 3170.0, 3170.0])
            self.assertEqual((live["avg_step_ms"], live["eta_ms"]), (3170.0, 3170.0))
            self.assertTrue(base64.b64decode(live["image_b64"]).startswith(b"\xff\xd8"))
            self.assertIsNone(hub._entries.get(foreign))
            rev = live["rev"]
            hub.handle(json.dumps({"type": "execution_success", "data": {"prompt_id": own}}))
            done = hub.live(own)
            self.assertEqual(done["state"], "done")
            self.assertIsNone(done["image_b64"])  # final picture replaces the preview
            self.assertGreater(done["rev"], rev)
            await hub.stop()

    async def test_progress_only_without_the_node(self) -> None:
        clock = [100.0]
        hub = self.m.PreviewHub("ws://unused", clock=lambda: clock[0])
        own = "own-" + secrets.token_hex(4)
        hub.watch(own)
        for step in range(1, 5):
            hub.handle(base.progress(own, step, 8))
            clock[0] += 2.5
        live = hub.live(own)
        self.assertEqual((live["source"], live["step"], live["total"], live["image_b64"]), ("progress", 4, 8, None))
        self.assertEqual(live["step_times"], [None, 2500.0, 2500.0, 2500.0])  # the first step had no observed start
        self.assertEqual(live["eta_ms"], 10000.0)
        self.assertEqual(live["state"], "no_preview")

    async def test_memory_stays_bounded(self) -> None:
        hub = self.m.PreviewHub("ws://unused")
        own = "own-" + secrets.token_hex(4)
        hub.watch(own)
        hub._current = own
        total = self.m.KJ_MAX_STEPS
        hub.handle(json.dumps({"type": "kj_preview_override", "data": {"node_id": "500", "step": 0, "total": total, "sigmas": list(range(5000))}}))
        for step in range(1, total + 1):
            hub._handle_kj(hub._entries[own], {"node_id": "500", "step": step, "total": total, "delta": 0.1, "step_ms": 5.0, "image": "QUJD"})
        hub._handle_kj(hub._entries[own], {"node_id": "500", "step": total + 1, "total": total + 1})  # out of bounds: ignored
        entry = hub._entries[own]
        self.assertLessEqual(len(entry.sigmas), total + 1)
        self.assertEqual(len(entry.deltas), total)
        self.assertEqual(entry.kj_image, "QUJD")  # last picture only
        hub._handle_kj(entry, {"node_id": "500", "step": 5, "total": 9, "image": "x" * (self.m.KJ_MAX_IMAGE_CHARS + 1)})
        self.assertEqual(entry.kj_image, "QUJD")  # oversized picture dropped
        for i in range(self.m.MAX_WATCHED + 10):
            hub.watch(f"p{i}")
        self.assertEqual(hub.size(), self.m.MAX_WATCHED)

    async def test_reconnects_after_a_drop_and_keeps_relaying(self) -> None:
        own = "own-" + secrets.token_hex(4)
        async with base.FakeComfy() as server:
            server.close_after_script = True
            server.script = [json.dumps({"type": "execution_start", "data": {"prompt_id": own}}), kj_init(2)]
            hub = self.m.PreviewHub(f"ws://127.0.0.1:{server.port}/ws?clientId=x", backoff=(0.05,))
            hub.watch(own)
            hub.ensure_started()
            for _ in range(200):
                if hub.connects >= 2:
                    break
                await asyncio.sleep(0.02)
            self.assertGreaterEqual(hub.connects, 2)
            self.assertEqual(hub.live(own)["total"], 2)
            await hub.stop()

    async def test_comfyui_down_is_connecting_and_never_raises(self) -> None:
        hub = self.m.PreviewHub("ws://127.0.0.1:9/ws?clientId=x", backoff=(0.05,))
        own = "own-" + secrets.token_hex(4)
        hub.watch(own)
        hub.ensure_started()
        await asyncio.sleep(0.2)
        live = hub.live(own)
        self.assertEqual(live["state"], "connecting")
        self.assertEqual((live["step"], live["image_b64"], live["deltas"]), (None, None, []))
        self.assertIsNone(hub.live("never-watched")["step"])
        await hub.stop()


class LiveRouteTests(base.PreviewRouteTests):
    """GET /image/preview/live on the real route with a fed hub."""

    def get(self, params: dict, headers: dict | None = None):
        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=30) as c:
                return await c.get("/image/preview/live", params=params, headers=headers or {})
        return asyncio.run(call())

    def test_contract_rev_and_etag(self) -> None:
        job_id, prompt_id = self.submit()
        self.hub.connected = True
        first = self.get({"job": job_id, "scope": SCRATCH})
        self.assertEqual(first.status_code, 200)
        body = first.json()
        self.assertEqual(set(body), {"schema", "image_producer_job_id", "owner_scope", "state", "preview", "rev", "unchanged", "step", "total", "w", "h",
                                     "sigma", "delta", "step_ms", "avg_step_ms", "eta_ms", "source", "sigmas", "deltas", "step_times", "image_b64", "mime"})
        self.assertEqual((body["schema"], body["state"], body["unchanged"]), ("studio.image-preview-live/1", "queued", False))
        self.hub._current = prompt_id
        self.hub.handle(kj_init(4))
        self.hub.handle(kj_step(1))
        self.hub.handle(kj_step(2))
        live = self.get({"job": job_id, "scope": SCRATCH}).json()
        self.assertEqual((live["state"], live["step"], live["total"], live["w"], live["h"]), ("running", 2, 4, 768, 512))
        self.assertEqual(len(live["sigmas"]), 5)
        self.assertEqual(len(live["deltas"]), 2)
        self.assertTrue(live["image_b64"])
        same = self.get({"job": job_id, "scope": SCRATCH, "since": str(live["rev"])})
        self.assertEqual(same.json(), {"schema": "studio.image-preview-live/1", "image_producer_job_id": job_id, "owner_scope": SCRATCH,
                                       "state": "running", "preview": live["preview"], "rev": live["rev"], "unchanged": True})
        etag = same.headers["etag"]
        self.assertTrue(self.get({"job": job_id, "scope": SCRATCH}, {"If-None-Match": etag}).json()["unchanged"])
        self.hub.handle(kj_step(3))
        self.assertGreater(self.get({"job": job_id, "scope": SCRATCH, "since": str(live["rev"])}).json()["rev"], live["rev"])

    def test_unknown_foreign_and_invalid(self) -> None:
        job_id, _ = self.submit()
        # Hermes Desktop appends ?profile=<name> to plugin API calls; it must not turn a valid poll into 422.
        self.assertEqual(self.get({"job": job_id, "scope": SCRATCH, "profile": "default"}).status_code, 200)
        self.assertEqual(self.get({"job": "imgjob_" + "0" * 32, "scope": SCRATCH}).status_code, 404)
        self.assertEqual(self.get({"job": job_id, "scope": self.project_scope}).status_code, 404)
        for bad in ({"job": "nope"}, {"job": job_id, "scope": "film_owner:other"}, {"job": job_id, "since": "-1"}):
            self.assertEqual(self.get(bad).status_code, 422, bad)

    def test_done_drops_the_picture(self) -> None:
        job_id, prompt_id = self.submit()
        self.hub._current = prompt_id
        self.hub.handle(kj_step(1))
        self.poll_kind = "running"
        self.hub.handle(json.dumps({"type": "execution_success", "data": {"prompt_id": prompt_id}}))
        body = self.get({"job": job_id, "scope": SCRATCH}).json()
        self.assertEqual(body["image_b64"], None)


for _name in [n for n in dir(base.PreviewRouteTests) if n.startswith("test_")]:
    setattr(LiveRouteTests, _name, None)  # the inherited contract tests run in their own module

if __name__ == "__main__":
    unittest.main()
