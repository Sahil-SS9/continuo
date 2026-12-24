"""A finished run is brought home even when no Image pane is watching it.

Before this, only ``POST /projects/image-producer/status`` - polled by an open
Image pane - turned a ``ready`` job (ComfyUI finished, picture still in its
temp output) into ``published``.  A pane closed at the wrong moment left the
job ``ready`` forever, and ComfyUI later cleared the picture.

Now the Jobs list, which the Film Suite page polls, also tries to collect the
scope's OWN ``ready`` jobs: bounded per call, throttled per job, idempotent,
never a re-submit, never a job of another scope.  When ComfyUI no longer has
the output the job ends quarantined with an honest reason instead of staying
``ready``.  Real root, real ledger, real ingestor; only the provider is faked.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import os
import secrets
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_image_picture_route import _png

SCHEMA = "studio.image-producer-operation/1"
SCRATCH = "film_owner:scratch"


class ReadyCollectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.png = _png(1024, 1024)

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        home = base / "hermes-home"
        composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        self.adapter_module = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        self.client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        for target, name in ((self.api, "_active_hermes_home"), (composition, "_active_hermes_home")):
            patch = mock.patch.object(target, name, return_value=home)
            patch.start(); self.addCleanup(patch.stop)

        patch = mock.patch.object(self.api._IMAGE_PREVIEW_HUB, "ensure_started", return_value=None)
        patch.start(); self.addCleanup(patch.stop)
        self.views: list[dict] = []
        self.submits = 0
        self.poll_kind = "ready"
        self.view_error: Exception | None = None
        test = self

        async def fake_submit(adapter_self, **kwargs):
            test.submits += 1
            return test.adapter_module.SubmitOutcome("accepted", provider_prompt_id="prompt-" + secrets.token_hex(6))

        async def fake_poll(adapter_self, provider_prompt_id, **kwargs):
            if test.poll_kind == "missing":
                return test.adapter_module.PollOutcome("missing", "missing", reason="job_lost")
            if test.poll_kind == "running":
                return test.adapter_module.PollOutcome("running", "running")
            return test.adapter_module.PollOutcome("ready", "ready", output_identity={
                "filename": "ComfyUI_temp_" + provider_prompt_id[-6:] + "_.png", "subfolder": "", "type": "temp",
                "mime_type": "image/png", "extension": ".png"})

        async def fake_view(client_self, output_ref):
            test.views.append(dict(output_ref))
            if test.view_error is not None:
                raise test.view_error
            return type(test).png

        for target, name, value in (
            (self.adapter_module.Krea2CreateAdapter, "submit", fake_submit),
            (self.adapter_module.Krea2CreateAdapter, "poll", fake_poll),
            (self.client_module.ComfyUIClient, "view", fake_view),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)

        self.root = composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        patch.start(); self.addCleanup(patch.stop)
        project_dir = base / "project"; project_dir.mkdir()
        created = self.root._project_store.create_project(project_dir, "Owner")
        self.project_id = created["project"]["project_id"]
        self.project_scope = "film_owner:" + self.project_id
        self.root.open_project(project_dir, expected_project_id=self.project_id)
        # The Shoot ledger is not under test here.
        patch = mock.patch.object(self.api, "_video_jobs_for_scope", return_value=[])
        patch.start(); self.addCleanup(patch.stop)
        # Fresh throttle state and a controllable clock for every test.
        self.now = [1_000.0]
        for name, value in (("_RECONCILE_LAST_TRY", {}), ("_RECONCILE_SWEPT_SCOPES", set())):
            patch = mock.patch.object(self.api, name, value)
            patch.start(); self.addCleanup(patch.stop)
        patch = mock.patch.object(self.api, "_READY_COLLECT_LAST_TRY", {})
        patch.start(); self.addCleanup(patch.stop)
        patch = mock.patch.object(self.api, "_ready_collect_clock", lambda: self.now[0])
        patch.start(); self.addCleanup(patch.stop)

        app = FastAPI(); app.include_router(self.api.router)
        self.app = app

    # ------------------------------------------------------------------ helpers
    def post(self, path: str, body: dict):
        async def call():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as client:
                return await client.post(path, json=body)
        return asyncio.run(call())

    def handoff(self, scope: str):
        return self.api._image_operations_handoff(self.root, scope)

    def rendered_not_collected(self, scope: str, prompt: str = "a red apple") -> str:
        """Submit, then let ComfyUI finish WITHOUT any pane polling status."""
        body = self.post("/projects/image-producer/submit", {
            "schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": scope,
            "operation_id": "imgop_" + secrets.token_hex(16), "prompt": prompt,
            "seed": 42, "width": 1024, "height": 1024}).json()
        self.assertNotIn("error", body, body)
        job_id = body["image_producer_job_id"]
        coordinator = self.handoff(scope).producer_coordinator()
        job = asyncio.run(coordinator.status(job_id))
        self.assertEqual(job["state"], "ready")
        return job_id

    def forget_descriptors(self, scope: str) -> None:
        """What a gateway restart does: the in-memory descriptor cache is gone."""
        self.handoff(scope).producer_coordinator()._descriptors.clear()

    def ledger_state(self, scope: str, job_id: str) -> dict:
        return self.handoff(scope).producer_jobs().get_job(job_id)

    def listed(self, scope: str) -> dict:
        payload = self.post("/jobs/list", {"schema": "studio.jobs-list/1", "owner_scope": scope}).json()
        self.assertEqual(payload["sources"]["image"], "ok", payload)
        return {row["job_id"]: row for row in payload["jobs"] if row["module"] == "image"}

    def _warm_prompt(self, websocket_delay):
        from aiohttp import web
        from tests.backend.test_kj_live_preview import kj_init, kj_step

        ready, registered, rendered, relayed = (threading.Event() for _ in range(4))
        shared, sockets = {}, {}
        prompt_id = "warm-prompt"

        def event(kind):
            return json.dumps({"type": kind, "data": {"prompt_id": prompt_id}})

        async def engine():
            loop = asyncio.get_running_loop()
            stop, emit_steps, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()
            shared.update(loop=loop, stop=stop, emit_steps=emit_steps)

            async def websocket(request):
                shared["ws_attempt"] = time.monotonic()
                if websocket_delay is None:
                    await stop.wait()
                    return web.Response(status=503)
                await asyncio.sleep(websocket_delay)
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                sid = request.query["clientId"]
                sockets[sid] = ws
                registered.set()
                await ws.send_json({"type": "status", "data": {"sid": sid, "status": {}}})
                try:
                    async for _ in ws:
                        pass
                finally:
                    sockets.pop(sid, None)
                return ws

            async def finish(client_id):
                await emit_steps.wait()
                if (ws := sockets.get(client_id)) is not None:
                    from tests.backend.test_comfyui_preview import progress
                    await ws.send_str(event("execution_start"))
                    for step in (1, 2):
                        await ws.send_str(progress(prompt_id, step, 2))
                        await ws.send_str(kj_step(step, 2))
                    await ws.send_str(event("execution_success"))
                rendered.set()
                completed.set()

            async def prompt(request):
                body = await request.json()
                client_id = body["client_id"]
                self.assertEqual(client_id, self.api._comfyui_preview_module.PREVIEW_CLIENT_ID)
                shared["posted"] = time.monotonic()
                ws = sockets.get(client_id)
                shared["boundary_sent"] = ws is not None
                if ws is not None:
                    await ws.send_str(event("execution_start"))
                    await ws.send_str(kj_init(2))  # cached engine: no socket at POST means this frame is lost
                shared["finish"] = asyncio.create_task(finish(client_id))
                return web.json_response({"prompt_id": prompt_id})

            app = web.Application()
            app.router.add_get("/ws", websocket)
            app.router.add_post("/prompt", prompt)
            runner = web.AppRunner(app, shutdown_timeout=2)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            shared["port"] = runner.addresses[0][1]
            ready.set()
            try:
                await stop.wait()
                for ws in list(sockets.values()):
                    await ws.close()
            finally:
                if (finish_task := shared.get("finish")) and not completed.is_set():
                    finish_task.cancel()
                    await asyncio.gather(finish_task, return_exceptions=True)
                await runner.cleanup()

        worker = threading.Thread(target=lambda: asyncio.run(engine()), daemon=True)
        worker.start()
        self.assertTrue(ready.wait(3))
        port = shared["port"]
        self.assertNotIn(port, (8188, 8000))
        mod = self.api._comfyui_preview_module
        hub = mod.PreviewHub(f"ws://127.0.0.1:{port}/ws?clientId={mod.PREVIEW_CLIENT_ID}")

        def notice(_pid, _rev, state):
            if state == "done":
                relayed.set()

        hub.on_change = notice
        if (wait_ready := getattr(hub, "wait_ready", None)) is not None:
            async def measure_wait():
                shared["gate_start"] = time.monotonic()
                await wait_ready()
                shared["gate_end"] = time.monotonic()
            hub.wait_ready = measure_wait

        async def submit(_adapter, **_kwargs):
            client = self.client_module.ComfyUIClient(f"http://127.0.0.1:{port}")
            receipt = await client.submit({}, client_id=mod.PREVIEW_CLIENT_ID)
            return self.adapter_module.SubmitOutcome("accepted", provider_prompt_id=receipt["prompt_id"])

        try:
            with mock.patch.object(self.api, "_IMAGE_PREVIEW_HUB", hub), \
                    mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": f"http://127.0.0.1:{port}"}), \
                    mock.patch.object(self.adapter_module.Krea2CreateAdapter, "submit", submit):
                answer = self.post("/projects/image-producer/submit", {
                    "schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": SCRATCH,
                    "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a grid",
                    "seed": 1, "width": 1024, "height": 1024}).json()
                self.assertIn("image_producer_job_id", answer, answer)
                job = answer["image_producer_job_id"]
                self.assertIn("boundary_sent", shared, answer)
                if websocket_delay is not None:
                    self.assertTrue(registered.wait(2))  # the old path connects after POST, so it only gets later steps
                shared["loop"].call_soon_threadsafe(shared["emit_steps"].set)
                self.assertTrue(rendered.wait(3))
                if websocket_delay is not None:
                    self.assertTrue(relayed.wait(2))
                status = self.post("/projects/image-producer/status", {
                    "schema": SCHEMA, "kind": "image_producer_status", "owner_scope": SCRATCH,
                    "image_producer_job_id": job}).json()
                self.assertEqual(status["state"], "published", status)

                async def steps():
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t") as client:
                        return (await client.get("/image/steps", params={"job": job, "scope": SCRATCH})).json()

                history = asyncio.run(steps())
                if websocket_delay is None:
                    self.assertEqual(history["source"], "none")
                    # Model checks also run after the socket starts. Measure only the added gate,
                    # not those independent checks or the HTTP transport after the gate returns.
                    self.assertIn("gate_end", shared)
                    self.assertLessEqual(shared["gate_end"], shared["posted"])
                    waited = shared["gate_end"] - shared["gate_start"]
                    self.assertGreaterEqual(waited, .9)
                    self.assertLess(waited, 1.3)
                else:
                    self.assertEqual(history["sigmas"], [1, .5, 0], history)
                    self.assertTrue(shared["boundary_sent"])
                    self.assertEqual((history["source"], [f["step"] for f in history["frames"]]), ("stored", [0, 1, 2]))
                    self.assertEqual(history["step_times"], [None, 3170.0])
        finally:
            shared["loop"].call_soon_threadsafe(shared["stop"].set)
            hub.close()
            worker.join(4)
        self.assertFalse(worker.is_alive())

    def test_preview_admission_is_a_noop_without_websockets(self):
        with mock.patch.object(self.api.importlib.util, "find_spec", return_value=None), \
                mock.patch.object(self.api, "_image_preview_hub") as hub:
            asyncio.run(self.api._image_preview_prepare()())
        hub.assert_not_called()

    def test_warm_prompt_has_a_reader_before_post(self):
        self._warm_prompt(0)

    def test_warm_prompt_waits_for_a_slow_websocket(self):
        self._warm_prompt(.3)

    def test_warm_prompt_publishes_when_websocket_never_answers(self):
        self._warm_prompt(None)

    # ------------------------------------------------------------------ the path
    def test_listing_brings_a_rendered_picture_home_without_a_pane(self) -> None:
        job_id = self.rendered_not_collected(self.project_scope)
        rows = self.listed(self.project_scope)
        self.assertEqual(rows[job_id]["raw_state"], "published", rows[job_id])
        self.assertEqual(self.ledger_state(self.project_scope, job_id)["state"], "published")
        self.assertEqual(len(self.views), 1)
        picture = self.post("/projects/image-producer/picture", {
            "schema": SCHEMA, "kind": "image_producer_picture", "owner_scope": self.project_scope,
            "image_producer_job_id": job_id}).json()
        self.assertNotIn("error", picture, picture)

    def test_collection_after_a_restart_recovers_the_descriptor_once(self) -> None:
        job_id = self.rendered_not_collected(self.project_scope)
        self.forget_descriptors(self.project_scope)
        rows = self.listed(self.project_scope)
        self.assertEqual(rows[job_id]["raw_state"], "published")

    def test_collection_is_idempotent_and_never_resubmits(self) -> None:
        job_id = self.rendered_not_collected(self.project_scope)
        for step in range(3):
            self.now[0] += 120
            self.listed(self.project_scope)
        self.assertEqual(len(self.views), 1, "a published job is never fetched again")
        self.assertEqual(self.submits, 1, "collecting must never submit")
        self.assertEqual(self.ledger_state(self.project_scope, job_id)["state"], "published")

    # ------------------------------------------------------------------ honest ends
    def test_output_cleared_by_comfyui_ends_quarantined_not_ready(self) -> None:
        job_id = self.rendered_not_collected(self.project_scope)
        self.view_error = self.client_module.ComfyClientError("ComfyUI HTTP 404", reason_code="unreachable", http_status=404)
        rows = self.listed(self.project_scope)
        job = self.ledger_state(self.project_scope, job_id)
        self.assertEqual(job["state"], "quarantined")
        self.assertEqual(job["quarantine_reason"], "output_missing")
        self.assertEqual(rows[job_id]["state"], "failed")
        self.assertEqual(rows[job_id]["raw_state"], "quarantined")

    def test_prompt_forgotten_by_comfyui_after_restart_ends_quarantined(self) -> None:
        job_id = self.rendered_not_collected(self.project_scope)
        self.forget_descriptors(self.project_scope)
        self.poll_kind = "missing"
        rows = self.listed(self.project_scope)
        job = self.ledger_state(self.project_scope, job_id)
        self.assertEqual((job["state"], job["quarantine_reason"]), ("quarantined", "job_lost"))
        self.assertEqual(rows[job_id]["state"], "failed")
        self.assertEqual(self.views, [], "nothing to fetch when ComfyUI forgot the prompt")

    def test_comfyui_unreachable_leaves_ready_and_retries_later_not_every_poll(self) -> None:
        job_id = self.rendered_not_collected(self.project_scope)
        self.view_error = self.client_module.ComfyClientError("ComfyUI output is unreachable", reason_code="unreachable")
        rows = self.listed(self.project_scope)
        self.assertEqual(rows[job_id]["raw_state"], "ready", "a transport failure is not proof the output is gone")
        self.assertEqual(len(self.views), 1)
        self.listed(self.project_scope)  # immediately again: throttled
        self.assertEqual(len(self.views), 1, "one job is not retried on every list poll")
        self.now[0] += self.api._READY_COLLECT_RETRY_SECONDS + 1
        self.view_error = None
        rows = self.listed(self.project_scope)
        self.assertEqual(rows[job_id]["raw_state"], "published")
        self.assertEqual(len(self.views), 2)

    # ------------------------------------------------------------------ the fence
    def test_listing_never_collects_another_scopes_job(self) -> None:
        foreign = self.rendered_not_collected(SCRATCH, "scratch apple")
        rows = self.listed(self.project_scope)
        self.assertNotIn(foreign, rows)
        self.assertEqual(self.views, [])
        self.assertEqual(self.ledger_state(SCRATCH, foreign)["state"], "ready")

    def test_unfinished_jobs_are_not_polled_by_the_list(self) -> None:
        body = self.post("/projects/image-producer/submit", {
            "schema": SCHEMA, "kind": "image_producer_submit", "owner_scope": self.project_scope,
            "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "still queued",
            "seed": 1, "width": 1024, "height": 1024}).json()
        polls = []
        original = self.adapter_module.Krea2CreateAdapter.poll

        async def counting_poll(adapter_self, provider_prompt_id, **kwargs):
            polls.append(provider_prompt_id)
            return await original(adapter_self, provider_prompt_id, **kwargs)

        with mock.patch.object(self.adapter_module.Krea2CreateAdapter, "poll", counting_poll):
            rows = self.listed(self.project_scope)
        # WP1: the list now reconciles unfinished owned rows (ghost jobs), once per window, never a submit.
        self.assertEqual(len(polls), 1, "the list reconciles an unfinished owned run exactly once per call")
        self.assertEqual(self.submits, 1, "reconciling must never submit")
        self.assertIn(rows[body["image_producer_job_id"]]["state"], {"queued", "running", "done"})

    def test_collection_per_list_call_is_bounded(self) -> None:
        ids = [self.rendered_not_collected(self.project_scope, f"apple {n}") for n in range(5)]
        self.listed(self.project_scope)
        published = [job_id for job_id in ids if self.ledger_state(self.project_scope, job_id)["state"] == "published"]
        self.assertEqual(len(published), self.api._READY_COLLECT_PER_CALL)
        for _ in range(3):
            self.listed(self.project_scope)
        self.assertTrue(all(self.ledger_state(self.project_scope, job_id)["state"] == "published" for job_id in ids))


if __name__ == "__main__":
    unittest.main()
