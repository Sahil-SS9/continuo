"""R2d: a take's diffusion step history is kept and persisted.

- hub: every step frame of a watched prompt is kept (bounded: <= 64 frames
  evenly spaced with first/last, <= 12 MB per take) and survives completion
  until it is persisted; expiry and the watch cap never drop a pending one.
- store: one folder per take in plugin-data, atomic write-once, bounded with
  LRU eviction, path-safe.
- route: GET /image/steps (stats + frame list, step=N bytes), ownership 404,
  host query keys ignored, 422 for bad own keys; published takes persist.
"""
from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
import secrets
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests.backend import test_comfyui_preview as base
from tests.backend.test_kj_live_preview import kj_init, kj_step, _jpeg_b64

SCRATCH = "film_owner:scratch"


def _job_id() -> str:
    return "imgjob_" + secrets.token_hex(16)


def _feed(hub, prompt_id: str, total: int, *, size=(48, 32)) -> None:
    hub._current = prompt_id
    hub.handle(kj_init(total))
    for step in range(1, total + 1):
        hub.handle(kj_step(step, total))


def _pass(hub, sigmas, *, through=None, delta=0.25, image="YQ==", prompt_id="p"):
    total = len(sigmas) - 1
    counts = []
    for step in range((total if through is None else through) + 1):
        hub.handle(json.dumps({"type": "kj_preview_override", "data": {
            "node_id": "500", "step": step, "total": total, "image": image,
            "sigmas": sigmas if step == 0 else None, "sigma": sigmas[max(0, step - 1)],
            "delta": delta if step else None, "step_ms": 20 * step if step else None}}))
        live = hub.live(prompt_id)
        counts.append((live["step"], live["total"]))
    return counts


class HubHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = base._module()
        self.now = [0.0]
        self.hub = self.mod.PreviewHub("ws://unused", clock=lambda: self.now[0])

    def test_kj_takes_over_times_when_the_boundary_was_missed(self) -> None:
        hub = self.hub
        hub.watch("p")
        hub.handle(json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "38"}}))
        self.now[0] += .5
        hub.handle(base.progress("p", 1, 2))
        hub.handle(kj_step(1, 2))
        hub.handle(base.progress("p", 2, 2))
        hub.handle(kj_step(2, 2))
        result = hub.history("p")
        self.assertEqual(result["sigmas"], [])
        self.assertEqual(result["step_times"], [None, 3170.0])

    def test_every_step_is_kept_and_survives_completion(self) -> None:
        self.hub.watch("p1")
        _feed(self.hub, "p1", 8)
        self.hub.handle(json.dumps({"type": "execution_success", "data": {"prompt_id": "p1"}}))
        live = self.hub.live("p1")
        self.assertIsNone(live["image_b64"])  # the live picture goes ...
        history = self.hub.history("p1")  # ... the step history stays
        self.assertEqual([f["step"] for f in history["frames"]], list(range(9)))
        self.assertEqual((history["total"], len(history["sigmas"]), len(history["deltas"]), history["done"]), (8, 9, 8, True))
        self.assertEqual(history["frames"][3]["sigma"], 1.0 - 2 / 8)

    def test_long_takes_keep_64_evenly_spaced_with_first_and_last(self) -> None:
        keep = self.mod.history_keep_steps(200)
        self.assertEqual(len(keep), 64)
        self.assertIn(0, keep); self.assertIn(200, keep)
        self.hub.watch("p2")
        self.hub._current = "p2"
        self.hub.handle(kj_init(200))
        for step in range(1, 201):
            self.hub.handle(kj_step(step, 200))
        steps = [f["step"] for f in self.hub.history("p2")["frames"]]
        self.assertEqual(len(steps), 64)
        self.assertEqual((steps[0], steps[-1]), (0, 200))
        gaps = {b - a for a, b in zip(steps, steps[1:])}
        self.assertLessEqual(max(gaps) - min(gaps), 1)

    def test_take_bytes_are_bounded(self) -> None:
        big = base64.b64encode(os.urandom(400_000)).decode("ascii")
        self.hub.watch("p3")
        self.hub._current = "p3"
        for step in range(0, 41):
            self.hub.handle(json.dumps({"type": "kj_preview_override", "data": {"node_id": "500", "step": step, "total": 40, "image": big, "w": 8, "h": 8}}))
        entry = self.hub._entries["p3"]
        self.assertLessEqual(entry.history_bytes, self.mod.HISTORY_MAX_BYTES)
        steps = sorted(entry.history)
        self.assertEqual((steps[0], steps[-1]), (0, 40))

    def test_explicit_image_passes_join_the_whole_measured_curve_and_live_counts(self) -> None:
        self.hub.watch("p", pass_steps=6)
        self.hub.handle(base.progress("p", 0, 3))
        first = _pass(self.hub, [1, .9, .8, .7])
        second = _pass(self.hub, [.7, .5, .2, 0], delta=.5, image="Yg==")
        self.assertEqual(first + second, [(0, 6), (1, 6), (2, 6), (3, 6), (3, 6), (4, 6), (5, 6), (6, 6)])
        history = self.hub.history("p")
        self.assertEqual(history["total"], 6)
        self.assertEqual(history["sigmas"], [1, .9, .8, .7, .5, .2, 0])
        self.assertEqual(history["deltas"], [.25, .25, .25, .5, .5, .5])
        self.assertEqual(history["step_times"], [20, 40, 60, 20, 40, 60])
        self.assertEqual([frame["step"] for frame in history["frames"]], list(range(7)))
        self.assertEqual(history["frames"][3]["image_b64"], "YQ==")

    def test_three_passes_join_even_if_a_boundary_image_shows_new_noise(self) -> None:
        self.hub.watch("p", pass_steps=6)
        self.hub.handle(base.progress("p", 0, 2))
        _pass(self.hub, [1, .8, .6])
        # A pass with fresh noise still uses the next slice of the measured schedule.
        _pass(self.hub, [.6, .4, .2], image="bm9pc2U=")
        self.hub.watch("p")
        _pass(self.hub, [.2, .1, 0])
        history = self.hub.history("p")
        self.assertEqual(history["sigmas"], [1, .8, .6, .4, .2, .1, 0])
        self.assertEqual([frame["step"] for frame in history["frames"]], list(range(7)))

    def test_refinement_interrupted_and_non_image_schedules_do_not_join(self) -> None:
        for flag, first, through, second in (
            (True, [1, .9, .5], None, [.8, .4, 0]),  # refinement starts at its own sigma
            (True, [1, .9, .5], 1, [.5, .4, 0]),  # prior schedule never finished
            (True, [1, .9, 0], None, [0, .4, 0]),  # zero is never a continuation boundary
            (False, [1, .9, .5], None, [.5, .4, 0]),  # another hub consumer retains the old path
        ):
            with self.subTest(flag=flag, first=first, through=through, second=second):
                hub = self.mod.PreviewHub("ws://unused")
                hub.watch("p", pass_steps=4 if flag else None)
                hub.handle(base.progress("p", 0, 2))
                _pass(hub, first, through=through)
                self.assertEqual(_pass(hub, second, delta=.5), [(0, 2), (1, 2), (2, 2)])
                history = hub.history("p")
                self.assertEqual(history["sigmas"], second)
                self.assertEqual(history["deltas"], [.5, .5])
                self.assertEqual([frame["step"] for frame in history["frames"]], [0, 1, 2])

    def test_joined_history_remains_bounded_in_frames_and_bytes(self) -> None:
        for byte_limit in (self.mod.HISTORY_MAX_BYTES, 45):
            with self.subTest(byte_limit=byte_limit):
                self.mod.HISTORY_MAX_BYTES = byte_limit
                hub = self.mod.PreviewHub("ws://unused")
                hub.watch("p", pass_steps=120)
                hub.handle(base.progress("p", 0, 60))
                _pass(hub, [v / 120 for v in range(120, 59, -1)])
                _pass(hub, [v / 120 for v in range(60, -1, -1)])
                history = hub.history("p")
                frames = history["frames"]
                self.assertEqual(history["total"], 120)
                self.assertEqual((frames[0]["step"], frames[-1]["step"]), (0, 120))
                self.assertLessEqual(len(frames), self.mod.HISTORY_MAX_FRAMES)
                self.assertLessEqual(sum(frame["bytes"] for frame in frames), byte_limit)

    def test_native_passes_use_global_numbers_and_ignore_unrelated_events(self) -> None:
        hub = self.hub
        hub.watch("p", pass_steps=4, pass_nodes={"1503": (0, 2), "1506": (2, 2)})

        def start(node):
            hub.handle(json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": node}}))

        def step(node, value, expected, elapsed=None, *, metadata=False):
            frame_seq = hub.snapshot("p")["frame_seq"]
            self.now[0] += .125
            hub.handle(base.progress("p", value, 2, node))
            hub.handle(base.preview_frame_with_metadata(bytes([value]), "p", node) if metadata
                       else base.preview_frame(bytes([value])))
            state = hub.live("p")
            self.assertEqual((state["step"], state["total"]), (expected, 4))
            self.assertEqual(state["frame_seq"], frame_seq + int(elapsed is not None))
            self.assertEqual(hub.history("p")["frames"][-1]["step"], expected)
            if elapsed is not None:
                self.assertEqual(hub.history("p")["frames"][-1]["step_ms"], elapsed)

        start("1503")
        step("1503", 1, 1, 125)
        step("1506", 1, 1)  # first pass has not completed
        step("1503", 2, 2, 250)
        step("1503", 1, 2)  # a restart of the same node is not a new pass
        step("enhancer", 1, 2)  # even the right length does not make this a sampler
        start("1506")
        step("1506", 1, 3, 375, metadata=True)
        frame_seq = hub.snapshot("p")["frame_seq"]
        hub.handle(base.preview_frame_with_metadata(b"old", "p", "1503"))
        self.assertEqual(hub.snapshot("p")["frame_seq"], frame_seq)
        step("1503", 2, 3)  # late progress and its following frame do not overwrite step 3
        step("1506", 2, 4, 250, metadata=True)
        start("decoder")
        step("decoder", 2, 4, metadata=True)
        history = hub.history("p")
        self.assertEqual(history["step_times"], [125, 250, 375, 250])
        self.assertEqual([f["step"] for f in history["frames"]], [1, 2, 3, 4])
        self.assertEqual((history["sigmas"], history["deltas"]), ([], []))

    def test_native_frames_pair_with_progress_in_both_wire_orders(self) -> None:
        for metadata in (True, False):
            with self.subTest(metadata=metadata):
                hub = self.mod.PreviewHub("ws://unused", clock=lambda: self.now[0])
                hub.watch("p", pass_steps=4, pass_nodes={"1503": (0, 2), "1506": (2, 2)})
                states = {}
                for node in ("1503", "1506"):
                    hub.handle(json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": node}}))
                    for step in (1, 2):
                        self.now[0] += .125
                        states[node] = {"state": "running", "value": step, "max": 2}
                        hub.handle(json.dumps({"type": "progress_state", "data": {"prompt_id": "p", "nodes": states}}))
                        frame = f"{node}/{step}".encode()
                        if metadata:
                            hub.handle(base.preview_frame_with_metadata(frame, "p", node))
                        hub.handle(base.progress("p", step, 2, node))
                        if not metadata:
                            hub.handle(base.preview_frame(frame))
                    states[node]["state"] = "finished"
                history = hub.history("p")
                self.assertIsNotNone(history)
                self.assertEqual([(f["step"], base64.b64decode(f["image_b64"])) for f in history["frames"]],
                                 [(1, b"1503/1"), (2, b"1503/2"), (3, b"1506/1"), (4, b"1506/2")])
                self.assertEqual(history["step_times"], [125] * 4)

    def test_native_passes_do_not_fill_missing_steps_or_time(self) -> None:
        self.hub.watch("p", pass_steps=5, pass_nodes={"a": (0, 2), "b": (2, 2), "c": (4, 2)})
        for node in ("a", "b", "c"):
            self.hub.handle(base.progress("p", 2, 2, node))
            self.hub.handle(base.preview_frame(b"image"))
        history = self.hub.history("p")
        self.assertEqual([f["step"] for f in history["frames"]], [2, 4])
        self.assertEqual(history["step_times"], [None] * 4)
        self.assertEqual(self.hub.live("p")["step"], 4)

    def test_ordinary_native_frames_and_times_follow_the_step_on_both_protocols(self) -> None:
        for metadata, total, start_observed in ((True, 4, True), (False, 10, False)):
            with self.subTest(metadata=metadata):
                hub = self.mod.PreviewHub("ws://unused", clock=lambda: self.now[0])
                hub.watch("p")
                if start_observed:
                    hub.handle(json.dumps({"type": "executing", "data": {"prompt_id": "p", "node": "38"}}))
                for step in range(1, total + 1):
                    self.now[0] += .125
                    if metadata:
                        hub.handle(json.dumps({"type": "progress_state", "data": {"prompt_id": "p", "nodes": {
                            "38": {"state": "running", "value": step, "max": total}}}}))
                        hub.handle(base.preview_frame_with_metadata(bytes([step]), "p", "38"))
                    else:
                        hub.handle(base.progress("p", step, total))
                        hub.handle(base.preview_frame(bytes([step])))
                    live = hub.live("p")
                    self.assertEqual((live["step"], live["total"]), (step, total))
                    if metadata:
                        hub.handle(base.progress("p", step, total))  # arrives after the frame
                    if step == 2:
                        hub.handle(base.progress("p", 1, total))  # late, same sampler
                        if not metadata:
                            hub.handle(base.preview_frame(b"late step one"))
                        self.assertEqual(hub.live("p")["step"], 2)
                hub.handle(json.dumps({"type": "execution_success", "data": {"prompt_id": "p"}}))
                history = hub.history("p")
                expected = [125.0 if start_observed else None] + [125.0] * (total - 1)
                self.assertEqual(history["step_times"], expected)
                self.assertEqual([f["step_ms"] for f in history["frames"]], expected)
                self.assertEqual([(f["step"], base64.b64decode(f["image_b64"])) for f in history["frames"]],
                                 [(step, bytes([step])) for step in range(1, total + 1)])
                self.assertEqual((history["sigmas"], history["deltas"]), ([], []))

    def test_a_node_that_counts_again_after_its_last_step_shows_every_round(self) -> None:
        """A node may run its progress once per tile or chunk; only a step inside a round never goes back."""
        self.hub.watch("p")
        counts = []
        for _ in range(3):
            for step in (1, 2, 3):
                self.hub.handle(json.dumps({"type": "progress_state", "data": {"prompt_id": "p", "nodes": {
                    "38": {"state": "running", "value": step, "max": 3}}}}))
                self.hub.handle(base.progress("p", step, 3))
                live = self.hub.live("p")
                counts.append((live["step"], live["total"]))
        self.assertEqual(counts, [(1, 3), (2, 3), (3, 3)] * 3)

    def test_ordinary_metadata_pairs_only_with_the_matching_prompt_and_node(self) -> None:
        hub = self.hub
        for pid in ("ours", "other"):
            hub.watch(pid)
        hub.handle(base.progress("ours", 1, 4))
        hub.handle(base.preview_frame(b"step one"))
        for prompt_id, frame_node in (("other", "38"), ("ours", "decoder")):
            hub.handle(json.dumps({"type": "progress_state", "data": {"prompt_id": prompt_id, "nodes": {
                "38": {"state": "running", "value": 4, "max": 4}}}}))
            hub.handle(base.preview_frame_with_metadata(b"unpaired thumbnail", "ours", frame_node))
        self.assertEqual(hub.live("ours")["step"], 1)
        self.assertEqual(base64.b64decode(hub.history("ours")["frames"][0]["image_b64"]), b"step one")
        self.assertIsNone(hub.live("other")["step"])

    def test_native_run_without_passes_keeps_legacy_numbering(self) -> None:
        for metadata in (True, False):
            with self.subTest(metadata=metadata):
                hub = self.mod.PreviewHub("ws://unused")
                hub.watch("p")
                counts = []
                for node in ("a", "b"):
                    for step in (1, 2):
                        if metadata:
                            hub.handle(json.dumps({"type": "progress_state", "data": {"prompt_id": "p", "nodes": {
                                node: {"state": "running", "value": step, "max": 2}}}}))
                            hub.handle(base.preview_frame_with_metadata(bytes([step]), "p", node))
                        hub.handle(base.progress("p", step, 2, node))
                        if not metadata:
                            hub.handle(base.preview_frame(bytes([step])))
                        live = hub.live("p")
                        counts.append((live["step"], live["total"]))
                self.assertEqual(counts, [(1, 2), (2, 2)] * 2)
                self.assertEqual([f["step"] for f in hub.history("p")["frames"]], [1, 2])

    def test_pending_history_outlives_expiry_and_watch_cap_until_persisted(self) -> None:
        self.hub.watch("keep")
        _feed(self.hub, "keep", 4)
        self.hub.handle(json.dumps({"type": "execution_success", "data": {"prompt_id": "keep"}}))
        self.now[0] += self.mod.EXPIRE_SECONDS + 5
        for i in range(self.mod.MAX_WATCHED + 3):
            self.hub.watch(f"other-{i}")
        self.assertIsNotNone(self.hub.history("keep"), "pending history must not be dropped before it is persisted")
        self.hub.mark_persisted("keep")
        self.assertIsNone(self.hub.history("keep"))
        self.hub.handle(kj_step(1, 4))  # nothing is recorded after persistence
        self.assertEqual(self.hub._entries["keep"].history_bytes, 0)
        self.now[0] += self.mod.EXPIRE_SECONDS + 5
        self.hub.watch("late")
        self.assertNotIn("keep", self.hub._entries)


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = base._module()
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "image-step-history"

    def history(self, steps=8, size=(48, 32)):
        hub = self.mod.PreviewHub("ws://unused")
        hub.watch("p")
        _feed(hub, "p", steps)
        return hub.history("p")

    def test_save_is_atomic_write_once_and_readable(self) -> None:
        store = self.mod.StepHistoryStore(self.root)
        job = _job_id()
        self.assertTrue(store.save(job, self.history()))
        self.assertFalse(store.save(job, self.history()))  # write-once
        names = sorted(p.name for p in (self.root / job).iterdir())
        self.assertEqual(names, [f"s{i:04d}.jpg" for i in range(9)] + ["steps.json"])
        self.assertEqual([p.name for p in self.root.iterdir() if p.name.startswith(".tmp-")], [])
        meta = store.read(job)
        self.assertEqual((meta["schema"], meta["total"], len(meta["frames"])), ("studio.image-step-history/1", 8, 9))
        data, mime = store.frame(job, 5)
        self.assertEqual((data[:2], mime), (b"\xff\xd8", "image/jpeg"))
        self.assertIsNone(store.frame(job, 99))

    def test_a_failed_write_leaves_no_take(self) -> None:
        store = self.mod.StepHistoryStore(self.root)
        job = _job_id()
        original = self.mod.json.dump
        self.mod.json.dump = lambda *a, **k: (_ for _ in ()).throw(OSError("disk full"))
        try:
            with self.assertRaises(OSError):
                store.save(job, self.history())
        finally:
            self.mod.json.dump = original
        self.assertFalse((self.root / job).exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_store_is_bounded_with_lru_eviction(self) -> None:
        one = self.history()
        store = self.mod.StepHistoryStore(self.root)
        a, b, c, d = (_job_id() for _ in range(4))
        store.save(a, one)
        size = sum(p.stat().st_size for p in (self.root / a).iterdir())  # frames + steps.json on disk
        store.max_bytes = int(size * 3.5)
        for job in (b, c):
            store.save(job, one)
            time.sleep(0.02)
        past = time.time() - 100
        for i, job in enumerate((a, b, c)):
            os.utime(self.root / job / "steps.json", (past + i, past + i))
        store.read(a)  # a is used again: b is now the least recently used
        store.save(d, one)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), sorted([a, c, d]))

    def test_invalid_ids_never_touch_the_disk(self) -> None:
        store = self.mod.StepHistoryStore(self.root)
        for bad in ("../x", "imgjob_" + "g" * 32, "C:/x"):
            with self.assertRaises(ValueError):
                store.save(bad, self.history())
            self.assertIsNone(store.read(bad))
        self.assertFalse(self.root.exists())


class StepsRouteTests(base.PreviewRouteTests):
    """GET /image/steps on the real route."""

    def get(self, params: dict):
        import httpx

        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=30) as c:
                return await c.get("/image/steps", params=params)
        return asyncio.run(call())

    def _chat_reader(self, continuous):
        import httpx
        from websockets.sync.server import serve

        ready, send, sent, received, closed = (threading.Event() for _ in range(5))
        paths = []
        prompt = []

        def engine(socket):
            paths.append(socket.request.path)
            self.assertEqual(json.loads(socket.recv(timeout=3))["type"], "feature_flags")
            ready.set()
            if send.wait(5):
                socket.send(json.dumps({"type": "execution_start", "data": {"prompt_id": prompt[0]}}))
                for message in (kj_init(2), kj_step(1, 2), kj_step(2, 2)):
                    socket.send(message)
                socket.send(json.dumps({"type": "execution_success", "data": {"prompt_id": prompt[0]}}))
                sent.set()
            try:
                for _ in socket:
                    pass
            finally:
                closed.set()

        def changed(pid, rev, state):
            if state == "done" and pid == prompt[0]:
                received.set()

        async def submit():
            response = await request("POST", "/projects/image-producer/submit", json={
                "schema": base.SCHEMA, "kind": "image_producer_submit", "owner_scope": SCRATCH,
                "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a grid",
                "seed": 1, "width": 1024, "height": 1024})
            job = response["image_producer_job_id"]
            store = self.api._image_operations_handoff(self.root, SCRATCH).producer_jobs()
            prompt.append(store.get_job(job)["provider"]["prompt_id"])
            return job

        async def request(method, path, **kwargs):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t") as c:
                response = await c.request(method, path, **kwargs)
                self.assertEqual(response.status_code, 200, response.text)
                return response.json()

        async def poll(job):
            polled = await request("POST", "/projects/image-producer/status", json={
                "schema": base.SCHEMA, "kind": "image_producer_status", "owner_scope": SCRATCH,
                "image_producer_job_id": job})
            self.assertEqual(polled["image_producer_job_id"], job)

        async def steps(job):
            return await request("GET", "/image/steps", params={"job": job, "scope": SCRATCH})

        def engine_run():
            ready.wait(2)
            send.set()
            received.wait(1)

        async def desktop():
            job = await submit()
            await asyncio.to_thread(engine_run)
            await poll(job)
            return await steps(job)

        def chat(worker):
            with asyncio.Runner() as tool_loop:
                job = tool_loop.run(submit())
                engine_run()  # No caller loop runs while the websocket receives the entire take.
            worker.submit(lambda: asyncio.run(poll(job))).result(timeout=5)
            return worker.submit(lambda: asyncio.run(steps(job))).result(timeout=5)

        with serve(engine, "127.0.0.1", 0) as server, ThreadPoolExecutor(max_workers=1) as worker:
            port = server.socket.getsockname()[1]
            self.assertNotIn(port, (8188, 8000))
            self.hub._url = f"ws://127.0.0.1:{port}/ws?clientId={self.api._comfyui_preview_module.PREVIEW_CLIENT_ID}"
            del self.hub.ensure_started  # exercise the real startup path for this route test
            self.hub.on_change = changed
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            try:
                result = asyncio.run(desktop()) if continuous else chat(worker)
                self.assertEqual(result["source"], "memory", result)
                self.assertEqual(result["sigmas"], [1, .5, 0])
                self.assertEqual([frame["step"] for frame in result["frames"]], [0, 1, 2])
                self.assertTrue(sent.is_set())
                self.assertEqual(len(paths), 1)
            finally:
                asyncio.run(self.hub.stop())
                server.shutdown()
                server_thread.join(3)
            self.assertTrue(closed.wait(2))

    def test_chat_reader_between_tool_loops(self) -> None:
        self._chat_reader(continuous=False)

    def test_chat_reader_with_continuously_running_loop(self) -> None:
        self._chat_reader(continuous=True)

    def test_memory_then_persisted_on_publish_with_frames_and_ownership(self) -> None:
        job_id, prompt_id = self.submit()
        self.hub.watch(prompt_id)
        none = self.get({"job": job_id, "scope": SCRATCH, "profile": "default"})
        self.assertEqual(none.status_code, 200)
        self.assertEqual((none.json()["source"], none.json()["frames"]), ("none", []))
        _feed(self.hub, prompt_id, 8)
        mem = self.get({"job": job_id, "scope": SCRATCH, "profile": "default", "extra": "1"}).json()
        self.assertEqual((mem["source"], len(mem["frames"]), mem["total"]), ("memory", 9, 8))
        self.assertNotIn("image_b64", mem["frames"][0])
        one = self.get({"job": job_id, "scope": SCRATCH, "step": "3"}).json()
        self.assertEqual((one["frame"]["step"], one["frame"]["mime"]), (3, "image/jpeg"))
        # The ledger publishes the take: the next read persists it and frees the hub.
        jobs = self.api._image_operations_handoff(self.root, SCRATCH).producer_jobs()
        job = jobs.get_job(job_id)
        published = {**job, "state": "published"}
        self.assertTrue(asyncio.run(self.api._image_steps_persist(published)))
        self.assertIsNone(self.hub.history(prompt_id))
        store = self.api._image_step_store()
        self.assertTrue(store.has(job_id))
        self.assertTrue(str(store.root).replace("\\", "/").endswith("plugin-data/film-suite/image-step-history"))
        stored = self.get({"job": job_id, "scope": SCRATCH, "profile": "default"}).json()
        self.assertEqual((stored["source"], len(stored["frames"]), len(stored["sigmas"]), len(stored["deltas"]), len(stored["step_times"])), ("stored", 9, 9, 8, 8))
        frame = self.get({"job": job_id, "scope": SCRATCH, "step": "8"}).json()["frame"]
        self.assertEqual(base64.b64decode(frame["image_b64"])[:2], b"\xff\xd8")
        self.assertEqual(self.get({"job": job_id, "scope": SCRATCH, "step": "42"}).status_code, 404)
        # foreign scope and unknown job answer the same 404; bad own keys are 422
        self.assertEqual(self.get({"job": job_id, "scope": self.project_scope}).status_code, 404)
        self.assertEqual(self.get({"job": "imgjob_" + "0" * 32, "scope": SCRATCH}).status_code, 404)
        for bad in ({"job": "nope"}, {"job": job_id, "scope": "film_owner:other"}, {"job": job_id, "step": "-1"}, {"job": job_id, "step": "12345"}):
            self.assertEqual(self.get(bad).status_code, 422, bad)

    def test_unpublished_jobs_are_not_persisted(self) -> None:
        job_id, prompt_id = self.submit()
        self.hub.watch(prompt_id)
        _feed(self.hub, prompt_id, 4)
        job = self.api._image_operations_handoff(self.root, SCRATCH).producer_jobs().get_job(job_id)
        self.assertFalse(asyncio.run(self.api._image_steps_persist(job)))
        self.assertIsNotNone(self.hub.history(prompt_id))


for _name in [n for n in dir(base.PreviewRouteTests) if n.startswith("test_")]:
    setattr(StepsRouteTests, _name, None)

if __name__ == "__main__":
    unittest.main()
