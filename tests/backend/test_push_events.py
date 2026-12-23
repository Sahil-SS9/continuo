"""Weg A1 push events (the push-event design 3b) and bridge store hygiene.

Events are hints. These tests pin the contract the renderer lane builds on:
names, payload keys, when each event fires, and that an event can never
change a route's answer or fail it.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

import tests.backend.test_image_job_truth as job_truth
from tests.backend.helpers import load_repository_plugin_api, repository_root
from tests.backend.test_image_bridge import ack as image_ack
from tests.backend.test_image_bridge import snapshot as image_snapshot
from tests.backend.test_music_agent_bridge import snapshot as music_snapshot

DASHBOARD = repository_root() / "backend" / "film-suite" / "dashboard"
CONTRACT_EVENTS = ["hello", "jobs.changed", "media.changed", "bridge.action", "preview.frame", "timeline.changed", "script.changed", "shoot.changed",
                   "project.changed",  # lane p6-name: project rename (display name), the page or Hermes
                   "subtitles.changed"]  # Changed by w23-subs: the cut's subtitle track (page or Hermes), appended
PAYLOAD_KEYS = {
    "hello": {"v", "at", "events"},
    "jobs.changed": {"v", "at", "job_ids", "reason"},
    "media.changed": {"v", "at"},
    "bridge.action": {"v", "at", "surface", "window_id", "action_id"},
    "preview.frame": {"v", "at", "prompt_id", "rev", "state"},
    # Timeline write/apply (fs-int wiring; tests/backend/test_timeline_wiring.py).
    "timeline.changed": {"v", "at", "project_id", "revision", "by"},
    # Script write routes (lane w2-script; tests/backend/test_script_pdf.py).
    "script.changed": {"v", "at", "project_id", "revision", "by", "scenes"},
    # Shoot state writes (lane w5-backend item 2): PUT /projects/state, the page or Hermes.
    "shoot.changed": {"v", "at", "project_id", "by"},
    # Project rename (lane p6-name): POST /projects/rename, the page or Hermes.
    "project.changed": {"v", "at", "project_id", "name", "by"},
    # Lane w23-subs: /projects/subtitles/apply and a finished transcription, the page or Hermes.
    "subtitles.changed": {"v", "at", "project_id", "revision", "by"},
}
OPTIONAL_KEYS = {"jobs.changed": {"owner_scope", "by"},  # Changed by w31-fix4 item 0 (IMG-217): a submit names its sender
                 "media.changed": {"owner_scope"},
                 "preview.frame": {"image_producer_job_id"}}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Recorder:
    """Stands in for the host broadcast: records (event, payload)."""

    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def __call__(self, event: str, payload: dict) -> bool:
        self.events.append((event, payload))
        return True

    def named(self, event: str) -> list[dict]:
        return [payload for name, payload in self.events if name == event]

    def check_contract(self, case: unittest.TestCase) -> None:
        for event, payload in self.events:
            case.assertIn(event, CONTRACT_EVENTS)
            keys = set(payload)
            case.assertTrue(PAYLOAD_KEYS[event] <= keys <= PAYLOAD_KEYS[event] | OPTIONAL_KEYS.get(event, set()), (event, payload))
            case.assertEqual(payload["v"], 1)
            case.assertIsInstance(payload["at"], int)
            text = json.dumps(payload)
            case.assertNotIn("\\\\", text)
            case.assertNotIn("/", text)


def _record(case: unittest.TestCase, module) -> Recorder:
    recorder = Recorder()
    patch = mock.patch.object(module, "_send", recorder)
    patch.start()
    case.addCleanup(patch.stop)
    return recorder


# --------------------------------------------------------------------- helper
class EventHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.events = _load("film_suite_events_test", DASHBOARD / "film_events.py")

    def test_payloads_carry_version_and_epoch_ms(self) -> None:
        recorder = _record(self, self.events)
        before = int(time.time() * 1000)
        self.assertTrue(self.events.hello())
        self.assertTrue(self.events.media_changed("film_owner:scratch"))
        self.assertTrue(self.events.bridge_action("image", "win_" + "1" * 32, "act_" + "2" * 32))
        self.assertFalse(self.events.emit("jobs.renamed", {}), "only contract events are sent")
        self.assertFalse(self.events.bridge_action("video", "win_" + "1" * 32, "act_" + "2" * 32))
        recorder.check_contract(self)
        self.assertEqual(recorder.named("hello")[0]["events"], CONTRACT_EVENTS)
        self.assertGreaterEqual(recorder.events[0][1]["at"], before)

    def test_job_ids_are_capped_at_50_and_never_paths(self) -> None:
        recorder = _record(self, self.events)
        ids = [f"imgjob_{n:032x}" for n in range(60)]
        self.assertTrue(self.events.jobs_changed(ids + ["C:\\Users\\artist.png", "/home/artist", "a b"], "state", "film_owner:scratch"))
        payload = recorder.named("jobs.changed")[0]
        self.assertEqual(payload["job_ids"], ids[:50])
        self.assertEqual(payload["owner_scope"], "film_owner:scratch")
        self.assertFalse(self.events.jobs_changed(["C:\\x"], "state"), "nothing left to announce")
        self.assertFalse(self.events.jobs_changed(ids, "exploded"), "unknown reasons are refused")
        self.assertTrue(self.events.jobs_changed(ids[:1], "kept", "C:/x"))
        self.assertNotIn("owner_scope", recorder.named("jobs.changed")[-1], "a path-like scope is dropped")
        recorder.check_contract(self)

    def test_preview_frames_are_throttled_per_job_but_state_changes_pass(self) -> None:
        recorder = _record(self, self.events)
        now = [100.0]
        patch = mock.patch.object(self.events, "_clock", lambda: now[0])
        patch.start(); self.addCleanup(patch.stop)
        for rev in range(1, 41):  # 40 frames within one second
            self.events.preview_frame("prompt-a", rev, "running", "imgjob_" + "a" * 32)
            now[0] += 0.025
        sent = recorder.named("preview.frame")
        self.assertLessEqual(len(sent), 8)
        self.assertGreaterEqual(len(sent), 7)
        self.events.preview_frame("prompt-b", 1, "running")  # another job is not throttled by the first
        self.events.preview_frame("prompt-a", 41, "done", "imgjob_" + "a" * 32)  # state change passes
        sent = recorder.named("preview.frame")
        self.assertEqual(sent[-2]["prompt_id"], "prompt-b")
        self.assertNotIn("image_producer_job_id", sent[-2])
        self.assertEqual((sent[-1]["state"], sent[-1]["rev"]), ("done", 41))
        recorder.check_contract(self)

    def test_no_gateway_in_process_is_a_silent_no_op(self) -> None:
        with mock.patch.dict(sys.modules):
            for name in [n for n in sys.modules if n == "tui_gateway" or n.startswith("tui_gateway.")]:
                del sys.modules[name]
            self.assertFalse(self.events.hello())
            self.assertFalse(any(n.startswith("tui_gateway") for n in sys.modules), "never imports the gateway")

    def test_missing_or_failing_host_never_raises(self) -> None:
        gateway = types.ModuleType("tui_gateway.server")
        broken = types.ModuleType("hermes_cli.plugin_events")  # no broadcast_plugin_event: ImportError
        with mock.patch.dict(sys.modules, {"tui_gateway.server": gateway, "hermes_cli.plugin_events": broken}):
            self.assertFalse(self.events.hello())
        calls = []

        def broadcast(plugin_id, event, payload):
            calls.append((plugin_id, event, payload))
            if event == "media.changed":
                raise ValueError("bad name")

        host = types.ModuleType("hermes_cli.plugin_events")
        host.broadcast_plugin_event = broadcast
        with mock.patch.dict(sys.modules, {"tui_gateway.server": gateway, "hermes_cli.plugin_events": host}):
            self.assertTrue(self.events.hello())
            self.assertFalse(self.events.media_changed())
            self.assertFalse(self.events.preview_frame("p", "not-an-int", "running"))
        self.assertEqual(calls[0][:2], ("film-suite", "hello"))
        self.assertEqual(len(calls), 2)


# ---------------------------------------------------------------------- route
class EventsPingRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def test_ping_broadcasts_hello_and_ignores_body_and_query_keys(self) -> None:
        recorder = _record(self, self.api.film_events)
        app = FastAPI(); app.include_router(self.api.router)

        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
                return [await client.post("/events/ping?profile=default&x=1", json=body) for body in ({}, {"extra": 1})]

        for response in asyncio.run(call()):
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"ok": True, "v": 1, "events": CONTRACT_EVENTS})
        self.assertEqual(len(recorder.named("hello")), 2)
        recorder.check_contract(self)


# ------------------------------------------------------------- shoot.changed
class ShootChangedTests(unittest.TestCase):
    """lane w5-backend item 2: a Shoot state write announces shoot.changed {project_id, by}."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def test_state_write_announces_the_author(self) -> None:
        recorder = _record(self, self.api.film_events)
        project = "prj_" + "4" * 32
        written = {"schema": "studio.shoot-state/1", "revision": 2, "state": {}}

        class _Store:
            def write_shoot_state(self, directory, **kwargs):
                return written

        body = {"project_ref": {"project_id": project}, "expected_revision": 1, "state": {}}
        tools = _load("w5_agent_tools_events", repository_root() / "backend" / "film-suite" / "agent_tools.py")
        with mock.patch.object(self.api, "_project_reference_directory", return_value="x"), \
                mock.patch.object(self.api, "_project_store_factory", return_value=_Store()):
            app = FastAPI(); app.include_router(self.api.router)

            async def call():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
                    return await client.put("/projects/state", json=body)

            response = asyncio.run(call())
            agent = json.loads(asyncio.run(tools.handlers_for(self.api)["continuo_project_state_write"](body)))
        self.assertEqual(response.json(), written)
        self.assertEqual(agent["data"], written)
        self.assertEqual([(p["project_id"], p["by"]) for p in recorder.named("shoot.changed")], [(project, "artist"), (project, "hermes")])
        recorder.check_contract(self)

    def test_a_refused_write_announces_nothing(self) -> None:
        recorder = _record(self, self.api.film_events)

        class _Store:
            def write_shoot_state(self, directory, **kwargs):
                raise self_api.studio_core.ProjectError("project_revision_conflict", "conflict")

        self_api = self.api
        with mock.patch.object(self.api, "_project_reference_directory", return_value="x"), \
                mock.patch.object(self.api, "_project_store_factory", return_value=_Store()):
            try:
                asyncio.run(self.api.projects_state_write(self.api.ProjectStateWriteRequest(project_ref={"project_id": "prj_" + "4" * 32}, expected_revision=1, state={})))
            except Exception:  # noqa: BLE001 - the error envelope is not this test's subject
                pass
        self.assertEqual(recorder.named("shoot.changed"), [])

# ----------------------------------------------------------- image job events
class ImageJobEventTests(job_truth.JobTruthTests):
    """Real ledger and routes (the job-truth fixture); the broadcast is recorded."""

    def setUp(self) -> None:
        super().setUp()
        self.recorder = _record(self, self.api.film_events)

    def jobs_events(self) -> list[dict]:
        return self.recorder.named("jobs.changed")

    def test_submit_announces_the_new_job(self) -> None:
        job_id, _prompt = self.ghost()
        submitted = [p for p in self.jobs_events() if p["reason"] == "submitted"]
        self.assertEqual(submitted[0]["job_ids"], [job_id])
        self.assertEqual(submitted[0]["owner_scope"], self.scope)
        self.recorder.check_contract(self)

    def test_list_announces_only_rows_whose_state_moved(self) -> None:
        job_id, prompt = self.ghost()
        other, _ = self.ghost(prompt="a pear")
        self.poll_kind[prompt] = "ready"
        self.recorder.events.clear()
        self.listed()
        moved = [p for p in self.jobs_events()]
        self.assertTrue(moved)
        self.assertTrue(all(other not in p["job_ids"] for p in moved), "a still-running row stays silent")
        self.assertIn(job_id, [i for p in moved for i in p["job_ids"]])
        if self.ledger(job_id)["state"] == "published":
            self.assertTrue(self.recorder.named("media.changed"))
        # Later lists may still bring the picture home (ready -> published, a
        # real change); once the row is settled, a list is silent.
        for _ in range(3):
            self.now[0] += self.api._RECONCILE_RETRY_SECONDS + self.api._READY_COLLECT_RETRY_SECONDS + 1
            self.listed()
        self.recorder.events.clear()
        self.now[0] += self.api._RECONCILE_RETRY_SECONDS + self.api._READY_COLLECT_RETRY_SECONDS + 1
        self.listed()
        self.assertEqual(self.jobs_events(), [], "nothing changed: no event")
        self.recorder.check_contract(self)

    def test_unreachable_provider_keeps_the_list_silent(self) -> None:
        _job_id, prompt = self.ghost()
        self.poll_kind[prompt] = "transport"
        self.recorder.events.clear()
        self.listed()
        self.assertEqual(self.jobs_events(), [])

    def test_cancel_announces_cancelled(self) -> None:
        job_id, _prompt = self.ghost()
        self.recorder.events.clear()
        self.assertEqual(self.cancel(job_id).json()["state"], "cancelled")
        self.assertEqual(self.jobs_events(), [{**self.jobs_events()[0], "job_ids": [job_id], "reason": "cancelled"}])
        self.recorder.events.clear()
        self.cancel(job_id)  # already finished: unchanged, silent
        self.assertEqual(self.jobs_events(), [])

    def test_status_announces_published_and_media(self) -> None:
        job_id, prompt = self.ghost()
        self.poll_kind[prompt] = "ready"
        self.recorder.events.clear()
        body = self.post("/projects/image-producer/status", {
            "schema": job_truth.SCHEMA, "kind": "image_producer_status", "owner_scope": self.scope,
            "image_producer_job_id": job_id}).json()
        self.assertEqual(body["state"], "published", body)
        self.assertEqual([p["reason"] for p in self.jobs_events()], ["published"])
        self.assertEqual(self.recorder.named("media.changed")[0]["owner_scope"], self.scope)
        self.recorder.events.clear()
        self.post("/projects/image-producer/status", {
            "schema": job_truth.SCHEMA, "kind": "image_producer_status", "owner_scope": self.scope,
            "image_producer_job_id": job_id})
        self.assertEqual(self.recorder.events, [], "a finished job read again is silent")

    def test_an_exploding_event_never_changes_the_answer(self) -> None:
        with mock.patch.object(self.api.film_events, "_send", side_effect=RuntimeError("boom")):
            job_id, _prompt = self.ghost()
            self.assertEqual(self.cancel(job_id).json()["state"], "cancelled")


# Inherited job-truth tests already run in their own module.
for _name in dir(job_truth.JobTruthTests):
    if _name.startswith("test_"):
        setattr(ImageJobEventTests, _name, None)


# ----------------------------------------------------------- shoot job events
class ShootJobEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.recorder = _record(self, self.api.film_events)
        patch = mock.patch.object(self.api, "_SHOOT_ANNOUNCED", {})
        patch.start(); self.addCleanup(patch.stop)

    @staticmethod
    def receipt(status: str, job_id: str = "studio:1", project_id: str | None = "proj_1") -> dict:
        return {"result": None, "details": {"id": job_id, "status": status, "project_id": project_id,
                                            "saved_path": "C:/never/sent.mp4"}, "reason_code": None, "retry_after": None}

    def test_submit_poll_cancel_announce_only_new_statuses(self) -> None:
        api = self.api
        answers = iter([self.receipt("queued"), self.receipt("running"), self.receipt("running"), self.receipt("ready")])

        async def fake(_request, *_args):
            return next(answers)

        request = api.SubmitRequest(schema="studio.generation-request/1", provider_id="gmi-cloud", target_id="wan3-video",
                                    args={}, client_request_id="c1", requested_basename="take.mp4")
        from tests.backend.test_p5_vid_local_only import offer_paid_targets  # lane p5-vid: test-only registry
        with mock.patch.object(api, "_v4_submit_route", fake), mock.patch.object(api, "_poll_route", fake), offer_paid_targets(api):
            first = asyncio.run(api.submit(request))
            for _ in range(3):
                asyncio.run(api.poll(api.PollRequest(id="studio:1", expected_project_id=None)))
        self.assertEqual(first["details"]["status"], "queued", "the receipt is returned unchanged")
        reasons = [p["reason"] for p in self.recorder.named("jobs.changed")]
        self.assertEqual(reasons, ["submitted", "state", "published"])
        self.assertEqual(self.recorder.named("jobs.changed")[0]["owner_scope"], "film_owner:proj_1")
        self.assertEqual(len(self.recorder.named("media.changed")), 1)
        with mock.patch.object(api, "_cancel_route", mock.AsyncMock(return_value=self.receipt("cancelled", "studio:2", None))):
            asyncio.run(api.cancel(api.CancelRequest(id="studio:2", expected_project_id=None)))
        last = self.recorder.named("jobs.changed")[-1]
        self.assertEqual((last["reason"], last["job_ids"]), ("cancelled", ["studio:2"]))
        self.assertNotIn("owner_scope", last)
        self.recorder.check_contract(self)

    def test_error_receipts_are_silent(self) -> None:
        self.api._announce_shoot_job({"error": "Generation request is invalid"})
        self.api._announce_shoot_job(None)
        self.assertEqual(self.recorder.events, [])


# -------------------------------------------------------------- preview.frame
class PreviewFrameEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.recorder = _record(self, self.api.film_events)
        patch = mock.patch.object(self.api.film_events, "_preview_sent", {})
        patch.start(); self.addCleanup(patch.stop)
        self.hub = self.api._comfyui_preview_module.PreviewHub("ws://unused")
        self.hub.ensure_started = lambda: None  # this event test feeds frames by hand
        patch = mock.patch.object(self.api, "_IMAGE_PREVIEW_HUB", self.hub)
        patch.start(); self.addCleanup(patch.stop)

    @staticmethod
    def progress(prompt: str, value: int) -> str:
        return json.dumps({"type": "progress", "data": {"prompt_id": prompt, "value": value, "max": 8, "node": "3"}})

    def test_new_steps_and_state_changes_are_announced_with_the_job(self) -> None:
        job_id = "imgjob_" + "e" * 32
        self.api._image_preview_watch({"provider": {"prompt_id": "p-1"}, "state": "running", "image_producer_job_id": job_id})
        self.hub.handle(self.progress("p-1", 1))
        self.hub.handle(self.progress("p-1", 1))  # same step again: nothing new
        self.hub.handle(self.progress("foreign", 1))  # not watched: never announced
        self.hub.handle(json.dumps({"type": "execution_success", "data": {"prompt_id": "p-1"}}))
        sent = self.recorder.named("preview.frame")
        self.assertEqual([(p["state"], p["rev"]) for p in sent], [("running", 1), ("done", 2)])
        self.assertTrue(all(p["image_producer_job_id"] == job_id and p["prompt_id"] == "p-1" for p in sent))
        self.recorder.check_contract(self)

    def test_a_failing_listener_never_breaks_the_reader(self) -> None:
        self.hub.on_change = mock.Mock(side_effect=RuntimeError("boom"))
        self.hub.watch("p-2")
        self.hub.handle(self.progress("p-2", 3))
        self.assertEqual(self.hub.snapshot("p-2")["step"], 3)


# -------------------------------------------------------------- bridge.action
class BridgeActionEventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_repository_plugin_api()  # hermes_constants on sys.path
        cls.agent = _load("film_suite_agent_events_test", repository_root() / "backend" / "film-suite" / "__init__.py")

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.recorder = _record(self, self.agent.film_events)
        self.window = "win_" + "4" * 32

    def test_image_action_announces_window_and_action(self) -> None:
        store = self.agent.image_bridge.ImageBridgeStore(self.root / "image")
        store.write_snapshot(self.window, image_snapshot())
        with mock.patch.object(self.agent, "_image_bridge_store", return_value=store), \
                mock.patch.object(store, "consume_ack", return_value=image_ack()):
            result = json.loads(self.agent._handle_image_action({"action": "generate"}))
        self.assertEqual(self.recorder.named("bridge.action")[0] | {"at": 0}, {
            "v": 1, "at": 0, "surface": "image", "window_id": self.window, "action_id": result["action_id"]})
        self.recorder.check_contract(self)

    def test_music_action_announces_window_and_action(self) -> None:
        store = self.agent.music_bridge.MusicBridgeStore(self.root / "music")
        store.write_snapshot(self.window, music_snapshot())
        ack = {"ok": True, "reason_code": None, "message": None, "applied": None, "revision": 2, "context_epoch": "ctx_1"}
        with mock.patch.object(self.agent, "_music_bridge_store", return_value=store), \
                mock.patch.object(store, "consume_ack", return_value=ack):
            result = json.loads(self.agent._handle_music_action({"action": "seek", "payload": {"position": 1.0}}))
        payload = self.recorder.named("bridge.action")[0]
        self.assertEqual((payload["surface"], payload["window_id"], payload["action_id"]), ("music", self.window, result["action_id"]))

    def test_invalid_action_is_not_announced(self) -> None:
        store = self.agent.image_bridge.ImageBridgeStore(self.root / "image")
        store.write_snapshot(self.window, image_snapshot())
        with mock.patch.object(self.agent, "_image_bridge_store", return_value=store):
            self.assertFalse(json.loads(self.agent._handle_image_action({"action": "set_seed", "payload": {"seed": -1}}))["ok"])
        self.assertEqual(self.recorder.events, [])


# ------------------------------------------------------------- store hygiene
class BridgeStoreHygieneTests(unittest.TestCase):
    """Both stores share the hygiene rules; each test runs for image and music."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = [1_000_000.0]
        self.kinds = {
            "image": (_load("film_suite_image_bridge_hygiene", DASHBOARD / "image_bridge.py"), image_snapshot),
            "music": (_load("film_suite_music_bridge_hygiene", DASHBOARD / "music_bridge.py"), music_snapshot),
        }

    def store(self, kind: str):
        module, _ = self.kinds[kind]
        return module.ImageBridgeStore(self.root / kind, clock=lambda: self.now[0]) if kind == "image" else \
            module.MusicBridgeStore(self.root / kind, clock=lambda: self.now[0])

    @staticmethod
    def age(path: Path, at: float) -> None:
        os.utime(path, (at, at))

    def test_idle_windows_are_pruned_at_first_use_then_at_most_hourly(self) -> None:
        for kind, (module, snapshot) in self.kinds.items():
            with self.subTest(kind=kind):
                store = self.store(kind)
                old, fresh, later = ("win_" + c * 32 for c in "abc")
                for window in (old, fresh, later):
                    store.write_snapshot(window, snapshot())
                module._PRUNED_AT.clear()
                day = module.PRUNE_AGE_SECONDS
                self.age(store.state_dir / f"{old}.json", self.now[0] - day - 60)
                (store.action_dir / old / "acks").mkdir(parents=True)
                self.age(store.action_dir / old / "acks", self.now[0] - day - 60)
                self.age(store.action_dir / old, self.now[0] - day - 60)
                rows = store.list_snapshots(max_age_seconds=day * 2)
                self.assertEqual(sorted(row["window_id"] for row in rows), sorted([fresh, later]))
                self.assertFalse((store.state_dir / f"{old}.json").exists())
                self.assertFalse((store.action_dir / old).exists())
                # Within the hour nothing is pruned again, even if a window turns idle.
                self.age(store.state_dir / f"{later}.json", self.now[0] - day - 60)
                self.now[0] += 60
                self.assertIn(later, [row["window_id"] for row in store.list_snapshots(max_age_seconds=day * 3)])
                self.now[0] += module.PRUNE_INTERVAL_SECONDS
                self.assertNotIn(later, [row["window_id"] for row in store.list_snapshots(max_age_seconds=day * 3)])
                self.assertIn(fresh, [row["window_id"] for row in store.list_snapshots(max_age_seconds=day * 3)])

    def test_reporting_window_keeps_its_action_folder(self) -> None:
        for kind, (module, snapshot) in self.kinds.items():
            with self.subTest(kind=kind):
                store = self.store(kind)
                window = "win_" + "d" * 32
                store.write_snapshot(window, snapshot())
                (store.action_dir / window / "pending").mkdir(parents=True)
                self.age(store.action_dir / window, self.now[0] - module.PRUNE_AGE_SECONDS - 60)
                self.age(store.action_dir / window / "pending", self.now[0] - module.PRUNE_AGE_SECONDS - 60)
                self.assertEqual(store.prune(), [])
                self.assertTrue((store.action_dir / window).is_dir())

    def test_unchanged_heartbeat_refreshes_observed_at_without_fsync(self) -> None:
        for kind, (module, snapshot) in self.kinds.items():
            with self.subTest(kind=kind):
                store = self.store(kind)
                window = "win_" + "e" * 32
                with mock.patch.object(module.os, "fsync", wraps=os.fsync) as fsync:
                    first = store.write_snapshot(window, snapshot())
                    self.assertEqual(fsync.call_count, 1)
                    self.now[0] += 4
                    beat = store.write_snapshot(window, snapshot())
                    self.assertEqual(fsync.call_count, 1, "a heartbeat is not fsynced")
                    changed_state = snapshot()
                    changed_state["context_key"] = "other"
                    changed = store.write_snapshot(window, changed_state)
                    self.assertEqual(fsync.call_count, 2)
                self.assertEqual(set(first), set(beat))
                self.assertEqual((first["revision"], beat["revision"], changed["revision"]), (1, 1, 2))
                self.assertEqual(beat["observed_at"], first["observed_at"] + 4)
                self.assertEqual(json.loads((store.state_dir / f"{window}.json").read_text(encoding="utf-8"))["observed_at"],
                                 changed["observed_at"])


class BridgeRoutesOffLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        patch = mock.patch.object(self.api, "_active_hermes_home", return_value=Path(tmp.name))
        patch.start(); self.addCleanup(patch.stop)
        self.app = FastAPI(); self.app.include_router(self.api.router)

    def post_all(self, calls):
        loop_threads = []

        async def run():
            loop_threads.append(threading.get_ident())
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t") as client:
                return [await client.post(path, json=body) for path, body in calls]

        return asyncio.run(run()), loop_threads[0]

    def test_bridge_routes_run_store_io_off_the_loop_with_identical_answers(self) -> None:
        window = "win_" + "f" * 32
        for surface, state in (("image", image_snapshot()), ("music", music_snapshot())):
            with self.subTest(surface=surface):
                module = self.api.image_bridge if surface == "image" else self.api.music_bridge
                store_cls = module.ImageBridgeStore if surface == "image" else module.MusicBridgeStore
                threads: list[int] = []
                original = store_cls.write_snapshot

                def spy(store_self, *args, **kwargs):
                    threads.append(threading.get_ident())
                    return original(store_self, *args, **kwargs)

                with mock.patch.object(store_cls, "write_snapshot", spy):
                    responses, loop_thread = self.post_all([
                        (f"/{surface}/bridge/state", {"window_id": window, "state": state}),
                        (f"/{surface}/bridge/state", {"window_id": window, "state": state}),
                        (f"/{surface}/bridge/actions", {"window_id": window}),
                        (f"/{surface}/bridge/state", {"window_id": "bad", "state": state}),
                    ])
                first, beat, actions, bad = (r.json() for r in responses)
                self.assertTrue(threads and all(ident != loop_thread for ident in threads))
                self.assertEqual(set(first), {"ok", "schema", "window_id", "revision", "observed_at"})
                self.assertEqual(set(beat), set(first))
                self.assertEqual(first["revision"], beat["revision"])
                self.assertEqual(actions, {"ok": True, "actions": []})
                self.assertEqual(responses[3].status_code, 422)
                self.assertNotEqual(bad.get("ok"), True)


if __name__ == "__main__":
    unittest.main()
