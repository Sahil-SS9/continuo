"""A take sent to ComfyUI ends in its true state with nobody watching (no page, a hidden or closed window, a restart).

Only /poll moves a take's ledger row on. The Video page polls a take for 45 minutes after it starts and not while its
window is hidden; the line's starter follows only the takes it started while it has work. A lone take that renders
longer, or any take after a restart of Hermes, stayed queued or running for good although ComfyUI had finished it.
The backend now looks at every open local take itself, at a low rate, through the same /poll the page sends.

Real temp ledger and line store, the real /submit and /poll routes, a fake engine (nothing reaches ComfyUI). The
watcher's interval is scaled down; no test waits for the product's 30 seconds.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import os
import subprocess
import threading
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests.backend.helpers import node_executable
from tests.backend.test_w46_queue_video_line import LineRouteFixture

FAST = .2  # the watcher's interval in these tests (30 s in the product)
CLIP = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + bytes(range(256)) * 300  # 76 KiB, above the 64 KiB minimum


class _Watch(LineRouteFixture):
    def setUp(self) -> None:
        super().setUp()
        self.events: list[tuple[list[str], str]] = []
        original = self.api.film_events.jobs_changed

        def recorded(ids, reason, scope=None):
            self.events.append((list(ids), reason))
            return original(ids, reason, scope)
        patcher = mock.patch.object(self.api.film_events, "jobs_changed", recorded)
        patcher.start()
        self.addCleanup(patcher.stop)
        fast = mock.patch.multiple(self.api, create=True, _VT_LOOK_SECONDS=FAST)
        fast.start()
        self.addCleanup(fast.stop)
        self.views: list[str] = []

        async def stream_view_to_sink(ref, *, sink, min_bytes=65536, max_bytes=1 << 30):
            self.views.append(ref["filename"])
            sink.write(CLIP)
            sink.flush_and_close()
            return SimpleNamespace(sha256=hashlib.sha256(CLIP).hexdigest(), bytes_written=len(CLIP))
        self.fake_client.stream_view_to_sink = stream_view_to_sink

    def watcher(self):
        return getattr(self.api, "_vt_watcher", lambda: None)()

    def wait_for(self, check, seconds: float = 10.0) -> bool:
        deadline = time.monotonic() + seconds
        while not check() and time.monotonic() < deadline:
            time.sleep(.05)
        return bool(check())

    def history_reads(self, prompt_id: str) -> int:
        return sum(1 for call in list(self.fake_client.calls) if call == ("history", prompt_id))

    def engine_says(self, prompt_id: str, status: str) -> None:
        entry = {"status": {"status_str": status, "completed": status == "success", "messages": []}, "outputs": {}}
        if status == "success":
            entry["outputs"] = {"93": {"text": [f"/comfy/output/studio-h3/{prompt_id}.mp4"]}}
        self.fake_client.history_result[prompt_id] = entry

    def lone_take(self, crid: str) -> tuple[str, str]:
        """One take sent while nothing else runs or waits: it goes straight to ComfyUI and leaves the line at once. It is
        published into an approved folder of this test (without one it would go to the working folder)."""
        out = Path(self.temp_dir.name) / "takes"
        out.mkdir(exist_ok=True)
        answer = self.submit(crid, save_to=str(out), requested_basename=f"{crid}.mp4", approved_roots=[self.temp_dir.name])
        job = answer["details"]["id"]
        record = self.ledger(job)
        self.assertEqual((record.state, answer["details"]["status"]), ("queued", "queued"), answer)
        self.assertEqual(self.api._vq_count(), 0)  # nothing of the line waits: its starter has no reason to run
        return job, record.provider_job_id

    def state(self, job: str) -> tuple[str, str | None]:
        record = self.ledger(job)
        return record.state, record.reason_code

    def announced(self, job: str) -> list[str]:
        return [reason for ids, reason in self.events if job in ids]

    def age(self, job: str, seconds: float) -> None:
        """The take's ledger row last moved this long ago (past the missing-job grace of a poll, say)."""
        connection = self.api._comfy_store()._connect()
        try:
            connection.execute("UPDATE studio_jobs SET updated_at = ? WHERE studio_job_id = ?", (time.time() - seconds, job))
            connection.commit()
        finally:
            connection.close()

    def calls(self, name: str) -> int:
        return sum(1 for call in list(self.fake_client.calls) if call[0] == name)

    def engine_not_kept(self, job: str) -> None:
        """The take as stored before the ledger kept each take's engine (#56 keeps it; a take stored before has none).
        Without #56 no take has one, and there is nothing to clear."""
        keep = getattr(self.api._comfy_store(), "keep_engine", None)
        if callable(keep):
            keep(job, None)

    def forget(self) -> None:
        """This process forgets everything in memory (the watcher, what it looked at); the ledger stays."""
        self.api._vq_stop()
        state = getattr(self.api, "_vt_state", None)
        if state is not None:
            state()["looks"].clear()
            state()["misses"].clear()
        self.events.clear()

    def restart(self) -> None:
        """A start of Hermes: memory is gone, then the host mounts the routes again."""
        self.forget()
        for handler in list(self.api.router.on_startup):
            handler()

    def project_take(self, job: str, project: str, prompt: str) -> None:
        """A project take as /submit stores it (another process sent it), bound to its ComfyUI prompt."""
        request_json = json.dumps({"schema": "studio.generation-request/1", "client_request_id": "lt-" + job[-8:],
                                   "provider_id": "comfyui-local", "target_id": "minimax-h3-t2v",
                                   "args": {"prompt": "the harbour at dawn"}, "approved_roots": []},
                                  sort_keys=True, separators=(",", ":"))
        store = self.api._comfy_store()
        store.create_or_get_v4(studio_job_id=job, client_request_id="lt-" + job[-8:], provider_id="comfyui-local",
                               target_id="minimax-h3-t2v", project_id=project, request_json=request_json,
                               request_hash=hashlib.sha256(request_json.encode()).hexdigest(),
                               destination_identity="b" * 64, requested_basename="take.mp4")
        store.bind_provider_job(studio_job_id=job, provider_job_id=prompt, expected_project_id=project)


class LoneTakeTests(_Watch):
    def test_a_lone_take_that_ends_on_the_engine_is_published_with_no_page_open(self) -> None:
        job, prompt = self.lone_take("lt-ready")
        self.engine_says(prompt, "success")
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "no one looked at the take")
        # The row is ready while that poll still runs (sidecar, measure); the page is told when it answers.
        self.assertTrue(self.wait_for(lambda: "published" in self.announced(job)), "an open page is not told")
        record = self.ledger(job)
        print("LONE_READY:", record.state, record.published_identity, self.views, self.announced(job))
        self.assertEqual(record.state, "ready")
        self.assertEqual(record.published_identity, hashlib.sha256(CLIP).hexdigest())
        self.assertEqual(self.views, [f"{prompt}.mp4"])
        # The first page may ask for the tile before it ever polls the job.
        from PIL import Image

        jpeg = io.BytesIO()
        Image.new("RGB", (8, 8), "blue").save(jpeg, format="JPEG")
        cache = self.api._thumb_cache_module.ThumbCache(lambda: Path(self.temp_dir.name) / "thumbs")
        self.addCleanup(cache.close)
        preview = self.api.MediaFeedThumbRequest(schema="studio.media-feed/1", kind="media_feed_thumb",
                                                 owner_scope="film_owner:scratch", item_id=job)
        with mock.patch.object(self.api, "_THUMB_CACHE", cache), \
                mock.patch.object(self.api, "_video_poster_jpeg", return_value=jpeg.getvalue()) as draw:
            first = asyncio.run(self.api.media_feed_thumb(preview))
            again = asyncio.run(self.api.media_feed_thumb(preview))
        self.assertEqual(first, {"schema": "studio.media-feed/1", "mime_type": "image/jpeg",
                                 "data_base64": base64.b64encode(jpeg.getvalue()).decode("ascii")})
        self.assertEqual(again, first)
        draw.assert_called_once_with(str(Path(self.temp_dir.name) / "takes" / "lt-ready.mp4"), 320)
        # A page that opens later reads the published file (and nothing is fetched from ComfyUI again).
        answer = asyncio.run(self.api.poll(self.api.PollRequest(id=job, expected_project_id=None)))
        self.assertEqual(answer["details"]["status"], "ready")
        self.assertEqual(Path(answer["details"]["saved_path"]), Path(self.temp_dir.name) / "takes" / "lt-ready.mp4")
        self.assertEqual(Path(answer["details"]["saved_path"]).read_bytes(), CLIP)
        self.assertEqual(self.views, [f"{prompt}.mp4"])

    def test_a_lone_take_that_fails_or_is_stopped_on_the_engine_ends_so_with_no_page_open(self) -> None:
        for crid, status, expected in (("lt-fail", "error", ("failed", "execution_failed")),
                                       ("lt-stop", "interrupted", ("cancelled", "cancelled"))):
            with self.subTest(status=status):
                job, prompt = self.lone_take(crid)
                self.engine_says(prompt, status)
                self.assertTrue(self.wait_for(lambda: self.state(job)[0] not in ("queued", "running")), status)
                self.assertEqual(self.state(job), expected)
                self.assertTrue(self.wait_for(lambda: len(self.announced(job)) > 1), "an open page is not told")
                self.assertNotIn("published", self.announced(job))
        self.assertEqual(self.views, [])

    def test_a_running_take_stays_running_while_the_engine_renders_it_and_ends_when_it_does(self) -> None:
        api = self.api
        with mock.patch.object(api, "_vt_watch_start"):
            job, prompt = self.lone_take("lt-run")
            self.age(job, 600)
            self.queue_result["queue_pending"] = [[1, prompt, {}, {}, []]]
            answer = asyncio.run(api.poll(api.PollRequest(id=job, expected_project_id=None)))
            self.assertEqual(answer["details"]["status"], "queued")
            self.assertEqual(self.state(job), ("queued", None))
        self.assertNotIn("published", self.announced(job))
        self.queue_result["queue_pending"] = []
        self.queue_result["queue_running"] = [[1, prompt, {}, {}, []]]
        self.restart()
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] == "running"))
        before = self.history_reads(prompt)
        time.sleep(FAST * 8)
        self.assertEqual(self.state(job), ("running", None))
        self.assertGreaterEqual(self.history_reads(prompt) - before, 2, "the watcher stopped looking at a running take")
        self.assertNotIn("published", self.announced(job))
        self.assertEqual(self.views, [])
        self.queue_result["queue_running"] = []
        self.engine_says(prompt, "success")
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] == "ready"))

    def test_a_project_take_is_asked_in_its_own_project(self) -> None:
        project, job = "prj_" + "7" * 32, "studio:" + "7c" * 16
        self.project_take(job, project, "comfy-prj-1")
        ops = SimpleNamespace(load_for_job=lambda row: "operation", recover_delivery_before_provider=lambda op, row: None,
                              release_terminal_without_output=lambda op, state: None)
        row = lambda: self.api._comfy_store().get_scoped(studio_job_id=job, expected_project_id=project,  # noqa: E731
                                                          field_present=True)
        with mock.patch.object(self.api, "_private_ops", return_value=ops):
            self.restart()
            self.engine_says("comfy-prj-1", "error")
            self.assertTrue(self.wait_for(lambda: row().state != "queued"), "a project take is not asked in its project")
        self.assertEqual((row().state, row().reason_code, row().project_id), ("failed", "execution_failed", project))

    def test_a_contract3_row_is_left_to_the_page_as_on_dev(self) -> None:
        """No release writes a Contract-3 video row: the handler that makes one (_comfy_submit_route, a frozen handler
        tests seed rows with) has no caller in any release. Such a row has no engine of its own in the ledger, so the
        watcher does not poll it; a poll of the page moves it on, as on dev."""
        answer = asyncio.run(self.api._comfy_submit_route(self.api.SubmitRequest(
            schema="studio.generation-request/1", provider_id="comfyui-local", target_id="minimax-h3-t2v",
            args={"prompt": "exact artist prompt", "duration_seconds": 5, "seed": 1, "aspect_ratio": "16:9 (Widescreen)",
                  "megapixels": 1.0}, client_request_id="lt-c3")))
        job = answer["details"]["id"]
        record = self.api._comfy_store().get_job(job)
        self.assertEqual((record.row_contract, record.state), (3, "queued"))
        self.restart()
        self.engine_says(record.provider_job_id, "error")
        time.sleep(FAST * 6)
        self.assertEqual(self.api._comfy_store().get_job(job).state, "queued", "the watcher polled a Contract-3 row")
        self.assertEqual(self.history_reads(record.provider_job_id), 0)
        self.assertTrue(self.wait_for(lambda: self.watcher() is None, 5), "a watcher stays for a Contract-3 row alone")
        store, reads = self.api._comfy_store(), []
        real = store.active_rows

        def counted(connection_id):  # ledger reads after the watcher left: none starts again for the Contract-3 row
            reads.append(connection_id)
            return real(connection_id)
        with mock.patch.object(store, "active_rows", counted):
            time.sleep(FAST * 4)
        self.assertEqual(reads, [], "a watcher keeps starting for a Contract-3 row")
        asyncio.run(self.api.poll(self.api.PollRequest(id=job)))  # the page's poll, as on dev
        self.assertEqual(self.api._comfy_store().get_job(job).state, "failed")


class EngineChangeTests(_Watch):
    """A take sent to engine A, the address switched to a reachable engine B that does not know it, then a start with the
    take past its missing-job grace. When the ledger does not name the take's engine (#56 keeps it; a take stored
    before that has none), an empty answer from the engine in use alone does not end the take on the watcher's poll:
    the take stays open, and switching back to A brings it home. A poll someone asks for decides as before."""

    def test_a_start_after_an_engine_change_leaves_a_take_whose_engine_is_unknown_open(self) -> None:
        job, prompt = self.lone_take("lt-switch")
        self.engine_not_kept(job)
        self.queue_result["queue_running"] = [[1, prompt, {}, {}, []]]  # engine A renders it
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] == "running"))
        self.forget()
        self.queue_result["queue_running"] = []  # engine B: reachable, it knows nothing of the take
        self.age(job, 600)
        before = self.history_reads(prompt)
        self.restart()
        self.assertTrue(self.wait_for(lambda: self.history_reads(prompt) > before, 5), "the take is not asked after a start")
        self.wait_for(lambda: self.history_reads(prompt) - before >= 3 or self.state(job)[0] != "running")
        print("ENGINE_CHANGE:", self.state(job), "asked", self.history_reads(prompt) - before)
        self.assertEqual(self.state(job), ("running", None), "an empty answer of another engine ended the take")
        self.assertGreaterEqual(self.history_reads(prompt) - before, 3, "the watcher stopped asking")
        self.engine_says(prompt, "success")  # back on engine A, which finished it
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] == "ready"), "switching back does not bring it home")
        self.assertTrue(self.wait_for(lambda: "published" in self.announced(job)), "an open page is not told")

    def test_a_take_stored_before_its_engine_was_kept_stays_open_on_an_empty_answer(self) -> None:
        """The upgrade case with #56: the ledger keeps engines, but this row was written before (engine_of answers None)."""
        job, prompt = self.lone_take("lt-upgrade")
        self.forget()
        self.age(job, 600)
        with mock.patch.object(self.api._comfy_store(), "engine_of", create=True, new=lambda studio_job_id: None):
            self.restart()
            self.assertTrue(self.wait_for(lambda: self.history_reads(prompt) >= 1, 5), "the take is not asked")
            self.wait_for(lambda: self.history_reads(prompt) >= 2 or self.state(job)[0] != "queued")
            self.assertEqual(self.state(job), ("queued", None), "an empty answer of the engine in use ended the take")
            self.assertGreaterEqual(self.history_reads(prompt), 2, "the watcher stopped asking")

    def test_a_take_whose_engine_cannot_be_read_counts_as_one_whose_engine_is_unknown(self) -> None:
        """A ledger that cannot say the take's engine (locked, say) names none: the watcher's poll of that take stays
        undecided. Asked of _vt_undecided itself, because with #56 the poll's own routing reads the same engine first."""
        asked = SimpleNamespace(studio_job_id="studio:" + "3c" * 16)

        def busy(studio_job_id):
            raise RuntimeError("database is locked")
        mark = self.api._VT_ASKING.set(asked.studio_job_id)
        try:
            with mock.patch.object(self.api._comfy_store(), "engine_of", create=True, new=busy):
                self.assertTrue(self.api._vt_undecided(asked), "an engine that could not be read counted as known")
            with mock.patch.object(self.api._comfy_store(), "engine_of", create=True, new=lambda studio_job_id: "http://127.0.0.1:8188"):
                self.assertFalse(self.api._vt_undecided(asked), "a named engine counted as unknown")
        finally:
            self.api._VT_ASKING.reset(mark)

    def test_the_watchers_mark_names_the_take_it_asks_about(self) -> None:
        """What the watcher's poll starts runs in its context (Generate x N submits and follows its next take there, on
        the watcher's loop). Only the watcher's poll of the take it asks about is undecided; any other poll there decides."""
        asked, other = SimpleNamespace(studio_job_id="studio:" + "1a" * 16), SimpleNamespace(studio_job_id="studio:" + "2b" * 16)
        self.assertFalse(self.api._vt_undecided(asked), "a poll outside the watcher counts as its own")
        mark = self.api._VT_ASKING.set(asked.studio_job_id)
        try:
            self.assertTrue(self.api._vt_undecided(asked))
            self.assertFalse(self.api._vt_undecided(other), "a poll of another take in the watcher's context is undecided")
        finally:
            self.api._VT_ASKING.reset(mark)

    def test_a_take_whose_ledger_names_its_engine_ends_on_its_engines_empty_answer_as_before(self) -> None:
        """With #56 the take's polls go to the engine its ledger row names; an empty answer is that engine's own."""
        job, _ = self.lone_take("lt-known")
        self.forget()
        self.age(job, 600)
        origin = self.api._comfy_endpoint_module.job_origin()
        self.assertEqual(self.api._comfy_store().engine_of(job), origin)
        # Another ID in either successful snapshot does not confirm the requested take.
        self.queue_result["queue_running"] = [[1, "unrelated", {}, {}, []]]
        self.engine_says("unrelated", "success")
        self.restart()
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "the watcher no longer decides at all")
        self.assertEqual(self.state(job), ("failed", "job_lost"))
        self.assertTrue(self.wait_for(lambda: self.watcher() is None))
        self.assertNotIn("published", self.announced(job))
        self.assertEqual(self.views, [])
        self.assertEqual(self.prompts(), 1)

    def test_a_failed_engine_read_is_not_a_lost_take_after_grace(self) -> None:
        api = self.api
        with mock.patch.object(api, "_vt_watch_start"):
            job, _ = self.lone_take("lt-transport")
            self.age(job, 600)
            self.assertEqual(api._comfy_store().engine_of(job), api._comfy_endpoint_module.job_origin())
            for endpoint in ("queue", "history"):
                with self.subTest(endpoint=endpoint), mock.patch.object(
                        self.fake_client, endpoint, new=mock.AsyncMock(side_effect=ConnectionResetError("offline"))) as read:
                    answer = asyncio.run(api.poll(api.PollRequest(id=job, expected_project_id=None)))
                    read.assert_awaited_once()
                    self.assertEqual(answer["details"]["status"], "queued")
                    self.assertEqual(self.state(job), ("queued", None))
        self.assertNotIn("published", self.announced(job))
        self.assertEqual(self.views, [])
        self.assertEqual(self.prompts(), 1)

    def test_a_poll_from_the_page_ends_a_take_the_engine_in_use_does_not_list_as_on_dev(self) -> None:
        job, prompt = self.lone_take("lt-page-lost")
        self.forget()
        self.age(job, 600)
        answer = asyncio.run(self.api.poll(self.api.PollRequest(id=job, expected_project_id=None)))
        self.assertEqual((answer["details"]["status"], answer.get("reason_code")), ("failed", "job_lost"))

    def test_a_take_never_handed_to_comfyui_still_ends_on_the_watchers_look(self) -> None:
        """A take still submitting was never posted (the send's compare-and-set comes first), so no engine has it: past
        the lost-submit limit the watcher's look ends it, whatever engine is in use."""
        job = "studio:" + "5b" * 16
        request_json = json.dumps({"schema": "studio.generation-request/1", "client_request_id": "lt-unsent",
                                   "provider_id": "comfyui-local", "target_id": "minimax-h3-t2v",
                                   "args": {"prompt": "the harbour at dawn"}, "approved_roots": []},
                                  sort_keys=True, separators=(",", ":"))
        store = self.api._comfy_store()
        store.create_or_get_v4(studio_job_id=job, client_request_id="lt-unsent", provider_id="comfyui-local",
                               target_id="minimax-h3-t2v", project_id=None, request_json=request_json,
                               request_hash=hashlib.sha256(request_json.encode()).hexdigest(),
                               destination_identity="c" * 64, requested_basename="take.mp4")
        self.assertEqual(self.state(job), ("submitting", None))
        self.engine_not_kept(job)
        self.age(job, 3600)
        ops = SimpleNamespace(load_for_job=lambda row: "operation", recover_delivery_before_provider=lambda op, row: None,
                              release_terminal_without_output=lambda op, state: None)
        with mock.patch.object(self.api, "_private_ops", return_value=ops):
            self.restart()
            self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "submitting"), "a take never sent stays open")
        self.assertEqual(self.state(job), ("failed", "submission_unknown"))

    def test_a_start_after_an_engine_change_leaves_a_take_being_sent_open_until_its_engine_lists_it(self) -> None:
        """A take whose prompt went to A while its answer was lost (sending: queued without a prompt id). B does not list
        its marker; that alone does not give the take up on the watcher's poll. Back on A, the marker binds it."""
        out = Path(self.temp_dir.name) / "takes"
        out.mkdir(exist_ok=True)
        self.fake_client.submit_error = ConnectionResetError("lost answer")
        try:
            answer = self.submit("lt-sent", save_to=str(out), requested_basename="lt-sent.mp4",
                                 approved_roots=[self.temp_dir.name])
        finally:
            self.fake_client.submit_error = None
        job = answer["details"]["id"]
        record = self.ledger(job)
        self.assertEqual((record.state, record.provider_job_id), ("queued", None), answer)
        self.engine_not_kept(job)
        self.forget()
        self.age(job, 3600)  # well past the lost-submit limit
        before = self.calls("recent_history")
        self.restart()
        self.assertTrue(self.wait_for(lambda: self.calls("recent_history") > before, 5), "the take is not looked up")
        self.wait_for(lambda: self.calls("recent_history") - before >= 3 or self.state(job)[0] != "queued")
        print("SENDING_AFTER_CHANGE:", self.state(job), "looked up", self.calls("recent_history") - before)
        self.assertEqual(self.state(job), ("queued", None), "an empty marker lookup of another engine gave the take up")
        self.assertGreaterEqual(self.calls("recent_history") - before, 3, "the watcher stopped looking it up")
        self.queue_result["queue_pending"] = [[1, "comfy-a-1", {}, {"studio": {"client_request_id": record.client_request_id}},
                                               []]]  # back on A, which has the prompt
        self.assertTrue(self.wait_for(lambda: self.ledger(job).provider_job_id == "comfy-a-1"), "the marker on A binds nothing")
        self.queue_result["queue_pending"] = []
        self.engine_says("comfy-a-1", "success")
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] == "ready"), "the take bound on A is not brought home")


class RestartTests(_Watch):
    def test_completion_between_engine_snapshots_is_published_once_on_the_original_engine(self) -> None:
        from tests.backend.test_job_stays_on_its_engine_routes import A, B, _move_to

        api = self.api
        self.addCleanup(api._comfy_endpoint_module.forget)
        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": A}):
            _move_to(api, A)
            previous = api._comfy_job_store
            previous.close()
            home = Path(self.temp_dir.name) / "bound-ledger"
            home.mkdir()
            path = home / "generation-jobs.sqlite3"
            previous = api._comfy_job_store = api._comfy_job_store_module.JobStore(path)
            with mock.patch.object(api, "_vt_watch_start"):
                job, prompt = self.lone_take("lt-between-snapshots")
            self.assertEqual(previous.engine_of(job), A)
            self.forget()
            self.age(job, 3600)
            self.queue_result["queue_running"] = [[1, prompt, {}, {}, []]]

            fake = self.fake_client
            history, queue, view = fake.history, fake.queue, fake.stream_view_to_sink
            contacts = []

            def observed(endpoint, origin, snapshot):
                contacts.append((endpoint, origin))
                if len(contacts) == 1:
                    # Completion is atomic, after the first real snapshot and before the next request.
                    # Never let the later history write mutate an earlier response.
                    self.queue_result["queue_running"] = []
                    self.engine_says(prompt, "success")
                return snapshot

            async def snapshot_history(prompt_id):
                origin = api._comfy_endpoint_module.job_origin()
                snapshot = deepcopy(await history(prompt_id)) if origin == A else {}
                return observed("history", origin, snapshot)

            async def snapshot_queue():
                origin = api._comfy_endpoint_module.job_origin()
                snapshot = deepcopy(await queue()) if origin == A else {"queue_running": [], "queue_pending": []}
                return observed("queue", origin, snapshot)

            async def noted_view(ref, **kwargs):
                origin = api._comfy_endpoint_module.job_origin()
                contacts.append(("download", origin))
                self.assertEqual(origin, A)
                return await view(ref, **kwargs)

            fake.history, fake.queue, fake.stream_view_to_sink = snapshot_history, snapshot_queue, noted_view
            _move_to(api, B)
            self.assertEqual(api._comfy_endpoint_module.job_origin(), B)
            previous.close()
            api._comfy_job_store = None
            with mock.patch.object(api._comfy_job_store_module, "state_root", return_value=home), \
                    mock.patch.object(api, "_h3_measure_take", new=mock.AsyncMock()):
                for handler in list(api.router.on_startup):
                    handler()
                opened = api._comfy_job_store
                self.assertIsNotNone(opened)
                self.assertIsNot(opened, previous)
                self.addCleanup(opened.close)
                self.assertEqual(Path(opened.path), path)
                self.assertTrue(self.wait_for(lambda: self.state(job)[0] not in {"queued", "running"}))
                self.assertEqual(self.state(job), ("ready", None), contacts)
                self.assertTrue(self.wait_for(lambda: self.watcher() is None))
                self.assertEqual(self.announced(job).count("published"), 1)

                for _ in range(2):
                    answer = asyncio.run(api.poll(api.PollRequest(id=job, expected_project_id=None)))
                    self.assertEqual(answer["details"]["status"], "ready")
                published = Path(answer["details"]["saved_path"])
                self.assertEqual(published.read_bytes(), CLIP)
                self.assertEqual(list(published.parent.glob("*.mp4")), [published])
                self.assertCountEqual(contacts, [("queue", A), ("history", A), ("download", A)])
                self.assertEqual(self.views, [f"{prompt}.mp4"])
                self.assertEqual(self.announced(job).count("published"), 1)
                self.assertEqual(self.prompts(), 1)
                self.assertEqual(opened.engine_of(job), A)

    def test_after_a_restart_an_open_take_is_followed_with_no_request_at_all(self) -> None:
        job, prompt = self.lone_take("lt-restart")
        self.restart()
        self.engine_says(prompt, "success")
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "the take waits for a page after a restart")
        self.assertEqual(self.state(job), ("ready", None))
        self.assertTrue(self.wait_for(lambda: "published" in self.announced(job)), "an open page is not told")

    def test_a_fresh_process_opens_the_ledger_it_finds_and_follows_its_open_take(self) -> None:
        home = Path(self.temp_dir.name) / "home-data"
        home.mkdir()
        self.api._comfy_job_store.close()
        self.api._comfy_job_store = self.api._comfy_job_store_module.JobStore(home / "generation-jobs.sqlite3")
        with mock.patch.object(self.api._comfy_job_store_module, "state_root", return_value=home):
            job, prompt = self.lone_take("lt-fresh")
            self.forget()
            self.api._comfy_job_store.close()
            self.api._comfy_job_store = None  # a new process: nothing of the ledger is in memory
            for handler in list(self.api.router.on_startup):
                handler()
            self.assertIsNotNone(self.api._comfy_job_store, "the start did not open the ledger it found")
            self.addCleanup(self.api._comfy_job_store.close)
            self.assertEqual(Path(self.api._comfy_job_store.path), home / "generation-jobs.sqlite3")
            self.engine_says(prompt, "error")
            self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "a fresh process follows nothing")
        self.assertEqual(self.state(job), ("failed", "execution_failed"))

    def test_a_take_another_process_sent_is_followed_after_one_poll_here(self) -> None:
        job, prompt = self.lone_take("lt-other")
        self.forget()  # as if another process sent it: this one has no watcher and knows nothing of the take
        asyncio.run(self.api.poll(self.api.PollRequest(id=job, expected_project_id=None)))  # a page reads it once
        self.engine_says(prompt, "error")
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "one poll of an open take starts nothing")
        self.assertEqual(self.state(job), ("failed", "execution_failed"))

    def test_a_take_another_process_sent_is_followed_after_a_jobs_list_here(self) -> None:
        job, prompt = self.lone_take("lt-list")
        self.forget()  # another process sent it and is gone; this one has no watcher
        listed = self.api._video_jobs_for_scope(None, 20)
        self.assertIn(job, [row["job_id"] for row in listed])
        self.engine_says(prompt, "error")
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "a listed open take is followed by nobody")
        self.assertEqual(self.state(job), ("failed", "execution_failed"))

    def test_a_start_with_no_open_take_starts_nothing_and_creates_no_ledger(self) -> None:
        self.assertEqual(self.api._comfy_store().active_rows("comfyui-local"), [])
        self.restart()
        self.assertTrue(self.wait_for(lambda: self.watcher() is None, 5), "a watcher stays with no open take")
        # A start where the ledger was never written (a fresh home): the start reads nothing into being.
        fresh = Path(self.temp_dir.name) / "fresh-home"
        fresh.mkdir()
        default = fresh / "generation-jobs.sqlite3"  # where JobStore() keeps the ledger of this home
        self.api._comfy_job_store = None
        with mock.patch.object(self.api._comfy_job_store_module, "state_root", return_value=fresh):
            for handler in list(self.api.router.on_startup):
                handler()
            self.assertTrue(self.wait_for(lambda: self.watcher() is None, 5))
            self.assertFalse(default.exists())
            self.assertIsNone(self.api._comfy_job_store)


class PaceTests(_Watch):
    def test_a_take_whose_engine_does_not_answer_stays_open_and_is_asked_at_the_watchers_pace(self) -> None:
        job, prompt = self.lone_take("lt-gone")
        self.fake_client.history_error = ConnectionRefusedError("engine gone")
        store, reads = self.api._comfy_store(), []
        real = store.active_rows

        def counted(connection_id):  # the watcher's ledger reads
            reads.append(connection_id)
            return real(connection_id)
        window = FAST * 10
        with mock.patch.object(store, "active_rows", counted):
            self.assertTrue(self.wait_for(lambda: self.history_reads(prompt) >= 1, 5), "a take whose engine is gone is never asked")
            start, ledger_start = self.history_reads(prompt), len(reads)
            time.sleep(window)
            asked, ledger_reads = self.history_reads(prompt) - start, len(reads) - ledger_start
        print("ENGINE_GONE_READS:", asked, "LEDGER_READS:", ledger_reads, "in", window, "s at", FAST, "s")
        self.assertEqual(self.state(job), ("queued", None))  # not ended on a poll: the take waits for its engine
        self.assertGreaterEqual(asked, 3, "the watcher gave up on a take whose engine is away")
        self.assertLessEqual(asked, window / FAST + 2, "the watcher asks faster than its interval")
        self.assertLessEqual(ledger_reads, window / FAST + 2, "the watcher spins on the ledger")
        self.fake_client.history_error = None  # the engine is back and has the take's result
        self.engine_says(prompt, "success")
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] == "ready"))

    def test_a_take_the_page_polls_is_not_asked_again_by_the_watcher(self) -> None:
        page_polls = 0
        with mock.patch.multiple(self.api, create=True, _VT_LOOK_SECONDS=1.0):  # room for a slow poll on a busy machine
            job, prompt = self.lone_take("lt-page")
            self.assertTrue(self.wait_for(lambda: self.watcher() is not None, 5), "no watcher for an open take")
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline:  # the page asks well within the watcher's interval
                asyncio.run(self.api.poll(self.api.PollRequest(id=job, expected_project_id=None)))
                page_polls += 1
                time.sleep(.1)
            reads = self.history_reads(prompt)  # counted while the page still asks within the interval
        print("PAGE_POLLS:", page_polls, "HISTORY_READS:", reads)
        self.assertEqual(reads, page_polls)

    def test_only_the_recent_takes_asked_about_are_remembered(self) -> None:
        state = getattr(self.api, "_vt_state", None)
        self.assertIsNotNone(state, "nothing notes when a take was last asked about")

        looked = self.api._vt_looked
        looked("studio:again")
        for n in range(300):
            looked(f"studio:{n:032x}")
        looked("studio:again")  # asked again: it is recent now
        for n in range(300, 612):
            looked(f"studio:{n:032x}")
        looks = state()["looks"]
        self.assertEqual(len(looks), 512)
        self.assertIn("studio:again", looks)
        self.assertIn(f"studio:{611:032x}", looks)
        self.assertNotIn(f"studio:{0:032x}", looks)

    def test_polls_that_are_refused_do_not_silence_the_watcher(self) -> None:
        project, job = "prj_" + "8" * 32, "studio:" + "8d" * 16
        self.project_take(job, project, "comfy-prj-2")
        ops = SimpleNamespace(load_for_job=lambda row: "operation", recover_delivery_before_provider=lambda op, row: None,
                              release_terminal_without_output=lambda op, state: None)
        row = lambda: self.api._comfy_store().get_scoped(studio_job_id=job, expected_project_id=project,  # noqa: E731
                                                          field_present=True)
        with mock.patch.object(self.api, "_private_ops", return_value=ops):
            self.restart()
            self.engine_says("comfy-prj-2", "error")
            deadline = time.monotonic() + 5
            while row().state == "queued" and time.monotonic() < deadline:  # a caller with the wrong project, often
                answer = asyncio.run(self.api.poll(self.api.PollRequest(id=job, expected_project_id="prj_" + "9" * 32)))
                self.assertEqual(answer.get("reason_code"), "project_scope_mismatch", answer)
                time.sleep(FAST / 4)
        self.assertEqual((row().state, row().reason_code), ("failed", "execution_failed"))

    def test_a_take_whose_poll_keeps_answering_an_error_is_asked_less_and_less_often(self) -> None:
        look = .3
        tries: list[float] = []

        async def cannot_publish(*args, **kwargs):  # e.g. its folder was removed: every poll answers an error
            tries.append(time.monotonic())
            raise RuntimeError("the take's folder is gone")
        # The longest wait is 2**2 intervals here (2**6 in the product).
        with mock.patch.multiple(self.api, create=True, _VT_LOOK_SECONDS=look, _VT_MISSES_MAX=2), \
                mock.patch.object(self.api, "_v4_deliver_ready", cannot_publish):
            job, prompt = self.lone_take("lt-err")
            self.engine_says(prompt, "success")
            self.assertTrue(self.wait_for(lambda: len(tries) >= 1, 5), "never asked")
            time.sleep(look * 16)
        gaps = [round(b - a, 2) for a, b in zip(tries, tries[1:])]
        print("ERROR_TRIES:", len(tries), "GAPS:", gaps)
        self.assertEqual(self.state(job), ("queued", None))
        self.assertGreaterEqual(len(tries), 3, "a take whose poll fails is given up")
        self.assertLessEqual(len(tries), 6, "a failure that stays is fetched again at the full pace")
        self.assertGreater(gaps[1], gaps[0], gaps)
        self.assertLess(max(gaps), look * 7, "the wait grows past its bound")
        asyncio.run(self.api.poll(self.api.PollRequest(id=job, expected_project_id=None)))  # works again: published
        self.assertEqual(self.state(job), ("ready", None))
        self.assertIsNone(self.api._vt_state()["misses"].get(job))

    def test_a_look_whose_answer_never_comes_is_cut_and_the_next_one_ends_the_take(self) -> None:
        job, prompt = self.lone_take("lt-slow")
        original = self.api.poll
        calls: list[str] = []

        async def first_answer_never_comes(request):
            calls.append(request.id)
            if len(calls) == 1:
                await asyncio.sleep(60)
            return await original(request)
        with mock.patch.object(self.api, "poll", first_answer_never_comes), \
                mock.patch.multiple(self.api, _VQ_STEP_SECONDS=FAST * 2):
            self.engine_says(prompt, "error")
            self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued", 8), "a look without an answer stops the watcher")
        self.assertEqual(self.state(job), ("failed", "execution_failed"))

    def test_a_ledger_that_cannot_be_read_keeps_the_watcher_looking(self) -> None:
        job, prompt = self.lone_take("lt-busy")
        self.forget()
        store, reads = self.api._comfy_store(), []
        real = store.active_rows

        def busy_twice(connection_id):
            reads.append(connection_id)
            if len(reads) <= 2:
                raise RuntimeError("database is locked")
            return real(connection_id)
        with mock.patch.object(store, "active_rows", busy_twice):
            self.api._vt_watch_start()
            self.engine_says(prompt, "error")
            self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "an unreadable ledger ended the watcher")
        self.assertEqual(self.state(job), ("failed", "execution_failed"))

    def test_no_watcher_starts_while_the_plugin_stops(self) -> None:
        job, prompt = self.lone_take("lt-stopping")
        self.fake_client.history_error = ConnectionRefusedError("engine gone")
        original = self.api._vq_stop_before_takes

        def starter_stops(timeout=10.0):  # a poll of the stopping starter names the open take meanwhile
            self.api._vt_watch_start()
            return original(timeout)
        with mock.patch.object(self.api, "_vq_stop_before_takes", starter_stops):
            self.api._vq_stop()
        self.assertIsNone(self.watcher())
        self.assertEqual(self.state(job), ("queued", None))

    def test_the_watcher_leaves_when_no_take_is_open_and_halts_with_the_plugin(self) -> None:
        job, prompt = self.lone_take("lt-leave")
        self.assertTrue(self.wait_for(lambda: self.watcher() is not None, 5), "no watcher for an open take")
        self.engine_says(prompt, "error")
        self.assertTrue(self.wait_for(lambda: self.state(job)[0] == "failed"))
        self.assertTrue(self.wait_for(lambda: self.watcher() is None, 5), "the watcher outlives the last open take")
        second, other = self.lone_take("lt-halt")
        self.fake_client.history_error = ConnectionRefusedError("engine gone")
        self.assertTrue(self.wait_for(lambda: self.watcher() is not None, 5))
        thread = self.watcher()
        self.api._vq_stop()  # plugin unload, a test's end
        self.assertFalse(thread.is_alive(), "the watcher outlives the plugin")
        self.assertEqual(self.state(second), ("queued", None))

    def test_stop_waits_for_the_watchers_final_ledger_read(self) -> None:
        reading, release = threading.Event(), threading.Event()
        original = self.api._vt_open
        readers = []

        def hold_second_read(store):
            readers.append(threading.current_thread())
            if len(readers) == 2:
                reading.set()
                release.wait(5)
            return original(store)

        with mock.patch.object(self.api, "_vt_open", hold_second_read):
            self.api._vt_watch_start()
            try:
                self.assertTrue(reading.wait(5), "the watcher did not recheck the empty ledger")
                thread = readers[-1]
                join = thread.join

                def finish_read_then_join(timeout=None):
                    release.set()
                    join(timeout)

                with mock.patch.object(thread, "join", finish_read_then_join):
                    self.api._vq_stop(timeout=2)
                    self.assertFalse(thread.is_alive(), "stop returned while the watcher was still reading")
            finally:
                release.set()
                if readers:
                    readers[0].join(5)

    def test_a_start_during_the_final_empty_read_keeps_one_watcher(self) -> None:
        reading, release = threading.Event(), threading.Event()
        store = self.api._comfy_store()
        original = self.api._vt_open
        readers = []
        job, project, prompt = "studio:" + "71" * 16, "prj_" + "72" * 16, "prompt-71"

        def hold_second_snapshot(ledger):
            rows = original(ledger)
            readers.append(threading.current_thread())
            if len(readers) == 2:
                reading.set()
                release.wait(5)
            return rows

        ops = SimpleNamespace(load_for_job=lambda row: "operation", recover_delivery_before_provider=lambda op, row: None,
                              release_terminal_without_output=lambda op, state: None)
        with mock.patch.object(self.api, "_vt_open", hold_second_snapshot), \
                mock.patch.object(self.api, "_private_ops", return_value=ops):
            self.api._vt_watch_start()
            try:
                self.assertTrue(reading.wait(5), "the watcher did not take its final empty snapshot")
                self.project_take(job, project, prompt)
                self.engine_says(prompt, "error")
                self.api._vt_watch_start()
                self.assertIs(self.watcher(), readers[0], "a second watcher started while the first was reading")
            finally:
                release.set()
            def failed():
                return store.get_scoped(studio_job_id=job, expected_project_id=project, field_present=True).state == "failed"

            self.assertTrue(self.wait_for(failed, 5), "the take opened after the last snapshot was not followed")

    def test_stop_times_out_during_a_read_and_can_be_called_by_the_watcher(self) -> None:
        reading, release, stopped = threading.Event(), threading.Event(), threading.Event()
        original = self.api._vt_open

        def hold_read(store):
            if not reading.is_set():
                reading.set()
                if release.wait(5):
                    self.api._vq_stop()
                    stopped.set()
            return original(store)

        with mock.patch.object(self.api, "_vt_open", hold_read):
            self.api._vt_watch_start()
            try:
                self.assertTrue(reading.wait(5), "the watcher did not start reading")
                thread = self.watcher()
                self.api._vq_stop(timeout=0.05)
                self.assertTrue(thread.is_alive(), "stop waited past its timeout for a blocked read")
            finally:
                release.set()
            self.assertTrue(stopped.wait(5), "the watcher could not stop itself")
            thread.join(5)
            self.assertFalse(thread.is_alive())

    def test_a_take_opened_while_the_watcher_leaves_is_followed(self) -> None:
        job, prompt = self.lone_take("lt-race")
        self.forget()  # no watcher runs; the take is open
        store, reads = self.api._comfy_store(), []
        real = store.active_rows

        def first_read_misses_it(connection_id):  # the watcher read before the submit wrote the row
            reads.append(connection_id)
            return [] if len(reads) == 1 else real(connection_id)
        with mock.patch.object(store, "active_rows", first_read_misses_it):
            getattr(self.api, "_vt_watch_start", lambda: None)()
            self.engine_says(prompt, "error")
            self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "a take opened meanwhile waits for a page")
        self.assertEqual(self.state(job), ("failed", "execution_failed"))

    def test_a_watcher_of_a_replaced_ledger_leaves_and_never_touches_the_new_one(self) -> None:
        job, prompt = self.lone_take("lt-swap")
        self.fake_client.history_error = ConnectionRefusedError("engine gone")
        self.assertTrue(self.wait_for(lambda: self.watcher() is not None, 5))
        thread = self.watcher()
        old = self.api._comfy_job_store
        self.api._comfy_job_store = self.api._comfy_job_store_module.JobStore(Path(self.temp_dir.name) / "other.sqlite3")
        self.addCleanup(self.api._comfy_job_store.close)
        self.assertTrue(self.wait_for(lambda: not thread.is_alive(), 5), "a watcher of a replaced ledger stays")
        self.api._comfy_job_store.close()
        self.api._comfy_job_store = old

    def test_a_watcher_that_looks_in_time_is_not_replaced(self) -> None:
        job, prompt = self.lone_take("lt-alive")
        self.fake_client.history_error = ConnectionRefusedError("engine gone")
        with mock.patch.multiple(self.api, create=True, _VT_HUNG_SECONDS=FAST * 10):
            self.assertTrue(self.wait_for(lambda: self.watcher() is not None, 5))
            thread = self.watcher()
            for _ in range(30):  # well past the bound: every start finds the same watcher looking
                time.sleep(FAST / 2)
                self.api._vt_watch_start()
                self.assertIs(self.watcher(), thread)

    def test_a_look_that_hangs_does_not_stop_the_looking(self) -> None:
        job, prompt = self.lone_take("lt-hang")
        entered, release = threading.Event(), threading.Event()
        original = self.api.poll
        hung: list[str] = []

        async def first_look_hangs(request):
            if not hung:
                hung.append(request.id)
                entered.set()
                release.wait(30)  # synchronous: the watcher's loop and thread are stuck in this look
            return await original(request)
        with mock.patch.object(self.api, "poll", first_look_hangs), \
                mock.patch.multiple(self.api, create=True, _VT_HUNG_SECONDS=FAST * 3):
            try:
                self.assertTrue(entered.wait(5), "the watcher never looked")
                old = self.watcher()
                time.sleep(FAST * 4)
                getattr(self.api, "_vt_watch_start", lambda: None)()  # what the next submit, poll or start does
                new = self.watcher()
                self.assertIsNotNone(new)
                self.assertIsNot(new, old, "a hung watcher is kept")
                self.assertTrue(self.wait_for(lambda: self.history_reads(prompt) >= 1, 5), "the new watcher never asks")
            finally:
                release.set()
            old.join(5)
            self.assertFalse(old.is_alive(), "the replaced watcher does not leave when its look returns")
            self.assertIs(self.watcher(), new, "the replaced watcher took the new one's place")
            self.engine_says(prompt, "error")
            self.assertTrue(self.wait_for(lambda: self.state(job)[0] == "failed", 5), "a hung look stopped the watcher")


class BookkeepingTests(_Watch):
    """What the watcher notes (looks, misses) is written by other threads too: a poll's answer on a request's thread, the
    late look of a replaced watcher. Neither a change made meanwhile nor any other error in a round ends the watcher."""

    def test_a_take_is_followed_to_its_end_while_other_threads_change_the_misses_the_watcher_reads(self) -> None:
        job, prompt = self.lone_take("lt-misses")
        self.forget()  # no watcher runs; the take is open
        state, other = self.api._vt_state(), "studio:" + "0e" * 16
        self.addCleanup(lambda: (state["looks"].pop(other, None), state["misses"].pop(other, None)))
        writes: list[str] = []

        def another_thread_writes() -> None:
            misses = state["misses"]
            if other in misses:  # a page's poll gets an answer about the other take
                self.api._vt_answered(other, {"details": {"id": other, "status": "ready"}})
                writes.append("answer")
            else:  # the late look of a replaced watcher counts a miss for the other take
                misses[other] = misses.get(other, 0) + 1
                writes.append("miss")

        class Row:
            """A ledger row whose id, when the watcher reads it, halts the watcher until another thread has written."""

            def __init__(self, row) -> None:
                self._row = row

            def __getattr__(self, name):
                if name == "studio_job_id":
                    writer = threading.Thread(target=another_thread_writes)
                    writer.start()
                    writer.join()
                return getattr(self._row, name)
        store = self.api._comfy_store()
        real = store.active_rows

        def rows_the_watcher_reads(connection_id):
            rows = real(connection_id)
            return [Row(row) for row in rows] if threading.current_thread().name == "fs-video-takes" else rows
        with mock.patch.object(store, "active_rows", rows_the_watcher_reads):
            self.api._vt_watch_start()
            self.engine_says(prompt, "error")
            self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "a change meanwhile ended the watcher")
        print("OTHER_THREAD_WRITES:", len(writes), sorted(set(writes)))
        self.assertEqual(self.state(job), ("failed", "execution_failed"))
        self.assertEqual(sorted(set(writes)), ["answer", "miss"])

    def test_a_round_whose_bookkeeping_fails_is_done_again_at_the_watchers_pace(self) -> None:
        job, prompt = self.lone_take("lt-books")
        self.forget()  # no watcher runs; the take is open
        state, failing = self.api._vt_state(), [True]

        class Misses(dict):
            """The watcher's misses; while failing, reading one fails as a change by another thread can make it fail."""

            def get(self, key, default=None):
                if failing[0]:
                    raise RuntimeError("dictionary changed size during iteration")
                return super().get(key, default)
        original = state["misses"]
        state["misses"] = Misses()
        self.addCleanup(state.__setitem__, "misses", original)
        store, reads = self.api._comfy_store(), []
        real = store.active_rows

        def counted(connection_id):  # the watcher's ledger reads, one per round
            if threading.current_thread().name == "fs-video-takes":
                reads.append(connection_id)
            return real(connection_id)
        window = FAST * 10
        with mock.patch.object(store, "active_rows", counted):
            self.api._vt_watch_start()
            self.engine_says(prompt, "error")
            time.sleep(window)
            rounds, thread = len(reads), self.watcher()
            print("FAILED_ROUNDS:", rounds, "in", window, "s at", FAST, "s")
            self.assertIsNotNone(thread, "a round that failed ended the watcher")
            self.assertEqual(self.state(job), ("queued", None))  # no round got as far as asking
            self.assertGreaterEqual(rounds, 3, "a round that failed is not done again")
            self.assertLessEqual(rounds, window / FAST + 2, "a round that failed is done again at once")
            failing[0] = False
            self.assertTrue(self.wait_for(lambda: self.state(job)[0] != "queued"), "the take is not followed after it")
        self.assertEqual(self.state(job), ("failed", "execution_failed"))


def test_the_page_reads_a_take_past_its_cap_once_when_it_opens():
    """The page side: checks/long-take-once.cjs runs the real useShootJobs ticker (a reload, a hidden window, the cap)."""
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([node_executable() or "node", str(root / "checks" / "long-take-once.cjs")], cwd=root,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_an_event_during_the_pages_read_of_a_take_is_read_once_after_it():
    """The page side: checks/take-event-during-read.cjs runs the real useShootJobs with held answers (the review's case:
    the one read after a reopen past the cap, a published event during it, then the older running answer)."""
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([node_executable() or "node", str(root / "checks" / "take-event-during-read.cjs")], cwd=root,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
