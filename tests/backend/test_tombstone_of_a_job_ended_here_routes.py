"""A job a cancel ended here because its engine was gone has its prompt stopped there once that engine answers again.

Hermes tier: the real routes on the plugin's own modules. A video take of the line (Contract 4), a Contract-3 take and an
image job are posted to engine A; A goes away (its port closed) and B is saved as the address; the cancel ends the job
here (#56) and keeps a tombstone. A comes back on the same port with the prompt still there, and the tombstone watcher
asks A, and only A, to stop exactly that prompt. The video jobs' ComfyUI client is the fake of the line tests, noting
the address a real client would ask; the stop itself and the gone check reach stand-in engines on 127.0.0.1 for real
(test_tombstone_of_a_job_ended_here.py, the stop and the image coordinator in the core tier).
"""
from __future__ import annotations

import asyncio
import os
import secrets
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import tests.backend.test_image_job_truth as _truth
import tests.backend.test_routes as _routes_tests
import tests.backend.test_w46_queue_video_line as _line
from tests.backend.test_tombstone_of_a_job_ended_here import _Comfy

run_async = _routes_tests.run_async
FAST = 0.1  # the watcher's interval in these tests (15 s in the product)


def _move_to(api, origin: str) -> None:
    """What saving another address in the settings does: the setting changes and kept answers go."""
    os.environ["FILM_SUITE_COMFY_URL"] = origin
    api._comfy_endpoint_module.forget()


def _wait_for(check, seconds: float = 20.0) -> bool:
    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        time.sleep(0.05)
    return bool(check())


class _Engines:
    """Stand-in engines A and B (B saved as the address once A is gone) and A back on its own port."""

    def comfy(self, name: str, port: int = 0, **kwargs) -> _Comfy:
        one = _Comfy(name, port, **kwargs)
        self.addCleanup(one.close)
        return one

    def a_back(self, *, waiting=(), running=(), jobs_api: bool | int = True) -> _Comfy:
        """The same engine back on A's port, with these prompts waiting and running."""
        back = self.comfy("a", self.a.port, jobs_api=jobs_api)
        back.waiting, back.running = list(waiting), list(running)
        return back

    def tombs(self) -> list[tuple[str, str]]:
        return getattr(self.api, "_vq_ended_live", lambda: [])()

    def look(self) -> None:
        """One look of the tombstone watcher at the tombstones of jobs ended here."""
        self.api._vq_ended_pass()

    def watcher(self):
        return self.api._vq_tomb_watcher()

    def fast_watcher(self):
        return mock.patch.multiple(self.api, _VQ_TOMB_WATCH_SECONDS=FAST, _VQ_TOMB_LOOK_SECONDS=0.05)

    def two_looks_at_once(self) -> list[BaseException]:
        """Two looks at once, as by two processes on one Hermes home: each has read the tombstones before either goes
        on. Answers what they raised."""
        read, both, errors = self.api._vq_ended_live, threading.Barrier(2), []

        def read_together() -> list[tuple[str, str]]:
            tombs = read()
            if threading.current_thread().name.startswith("look-"):
                both.wait(5.0)
            return tombs

        def one_process() -> None:
            try:
                self.look()
            except BaseException as exc:  # noqa: BLE001 - reported to the caller
                errors.append(exc)
        with mock.patch.object(self.api, "_vq_ended_live", read_together):
            looks = [threading.Thread(target=one_process, name=f"look-{n}") for n in (1, 2)]
            for look in looks:
                look.start()
            for look in looks:
                look.join(15)
        return errors

    def claimed(self, prompt_id: str, at: float | None) -> None:
        """A look's claim on the tombstone of ``prompt_id``, made at ``at`` (by another process)."""
        self.api._vq_tomb_exec("UPDATE engine_tombstones SET claimed_at = ? WHERE prompt_id = ?", (at, prompt_id))

    def claim_of(self, prompt_id: str) -> float | None:
        connection = sqlite3.connect(self.api._vq_path())  # closed here: Windows keeps an open file from being removed
        try:
            row = connection.execute("SELECT claimed_at FROM engine_tombstones WHERE prompt_id = ?", (prompt_id,))
            return row.fetchone()[0]
        finally:
            connection.close()

    def ended_here_unwatched(self, studio_id: str) -> str:
        """As ended_here, with no watcher started: only the looks of the test ask the engine."""
        with mock.patch.object(self.api, "_vq_tomb_watch_start", lambda: None):
            return self.ended_here(studio_id)


class _TakeFixture(_Engines, _line.LineRouteFixture):
    """The line fixture; its fake client answers as a real one would at the address it asks: the client error of a
    refused connection at a gone A, its fixtures elsewhere. The gone check asks the stand-ins for real."""

    _comfy_submit = _routes_tests.ComfyLifecycleRouteTests._comfy_submit  # a Contract-3 take

    def setUp(self) -> None:
        self.a_is = "up"
        self.a, self.b = self.comfy("a"), self.comfy("b")
        env = mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": self.a.origin})
        env.start()
        self.addCleanup(env.stop)
        super().setUp()
        endpoint = self.api._comfy_endpoint_module
        endpoint.forget()
        self.addCleanup(endpoint.forget)
        error = self.api._comfy_client_module.ComfyClientError
        self.a_is, self.asked = "up", []
        for name in ("submit", "history", "queue", "recent_history", "cancel_prompt"):
            original = getattr(self.fake_client, name)

            async def call(*args, _name=name, _original=original, **kwargs):
                self.asked.append((_name, endpoint.job_origin(), args))
                if endpoint.job_origin() == self.a.origin and self.a_is == "gone":
                    raise error("ComfyUI unreachable: [Errno 111] Connection refused", reason_code="unreachable")
                return await _original(*args, **kwargs)
            setattr(self.fake_client, name, call)

    def sent(self) -> tuple[str, str]:
        """A take of the line sent to A (its prompt id) and a second one waiting behind it."""
        first = self.submit(f"tomb-{secrets.token_hex(4)}")["details"]["id"]
        self.step()
        second = self.submit(f"tomb-{secrets.token_hex(4)}", seed=2)["details"]["id"]
        self.assertEqual((self.ledger(first).state, self.api._vq_get(second)["state"]), ("queued", "waiting"))
        self.assertEqual(self.api._comfy_store().engine_of(first), self.a.origin)
        return first, second

    def a_gone(self, *, saved_b: bool = True) -> None:
        self.a_is = "gone"
        self.a.close()
        if saved_b:
            _move_to(self.api, self.b.origin)

    def cancel(self, studio_id: str) -> dict:
        return run_async(self.api.cancel(self.api.CancelRequest(id=studio_id, expected_project_id=None)))

    def ended_here(self, studio_id: str) -> str:
        """Cancel a job whose engine A is gone: it ends here and keeps its tombstone. Answers its prompt id."""
        prompt_id = self.ledger(studio_id).provider_job_id
        cancelled = self.cancel(studio_id)
        self.assertEqual((cancelled["details"]["status"], cancelled["reason_code"]), ("cancelled", "unreachable"), cancelled)
        self.assertEqual(self.tombs(), [(self.a.origin, prompt_id)])
        return prompt_id


class TakeTombstoneTests(_TakeFixture):
    def test_a_take_ended_here_has_its_prompt_stopped_once_its_engine_answers_again(self) -> None:
        # The review's case: A takes the take, B is saved, A's port is closed during the cancel and A comes back with
        # the prompt still queued.
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        self.look()  # A does not answer yet: nothing is decided, the tombstone stays
        self.assertEqual(self.tombs(), [(self.a.origin, prompt_id)])
        a = self.a_back(waiting=[prompt_id, "other-2"], running=["other-1"])
        self.look()
        self.assertEqual(a.asked(), [("POST", f"/api/jobs/{prompt_id}/cancel")])
        self.assertEqual((a.waiting, a.running), (["other-2"], ["other-1"]))  # other work on A stays as it was
        self.assertEqual(self.tombs(), [])
        self.look()
        self.assertEqual(len(a.requests), 1)  # the tombstone ended with A's answer
        self.assertEqual(self.b.requests, [])  # the address in use is never asked for it

    def test_a_running_take_ended_here_is_stopped_and_no_other_prompt_is(self) -> None:
        first, _second = self.sent()
        self.fake_client.queue_result["queue_running"] = [[1, self.ledger(first).provider_job_id, {}, {}, []]]
        polled = run_async(self.api.poll(self.api.PollRequest(id=first, expected_project_id=None)))
        self.assertEqual(polled["details"]["status"], "running", polled)
        self.a_gone()
        prompt_id = self.ended_here(first)
        a = self.a_back(running=[prompt_id], waiting=["other-1"])
        self.look()
        self.assertEqual(a.asked(), [("POST", f"/api/jobs/{prompt_id}/cancel")])
        self.assertEqual((a.running, a.waiting, self.tombs()), ([], ["other-1"], []))

    def test_a_contract3_take_ended_here_has_its_prompt_stopped_too(self) -> None:
        studio_id = self._comfy_submit(client_request_id="tomb-c3")["details"]["id"]
        self.assertEqual(self.api._comfy_store().engine_of(studio_id), self.a.origin)
        self.a_gone()
        prompt_id = self.ended_here(studio_id)
        a = self.a_back(waiting=[prompt_id])
        self.look()
        self.assertEqual((a.asked(), a.waiting, self.tombs()), ([("POST", f"/api/jobs/{prompt_id}/cancel")], [], []))
        self.assertEqual(self.b.requests, [])

    def test_the_next_take_is_another_prompt_and_never_touched(self) -> None:
        # The line goes on with its next take; with A saved again it goes to A as well. Only the ended take's prompt
        # is stopped there.
        first, second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        a = self.a_back(waiting=[prompt_id])
        self.a_is = "up"
        _move_to(self.api, self.a.origin)
        self.step()
        self.assertEqual(self.api._vq_get(second)["state"], "started")
        next_prompt = self.ledger(second).provider_job_id
        self.assertNotEqual(next_prompt, prompt_id)
        self.assertEqual(self.api._comfy_store().engine_of(second), self.a.origin)
        a.running = [next_prompt]
        self.look()
        self.assertEqual(a.asked(), [("POST", f"/api/jobs/{prompt_id}/cancel")])
        self.assertEqual((a.running, a.waiting, self.tombs()), ([next_prompt], [], []))

    def test_an_engine_that_started_anew_without_the_prompt_ends_it_with_one_request(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        a = self.a_back(running=["other-1"])
        self.look()
        self.assertEqual((a.asked(), a.running, self.tombs()), ([("POST", f"/api/jobs/{prompt_id}/cancel")], ["other-1"], []))

    def test_an_engine_without_the_jobs_endpoint_has_the_waiting_prompt_deleted_and_nothing_interrupted(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        a = self.a_back(waiting=[prompt_id], running=["other-1"], jobs_api=404)
        self.look()
        self.assertEqual(a.asked(), [("POST", f"/api/jobs/{prompt_id}/cancel"), ("GET", "/queue"), ("POST", "/queue")])
        self.assertEqual((a.waiting, a.running, self.tombs()), ([], ["other-1"], []))

    def test_an_engine_without_the_jobs_endpoint_never_gets_a_running_interrupt(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        a = self.a_back(running=[prompt_id], waiting=["other-1"], jobs_api=405)
        self.look()
        self.assertEqual(a.asked(), [("POST", f"/api/jobs/{prompt_id}/cancel"), ("GET", "/queue")])
        self.assertEqual((a.running, a.waiting, self.tombs()), ([prompt_id], ["other-1"], []))

    def test_a_tombstone_ends_after_a_day_without_asking_its_engine(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        self.api._vq_tomb_exec("UPDATE engine_tombstones SET ended_at = ?", (time.time() - self.api._VQ_TOMB_KEEP_SECONDS - 1,))
        a = self.a_back(waiting=[prompt_id])
        self.look()
        self.assertEqual((a.requests, a.waiting, self.tombs()), ([], [prompt_id], []))

    def test_two_processes_that_read_one_tombstone_at_once_send_one_stop(self) -> None:
        # Both read the tombstone before either asks: the look that claims it asks, the other leaves it to that look.
        # Other work on the engine is never touched.
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here_unwatched(first)
        a = self.a_back(waiting=[prompt_id], running=["other-1"])
        self.assertEqual(self.two_looks_at_once(), [])
        self.assertEqual(a.asked(), [("POST", f"/api/jobs/{prompt_id}/cancel")])
        self.assertEqual((a.waiting, a.running, self.tombs()), ([], ["other-1"], []))

    def test_two_processes_send_one_queue_read_and_no_global_interrupt(self) -> None:
        # Both looks read the tombstone at once. The engine briefly waits for a second queue read, which must not come.
        # A legacy interrupt would stop whichever prompt is running, so neither look may send one.
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here_unwatched(first)
        a = self.a_back(running=[prompt_id], waiting=["other-1"], jobs_api=404)
        reads, stopped = threading.Barrier(2), []

        def hold_a_queue_read(method: str, path: str) -> None:
            if (method, path) == ("GET", "/queue"):
                try:
                    reads.wait(1.0)
                except threading.BrokenBarrierError:  # one read only: it goes on alone
                    pass

        def interrupt_whatever_runs(handler) -> None:
            stopped.extend(a.running)
            a.running, a.waiting = a.waiting[:1], a.waiting[1:]
            handler._send(200, b"")
        a.on_request, a.interrupt_reply = hold_a_queue_read, interrupt_whatever_runs
        self.assertEqual(self.two_looks_at_once(), [])
        self.assertEqual(a.asked(), [("POST", f"/api/jobs/{prompt_id}/cancel"), ("GET", "/queue")])
        self.assertEqual(stopped, [])
        self.assertEqual((a.running, a.waiting, self.tombs()), ([prompt_id], ["other-1"], []))

    def test_a_claim_under_way_is_left_and_one_left_behind_is_taken(self) -> None:
        # A tombstone another process claimed for its look is left to that look. A claim older than
        # _VQ_ENDED_CLAIM_SECONDS was left by a process that ended during its look, and one dated as far ahead was made
        # before the clock was set back: the next look takes either and stops the prompt.
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here_unwatched(first)
        with mock.patch.object(self.api, "_vq_tomb_watch_start", lambda: None):
            self.api._vq_ended_keep(self.a.origin, "other-ended")  # a second job ended here on the same engine
        a = self.a_back(waiting=[prompt_id, "other-ended", "other-1"])
        claim, now = self.api._VQ_ENDED_CLAIM_SECONDS, time.time()
        self.claimed(prompt_id, now - claim + 30)  # a look under way
        self.claimed("other-ended", now - claim - 1)  # left behind
        self.look()
        self.assertEqual((a.asked(), self.tombs()), ([("POST", "/api/jobs/other-ended/cancel")], [(self.a.origin, prompt_id)]))
        self.claimed(prompt_id, time.time() + claim + 30)  # made before the clock was set back
        self.look()
        self.assertEqual((a.asked()[1:], a.waiting, self.tombs()), ([("POST", f"/api/jobs/{prompt_id}/cancel")], ["other-1"], []))

    def test_a_look_gives_back_only_its_own_claim(self) -> None:
        # The engine gave no answer, or the ask raised: the claim is given back, so the next look of any process asks
        # at once. A look whose claim another process took meanwhile (its ask outlived the claim) leaves that process's
        # claim as it is.
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here_unwatched(first)
        a = self.a_back(waiting=[prompt_id])
        a.reply = 500
        self.look()
        self.assertEqual((len(a.requests), self.claim_of(prompt_id)), (1, None))

        def raises(engine: str, prompt: str) -> bool:
            raise RuntimeError("the ask failed")
        with mock.patch.object(self.api._comfy_endpoint_module, "stop_prompt", raises):
            self.look()
        self.assertEqual((len(a.requests), self.claim_of(prompt_id)), (1, None))
        taken = time.time() + 1.0
        stop = self.api._comfy_endpoint_module.stop_prompt

        def taken_meanwhile(engine: str, prompt: str) -> bool:
            answered = stop(engine, prompt)
            self.claimed(prompt, taken)
            return answered
        with mock.patch.object(self.api._comfy_endpoint_module, "stop_prompt", taken_meanwhile):
            self.look()
        self.assertEqual((len(a.requests), self.claim_of(prompt_id), self.tombs()), (2, taken, [(self.a.origin, prompt_id)]))

    def test_a_late_answer_does_not_remove_the_new_watchers_claim(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here_unwatched(first)
        a = self.a_back(waiting=[prompt_id])
        takeover = time.time() + 1.0

        def new_owner_then_answer(handler) -> None:
            self.claimed(prompt_id, takeover)  # another watcher owns the lease when the reply arrives
            handler._json({"cancelled": False})

        a.reply = new_owner_then_answer
        self.look()
        self.assertEqual(self.tombs(), [(a.origin, prompt_id)])
        self.assertEqual(self.claim_of(prompt_id), takeover)
        self.assertEqual(a.asked(), [("POST", f"/api/jobs/{prompt_id}/cancel")])

    def test_a_tombstone_outlives_a_restart_and_the_start_looks_for_it(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        self.api._vq_stop()  # the process ends
        store = self.api._comfy_job_store_module.JobStore(self.api._comfy_store().path)  # a new process, same files
        self.addCleanup(store.close)
        self.api._comfy_job_store = store
        a = self.a_back(waiting=[prompt_id])
        with self.fast_watcher():
            self.api._vq_on_startup()
            self.assertTrue(_wait_for(lambda: a.waiting == []), a.asked())
            self.assertTrue(_wait_for(lambda: self.watcher() is None), "the watcher ends with the last tombstone")
        self.assertEqual((a.asked(), self.tombs()), ([("POST", f"/api/jobs/{prompt_id}/cancel")], []))

    def test_the_watcher_alone_stops_it_and_then_ends(self) -> None:
        with self.fast_watcher():
            first, _second = self.sent()
            self.a_gone()
            prompt_id = self.ended_here(first)
            self.assertIsNotNone(self.watcher(), "the tombstone starts the watcher")
            time.sleep(4 * FAST)
            self.assertIsNotNone(self.watcher(), "an engine that does not answer keeps it looking")
            a = self.a_back(waiting=[prompt_id])
            self.assertTrue(_wait_for(lambda: a.waiting == []), a.asked())
            self.assertTrue(_wait_for(lambda: self.watcher() is None), "the watcher ends with the last tombstone")
        self.assertEqual((a.asked(), self.tombs()), ([("POST", f"/api/jobs/{prompt_id}/cancel")], []))

    def test_an_error_in_a_look_leaves_the_watcher_looking(self) -> None:
        # The store is busy at one look (the line's mutex is taken with a bound and then raises): the watcher looks
        # again at its next interval, for these tombstones and for the given-up takes' late copies alike.
        first, _second = self.sent()
        self.a_gone()
        with mock.patch.object(self.api, "_vq_tomb_watch_start", lambda: None):
            prompt_id = self.ended_here(first)
        look, looks = self.api._vq_ended_pass, []

        def busy_once() -> None:
            looks.append(1)
            if len(looks) == 1:
                raise sqlite3.OperationalError("the take line is busy")
            look()
        a = self.a_back(waiting=[prompt_id])
        with self.fast_watcher(), mock.patch.object(self.api, "_vq_ended_pass", busy_once):
            self.api._vq_tomb_watch_start()
            self.assertTrue(_wait_for(lambda: a.waiting == [], 10.0), (looks, a.asked()))
            self.assertTrue(_wait_for(lambda: self.watcher() is None), "the watcher ends with the last tombstone")
        self.assertEqual((len(looks) >= 2, self.tombs()), (True, []))

    def test_a_request_never_asks_that_engine(self) -> None:
        # The engine was gone when the tombstone was written; asking it can take the whole timeout, so a poll or the
        # Jobs list never does: only the watcher does.
        first, second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        self.api._vq_stop()
        a = self.a_back(waiting=[prompt_id])
        run_async(self.api._vq_engine_pass())
        self.api._vq_engine_pass_sync()
        run_async(self.api.poll(self.api.PollRequest(id=second, expected_project_id=None)))
        self.api._video_jobs_for_scope(None, 50)
        self.assertEqual((a.requests, self.tombs()), ([], [(self.a.origin, prompt_id)]))

    def _unchanged(self, studio_id: str) -> None:
        """One engine, never another address: it goes away during the cancel and comes back. The cancel is refused and
        the job waits, as before; nothing is kept, so the engine gets no request it did not get before and no look of
        the watcher sends one. The second cancel reaches it."""
        prompt_id = self.ledger(studio_id).provider_job_id
        self.asked.clear()
        self.a_gone(saved_b=False)
        self.assertIn("error", self.cancel(studio_id))
        self.assertIn(self.ledger(studio_id).state, ("queued", "running"))
        a = self.a_back(waiting=[prompt_id])
        self.a_is = "up"
        getattr(self.api, "_vq_ended_pass", lambda: None)()
        self.assertEqual((self.tombs(), self.watcher()), ([], None))
        self.assertEqual(self.cancel(studio_id)["details"]["status"], "cancelled")
        self.assertEqual(self.asked, [("cancel_prompt", self.a.origin, (prompt_id,))] * 2)
        self.assertEqual((a.requests, self.a.requests, self.b.requests), ([], [], []))
        connection = sqlite3.connect(self.api._vq_path())  # closed here: Windows keeps an open file from being removed
        try:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            connection.close()
        self.assertNotIn("engine_tombstones", tables)

    def test_with_the_address_unchanged_a_takes_requests_are_those_of_before(self) -> None:
        first, _second = self.sent()
        self._unchanged(first)

    def test_with_the_address_unchanged_a_contract3_takes_requests_are_those_of_before(self) -> None:
        self._unchanged(self._comfy_submit(client_request_id="tomb-same-c3")["details"]["id"])


    def test_one_look_waits_for_an_engine_without_an_answer_once(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        prompt_id = self.ended_here(first)
        self.api._vq_ended_keep(self.a.origin, "other-ended")  # a second job ended here on the same engine
        a = self.a_back(waiting=[prompt_id, "other-ended"])
        a.reply = 500  # it answers, but not that the prompt is stopped
        self.look()
        self.assertEqual(len(a.requests), 1)  # its other tombstone waits for the next look
        a.reply = None
        self.look()
        self.assertEqual((len(a.requests), a.waiting, self.tombs()), (3, [], []))

    def test_looking_creates_no_store_when_no_job_was_ended_here(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = self.api._comfy_job_store_module.JobStore(Path(folder.name) / "jobs.sqlite3")
        self.addCleanup(store.close)
        self.api._comfy_job_store = store
        self.assertFalse(self.api._vq_path().exists())
        self.assertEqual((self.tombs(), self.api._vq_tomb_maybe(), self.api._vq_ended_any()), ([], False, False))
        self.assertFalse(self.api._vq_path().exists())

    def test_a_tombstone_written_while_the_watcher_leaves_is_still_looked_for(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        with mock.patch.object(self.api, "_vq_tomb_watch_start", lambda: None):
            prompt_id = self.ended_here(first)
        a = self.a_back(waiting=[prompt_id])
        real, seen = self.api._vq_ended_live, []

        def late():  # the watcher's own check reads the store just before the tombstone is there
            seen.append(1)
            return [] if len(seen) == 1 else real()
        with self.fast_watcher(), mock.patch.object(self.api, "_vq_ended_live", late):
            self.api._vq_tomb_watch_start()
            self.assertTrue(_wait_for(lambda: a.waiting == []), a.asked())
            self.assertTrue(_wait_for(lambda: self.watcher() is None))
        self.assertEqual(self.tombs(), [])


class TakeTombstoneRaceTests(_TakeFixture):
    def test_a_cancel_whose_engine_answers_its_check_ends_nothing_and_keeps_no_tombstone(self) -> None:
        # A came back between the refused cancel and the check: it answers, so it is not gone; the cancel is refused as
        # before and a later cancel reaches it.
        first, _second = self.sent()
        self.a_is = "gone"  # the cancel finds no connection
        _move_to(self.api, self.b.origin)
        self.assertEqual(self.cancel(first).get("error"), "Comfy cancellation failed: Provider unavailable")
        self.assertEqual((self.ledger(first).state, self.tombs()), ("queued", []))
        self.assertEqual(self.a.asked(), [("GET", "/system_stats")])
        self.assertIsNone(self.watcher())

    def test_a_take_its_poll_moved_while_the_cancel_found_its_engine_gone_keeps_no_tombstone(self) -> None:
        # A poll at the engine back for a moment moved the take on while the cancel decided it was gone: the cancel's
        # end does not happen, and no tombstone is kept for a take that was not ended here.
        first, _second = self.sent()
        self.a_gone()
        store, gone = self.api._comfy_store(), self.api._comfy_endpoint_module.engine_gone

        def moved_meanwhile(engine, *args, **kwargs):
            store.transition_scoped(studio_job_id=first, expected_project_id=None, allowed_from=("queued",), new_status="running")
            return gone(engine, *args, **kwargs)
        with mock.patch.object(self.api._comfy_endpoint_module, "engine_gone", moved_meanwhile):
            answer = self.cancel(first)
        self.assertIn("error", answer)
        self.assertEqual((self.ledger(first).state, self.tombs()), ("running", []))

    def test_a_tombstone_that_cannot_be_written_never_fails_the_cancel(self) -> None:
        first, second = self.sent()
        self.a_gone()

        def busy(*_args, **_kwargs):
            raise sqlite3.OperationalError("database is locked")
        with mock.patch.object(self.api, "_vq_tomb_connect", busy):
            cancelled = self.cancel(first)
        self.assertEqual((cancelled["details"]["status"], cancelled["reason_code"]), ("cancelled", "unreachable"), cancelled)
        self.assertIn("reason_text", cancelled)
        self.assertEqual(self.tombs(), [])
        self.step()
        self.assertEqual(self.api._vq_get(second)["state"], "started")  # the line goes on


    def _ended_here_while_the_store_is_busy(self, studio_id: str) -> None:
        """Cancel a job whose engine is gone while the tombstone's store is busy until the request's own event loop frees
        it: the tombstone waits for the store off that loop (other requests go on meanwhile), then it is kept."""
        prompt_id = self.ledger(studio_id).provider_job_id
        keep, entered, freed, loop_ran_on = self.api._vq_ended_keep, threading.Event(), threading.Event(), []

        def busy_store(engine, prompt) -> None:
            entered.set()
            loop_ran_on.append(freed.wait(5.0))
            keep(engine, prompt)

        async def cancel_while_busy() -> dict:
            async def free_when_waited_for() -> None:
                while not entered.is_set():
                    await asyncio.sleep(0.01)
                freed.set()
            freeing = asyncio.ensure_future(free_when_waited_for())
            try:
                return await self.api.cancel(self.api.CancelRequest(id=studio_id, expected_project_id=None))
            finally:
                freeing.cancel()
        with mock.patch.object(self.api, "_vq_ended_keep", busy_store):
            cancelled = asyncio.run(cancel_while_busy())
        self.assertEqual((cancelled["details"]["status"], cancelled["reason_code"]), ("cancelled", "unreachable"), cancelled)
        self.assertEqual((loop_ran_on, self.tombs()), ([True], [(self.a.origin, prompt_id)]))

    def test_a_take_ended_here_waits_for_a_busy_store_off_the_event_loop(self) -> None:
        first, _second = self.sent()
        self.a_gone()
        self._ended_here_while_the_store_is_busy(first)

    def test_a_contract3_take_ended_here_waits_for_a_busy_store_off_the_event_loop(self) -> None:
        studio_id = self._comfy_submit(client_request_id="tomb-busy-c3")["details"]["id"]
        self.a_gone()
        self._ended_here_while_the_store_is_busy(studio_id)

    def test_a_cancel_stopped_while_it_keeps_the_tombstone_has_released_the_take_already(self) -> None:
        # The request can be cancelled while it waits for the tombstone's store (a client that went away): the take's
        # delivery is released before that wait, so the line is never left holding it.
        first, _second = self.sent()
        self.a_gone()
        ops = type(self.api._private_ops())

        def interrupted(*_args):
            raise asyncio.CancelledError()
        with mock.patch.object(ops, "release_terminal_without_output", autospec=True,
                               side_effect=ops.release_terminal_without_output) as released, \
                mock.patch.object(self.api, "_vq_ended_keep", interrupted):
            with self.assertRaises(asyncio.CancelledError):
                run_async(self.api._cancel_route_before_line(self.api.CancelRequest(id=first, expected_project_id=None)))
        self.assertEqual([call.args[-1] for call in released.call_args_list], ["cancelled"])
        self.assertEqual((self.ledger(first).state, self.ledger(first).reason_code), ("cancelled", "unreachable"))

class ImageTombstoneTests(_Engines, unittest.TestCase):
    """The image job truth fixture (real root and ledger, the provider adapter's submit and poll and the client's cancel
    faked): the job's address is the stand-in A's, and the cancel's answer is that of a gone A."""

    setUpClass = classmethod(_truth.JobTruthTests.setUpClass.__func__)
    post, handoff, ledger = _truth.JobTruthTests.post, _truth.JobTruthTests.handoff, _truth.JobTruthTests.ledger
    image_cancel = _truth.JobTruthTests.cancel

    def setUp(self) -> None:
        self.a, self.b = self.comfy("a"), self.comfy("b")
        env = mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": self.a.origin})
        env.start()
        self.addCleanup(env.stop)
        _truth.JobTruthTests.setUp(self)
        # The live preview follows the address in use; its reader would open a socket at B, which these tests keep silent.
        reader = mock.patch.object(self.api._IMAGE_PREVIEW_HUB, "ensure_started", return_value=None)
        reader.start()
        self.addCleanup(reader.stop)
        endpoint = self.api._comfy_endpoint_module
        endpoint.forget()
        self.addCleanup(endpoint.forget)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = self.api._comfy_job_store_module.JobStore(Path(folder.name) / "jobs.sqlite3")  # the tombstones live beside it
        before = self.api._comfy_job_store
        self.api._comfy_job_store = None  # an image session opened no video ledger yet; a tombstone opens it (here: store)

        def opened():
            self.api._comfy_job_store = self.api._comfy_job_store or store
            return self.api._comfy_job_store
        patch = mock.patch.object(self.api, "_comfy_store", opened)
        patch.start()

        def restore() -> None:
            self.api._vq_stop()
            patch.stop()
            self.api._comfy_job_store = before
            store.close()
        self.addCleanup(restore)

    def submitted(self) -> tuple[str, str]:
        job_id, prompt_id = _truth.JobTruthTests.ghost(self)
        self.assertEqual(self.handoff(self.scope).producer_jobs().engine_of(job_id), self.a.origin)
        return job_id, prompt_id

    def a_gone(self) -> None:
        self.a.close()
        _move_to(self.api, self.b.origin)
        self.cancel_answer = self.client_module.ComfyClientError("ComfyUI unreachable", reason_code="unreachable")

    def test_an_image_job_ended_here_has_its_prompt_stopped_once_its_engine_answers_again(self) -> None:
        job_id, prompt_id = self.submitted()
        self.a_gone()
        answer = self.image_cancel(job_id).json()
        self.assertEqual(answer["state"], "cancelled", answer)
        self.assertEqual(self.tombs(), [(self.a.origin, prompt_id)])
        a = self.a_back(waiting=[prompt_id], running=["other-1"])
        self.look()
        self.assertEqual((a.asked(), a.waiting, a.running, self.tombs()),
                         ([("POST", f"/api/jobs/{prompt_id}/cancel")], [], ["other-1"], []))
        self.assertEqual(self.b.requests, [])

    def test_the_watcher_stops_an_image_jobs_prompt_also_when_no_video_ledger_was_open(self) -> None:
        job_id, prompt_id = self.submitted()
        self.a_gone()
        with self.fast_watcher():
            self.assertEqual(self.image_cancel(job_id).json()["state"], "cancelled")
            self.assertIsNotNone(self.watcher(), "the tombstone opens the ledger and starts the watcher")
            a = self.a_back(waiting=[prompt_id])
            self.assertTrue(_wait_for(lambda: a.waiting == []), a.asked())
            self.assertTrue(_wait_for(lambda: self.watcher() is None))
        self.assertEqual((a.asked(), self.tombs()), ([("POST", f"/api/jobs/{prompt_id}/cancel")], []))

    def test_a_stopped_run_keeps_a_tombstone_for_each_job_ended_here_and_a_retry_is_never_touched(self) -> None:
        job_id, prompt_id = self.submitted()
        head = self.ledger(job_id)
        coordinator = self.handoff(self.scope).producer_coordinator()
        member = run_async(coordinator.submit(head["idempotency_key"] + ":run-1", head["request_snapshot"],
                                              client_request_id=head["idempotency_key"] + ":run-1"))
        member_prompt = run_async(coordinator.status(member["image_producer_job_id"]))["provider"]["prompt_id"]
        self.a_gone()
        self.assertEqual(self.image_cancel(job_id).json()["state"], "cancelled")
        self.assertEqual(self.ledger(member["image_producer_job_id"])["state"], "cancelled")
        self.assertEqual(sorted(self.tombs()), sorted([(self.a.origin, prompt_id), (self.a.origin, member_prompt)]))
        # The artist saves A again and retries the job: a new prompt on A, which the tombstones never name.
        _move_to(self.api, self.a.origin)
        self.assertEqual(coordinator.retry(job_id, "retry-" + secrets.token_hex(4))["state"], "accepted")
        run_async(coordinator.submit(head["idempotency_key"], head["request_snapshot"], client_request_id=head["idempotency_key"]))
        new_prompt = self.ledger(job_id)["provider"]["prompt_id"]
        self.assertEqual(self.handoff(self.scope).producer_jobs().engine_of(job_id), self.a.origin)
        self.assertNotIn(new_prompt, (None, prompt_id, member_prompt))
        a = self.a_back(waiting=[prompt_id, member_prompt], running=[new_prompt])
        self.look()
        self.assertEqual(sorted(a.asked()), sorted([("POST", f"/api/jobs/{prompt_id}/cancel"),
                                                    ("POST", f"/api/jobs/{member_prompt}/cancel")]))
        self.assertEqual((a.waiting, a.running, self.tombs()), ([], [new_prompt], []))


if __name__ == "__main__":
    unittest.main()
