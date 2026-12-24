"""Lane w45-s11 item 1 (cold review of s10, High 1 + High 2), revised by w45-s17 (no background publication): the
bring-home of a finished picture runs inside the request that asked for it; two loops asking for the same job share one
publication through the collector's per-job lock, a hung fetch is cut by the list timeout and recorded, the record is
bounded. Removed by w45-s17 (they tested only the s11/s14 service): "outlives the closed loop of its first caller"
(nothing outlives the request now), "admission joins and caps" (the cap is _READY_COLLECT_JOBS_PER_CALL per call),
"one named daemon thread and shuts down" (there is no thread).

Page routes and Hermes' tool dispatch run on different event loops (generation/image_collect.py), and a tool call's
loop may close right after it answers. Proven here with real loops in real threads; only the provider is faked, the
root, ledger and ingestor are real. Never contacts ComfyUI.
"""
from __future__ import annotations

import asyncio
import threading
import time
import unittest
from unittest import mock

from tests.backend import test_image_ready_collect as rc
from tests.backend.helpers import fetch_lock_free


class CollectServiceTests(unittest.TestCase):
    # The real-root scene of test_image_ready_collect (fake provider, real ledger and ingestor), borrowed without its tests.
    setUpClass = classmethod(rc.ReadyCollectTests.setUpClass.__func__)
    setUp = rc.ReadyCollectTests.setUp
    post = rc.ReadyCollectTests.post
    handoff = rc.ReadyCollectTests.handoff
    rendered_not_collected = rc.ReadyCollectTests.rendered_not_collected
    ledger_state = rc.ReadyCollectTests.ledger_state

    def list_payload(self) -> dict:
        return self.post("/jobs/list", {"schema": "studio.jobs-list/1", "owner_scope": self.project_scope}).json()

    def gated_view(self, gate: threading.Event | None, delay: float = 0.0):
        test = self

        async def view(client_self, output_ref):
            test.views.append(dict(output_ref))
            if delay:
                await asyncio.sleep(delay)
            while gate is not None and not gate.is_set():
                await asyncio.sleep(0.01)
            return type(test).png
        return mock.patch.object(self.client_module.ComfyUIClient, "view", view)

    def wait_for_state(self, job_id: str, state: str, seconds: float = 5.0) -> str:
        end = time.monotonic() + seconds
        current = self.ledger_state(self.project_scope, job_id)["state"]
        while current != state and time.monotonic() < end:
            time.sleep(0.02)
            current = self.ledger_state(self.project_scope, job_id)["state"]
        return current

    # ------------------------------------------------------------------ two loops, one bring-home
    def test_two_loops_in_two_threads_share_one_bring_home_and_both_see_it(self) -> None:
        # w45-s17: no service any more; the collector's per-job lock (a threading.Lock awaited without blocking any loop)
        # lets one caller publish inside its request while the other waits and then finds the job published.
        job_id = self.rendered_not_collected(self.project_scope)
        gate = threading.Event()
        start = threading.Barrier(2)
        answers: dict[str, dict] = {}
        errors: list[BaseException] = []

        def caller(name: str) -> None:
            try:
                start.wait(5)
                answers[name] = self.list_payload()  # asyncio.run: this thread's own, new event loop
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)
        with self.gated_view(gate):
            threads = [threading.Thread(target=caller, args=(name,)) for name in ("page", "hermes")]
            for thread in threads:
                thread.start()
            time.sleep(0.4)  # both calls are inside the list now, one fetching, one waiting on the job's lock
            gate.set()
            for thread in threads:
                thread.join(15)
        self.assertEqual(errors, [])
        self.assertEqual(len(self.views), 1, "one bring-home for one job, whichever loop asked first")
        for name in ("page", "hermes"):
            row = next(r for r in answers[name]["jobs"] if r["job_id"] == job_id)
            self.assertEqual(row["raw_state"], "published", (name, row, answers[name].get("collect")))
            self.assertNotIn("collect", answers[name])

    # ------------------------------------------------------------------ a hung bring-home ends
    def test_a_hung_bring_home_hits_the_list_timeout_and_is_recorded(self) -> None:
        # w45-s17: the deadline is the list call's own timeout; the hung fetch is cut inside the request.
        job_id = self.rendered_not_collected(self.project_scope)
        never = threading.Event()
        self.addCleanup(never.set)
        with self.gated_view(never), mock.patch.object(self.api, "_READY_COLLECT_TIMEOUT_SECONDS", 0.1):
            answer = self.list_payload()
        failed = answer["collect"]["failed"]
        self.assertEqual([(f["job_id"], f["error"], f["code"]) for f in failed], [(job_id, "TimeoutError", "collect-deadline")])
        row = next(r for r in answer["jobs"] if r["job_id"] == job_id)
        self.assertEqual((row["raw_state"], row["collect_error"]), ("ready", "TimeoutError"))
        self.assertEqual(self.ledger_state(self.project_scope, job_id)["state"], "ready", "tried again on the next call")
        collector = self.handoff(self.project_scope).result_services()[0]
        self.assertTrue(fetch_lock_free(collector, job_id), "the cut fetch holds no lock")

    def test_a_provider_timeout_keeps_its_own_label(self) -> None:
        self.api._ready_collect_record("job", TimeoutError("provider read timed out"))
        self.api._ready_collect_record("deadline", self.api._ReadyCollectDeadline())
        record = self.api._ready_collect_failed_snapshot()
        self.assertEqual((record["job"]["error"], record["job"]["code"]), ("TimeoutError", None))
        self.assertEqual(record["deadline"]["code"], "collect-deadline")

    # ------------------------------------------------------------------ bounds
    def test_six_hundred_failures_keep_the_record_at_five_hundred(self) -> None:
        patch = mock.patch.object(self.api, "_READY_COLLECT_FAILED", __import__("collections").OrderedDict())
        patch.start(); self.addCleanup(patch.stop)
        for n in range(600):
            self.api._ready_collect_record(f"job-{n}", RuntimeError("disk full"))
        record = self.api._ready_collect_failed_snapshot()
        self.assertEqual(len(record), 500)
        self.assertIn("job-599", record)
        self.assertNotIn("job-99", record)
        self.api._ready_collect_record("job-599", None)
        self.assertNotIn("job-599", self.api._ready_collect_failed_snapshot(), "success clears the record")
        self.assertEqual(self.api._READY_COLLECT_FAILED_MAX, 500)
        self.assertEqual(self.api._READY_COLLECT_JOBS_PER_CALL, 4)


if __name__ == "__main__":
    unittest.main()
