"""Lane w45-s21: the synchronous publication no longer blocks the request's event loop.

Measured on 4bb057bd (scripts/picture_publication_timing.py): one Jobs list call publishing 4 x 16 MP blocked the loop
for 1474 ms (16 MP 326 ms, 33 MP 612 ms each). Now each publication runs on its own short-lived daemon thread that holds
the job's lock until the publication has really ended (released in the thread's own ``finally``), awaited through an
asyncio future. A cancelled caller never frees the lock early; a loop that is gone does not stop the thread from
finishing and releasing; a thread cut off at exit leaves the job ``ingested`` and the next look finishes it.
Real root, ledger and ingestor where it matters; only the provider is faked. Never contacts ComfyUI.
"""
from __future__ import annotations

import asyncio
import importlib
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx

from tests.backend import test_w45_s17_request_publication as s17
from tests.backend.helpers import fetch_lock_free

ROOT = Path(__file__).resolve().parents[2]


class PublicationThreadTests(s17.RequestPublicationTests):
    # ------------------------------------------------------------------ the loop stays free
    def test_a_concurrent_request_is_not_held_up_by_publications(self) -> None:
        jobs = [self.rendered_not_collected(self.project_scope, f"apple {i}") for i in range(2)]
        beats: list[float] = []

        async def run():
            stop = asyncio.Event()

            async def heartbeat():
                while not stop.is_set():
                    beats.append(time.monotonic())
                    await asyncio.sleep(0.01)
            beat = asyncio.ensure_future(heartbeat())
            await asyncio.sleep(0.03)
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as client:
                await client.post("/jobs/list", json={"schema": "studio.jobs-list/1", "owner_scope": self.project_scope})
            stop.set(); await beat
        with self.recorded_ingestor(delay=0.4):  # a publication that takes 0.4 s, like a 16 MP picture
            asyncio.run(run())
        self.assertEqual(len(self.publications), 2, self.publications)
        for job_id in jobs:
            self.assertEqual(self.ledger_state(self.project_scope, job_id)["state"], "published")
        gap = max(b - a for a, b in zip(beats, beats[1:]))
        self.assertLess(gap, 0.25, f"the loop was blocked {gap * 1000:.0f} ms by the publications")

    # ------------------------------------------------------------------ the lock is the thread's
    def collector(self, ingest):
        module = importlib.import_module(self.api._image_contract_module().__package__ + ".image_collect")

        class Store:
            def get_job(self, key):
                return {"state": "ingested", "image_producer_job_id": key, "result_evidence": {"x": 1}}

        class Ingestor:
            def ingest_and_publish(self, *a, **k):
                return ingest()
        return module.ImageResultCollector(job_store=Store(), ingestor=Ingestor(), fetch=lambda ref: None)

    def test_a_cancelled_caller_does_not_free_the_lock_before_the_publication_ends(self) -> None:
        release = threading.Event()
        threads: list[threading.Thread] = []

        def ingest():
            threads.append(threading.current_thread())
            release.wait(10)
            return {"state": "published"}
        collector = self.collector(ingest)

        async def cut():
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(collector.collect("job", None), 0.1)
            self.assertFalse(fetch_lock_free(collector, "job"), "the publishing thread still holds the job")
        asyncio.run(cut())  # the loop is gone while the thread still publishes
        self.assertEqual(len(threads), 1)
        self.assertTrue(threads[0].daemon and threads[0] is not threading.main_thread())
        self.assertFalse(fetch_lock_free(collector, "job"), "held after the loop closed")
        release.set()
        threads[0].join(5)
        self.assertFalse(threads[0].is_alive())
        self.assertTrue(fetch_lock_free(collector, "job"), "released by the thread once it ended")

    def test_a_failed_publication_reaches_the_caller_and_releases(self) -> None:
        def ingest():
            raise OSError("disk full")
        collector = self.collector(ingest)
        with self.assertRaises(OSError):
            asyncio.run(collector.collect("job", None))
        self.assertTrue(fetch_lock_free(collector, "job"))

    def test_the_list_deadline_waits_for_a_publication_already_running(self) -> None:
        # The call's timeout stops a fetch, never a publication that has begun: the disclosure "that call waits for it".
        job_id = self.rendered_not_collected(self.project_scope)
        with self.recorded_ingestor(delay=0.4), mock.patch.object(self.api, "_READY_COLLECT_TIMEOUT_SECONDS", 0.05):
            rows = self.listed(self.project_scope)
            state_at_answer = self.ledger_state(self.project_scope, job_id)["state"]
        self.assertEqual((state_at_answer, rows[job_id]["raw_state"]), ("published", "published"))
        self.assertNotIn("collect_error", rows[job_id])

    # ------------------------------------------------------------------ exit
    def test_a_child_whose_publication_thread_is_cut_by_exit_exits_and_the_next_look_finishes_it(self) -> None:
        code = textwrap.dedent("""
            import asyncio, importlib, sys, threading
            sys.path.insert(0, %r)
            from tests.backend.helpers import fetch_lock_free, load_repository_plugin_api
            api = load_repository_plugin_api()
            mod = importlib.import_module(api._image_contract_module().__package__ + ".image_collect")
            never = threading.Event()
            started = threading.Event()

            class Store:
                def get_job(self, key):
                    return {"state": "ingested", "image_producer_job_id": key, "result_evidence": {}}

            class Ingestor:
                def ingest_and_publish(self, *a, **k):
                    started.set()
                    never.wait()  # the publication is still running when Hermes exits

            async def fetch(ref):
                raise AssertionError("an ingested job is never fetched")
            collector = mod.ImageResultCollector(job_store=Store(), ingestor=Ingestor(), fetch=fetch)

            async def main():
                try:
                    await asyncio.wait_for(collector.collect("job", None), 0.2)
                except asyncio.TimeoutError:
                    pass
                assert started.is_set()
                assert not fetch_lock_free(collector, "job"), "the publishing thread keeps the job"
            asyncio.run(main())
            alive = [t for t in threading.enumerate() if t is not threading.main_thread()]
            print("cut", [t.name for t in alive if not t.daemon], len([t for t in alive if t.daemon]) >= 1, flush=True)
        """) % str(ROOT)
        started = time.monotonic()
        proc = subprocess.Popen([sys.executable, "-c", code], cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        try:
            out, err = proc.communicate(timeout=60)
        finally:
            if proc.poll() is None:
                proc.kill(); proc.communicate(timeout=5)
        self.assertEqual(proc.returncode, 0, err[-2000:])
        self.assertIn("cut [] True", out, "only the daemon publication thread was left, and it did not hold the exit")
        self.assertLess(time.monotonic() - started, 60)
        # The job such an exit leaves is ingested; the next look finishes it from the ledger, once.
        job_id = self.stopped_in_publication("after-link")
        rows = self.listed(self.project_scope)
        self.assertEqual(rows[job_id]["raw_state"], "published")
        self.assert_one_published(job_id)


for _name in dir(s17.RequestPublicationTests):
    if _name.startswith("test_") and _name not in PublicationThreadTests.__dict__:
        setattr(PublicationThreadTests, _name, None)


if __name__ == "__main__":
    unittest.main()
