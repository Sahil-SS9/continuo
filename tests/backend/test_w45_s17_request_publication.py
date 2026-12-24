"""Lane w45-s17 (cold review of s14): no background publication. The Jobs list and the producer status call publish a
finished picture inside the request, awaited to the end; nothing outlives the request.

From the review's three probes (independent, hidden overdue, exit):
- High 1: the status route published on a module-level executor beside the service. Now there is no executor at all:
  the publication runs in the request (asserted on the mounted list and status routes, both at once).
- High 2: a failed or overdue publication of an ``ingested`` job was hidden from Jobs. Now it is shown on the row and
  in collect.failed while the job is ingested, and gone once the next look has finished it (mounted route).
- High 3 / Medium 1 (shutdown race, stale callbacks): there is no service, no shutdown and no callback left to race;
  asserted as the absence of that machinery.
- Medium 2 (exit): a child process whose bring-home was cut by the list timeout exits within 3 s, and the picture is
  finished once by the next look.
Real root, ledger and ingestor; only the provider is faked. Never contacts ComfyUI.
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

from tests.backend import test_image_ready_collect as rc
from tests.backend import test_w45_s14_ingested_recovery as recovery

SCHEMA = rc.SCHEMA
ROOT = Path(__file__).resolve().parents[2]


class RequestPublicationTests(recovery.IngestedRecoveryTests):
    # Borrow the real-root scene and helpers of the s14 recovery tests, not their tests.
    def recorded_ingestor(self, delay: float = 0.0, error: Exception | None = None):
        ingestor = self.ingestor()
        original = ingestor.ingest_and_publish
        self.publications: list[dict] = []

        def publish(*args, **kwargs):
            entry = {"thread": threading.current_thread().name, "start": time.monotonic()}
            self.publications.append(entry)
            if delay:
                time.sleep(delay)
            if error is not None:
                entry["end"] = time.monotonic()
                raise error
            try:
                return original(*args, **kwargs)
            finally:
                entry["end"] = time.monotonic()
        return mock.patch.object(ingestor, "ingest_and_publish", publish)

    # ------------------------------------------------------------------ item 1: one path, no executor
    def test_there_is_no_publication_executor_service_or_shutdown_left(self) -> None:
        collect_module = importlib.import_module(self.api._image_contract_module().__package__ + ".image_collect")
        for name in ("_PUBLISH_EXECUTOR", "_default_submit"):
            self.assertFalse(hasattr(collect_module, name), name)
        for name in ("_ReadyCollectService", "_READY_COLLECT_SERVICE"):
            self.assertFalse(hasattr(self.api, name), name)

    def test_list_and_status_at_once_publish_inside_their_requests(self) -> None:
        listed_job = self.rendered_not_collected(self.project_scope, "listed apple")
        status_job = self.rendered_not_collected(self.project_scope, "status apple")
        answered: dict[str, float] = {}

        async def both():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=30) as client:
                async def listing():
                    await client.post("/jobs/list", json={"schema": "studio.jobs-list/1", "owner_scope": self.project_scope})
                    answered["list"] = time.monotonic()

                async def status():
                    body = (await client.post("/projects/image-producer/status", json={
                        "schema": SCHEMA, "kind": "image_producer_status", "owner_scope": self.project_scope,
                        "image_producer_job_id": status_job})).json()
                    answered["status"] = time.monotonic()
                    return body
                return await asyncio.gather(listing(), status())
        with self.recorded_ingestor(delay=0.2):
            asyncio.run(both())
        for job_id in (listed_job, status_job):
            self.assertEqual(self.ledger_state(self.project_scope, job_id)["state"], "published")
        self.assertEqual(len(self.publications), 2, self.publications)
        for entry in self.publications:
            # w45-s21: each publication runs on its own short-lived thread (not s11's service thread), awaited.
            self.assertEqual(entry["thread"], "continuo-publish", entry)
            self.assertLessEqual(entry["end"], max(answered.values()), "every publication ended before its request answered")
        time.sleep(0.2)
        self.assertEqual([t.name for t in threading.enumerate() if t.name.startswith("continuo-")], [])

    def test_a_slow_publication_has_ended_when_the_list_answers(self) -> None:
        job_id = self.rendered_not_collected(self.project_scope)
        with self.recorded_ingestor(delay=0.4), mock.patch.object(self.api, "_READY_COLLECT_TIMEOUT_SECONDS", 0.05):
            rows = self.listed(self.project_scope)
            state_at_answer = self.ledger_state(self.project_scope, job_id)["state"]
        self.assertEqual(state_at_answer, "published", "nothing of the bring-home outlived the list call")
        self.assertEqual(rows[job_id]["raw_state"], "published")

    # ------------------------------------------------------------------ item 2: overdue / failure on ingested
    def test_a_failed_publication_of_an_ingested_job_is_shown_then_cleared_by_the_next_look(self) -> None:
        job_id = self.stopped_in_publication("before-link")
        with self.recorded_ingestor(error=OSError("disk full")):
            payload = self.post("/jobs/list", {"schema": "studio.jobs-list/1", "owner_scope": self.project_scope}).json()
        row = next(r for r in payload["jobs"] if r["job_id"] == job_id)
        self.assertEqual((row["raw_state"], row.get("collect_error")), ("ingested", "OSError"), row)
        self.assertEqual([(f["job_id"], f["error"]) for f in payload["collect"]["failed"]], [(job_id, "OSError")])
        again = self.post("/jobs/list", {"schema": "studio.jobs-list/1", "owner_scope": self.project_scope}).json()
        self.assertEqual(next(r for r in again["jobs"] if r["job_id"] == job_id).get("collect_error"), "OSError",
                         "still shown while the job waits for its retry window")
        self.now[0] += self.api._READY_COLLECT_RETRY_SECONDS + 1
        done = self.post("/jobs/list", {"schema": "studio.jobs-list/1", "owner_scope": self.project_scope}).json()
        row = next(r for r in done["jobs"] if r["job_id"] == job_id)
        self.assertEqual(row["raw_state"], "published")
        self.assertNotIn("collect_error", row)
        self.assertNotIn("collect", done, "the record disappears once the publication finished")
        self.assert_one_published(job_id)

    def test_a_status_failure_on_an_ingested_job_is_shown_in_jobs(self) -> None:
        job_id = self.stopped_in_publication("after-link")
        with self.recorded_ingestor(error=OSError("disk full")):
            answer = self.status(self.project_scope, job_id)
            self.assertEqual((answer["state"], answer.get("picture")), ("ingested", "unavailable"), answer)
            # the list tries once itself and fails the same way
            payload = self.post("/jobs/list", {"schema": "studio.jobs-list/1", "owner_scope": self.project_scope}).json()
        self.assertEqual(next(r for r in payload["jobs"] if r["job_id"] == job_id).get("collect_error"), "OSError")
        self.assertEqual(len(self.publications), 2, "status and list each tried once, each inside its own request")
        rows = self.listed(self.project_scope)  # throttled: shown, not retried
        self.assertEqual(rows[job_id].get("collect_error"), "OSError")
        self.now[0] += self.api._READY_COLLECT_RETRY_SECONDS + 1
        self.assertEqual(self.listed(self.project_scope)[job_id]["raw_state"], "published")

    # ------------------------------------------------------------------ item 5: process exit
    def test_a_child_whose_bring_home_was_cut_exits_and_the_next_look_finishes_it(self) -> None:
        code = textwrap.dedent("""
            import asyncio, importlib, sys, threading
            sys.path.insert(0, %r)
            from tests.backend.helpers import fetch_lock_free, load_repository_plugin_api
            api = load_repository_plugin_api()
            mod = importlib.import_module(api._image_contract_module().__package__ + ".image_collect")
            never = threading.Event()

            class Store:
                def get_job(self, key):
                    return {"state": "ready"}

            class Ingestor:
                def ingest_and_publish(self, *a, **k):
                    raise AssertionError("never reached")

            async def fetch(ref):
                while not never.is_set():  # ComfyUI never answers
                    await asyncio.sleep(0.01)
                return b"png"
            collector = mod.ImageResultCollector(job_store=Store(), ingestor=Ingestor(), fetch=fetch)

            async def main():
                try:
                    await asyncio.wait_for(collector.collect("job", {"filename": "a", "subfolder": "", "type": "temp"}), 0.2)
                except asyncio.TimeoutError:
                    pass
                assert fetch_lock_free(collector, "job"), "a cut bring-home holds no lock"
            asyncio.run(main())
            print("cut", [t.name for t in threading.enumerate() if not t.daemon and t is not threading.main_thread()], flush=True)
        """) % str(ROOT)
        proc = subprocess.Popen([sys.executable, "-c", code], cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        try:
            out, err = proc.communicate(timeout=60)
        finally:
            if proc.poll() is None:
                proc.kill(); proc.communicate(timeout=5)
        self.assertEqual(proc.returncode, 0, err[-2000:])
        self.assertIn("cut []", out, "no non-daemon thread is left to keep the process alive")
        # The next look in a new process finishes a picture cut between record_ingested and record_published, once.
        job_id = self.stopped_in_publication("after-link")
        rows = self.listed(self.project_scope)
        self.assertEqual(rows[job_id]["raw_state"], "published")
        self.assert_one_published(job_id)


for _name in dir(recovery.IngestedRecoveryTests):
    if _name.startswith("test_"):
        setattr(RequestPublicationTests, _name, None)


if __name__ == "__main__":
    unittest.main()
