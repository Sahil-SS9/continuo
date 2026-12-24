"""Lane w45-s14 item 2 (cold review of s11, High 2): a picture left ``ingested`` is finished on the next look.

Publication is ``ready -> ingested -> published``. A process stop after ``record_ingested`` and before
``record_published`` left the job ``ingested``: the Jobs list only picked ``ready``, the collector refused
``ingested`` and the producer status route only collected ``ready``. Here the stop is simulated by raising at that
point (before and after the durable link of the final picture), then a fresh service and a collector without its
in-memory state look again: the Jobs list and the status route each finish the job through the ingestor's replay of
an ``ingested`` job - same job, same project, the recorded evidence kept, no new fetch, exactly one published picture.
Real root, ledger and ingestor; only the provider is faked. Never contacts ComfyUI.
"""
from __future__ import annotations

import sys
import unittest
from unittest import mock

from tests.backend import test_image_ready_collect as rc

SCHEMA = rc.SCHEMA


class _Stop(RuntimeError):
    """The process stops here."""


class IngestedRecoveryTests(unittest.TestCase):
    setUpClass = classmethod(rc.ReadyCollectTests.setUpClass.__func__)
    setUp = rc.ReadyCollectTests.setUp
    post = rc.ReadyCollectTests.post
    handoff = rc.ReadyCollectTests.handoff
    rendered_not_collected = rc.ReadyCollectTests.rendered_not_collected
    forget_descriptors = rc.ReadyCollectTests.forget_descriptors
    ledger_state = rc.ReadyCollectTests.ledger_state
    listed = rc.ReadyCollectTests.listed

    def ingestor(self):
        return self.handoff(self.project_scope).result_services()[0].ingestor

    def stopped_in_publication(self, where: str) -> str:
        """Bring one picture home and stop the process at ``where``; the job is left ``ingested``."""
        job_id = self.rendered_not_collected(self.project_scope)
        ingestor = self.ingestor()
        if where == "before-link":
            target, name = type(ingestor), "_link_no_replace"
        else:
            target, name = type(ingestor.job_store), "record_published"

        def stop(*args, **kwargs):
            raise _Stop(where)
        with mock.patch.object(target, name, stop):
            self.listed(self.project_scope)
        job = self.ledger_state(self.project_scope, job_id)
        self.assertEqual(job["state"], "ingested", job)
        self.evidence = dict(job["result_evidence"])
        self.restart()
        return job_id

    def restart(self) -> None:
        """What a new process has: no failure record, no descriptor cache, no collector locks, no throttle.
        (w45-s17: there is no bring-home service any more; the record is the module's bounded dict.)"""
        patch = mock.patch.object(self.api, "_READY_COLLECT_FAILED", __import__("collections").OrderedDict())
        patch.start(); self.addCleanup(patch.stop)
        self.api._READY_COLLECT_LAST_TRY.clear()
        self.forget_descriptors(self.project_scope)
        sys.modules["_film_suite_picture_fetch_v1"].locks[1].clear()
        self.views_before = len(self.views)
        self.now[0] += 1_000

    def materials(self) -> list:
        return sorted(p.name for p in (self.ingestor().material_root / "materials").iterdir())

    def assert_one_published(self, job_id: str) -> None:
        job = self.ledger_state(self.project_scope, job_id)
        self.assertEqual(job["state"], "published", job)
        self.assertEqual(job["result_evidence"], self.evidence, "the recorded evidence is kept")
        self.assertEqual(len(self.views), self.views_before, "finishing an ingested job fetches nothing again")
        self.assertEqual(self.materials(), [job["pending_output"]["sha256"] + ".png"], "exactly one published picture")
        self.assertEqual(self.submits, 1)
        picture = self.post("/projects/image-producer/picture", {
            "schema": SCHEMA, "kind": "image_producer_picture", "owner_scope": self.project_scope,
            "image_producer_job_id": job_id}).json()
        self.assertNotIn("error", picture, picture)

    def status(self, scope: str, job_id: str) -> dict:
        return self.post("/projects/image-producer/status", {
            "schema": SCHEMA, "kind": "image_producer_status", "owner_scope": scope,
            "image_producer_job_id": job_id}).json()

    # ------------------------------------------------------------------ the Jobs list
    def test_list_finishes_a_job_stopped_before_the_durable_link(self) -> None:
        job_id = self.stopped_in_publication("before-link")
        self.assertEqual(self.materials(), [])
        rows = self.listed(self.project_scope)
        self.assertEqual(rows[job_id]["raw_state"], "published", rows[job_id])
        self.assert_one_published(job_id)

    def test_list_finishes_a_job_stopped_after_the_durable_link(self) -> None:
        job_id = self.stopped_in_publication("after-link")
        self.assertEqual(len(self.materials()), 1, "the final picture was linked before the stop")
        rows = self.listed(self.project_scope)
        self.assertEqual(rows[job_id]["raw_state"], "published", rows[job_id])
        self.assert_one_published(job_id)

    # ------------------------------------------------------------------ the producer status call
    def test_status_finishes_a_job_stopped_before_the_durable_link(self) -> None:
        job_id = self.stopped_in_publication("before-link")
        answer = self.status(self.project_scope, job_id)
        self.assertEqual((answer.get("state"), answer.get("picture")), ("published", "available"), answer)
        self.assert_one_published(job_id)

    def test_status_finishes_a_job_stopped_after_the_durable_link(self) -> None:
        job_id = self.stopped_in_publication("after-link")
        answer = self.status(self.project_scope, job_id)
        self.assertEqual((answer.get("state"), answer.get("picture")), ("published", "available"), answer)
        self.assert_one_published(job_id)

    # ------------------------------------------------------------------ ownership
    def test_another_scope_neither_sees_nor_finishes_an_ingested_job(self) -> None:
        job_id = self.stopped_in_publication("after-link")
        answer = self.status(rc.SCRATCH, job_id)
        self.assertEqual(answer["error"]["code"], "job_unknown")
        self.listed(rc.SCRATCH)
        self.assertEqual(self.ledger_state(self.project_scope, job_id)["state"], "ingested", "not touched by another scope")

    def test_a_replay_with_other_evidence_is_refused_and_publishes_nothing(self) -> None:
        job_id = self.stopped_in_publication("before-link")
        collector = self.handoff(self.project_scope).result_services()[0]
        real = collector._evidence

        def forged(job, sha):
            evidence = real(job, sha)
            evidence["result_sha256"] = "0" * 64
            return evidence
        with mock.patch.object(collector, "_ingested_evidence", lambda job: forged(job, "0" * 64)):
            self.listed(self.project_scope)
        self.assertNotEqual(self.ledger_state(self.project_scope, job_id)["state"], "published")
        self.assertEqual(self.materials(), [])


if __name__ == "__main__":
    unittest.main()
