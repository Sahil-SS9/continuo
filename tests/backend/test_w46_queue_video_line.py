"""Lane w46-a: one line for local video takes (HER-094, VID-172; study a design study).

Borrowed fixture: test_routes.ComfyLifecycleRouteTests (fake ComfyUI client, temp ledger; nothing reaches an engine).
The line's store lives beside the temp ledger, so every test has its own line.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
import unittest
from unittest import mock

import tests.backend.test_routes as routes_tests
from tests.backend.helpers import own_name

_BASE_SETUP = routes_tests.ComfyLifecycleRouteTests.setUp
_Base = routes_tests.ComfyLifecycleRouteTests


def _entry(n: int, **over):
    entry = {"studio_job_id": f"studio:{n:032x}", "client_request_id": f"cr-line-{n}", "project_id": None, "by": "artist",
             "request_json": json.dumps({"n": n}), "request_sha256": f"{n:064x}", "label": f"take {n}",
             "target_id": "minimax-h3-t2v", "requested_basename": f"take{n}.mp4"}
    entry.update(over)
    return entry


class LineFixture(unittest.TestCase):
    setUpClass = classmethod(_Base.setUpClass.__func__)

    def tearDown(self) -> None:
        # The borrowed lifecycle tearDown clears film_suite_generation.* and leaves it cleared; files that keep a loaded
        # plugin API in a class-level cache (test_image_edit.Modules) and import those names later then failed with
        # ModuleNotFoundError depending only on the run order (full suite at ddc8aef8: test_w47_r2_*, after
        # test_w47_m1_restart). Put back the very same module objects found before the test (as test_route_loader does).
        self._clear_generation_modules()
        sys.modules.update(self._generation_before)

    def setUp(self) -> None:
        self._generation_before = {name: module for name, module in sys.modules.items()
                                   if name == own_name("film_suite_generation") or name.startswith(own_name("film_suite_generation") + ".")}
        _BASE_SETUP(self)
        self.addCleanup(self.api._vq_stop)  # no starter of this test outlives it (runs before the store is reset)
        self.api._vq_stop()
        self.api._vq_claims_here().clear()
        fake = self.fake_client
        original = fake.submit

        async def numbered(prompt, *, client_id=None, extra_data=None):  # every prompt gets its own ComfyUI id
            fake.submit_result = {"prompt_id": f"comfy-p-{len(fake.submit_bodies) + 1}", "number": 1, "node_errors": []}
            return await original(prompt, client_id=client_id, extra_data=extra_data)
        fake.submit = numbered
    _clear_generation_modules = staticmethod(_Base._clear_generation_modules)
    _reset_comfy_store = _Base._reset_comfy_store
    _patch_client = _Base._patch_client
    _v4_comfy_submit = _Base._v4_comfy_submit


del _Base  # borrowed, not collected again


class VideoLineStoreTests(LineFixture):
    def test_the_line_lives_beside_the_ledger(self) -> None:
        self.assertEqual(self.api._vq_path().parent, self.api._comfy_store().path.parent)
        self.assertEqual(self.api._vq_path().name, "video-line.sqlite3")

    def test_admitted_takes_answer_their_place_in_submit_order(self) -> None:
        rows = [self.api._vq_admit(_entry(n))[0] for n in (1, 2, 3)]
        self.assertEqual([r["position"] for r in rows], [1, 2, 3])
        self.assertEqual([r["state"] for r in rows], ["waiting"] * 3)
        listed = self.api._vq_rows(None, ("waiting",))
        self.assertEqual([r["studio_job_id"] for r in listed], [_entry(n)["studio_job_id"] for n in (1, 2, 3)])
        self.assertEqual([r["position"] for r in listed], [1, 2, 3])

    def test_the_bound_refuses_take_201_and_adds_no_row(self) -> None:  # study test 9
        with mock.patch.object(self.api, "VIDEO_LINE_MAX", 3):
            for n in (1, 2, 3):
                self.api._vq_admit(_entry(n))
            with self.assertRaises(self.api._VideoLineFull):
                self.api._vq_admit(_entry(4))
        self.assertEqual(self.api._vq_count(), 3)
        self.assertIsNone(self.api._vq_get_by_request("cr-line-4"))
        self.assertEqual(self.api.VIDEO_LINE_MAX, 200)

    def test_an_exact_retry_answers_the_same_take(self) -> None:  # study test 10
        first, replayed = self.api._vq_admit(_entry(1))
        self.assertFalse(replayed)
        again, replayed = self.api._vq_admit(_entry(1, studio_job_id="studio:" + "f" * 32))
        self.assertTrue(replayed)
        self.assertEqual(again["studio_job_id"], first["studio_job_id"])
        self.assertEqual(self.api._vq_count(), 1)

    def test_a_changed_body_under_a_waiting_id_is_a_conflict(self) -> None:  # study test 11
        self.api._vq_admit(_entry(1))
        for change in ({"request_sha256": "e" * 64}, {"target_id": "minimax-h3-frames"}, {"project_id": "prj_" + "a" * 32}):
            with self.subTest(change=change), self.assertRaises(self.api._VideoLineConflict):
                self.api._vq_admit(_entry(1, studio_job_id="studio:" + "f" * 32, **change))
        self.assertEqual(self.api._vq_count(), 1)

    def test_remove_takes_only_a_waiting_take_out(self) -> None:
        for n in (1, 2):
            self.api._vq_admit(_entry(n))
        self.assertTrue(self.api._vq_remove(_entry(1)["studio_job_id"]))
        self.assertFalse(self.api._vq_remove(_entry(1)["studio_job_id"]))
        self.assertEqual(self.api._vq_get(_entry(1)["studio_job_id"])["state"], "removed")
        self.assertEqual(self.api._vq_get(_entry(2)["studio_job_id"])["position"], 1)
        claimed = self.api._vq_claim("1:1")
        self.assertEqual(claimed["studio_job_id"], _entry(2)["studio_job_id"])
        self.assertFalse(self.api._vq_remove(claimed["studio_job_id"]))  # a take being started is not removed

    def test_claim_takes_the_lowest_and_release_puts_it_back_at_its_place(self) -> None:
        for n in (1, 2):
            self.api._vq_admit(_entry(n))
        claimed = self.api._vq_claim("1:1")
        self.assertEqual(claimed["studio_job_id"], _entry(1)["studio_job_id"])
        self.assertIsNone(self.api._vq_claim("2:2"))  # w47-q1 item 2: one take per connection is starting at a time
        self.assertIsNone(self.api._vq_claim("3:3"))
        self.assertTrue(self.api._vq_release(_entry(1)["studio_job_id"]))
        self.assertEqual(self.api._vq_get(_entry(1)["studio_job_id"])["position"], 1)
        self.assertEqual(self.api._vq_claim("4:4")["studio_job_id"], _entry(1)["studio_job_id"])

    def test_finish_ends_a_claimed_take_once(self) -> None:
        self.api._vq_admit(_entry(1))
        self.api._vq_claim("1:1")
        self.assertTrue(self.api._vq_finish(_entry(1)["studio_job_id"], "failed", "path_refused", "The output folder is gone"))
        self.assertFalse(self.api._vq_finish(_entry(1)["studio_job_id"], "started"))
        row = self.api._vq_get(_entry(1)["studio_job_id"])
        self.assertEqual((row["state"], row["reason_code"], row["cause"], row["position"]),
                         ("failed", "path_refused", "The output folder is gone", None))

    def test_a_stale_claim_of_a_dead_owner_is_recovered_both_ways(self) -> None:  # study test 7
        for n in (1, 2, 3):
            self.api._vq_admit(_entry(n))
        # w47-q1 item 2: one take per connection is starting at a time, so the three cases run one after the other.
        sent = {"cr-line-1"}  # take 1 reached the ledger before its owner died; take 2 did not
        recover = lambda: self.api._vq_recover(ledger_has=lambda crid: crid in sent, alive=lambda token: token == "888888:1")  # noqa: E731
        self.api._vq_claim("999999:1")  # a process that is gone
        self.assertEqual(recover(), [_entry(1)["studio_job_id"]])
        self.api._vq_claim("999999:1")
        self.assertEqual(recover(), [_entry(2)["studio_job_id"]])
        self.assertEqual(self.api._vq_get(_entry(1)["studio_job_id"])["state"], "started")
        self.assertEqual(self.api._vq_get(_entry(2)["studio_job_id"])["state"], "waiting")
        self.assertEqual(self.api._vq_get(_entry(2)["studio_job_id"])["position"], 1)  # back at its old place
        live = self.api._vq_claim("888888:1")  # a process that still runs
        self.assertEqual(recover(), [])
        self.assertEqual(self.api._vq_get(live["studio_job_id"])["state"], "starting")  # a live owner keeps its take

    def test_the_owner_token_is_take_owners_own(self) -> None:
        self.assertEqual(self.api._vq_owner_token(), self.api._take_owner_module().process_token())


_ARGS = {"prompt": "exact artist prompt", "duration_seconds": 5, "seed": 1, "aspect_ratio": "16:9 (Widescreen)", "megapixels": 1.0}


class LineRouteFixture(LineFixture):
    """Admission and the starter through the real /submit route; the starter's thread is held (no wake) unless a test
    lets it run, so every step is driven and counted."""

    def setUp(self) -> None:
        super().setUp()
        self.wakes = 0

        def counted_wake():
            self.wakes += 1
        patcher = mock.patch.object(self.api, "_vq_wake", counted_wake)
        patcher.start()
        self.addCleanup(patcher.stop)

    def submit(self, crid: str, *, by: str | None = None, seed: int = 1, **fields):
        async def run():
            token = self.api._FILM_CALLER.set(by) if by else None
            try:
                return await self.api.submit(self.api.SubmitRequest(
                    schema="studio.generation-request/1", provider_id="comfyui-local", target_id="minimax-h3-t2v",
                    args={**_ARGS, "seed": seed}, client_request_id=crid, **fields))
            finally:
                if token is not None:
                    self.api._FILM_CALLER.reset(token)
        return asyncio.run(run())

    def step(self) -> bool:
        return asyncio.run(self.api._vq_step())

    def end(self, job_id: str, state: str = "failed") -> None:
        store = self.api._comfy_store()
        row = store.get_scoped(studio_job_id=job_id, expected_project_id=None, field_present=True)
        store.transition_scoped(studio_job_id=job_id, expected_project_id=None, allowed_from=(row.state,), new_status=state,
                                reason_code="execution_failed" if state == "failed" else "cancelled")

    def prompts(self) -> int:
        return len(self.fake_client.submit_bodies)

    def ledger(self, job_id: str):
        return self.api._read_ledger_row(job_id)


class VideoLineAdmissionTests(LineRouteFixture):
    def test_three_submits_in_a_row_are_all_admitted_with_id_status_and_position(self) -> None:  # study test 1
        a, b, c = (self.submit(f"cr-{n}", seed=i) for i, n in enumerate("abc", 1))
        self.assertEqual(a["details"]["status"], "queued")
        self.assertEqual([r["details"]["status"] for r in (b, c)], ["waiting", "waiting"])
        self.assertEqual([r["details"]["position"] for r in (b, c)], [1, 2])
        self.assertEqual(len({r["details"]["id"] for r in (a, b, c)}), 3)
        self.assertTrue(all(r["details"]["id"].startswith("studio:") for r in (a, b, c)))
        self.assertNotIn("error", b)
        self.assertEqual(self.prompts(), 1)  # only the first reached the engine
        self.assertGreaterEqual(self.wakes, 2)  # each admission wakes the starter
        refusals = self.api._job_refusals_for_scope(None, 50)
        self.assertEqual(refusals, [])  # a waiting take is no refused job (T12)

    def test_an_exact_retry_of_a_waiting_submit_answers_the_same_job(self) -> None:  # study test 10 (route)
        self.submit("cr-a")
        first = self.submit("cr-b", seed=2)
        again = self.submit("cr-b", seed=2)
        self.assertEqual(again["details"]["id"], first["details"]["id"])
        self.assertEqual(again["details"]["position"], 1)
        self.assertEqual(self.api._vq_count(), 1)

    def test_a_changed_body_under_a_waiting_id_is_request_id_conflict(self) -> None:  # study test 11 (route)
        self.submit("cr-a")
        self.submit("cr-b", seed=2)
        changed = self.submit("cr-b", seed=3)
        self.assertEqual(changed.get("reason_code"), "request_id_conflict", changed)
        self.assertNotIn("details", changed)
        self.assertEqual(self.api._vq_count(), 1)

    def test_the_bound_refuses_take_201_with_a_fact_and_adds_no_row(self) -> None:  # study test 9 (route)
        self.submit("cr-a")
        with mock.patch.object(self.api, "VIDEO_LINE_MAX", 2):
            self.submit("cr-b", seed=2)
            self.submit("cr-c", seed=3)
            full = self.submit("cr-d", seed=4)
        self.assertEqual(full["reason_code"], "queue_full")
        self.assertEqual(full["reason_text"], "200 takes are waiting; this one was not added")
        self.assertNotIn("details", full)
        self.assertEqual(self.api._vq_count(), 2)
        self.assertIsNone(self.api._vq_get_by_request("cr-d"))
        refused = self.api._job_refusals_for_scope(None, 50)
        self.assertEqual([r["reason_code"] for r in refused], ["queue_full"])  # noted once, by its own code

    def test_a_newcomer_never_overtakes_a_waiting_take_when_the_engine_is_free(self) -> None:  # study test 12
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        self.end(a["details"]["id"])  # the engine is free, the line still holds b
        c = self.submit("cr-c", seed=3)
        self.assertEqual(c["details"]["status"], "waiting")
        self.assertEqual(c["details"]["position"], 2)
        self.assertEqual(self.prompts(), 1)
        self.assertTrue(self.step())
        self.assertEqual(self.ledger(b["details"]["id"]).client_request_id, "cr-b")  # b first, under its own id

    def test_the_ledger_still_refuses_a_second_active_row(self) -> None:  # study test 16
        self.submit("cr-a")
        direct = asyncio.run(self.api._v4_submit_route_before_line(self.api.SubmitRequest(
            schema="studio.generation-request/1", provider_id="comfyui-local", target_id="minimax-h3-t2v",
            args={**_ARGS, "seed": 9}, client_request_id="cr-direct")))  # the unchanged path below the line
        self.assertEqual(direct.get("reason_code"), "provider_busy", direct)
        self.assertIsNone(direct.get("details"))
        self.assertEqual(self.prompts(), 1)

    def test_a_take_refused_by_its_settings_is_refused_now_not_admitted(self) -> None:
        self.submit("cr-a")
        bad = self.submit("cr-b", save_to=str(Path(self.temp_dir.name) / "nowhere"), requested_basename="b.mp4",
                          approved_roots=[self.temp_dir.name])
        self.assertIsNone(bad.get("details"), bad)
        self.assertTrue(bad.get("reason_code"))
        self.assertEqual(self.api._vq_count(), 0)


class VideoLineStarterTests(LineRouteFixture):
    def test_takes_run_strictly_one_at_a_time_in_submit_order(self) -> None:  # study test 2
        ids = [self.submit(f"cr-{n}", seed=i)["details"]["id"] for i, n in enumerate("abc", 1)]
        self.assertTrue(self.step())  # a runs: the starter only polls it
        self.assertEqual(self.prompts(), 1)
        self.end(ids[0])
        self.assertTrue(self.step())
        self.assertEqual(self.prompts(), 2)
        self.assertEqual(self.ledger(ids[1]).client_request_id, "cr-b")
        self.assertEqual(self.api._vq_get(ids[1])["state"], "started")
        self.assertEqual(self.api._vq_get(ids[2])["position"], 1)
        self.assertTrue(self.step())
        self.assertEqual(self.prompts(), 2)  # b still runs: c waits
        self.end(ids[1])
        self.assertTrue(self.step())
        self.assertEqual(self.prompts(), 3)
        self.assertEqual([b["prompt"] is not None for b in self.fake_client.submit_bodies], [True] * 3)
        seeds = [json.dumps(b["prompt"]) for b in self.fake_client.submit_bodies]
        self.assertEqual(len(set(seeds)), 3)
        self.end(ids[2])
        self.assertFalse(self.step())  # nothing waits, nothing of the line runs: the thread may end

    def test_a_failing_take_in_the_middle_does_not_block_the_third(self) -> None:  # study tests 4 + 15
        out = Path(self.temp_dir.name) / "out"
        out.mkdir()
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2, save_to=str(out), requested_basename="b.mp4", approved_roots=[self.temp_dir.name])
        c = self.submit("cr-c", seed=3)
        self.assertEqual(b["details"]["status"], "waiting", b)
        out.rmdir()  # T7: the folder is re-read at start, on purpose
        self.end(a["details"]["id"])
        self.assertTrue(self.step())
        row = self.api._vq_get(b["details"]["id"])
        self.assertEqual(row["state"], "failed")
        self.assertTrue(row["reason_code"])
        self.assertTrue(row["cause"])
        self.assertNotIn(self.temp_dir.name, row["cause"])
        self.assertEqual(self.prompts(), 1)
        self.assertTrue(self.step())
        self.assertEqual(self.prompts(), 2)
        self.assertEqual(self.ledger(c["details"]["id"]).client_request_id, "cr-c")

    def test_a_cancelled_running_take_lets_the_next_one_start(self) -> None:  # study test 5
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        cancelled = asyncio.run(self.api.cancel(self.api.CancelRequest(id=a["details"]["id"], expected_project_id=None)))
        self.assertEqual(cancelled["details"]["status"], "cancelled", cancelled)
        self.assertTrue(self.step())
        self.assertEqual(self.prompts(), 2)
        self.assertEqual(self.ledger(b["details"]["id"]).state, "queued")

    def test_a_busy_ledger_puts_the_claimed_take_back_never_fails_it(self) -> None:  # T2
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        self.end(a["details"]["id"])
        with mock.patch.object(self.api._comfy_store(), "active_rows", return_value=[]), \
                mock.patch.object(self.api._comfy_store(), "create_or_get_v4",
                                  side_effect=self.api._comfy_job_store_module.ProviderBusyError()):
            self.assertTrue(self.step())  # another process won the engine between the look and the insert
        row = self.api._vq_get(b["details"]["id"])
        self.assertEqual((row["state"], row["position"]), ("waiting", 1))
        self.assertEqual(self.prompts(), 0 + 1)
        self.assertTrue(self.step())
        self.assertEqual(self.ledger(b["details"]["id"]).client_request_id, "cr-b")

    def test_a_restart_between_submit_and_start_loses_nothing_and_duplicates_nothing(self) -> None:  # study test 6
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        c = self.submit("cr-c", seed=3)
        claimed = self.api._vq_claim("999999:1")  # a process claimed b, then died before its insert
        self.assertEqual(claimed["studio_job_id"], b["details"]["id"])
        path = self.api._comfy_store().path
        self.api._comfy_job_store.close()
        self.api._comfy_job_store = self.api._comfy_job_store_module.JobStore(path)  # a new process on the same files
        self.addCleanup(self.api._comfy_job_store.close)
        self.api._vq_claims_here().clear()
        self.end(a["details"]["id"])
        while self.step():
            row = self.api._comfy_store().active_rows("comfyui-local")
            for active in row:
                self.end(active.studio_job_id)
        self.assertEqual(self.prompts(), 3)
        crids = [json.dumps(body["extra_data"]) for body in self.fake_client.submit_bodies]
        self.assertTrue("cr-b" in crids[1] and "cr-c" in crids[2], crids)
        for take in (b, c):
            self.assertEqual(self.api._vq_get(take["details"]["id"])["state"], "started")
            self.assertEqual(self.ledger(take["details"]["id"]).studio_job_id, take["details"]["id"])

    def test_a_started_take_keeps_its_author(self) -> None:  # T6: FRM-024 on the line's path
        a = self.submit("cr-a")
        h = self.submit("cr-h", seed=2, by="hermes")
        p = self.submit("cr-p", seed=3)
        for _ in range(2):
            self.end(self.api._comfy_store().active_rows("comfyui-local")[0].studio_job_id)
            self.assertTrue(self.step())
        authors = self.api._job_authors_read([h["details"]["id"], p["details"]["id"]])
        self.assertEqual(authors.get(h["details"]["id"]), "hermes")
        self.assertEqual(authors.get(p["details"]["id"], "artist"), "artist")
        self.assertEqual(self.api._FILM_CALLER.get(), "artist")  # the starter put the caller back
        del a

    def test_the_starter_polls_its_take_so_it_is_published_with_no_page(self) -> None:
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        self.end(a["details"]["id"])
        self.assertTrue(self.step())
        polled: list[str] = []

        async def engine_poll(request):
            polled.append(request.id)
            return {"details": {"id": request.id, "status": "running"}}
        with mock.patch.object(self.api, "_poll_route", side_effect=engine_poll):
            self.assertTrue(self.step())
        self.assertEqual(polled, [b["details"]["id"]])


class VideoLinePollCancelListTests(LineRouteFixture):
    def poll(self, job_id, **scope):
        return asyncio.run(self.api.poll(self.api.PollRequest(id=job_id, **scope)))

    def cancel(self, job_id, **scope):
        return asyncio.run(self.api.cancel(self.api.CancelRequest(id=job_id, **scope)))

    def jobs(self, scope="film_owner:scratch", limit=40):
        return asyncio.run(self.api.jobs_list(self.api.JobsListRequest.model_validate(
            {"schema": "studio.jobs-list/1", "owner_scope": scope, "limit": limit})))["jobs"]

    def test_poll_and_jobs_list_show_waiting_takes_with_position_in_order(self) -> None:  # study test 13
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        c = self.submit("cr-c", seed=3)
        for take, place in ((b, 1), (c, 2)):
            polled = self.poll(take["details"]["id"], expected_project_id=None)
            self.assertEqual((polled["details"]["status"], polled["details"]["position"]), ("waiting", place), polled)
            self.assertNotIn("error", polled)
        shoot = [j for j in self.jobs() if j["module"] == "shoot"]
        waiting = [j for j in shoot if j["raw_state"] == "waiting"]
        self.assertEqual([j["job_id"] for j in waiting], [b["details"]["id"], c["details"]["id"]])
        self.assertEqual([(j["state"], j["position"]) for j in waiting], [("queued", 1), ("queued", 2)])
        self.assertEqual(waiting[0]["label"], "exact artist prompt")
        self.assertIn(a["details"]["id"], [j["job_id"] for j in shoot])
        self.assertEqual(len([j for j in shoot if j["job_id"] == b["details"]["id"]]), 1)
        # The limit includes the active take; waiting takes follow it in FIFO order.
        short = self.jobs(limit=1)
        self.assertEqual([j["job_id"] for j in short], [a["details"]["id"]])
        # once started, the same id answers from the ledger
        self.end(a["details"]["id"])
        self.assertTrue(self.step())
        polled = self.poll(b["details"]["id"], expected_project_id=None)
        self.assertEqual(polled["details"]["status"], "queued")
        self.assertIsNotNone(polled["details"]["provider_job_id"])
        self.assertEqual(self.poll(c["details"]["id"], expected_project_id=None)["details"]["position"], 1)

    def test_remove_takes_a_waiting_take_out_and_it_never_runs(self) -> None:  # study test 8
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        c = self.submit("cr-c", seed=3)
        cancelled = self.cancel(b["details"]["id"], expected_project_id=None)
        self.assertEqual((cancelled["details"]["status"], cancelled["reason_code"]), ("cancelled", "cancelled"), cancelled)
        self.assertEqual(self.poll(b["details"]["id"], expected_project_id=None)["details"]["status"], "cancelled")
        self.assertEqual(self.poll(c["details"]["id"], expected_project_id=None)["details"]["position"], 1)
        self.end(a["details"]["id"])
        while self.step():
            for row in self.api._comfy_store().active_rows("comfyui-local"):
                self.end(row.studio_job_id)
        self.assertEqual(self.prompts(), 2)
        self.assertEqual(self.ledger(c["details"]["id"]).client_request_id, "cr-c")
        with self.assertRaises(self.api._comfy_job_store_module.JobNotFoundError):
            self.ledger(b["details"]["id"])
        row = next(j for j in self.jobs() if j["job_id"] == b["details"]["id"])
        self.assertEqual((row["state"], row["raw_state"]), ("cancelled", "removed"))
        dismissed = asyncio.run(self.api.jobs_dismiss(self.api.JobsDismissRequest.model_validate(
            {"owner_scope": "film_owner:scratch", "job_ids": [b["details"]["id"]]})))
        self.assertTrue(dismissed["ok"], dismissed)

    def test_a_waiting_take_cannot_be_dismissed(self) -> None:
        self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        refused = asyncio.run(self.api.jobs_dismiss(self.api.JobsDismissRequest.model_validate(
            {"owner_scope": "film_owner:scratch", "job_ids": [b["details"]["id"]]})))
        self.assertEqual(refused.get("reason_code"), "job_running", refused)

    def test_a_waiting_take_of_another_project_is_not_answered_to_a_wrong_scope(self) -> None:  # study test 14
        self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        other = "prj_" + "c" * 32
        for call in (self.poll, self.cancel):
            with self.subTest(call=call.__name__):
                answer = call(b["details"]["id"], expected_project_id=other)
                self.assertEqual(answer.get("reason_code"), "project_scope_mismatch", answer)
                self.assertNotIn("details", answer)
        self.assertEqual(self.api._vq_get(b["details"]["id"])["state"], "waiting")
        listed = [j["job_id"] for j in self.jobs(scope="film_owner:" + other)]
        self.assertNotIn(b["details"]["id"], listed)

    def test_a_take_that_could_not_start_lists_failed_with_its_cause_and_keeps_its_id(self) -> None:  # study test 15
        out = Path(self.temp_dir.name) / "out"
        out.mkdir()
        a = self.submit("cr-a")
        b = self.submit("cr-b", seed=2, save_to=str(out), requested_basename="b.mp4", approved_roots=[self.temp_dir.name])
        out.rmdir()
        self.end(a["details"]["id"])
        self.assertTrue(self.step())
        polled = self.poll(b["details"]["id"], expected_project_id=None)
        self.assertEqual(polled["details"]["id"], b["details"]["id"])
        self.assertEqual(polled["details"]["status"], "failed")
        self.assertTrue(polled["reason_text"])
        row = next(j for j in self.jobs() if j["job_id"] == b["details"]["id"])
        self.assertEqual((row["state"], row["raw_state"]), ("failed", "failed"))
        self.assertTrue(row["error"])
        self.assertNotIn(self.temp_dir.name, row["error"])

    def test_poll_cancel_and_the_list_wake_the_line(self) -> None:
        self.submit("cr-a")
        b = self.submit("cr-b", seed=2)
        before = self.wakes
        self.poll(b["details"]["id"], expected_project_id=None)
        self.jobs()
        self.cancel(b["details"]["id"], expected_project_id=None)
        self.assertGreaterEqual(self.wakes - before, 2)


class VideoLineThreadTests(LineFixture):
    def test_the_second_take_starts_without_any_poll_from_a_caller(self) -> None:  # study test 3
        store = self.api._comfy_store()

        async def engine_poll(request):  # the fake engine: a polled take has finished
            row = store.get_scoped(studio_job_id=request.id, expected_project_id=None, field_present=True)
            if not row.is_terminal:
                row = store.transition_scoped(studio_job_id=row.studio_job_id, expected_project_id=None,
                                              allowed_from=(row.state,), new_status="failed", reason_code="execution_failed")
            return self.api._receipt_from_job(row)
        with mock.patch.object(self.api, "_poll_route", side_effect=engine_poll), \
                mock.patch.object(self.api, "_VQ_POLL_SECONDS", 0.01):
            for n, crid in enumerate(("cr-a", "cr-b", "cr-c"), 1):
                self.api.SubmitRequest  # noqa: B018
                result = self._v4_comfy_submit(args={**_ARGS, "seed": n}, client_request_id=crid)
                self.assertIn("details", result, result)
            for _ in range(1000):  # no caller polls: only time passes
                if len(self.fake_client.submit_bodies) == 3 and not store.active_rows("comfyui-local") and not self.api._vq_count():
                    break
                time.sleep(0.01)
            self.api._vq_stop()
        self.assertEqual(len(self.fake_client.submit_bodies), 3)
        self.assertEqual(self.api._vq_count(), 0)
        names = [t.name for t in self.api._VQ_THREADS]
        self.assertEqual(names, ["fs-video-line"])
        self.assertTrue(self.api._VQ_THREADS[0].daemon)

    def test_the_host_start_wakes_the_line(self) -> None:
        self.assertIn(self.api._vq_on_startup, self.api.router.on_startup)
        self.api._vq_admit(_entry(1))
        with mock.patch.object(self.api, "_vq_wake") as wake:
            self.api._vq_on_startup()
        wake.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
