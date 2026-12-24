"""Takes for a place, the cases L1-L4 as repo tests (real routes, offline engine).

L1: an abort AFTER the job was created (client gone: CancelledError) keeps the place registration of the running job;
    it is withdrawn only when the job verifiably does not exist; an unknown answer keeps it pending.
L2: reconcile never withdraws a submit in flight: the registration carries submitting {owner: process token} from the
    moment it is written until the submit answered; reconcile skips a live owner's mark and cleans a crashed
    process's mark (token no longer alive, or this process's own mark that is no longer in flight here).
L3: a failed submit for an unbound clip leaves its bind revision (nothing visible) and no pending job; the retry with
    the same request and for_place (its old expected_revision) is taken, and two parallel submits for one unbound clip
    both end at the same place: revisions since expected_revision that only bind THIS clip (checked by content, never
    by the caller-writable reason) are accepted; any other change is still timeline_conflict.
L4: a job that fails or is cancelled later is recorded from its real status (Video /poll, Image /status, reconcile):
    refused job_failed / job_cancelled with the reason, never attached, and its slot is free again (the cap of open
    place jobs cannot be exhausted by failures).
"""
from __future__ import annotations

import asyncio
from unittest import mock

import pytest

from tests.backend.test_r4_loop_image import _still_cut, studio  # noqa: F401
from tests.backend.test_r4_loop_video import _place, engine, submit  # noqa: F401
from tests.backend.test_r4_place_jobs_real import _jobs, _slot, real  # noqa: F401
from tests.backend.test_r4_place_route import _read, _v1, api, env, media  # noqa: F401
from tests.backend.helpers import own_name


def _rows(env, crid):
    a = env.api
    led = a._read_client_row(crid)
    return (led.studio_job_id if led else None), (a._vq_get_by_request(crid) or {}).get("studio_job_id")


def test_l1_a_cancel_after_the_job_was_written_keeps_its_place(real, engine):
    env, p = real.env, real.p
    inner = env.api._submit_plain

    async def then_cancel(req):
        await inner(req)
        raise asyncio.CancelledError()  # the client went away after the row was written; the take still runs
    with mock.patch.object(env.api, "_submit_plain", then_cancel), pytest.raises(BaseException):
        submit(env, "cx-1", for_place=_place(env, _read(env)[0], p.clips["B"]["id"]))
    job = _rows(env, "cx-1")[0]
    assert job and _jobs(env)[job]["status"] == "pending", "a job that exists keeps its place registration"
    revision = _read(env)[0]
    engine.finish(job)
    assert _read(env)[0] == revision + 1 and job in _slot(_read(env)[1], "place_1")["takes"]


def test_l1_a_cancel_before_any_job_withdraws_and_an_unknown_answer_keeps(real, engine):
    env, p = real.env, real.p

    async def cancel_at_once(req):
        raise asyncio.CancelledError()
    with mock.patch.object(env.api, "_submit_plain", cancel_at_once), pytest.raises(BaseException):
        submit(env, "cx-2", for_place=_place(env, _read(env)[0], p.clips["B"]["id"]))
    assert _jobs(env) == {}, "no job anywhere: withdrawn"
    with mock.patch.object(env.api, "_submit_plain", cancel_at_once), \
            mock.patch.object(env.api, "_read_ledger_row", side_effect=OSError("ledger busy")), pytest.raises(BaseException):
        submit(env, "cx-3", for_place=_place(env, _read(env)[0], p.clips["B"]["id"]))
    assert [j["status"] for j in _jobs(env).values()] == ["pending"], "existence unknown: kept, reconcile decides later"


def test_l1_an_image_abort_after_acceptance_keeps_its_place(real, studio):
    env = real.env
    _still, clip = _still_cut(env, studio)
    coordinator_cls = type(env.api._image_operations_handoff(env.api._image_producer_root(studio.scope), studio.scope).producer_coordinator())
    original = coordinator_cls.submit

    async def accepted_then_cancel(self, *a, **k):
        await original(self, *a, **k)
        raise asyncio.CancelledError()
    with mock.patch.object(coordinator_cls, "submit", accepted_then_cancel):
        try:
            studio.submit(for_place={"clip": clip, "expected_revision": _read(env)[0]}, seed=31)
        except BaseException:  # noqa: BLE001 - the route may answer the cancel as an error
            pass
    pending = [j for j in _jobs(env).values() if j["status"] == "pending"]
    assert len(pending) == 1, _jobs(env)
    studio.publish(pending[0]["job_id"])
    assert _jobs(env)[pending[0]["job_id"]]["status"] == "attached"


def test_l2_a_reconcile_while_a_video_submit_derives_keeps_it(real, engine):
    env, p = real.env, real.p
    derive = env.api._place_submit_derive
    seen = {}

    def derive_with_reconcile(store, directory, project_id, target, request):
        seen["reconcile"] = env.api._place_submit_orphans(store, directory, project_id)  # another caller's reconcile now
        return derive(store, directory, project_id, target, request)
    with mock.patch.object(env.api, "_place_submit_derive", derive_with_reconcile):
        out = submit(env, "win-1", for_place=_place(env, _read(env)[0], p.clips["B"]["id"]))
    job = out["details"]["id"]
    assert _jobs(env)[job]["status"] == "pending" and "submitting" not in _jobs(env)[job], _jobs(env)
    engine.finish(job)
    assert job in _slot(_read(env)[1], "place_1")["takes"]


def test_l2_a_reconcile_while_an_image_is_sent_keeps_it(real, studio):
    env = real.env
    _still, clip = _still_cut(env, studio)
    still_fn = env.api._place_image_still

    def still_with_reconcile(store, directory, project_id, context):
        env.api._place_submit_orphans(store, directory, project_id)
        return still_fn(store, directory, project_id, context)
    with mock.patch.object(env.api, "_place_image_still", still_with_reconcile):
        sent, _ = studio.submit(for_place={"clip": clip, "expected_revision": _read(env)[0]}, seed=21)
    job = sent["data"]["image_producer_job_id"]
    assert _jobs(env)[job]["status"] == "pending"
    studio.publish(job)
    assert _jobs(env)[job]["status"] == "attached"


def test_l2_marks_of_crashed_or_finished_submits_are_cleaned_a_live_owners_kept(real, engine):
    import os
    env, p = real.env, real.p
    api = env.api
    owner = api._take_owner_module()
    marks = {"studio:" + "1" * 32: "999999:1",                              # a crashed process: withdrawn
             "studio:" + "2" * 32: owner.process_token(os.getppid()),       # another process that still runs: kept
             "studio:" + "3" * 32: owner.process_token()}                   # this process, no longer in flight: withdrawn
    for job_id, token in marks.items():
        api._place_submit_context(env.store, str(env.directory), env.ref["project_id"],
                                  api.PlaceTarget(clip=p.clips["C"]["id"], expected_revision=_read(env)[0]), job_id, "hermes",
                                  {"id": "m-" + job_id[-4:], "kind": "video"}, submitting=token)
    assert {j["job_id"] for j in _jobs(env).values()} == set(marks)
    out = env.call("continuo_timeline_place_job_reconcile", project_ref=env.ref)
    assert out["ok"] and set(_jobs(env)) == {"studio:" + "2" * 32}, _jobs(env)


def test_l3_a_retry_after_a_failed_submit_on_an_unbound_clip_is_taken(real, engine):
    env, p = real.env, real.p
    a = p.clips["A"]["id"]
    r0 = _read(env)[0]
    busy = {"error": "Generation submission failed: The take line is busy; try again", "reason_code": "provider_busy"}

    async def busy_once(req):
        return dict(busy)
    with mock.patch.object(env.api, "_submit_plain", busy_once):
        failed = submit(env, "busy-1", for_place=_place(env, r0, a), requested_basename="busy.mp4")
    assert failed["reason_code"] == "provider_busy" and failed["place"]["job"] is None and failed["place"]["bound"]["created"] is True
    assert _read(env)[0] == r0 + 1 and _jobs(env) == {}, "left behind: the bind revision only"
    retry = submit(env, "busy-1", for_place=_place(env, r0, a), requested_basename="busy.mp4")
    assert retry["details"]["status"] == "queued" and retry["place"]["job"]["job_id"] == retry["details"]["id"], retry
    assert _read(env)[0] == r0 + 1 and retry["place"]["bound"] == {"place": failed["place"]["place"], "created": False}


def test_l3_after_another_edit_the_old_revision_still_conflicts(real, engine):
    env, p = real.env, real.p
    a = p.clips["A"]["id"]
    r0 = _read(env)[0]

    async def busy_once(req):
        return {"error": "busy", "reason_code": "provider_busy"}
    with mock.patch.object(env.api, "_submit_plain", busy_once):
        submit(env, "busy-2", for_place=_place(env, r0, a))
    assert env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=r0 + 1,
                    ops=[{"op": "set_label", "clip": a, "label": "A2"}])["ok"]
    again = submit(env, "busy-2", for_place=_place(env, r0, a))
    assert again["reason_code"] == "timeline_conflict" and "details" not in again, again
    forged = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=_read(env)[0],
                      ops=[{"op": "set_label", "clip": a, "label": "A3"}], reason="Replace take: the clip's own alternatives")
    assert forged["ok"]
    still = submit(env, "busy-3", for_place=_place(env, _read(env)[0] - 1, a))
    assert still["reason_code"] == "timeline_conflict", "a revision is taken as a bind by its content, never by its reason"


def test_l3_two_parallel_submits_for_one_unbound_clip_both_land_at_one_place(real, engine):
    import threading
    env, p = real.env, real.p
    a = p.clips["A"]["id"]
    r0 = _read(env)[0]
    out = [None, None]

    def run(i):
        out[i] = submit(env, f"par-{i}", for_place=_place(env, r0, a))
    threads = [threading.Thread(target=run, args=(i,)) for i in (0, 1)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert all(o.get("details") and o["place"]["job"] for o in out), out
    assert out[0]["place"]["place"] == out[1]["place"]["place"] and _read(env)[0] == r0 + 1, "one bind, one place"
    assert sorted(j["status"] for j in _jobs(env).values()) == ["pending", "pending"]


def _fail(real, job):
    pid = real.env.ref["project_id"]
    for before, state in (("queued", "running"), ("running", "failed")):
        real.videos.transition_scoped(studio_job_id=job, expected_project_id=pid, allowed_from=(before,), new_status=state,
                                      reason_code="execution_failed" if state == "failed" else None)


def test_l4_a_video_job_that_fails_later_is_recorded_and_frees_its_slot(real, engine):
    env, p = real.env, real.p
    pj = env.api._timeline_module("place_jobs")
    with mock.patch.object(pj, "MAX_JOBS", 2):
        revision = _read(env)[0]
        jobs = [submit(env, "fl-1", for_place=_place(env, revision, p.clips["B"]["id"]))["details"]["id"]]
        _fail(real, jobs[0])
        polled = asyncio.run(env.api.poll(env.api.PollRequest(id=jobs[0], expected_project_id=env.ref["project_id"])))
        assert polled["details"]["status"] == "failed"
        assert _jobs(env)[jobs[0]]["refused"]["code"] == "job_failed", "the poll alone records it"
        jobs.append(submit(env, "fl-2", for_place=_place(env, revision, p.clips["B"]["id"]))["details"]["id"])
        _fail(real, jobs[1])  # no poll reached it: reconcile records it
        env.call("continuo_timeline_place_job_reconcile", project_ref=env.ref)
        ended = _jobs(env)
        assert [ended[j]["status"] for j in jobs] == ["refused", "refused"] and {ended[j]["refused"]["code"] for j in jobs} == {"job_failed"}, ended
        assert "execution_failed" in ended[jobs[0]]["refused"]["message"] and _read(env)[0] == revision, "never attached"
        third = submit(env, "fl-3", for_place=_place(env, _read(env)[0], p.clips["B"]["id"]))
        assert third.get("details") and third["place"]["job"]["status"] == "pending", third


def test_l4_an_image_that_fails_later_is_recorded(real, studio):
    import importlib
    env = real.env
    _still, clip = _still_cut(env, studio)
    sent, _ = studio.submit(for_place={"clip": clip, "expected_revision": _read(env)[0]}, seed=41)
    job = sent["data"]["image_producer_job_id"]
    krea = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")

    async def failed(adapter_self, pid, **kwargs):
        return krea.PollOutcome("failed", "failed", reason="execution_failed")
    with mock.patch.object(krea.Krea2CreateAdapter, "poll", failed):
        out = env.call("continuo_image_poll", schema="studio.image-producer-operation/1", kind="image_producer_status",
                       owner_scope=studio.scope, image_producer_job_id=job)
    assert out["data"]["state"] == "failed", out
    assert _jobs(env)[job]["status"] == "refused" and _jobs(env)[job]["refused"]["code"] == "job_failed", _jobs(env)


# Hints and gaps: retryable/next on the for_place refusals; m18 (a picture that fails at once leaves no pending job);
# m23 (the same operation id for another clip is request_id_conflict).
def test_the_for_place_refusals_say_retryable_and_next(real, engine):
    env, p = real.env, real.p
    api = env.api
    out = asyncio.run(api.submit(api.SubmitRequestForPlace(schema="studio.generation-request/1", provider_id="comfyui-local", target_id="minimax-h3-t2v",
                                                           args={"prompt": "x", "seed": 1}, client_request_id="np-1",
                                                           for_place=api.PlaceTarget(clip=p.clips["B"]["id"], expected_revision=0))))
    assert out["place_refused"]["code"] == "for_place_project_missing" and out["place_refused"]["retryable"] is False and out["place_refused"]["next"], out
    with mock.patch.object(api, "_h3k_fans_out", return_value=True):
        batch = submit(env, "np-2", for_place=_place(env, _read(env)[0], p.clips["B"]["id"]))
    assert batch["place_refused"]["retryable"] is False and batch["place_refused"]["next"], batch


def test_m18_a_picture_that_fails_at_once_leaves_no_pending_job_and_m23_another_clip_conflicts(real, studio):
    import importlib
    env = real.env
    _still, clip = _still_cut(env, studio)
    krea = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")

    async def refused(adapter_self, **kwargs):
        return krea.SubmitOutcome("refused", reason="invalid_request")
    with mock.patch.object(krea.Krea2CreateAdapter, "submit", refused):
        sent, _ = studio.submit(for_place={"clip": clip, "expected_revision": _read(env)[0]}, seed=51)
    assert sent["data"]["state"] in ("failed", "quarantined") and sent["data"]["place"]["job"] is None, sent
    assert not [j for j in _jobs(env).values() if j["status"] == "pending"], _jobs(env)
    first, body = studio.submit(for_place={"clip": clip, "expected_revision": _read(env)[0]}, seed=52)
    assert first["ok"], first
    other = _v1(_read(env)[1])["A"]["id"]
    again = env.call("continuo_image_submit", **{**body, "for_place": {"clip": other, "expected_revision": _read(env)[0]}})
    assert again["ok"] is False and again["data"]["error"]["code"] == "request_id_conflict", again
    assert again["data"]["error"]["retryable"] is False and again["data"]["error"]["next"]


def _raw(env, job_id):
    return next(e for e in env.store.read_place_jobs(env.directory, project_id=env.ref["project_id"])["jobs"] if e["job_id"] == job_id)


def test_l2_another_process_sees_the_mark_and_the_mark_goes_with_the_answer(real, engine):
    """Seen from another process (its own token, an empty in-flight set) a submit in flight is kept by its mark alone;
    once the submit answered, the record carries no mark."""
    env, p = real.env, real.p
    api = env.api
    derive = api._place_submit_derive
    seen = {}

    def derive_seen_elsewhere(store, directory, project_id, target, request):
        job_id = next(e["job_id"] for e in store.read_place_jobs(directory, project_id=project_id)["jobs"] if e["status"] == "pending")
        seen["mark"] = _raw(env, job_id).get("submitting")
        with mock.patch.object(api, "_PLACE_SUBMITS_IN_FLIGHT", set()), mock.patch.object(api, "_place_submit_owner", return_value="1:1"):
            api._place_submit_orphans(store, directory, project_id)
        seen["kept"] = any(e["job_id"] == job_id for e in store.read_place_jobs(directory, project_id=project_id)["jobs"])
        return derive(store, directory, project_id, target, request)
    with mock.patch.object(api, "_place_submit_derive", derive_seen_elsewhere):
        out = submit(env, "other-1", for_place=_place(env, _read(env)[0], p.clips["B"]["id"]))
    assert seen["mark"] == {"owner": api._place_submit_owner()} and seen["kept"], seen
    assert "submitting" not in _raw(env, out["details"]["id"])


def test_l3_a_revision_that_binds_the_clip_and_changes_more_is_no_bind(real, engine):
    env, p = real.env, real.p
    a, b = p.clips["A"]["id"], p.clips["B"]["id"]
    r0 = _read(env)[0]
    both = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=r0,
                    ops=[{"op": "bind_place", "clip": a}, {"op": "set_label", "clip": b, "label": "B2"}])
    assert both["ok"], both
    out = submit(env, "mixed-1", for_place=_place(env, r0, a))
    assert out["reason_code"] == "timeline_conflict" and "details" not in out, out
