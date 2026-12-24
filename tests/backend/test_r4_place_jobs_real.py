"""CUT-129: a job submitted with replace_take's context attaches its result through the REAL completion
paths, with no caller-supplied result. Offline and synthetic: no ComfyUI (its client is a stub that fails on any use),
no GPU, no network.

* Video: a real generation ledger (job_store.JobStore, Contract 3, provider comfyui-local) holds the take; it is made
  ready and published like the Comfy publisher does; the Video page's real /poll route answers its receipt, and the
  hook after that receipt (_timeline_place_jobs_after_shoot) attaches the take to the place: once, never selected.
* Image: a real producer job of the project's owner scope (film_owner:<project>) is accepted, bound with replace_take,
  published by the real picture publisher (image_import.publish) and announced through _announce_image_jobs, the one
  function every Image route calls when a job changes state; the hook there attaches the picture.
* A refused result (clip deleted) stays reachable: the take and the picture are listed by the project's Media feed.
* A completion the hook missed (it never fails its route) is caught by reconcile: a pending job whose take is now
  published is finished and attached.
"""
from __future__ import annotations

import asyncio
import importlib
import secrets
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.backend.test_jobs_list_route import _PACKAGE_NAME, _load_package
from tests.backend.test_r4_place_route import B2, C2, FOREIGN, TA, TC, _apply, _read, _two_places, _v1, _video, api, env, media  # noqa: F401
from tests.backend.helpers import own_name


class _Ledger:
    """The real ledger; the synthetic sources of the A-B-C project answer as ready takes too."""

    def __init__(self, real, extra):
        self._real, self._extra = real, extra

    def get_job(self, job_id):
        if job_id in self._extra:
            return self._extra[job_id]
        return self._real.get_job(job_id)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _NoComfy:
    def __init__(self, *args, **kwargs):
        pass

    def __getattr__(self, name):
        raise AssertionError(f"ComfyUI was contacted ({name})")


@pytest.fixture
def real(env, tmp_path):
    package = _load_package()
    job_store = importlib.import_module(f"{_PACKAGE_NAME}.job_store")
    clock = [1000.0]
    videos = job_store.JobStore(tmp_path / "gen.sqlite3", clock=lambda: clock[0])
    pid = env.ref["project_id"]
    renders = tmp_path / "renders"
    renders.mkdir()
    extra = {t: SimpleNamespace(project_id=pid, state="ready", published_path=str(env.media["take"]), request={}) for t in (TA, TC, B2, C2)}
    ledger = _Ledger(videos, extra)

    def take(name):
        """A Video job of this project, submitted (queued); publish() makes it ready and published like the publisher."""
        out = _video(renders / f"{name}.mp4", 121, "256x144", "testsrc2")
        request = package.GenerationRequest(client_request_id=name, provider_id="comfyui-local", target_id="minimax-h3-t2v",
                                            args={"duration_seconds": 5, "prompt": name, "seed": 1}, save_to=str(out),
                                            approved_roots=[str(renders)], project_id=pid)
        job = videos.create_or_get_job(request, connection_id="local-loopback", frozen_destination=str(renders),
                                       requested_basename=f"{name}.mp4", state="queued")

        def publish():
            clock[0] += 1
            videos.set_output_identity(job.studio_job_id, {"filename": f"{name}.mp4"})
            videos.transition(job.studio_job_id, "running")
            videos.transition(job.studio_job_id, "ready")
            lease = videos.acquire_publication_lease(job.studio_job_id, "fixture", now=clock[0], lease_seconds=100.0)
            videos.release_publication_lease(job.studio_job_id, lease.owner_id, lease.token, now=clock[0], published_path=str(out),
                                             source_media_sha256="s" * 64, published_file_sha256="p" * 64)
        return job.studio_job_id, publish

    with mock.patch.object(env.api, "_comfy_store", return_value=ledger), \
            mock.patch.object(env.api._comfy_client_module, "ComfyUIClient", _NoComfy):
        p = _two_places(env)
        out = _apply(env, p.revision, p.ops)
        assert out["ok"], out
        p.revision, p.state = _read(env)
        yield SimpleNamespace(env=env, p=p, take=take, videos=videos)
    videos.close()


def _replace(env, clip, job_id):
    revision = _read(env)[0]
    out = env.call("continuo_timeline_replace_take", project_ref=env.ref, expected_revision=revision, clip=clip, job_id=job_id)
    assert out["ok"], out
    return out["data"]


def _poll(env, job_id):
    return asyncio.run(env.api.poll(env.api.PollRequest(id=job_id)))


def _slot(state, ident):
    return next(s for s in state["slots"] if s["id"] == ident)


def _jobs(env):
    return {j["job_id"]: j for j in env.call("continuo_timeline_read", project_ref=env.ref)["data"].get("place_jobs", [])}


def test_a_video_job_submitted_with_the_context_attaches_through_the_real_poll_once(real):
    env, p = real.env, real.p
    job_id, publish = real.take("c-retake")
    data = _replace(env, p.clips["C"]["id"], job_id)
    assert data["job"]["status"] == "pending" and data["context"]["place"] == "place_2"
    running = _poll(env, job_id)
    assert running["details"]["status"] != "ready" and _jobs(env)[job_id]["status"] == "pending"
    revision = _read(env)[0]
    publish()
    receipt = _poll(env, job_id)
    assert receipt["details"]["status"] == "ready", receipt
    state = _read(env)[1]
    assert _read(env)[0] == revision + 1 and _slot(state, "place_2")["takes"][-1] == job_id
    assert _slot(state, "place_2")["selected"] == TC and _v1(state)["C"]["source"]["ref"] == TC, "never selected"
    assert _jobs(env)[job_id]["status"] == "attached"
    _poll(env, job_id)
    assert _read(env)[0] == revision + 1 and _slot(_read(env)[1], "place_2")["takes"].count(job_id) == 1, "a second poll adds nothing"


def test_a_refused_video_result_stays_in_the_media_feed(real):
    env, p = real.env, real.p
    job_id, publish = real.take("b-retake")
    _replace(env, p.clips["B"]["id"], job_id)
    out = _apply(env, _read(env)[0], [{"op": "delete", "clips": [p.clips["B"]["id"]]}])
    assert out["ok"], out
    publish()
    _poll(env, job_id)
    assert _jobs(env)[job_id]["refused"]["code"] == "place_gone"
    feed = env.call("continuo_media_feed", schema="studio.media-feed/1", owner_scope=f"film_owner:{env.ref['project_id']}")
    assert job_id in {i.get("item_id") for i in feed["data"].get("items", [])}, feed


def test_reconcile_catches_a_completion_the_hook_missed(real):
    env, p = real.env, real.p
    job_id, publish = real.take("missed")
    _replace(env, p.clips["C"]["id"], job_id)
    publish()  # published, but no poll reached the hook (the app was closed)
    assert _jobs(env)[job_id]["status"] == "pending"
    fixed = env.call("continuo_timeline_place_job_reconcile", project_ref=env.ref)["data"]["jobs"]
    assert [(j["job_id"], j["status"]) for j in fixed] == [(job_id, "attached")]
    assert job_id in _slot(_read(env)[1], "place_2")["takes"]


@pytest.fixture
def pictures(real, tmp_path):
    env = real.env
    composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
    home = tmp_path / "image-home"
    home.mkdir()
    patches = [mock.patch.object(env.api, "_active_hermes_home", return_value=home),
               mock.patch.object(composition, "_active_hermes_home", return_value=home)]
    for patch in patches:
        patch.start()
    root = composition.ImageFilmCompositionRoot.open()
    root_patch = mock.patch.object(env.api, "_IMAGE_FILM_ROOT", root)
    root_patch.start()
    root.open_project(env.directory, expected_project_id=env.ref["project_id"])  # the app opened the project
    scope = f"film_owner:{env.ref['project_id']}"
    imported = importlib.import_module(env.api._image_contract_module().__package__ + ".image_import")

    def accepted(seed):
        """A producer job of the project's scope, accepted (not published yet), as the import route makes one."""
        import io
        import numpy as np
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(np.random.default_rng(seed).integers(0, 256, size=(48, 80, 3), dtype=np.uint8), "RGB").save(buf, format="PNG")
        png, facts = imported.decode(buf.getvalue())
        handoff = env.api._image_operations_handoff(env.api._image_producer_root(scope), scope)
        jobs, states = handoff.producer_jobs(), handoff.image_states()
        collector, _reader = handoff.result_services()
        key = imported.idempotency_key(scope, facts["source_sha256"])
        working = states.ensure_working_context("imgop_" + secrets.token_hex(16))
        claim = states.load_current_owner(working["context_id"], working["work_id"], "draft", None)
        basis = {k: claim[k] for k in ("context_id", "work_id", "basis_kind", "revision_id", "draft_generation", "basis_content_sha256")}
        policy = {"mode": "current", "owner_token": claim["owner_token"], "expected_revision": claim["expected_revision"]}
        provenance = {"schema": imported.SCHEMA, "file_name": f"retake {seed}.png",
                      **{k: facts[k] for k in ("source_sha256", "picture_sha256", "source_format", "bit_depth", "orientation", "icc", "alpha")}}
        job, _ = jobs.accept(key, imported.build_snapshot(provenance, facts["width"], facts["height"], basis, policy), key)

        def publish(announce=True):
            before = job.get("state")
            done = imported.publish(jobs, collector.ingestor, job, png)
            if announce:
                env.api._announce_image_jobs([(job["image_producer_job_id"], before, done.get("state"))], scope)
            return done
        return job["image_producer_job_id"], publish

    yield SimpleNamespace(accepted=accepted, scope=scope)
    root_patch.stop()
    root.close()
    for patch in reversed(patches):
        patch.stop()


def test_an_image_job_attaches_through_the_image_announce_funnel_and_a_refused_one_stays_in_media(real, pictures):
    env, p = real.env, real.p
    job_id, publish = pictures.accepted(5)
    _replace(env, p.clips["C"]["id"], job_id)
    revision = _read(env)[0]
    assert publish()["state"] == "published"
    state = _read(env)[1]
    assert _read(env)[0] == revision + 1 and _slot(state, "place_2")["takes"][-1] == job_id and _slot(state, "place_2")["selected"] == TC
    assert _jobs(env)[job_id]["status"] == "attached"
    lost, publish_lost = pictures.accepted(6)
    _replace(env, p.clips["B"]["id"], lost)
    assert _apply(env, _read(env)[0], [{"op": "delete", "clips": [p.clips["B"]["id"]]}])["ok"]
    publish_lost()
    assert _jobs(env)[lost]["refused"]["code"] == "place_gone"
    feed = env.call("continuo_media_feed", schema="studio.media-feed/1", owner_scope=pictures.scope)
    assert lost in {i.get("item_id") for i in feed["data"].get("items", [])}, feed


def test_a_published_new_job_report_reaches_the_hook_too_and_the_hook_never_fails_its_route(real, pictures):
    """Some Image routes report a job as new and published at once (before None); a broken ledger never fails them."""
    env, p = real.env, real.p
    job_id, publish = pictures.accepted(7)
    _replace(env, p.clips["C"]["id"], job_id)
    with mock.patch.object(env.api, "_timeline_place_jobs_published", side_effect=OSError("disk")):
        env.api._announce_image_jobs([(job_id, None, "published")], pictures.scope)  # does not raise
    assert _jobs(env)[job_id]["status"] == "pending"
    publish()
    env.api._announce_image_jobs([(job_id, None, "published")], pictures.scope)
    assert _jobs(env)[job_id]["status"] == "attached"


def test_one_failing_job_does_not_keep_the_next_published_job_from_its_place(real, pictures):
    env, p = real.env, real.p
    first, publish_first = pictures.accepted(8)
    second, publish_second = pictures.accepted(9)
    _replace(env, p.clips["B"]["id"], first)
    _replace(env, p.clips["C"]["id"], second)
    publish_first(announce=False)
    real_published = env.api._timeline_place_jobs_published
    with mock.patch.object(env.api, "_timeline_place_jobs_published",
                           side_effect=lambda pid, job: (_ for _ in ()).throw(OSError("disk")) if job == first else real_published(pid, job)):
        done = publish_second(announce=False)
        env.api._announce_image_jobs([(first, "ingested", "published"), (second, "ingested", done.get("state"))], pictures.scope)
    assert _jobs(env)[first]["status"] == "pending", "the failing one waits for reconcile"
    assert _jobs(env)[second]["status"] == "attached"



def test_q2_the_image_hook_never_blocks_the_event_loop_and_attaches_once(real, pictures):
    """An Image route announces on the event loop; the attach runs off the loop (one revision for
    three reports of the same publication), a ticker on the loop keeps running, a failing attach never reaches the route."""
    import time
    env, p = real.env, real.p
    job_id, publish = pictures.accepted(11)
    _replace(env, p.clips["C"]["id"], job_id)
    done = publish(announce=False)
    revision = _read(env)[0]
    slow_real = env.api._timeline_place_jobs_published

    def slow(project_id, job):
        time.sleep(0.6)
        return slow_real(project_id, job)

    async def route_like():
        ticks = []
        loop = asyncio.get_running_loop()

        async def ticker():
            for _ in range(10):
                start = loop.time()
                await asyncio.sleep(0.02)
                ticks.append(loop.time() - start)

        tick = asyncio.ensure_future(ticker())
        await asyncio.sleep(0)
        start = time.perf_counter()
        for _ in range(3):
            env.api._announce_image_jobs([(job_id, "ingested", done.get("state"))], pictures.scope)
        spent = time.perf_counter() - start
        await tick
        pending = list(getattr(env.api, "_TIMELINE_PLACE_JOB_PENDING", ()))
        if pending:
            await asyncio.gather(*pending)
        return spent, max(ticks)

    with mock.patch.object(env.api, "_timeline_place_jobs_published", side_effect=slow):
        spent, worst_tick = asyncio.run(route_like())
    assert spent < 0.2 and worst_tick < 0.3, (spent, worst_tick)
    state = _read(env)[1]
    assert _read(env)[0] == revision + 1 and _slot(state, "place_2")["takes"].count(job_id) == 1
    assert _jobs(env)[job_id]["status"] == "attached"

    async def failing():
        with mock.patch.object(env.api, "_timeline_place_jobs_published", side_effect=OSError("disk")):
            env.api._announce_image_jobs([(job_id, "ingested", "published")], pictures.scope)
            pending = list(getattr(env.api, "_TIMELINE_PLACE_JOB_PENDING", ()))
            if pending:
                await asyncio.gather(*pending)
        return True

    assert asyncio.run(failing())
