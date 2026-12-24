"""An Image receipt reaches the existing project store without a page poll."""
import asyncio
import importlib
import multiprocessing
import os
import threading
from pathlib import Path
from unittest import mock

import pytest
from tests.backend import test_comfyui_preview as preview
from tests.backend import test_image_catalog_workflow as workflow
from tests.backend import test_subscription_image as subscription
from tests.backend import test_w46_catalog_live_preview as frames
from tests.backend.helpers import load_repository_plugin_api, own_name


@pytest.fixture(scope="module", autouse=True)
def api_of_the_registered_package():
    """Files that ran before may have loaded the backend again. The kept API then uses other module objects than an import
    by name returns, and a stand-in for the engine set on the imported ones never reaches it."""
    modules = workflow.support.Modules
    kept = modules.load()
    if importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint") is not kept._image_follow_endpoint:
        modules.api = load_repository_plugin_api()
    yield
    modules.api = kept


@pytest.fixture(autouse=True)
def answering_engine():
    workflow.support.Modules.load()
    endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
    with mock.patch.object(endpoint, "reachable", return_value=True):
        yield


async def wait_for(read, expected, timeout=4):
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        value = await asyncio.to_thread(read)
        if value == expected or asyncio.get_running_loop().time() >= deadline:
            assert value == expected
            return
        await asyncio.sleep(0.02)


def test_a_submitted_picture_reaches_the_store_without_a_page_poll():
    async def run(scene):
        endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        api = scene.api
        jobs = scene.root.scratch_operations().producer_jobs()
        api._vq_stop()  # The fixture has already created a source picture.
        with (mock.patch.object(endpoint, "engine_in_use", return_value="http://127.0.0.1:39171"),
              mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.05, create=True)):
            try:
                for handler in api.router.on_startup:
                    handler()
                response = await scene.http.post("/projects/image-producer/workflow-submit", json=workflow.workflow_body())
                assert response.status_code == 200, response.text
                receipt = response.json()
                job_id = receipt["image_producer_job_id"]
                assert receipt["state"] == "queued"
                await wait_for(lambda: jobs.get_job(job_id)["state"], "published")
                assert len(scene.engine.submits) == 1
            finally:
                api._vq_stop()

    asyncio.run(workflow.with_scene(run))


def startup(api):
    for handler in api.router.on_startup:
        handler()


async def submit(scene, **change):
    response = await scene.http.post("/projects/image-producer/workflow-submit", json={**workflow.workflow_body(), **change})
    assert response.status_code == 200 and response.json()["state"] == "queued", response.text
    return response.json()


def test_a_booting_engine_is_not_evidence_that_the_picture_was_lost():
    async def run(scene):
        api = scene.api
        api._vq_stop()
        endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        origin = "http://127.0.0.1:39171"
        history = scene.engine.history
        seen, checks = [], []
        stage = "off"

        def health(url):
            # Only the follower's own questions count: a thread left by another test may look for a ComfyUI just now.
            if endpoint.IMAGE_FOLLOWING.get() is None and threading.current_thread().name != "fs-image-follower":
                return False
            checks.append((stage, url))
            return url == origin and stage == "ready"

        async def engine_history(pid):
            seen.append((stage, endpoint.job_origin()))
            if stage == "off":
                raise scene.engine._unreachable()
            if stage == "booting":
                return {}
            return await history(pid)

        with (mock.patch.object(endpoint, "engine_in_use", return_value=origin) as current,
              mock.patch.object(endpoint, "reachable", side_effect=health),
              mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.05),
              mock.patch.object(api, "_RECONCILE_RETRY_SECONDS", 0.02),
              mock.patch.object(scene.engine, "history", engine_history)):
            try:
                job = (await submit(scene))["image_producer_job_id"]
                jobs = scene.root.scratch_operations().producer_jobs()
                current.return_value = "http://127.0.0.1:39172"
                await wait_for(lambda: ("off", origin) in checks, True)
                assert jobs.get_job(job)["state"] == "queued"
                stage = "booting"
                await wait_for(lambda: checks.count(("booting", origin)) >= 2, True)
                assert jobs.get_job(job)["state"] == "queued"
                stage = "ready"
                await wait_for(lambda: jobs.get_job(job)["state"], "published")
                assert {url for _, url in seen + checks} == {origin}
                assert {phase for phase, _ in seen} == {"ready"}
                assert len(scene.engine.submits) == 1
            finally:
                api._vq_stop()

    asyncio.run(workflow.with_scene(run))


def reopen(scene):
    scene.api._vq_stop()
    scene.root_patch.stop()
    scene.root.close()
    scene.root = scene.composition.ImageFilmCompositionRoot.open()
    scene.root_patch = mock.patch.object(scene.api, "_IMAGE_FILM_ROOT", scene.root)
    scene.root_patch.start()
    scene.api._RECONCILE_LAST_TRY.clear()
    scene.api._READY_COLLECT_LAST_TRY.clear()
    return scene.root.scratch_operations()


@pytest.mark.parametrize("before", ["running", "finished", "ingested"])
def test_restart_brings_home_two_scopes(before):
    async def run(scene):
        api = scene.api
        endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        api._vq_stop()
        base = Path(scene.tmp.name) / "project"
        base.mkdir()
        project = (await scene.http.post("/projects/create", json={"directory": str(base), "name": "Synthetic"})).json()
        scope = "film_owner:" + project["project"]["project_id"]
        with mock.patch.object(endpoint, "engine_in_use", return_value="http://127.0.0.1:39171"):
            first = await submit(scene, owner_scope=scope)
            second = await submit(scene, operation_id="imgop_" + "b" * 32)
        ids = [row["image_producer_job_id"] for row in (first, second)]
        assert first["result_name"].endswith(".png")
        api._vq_stop()
        handoff = scene.root.scratch_operations()
        jobs = handoff.producer_jobs()
        if before == "running":
            for job_id in ids:
                jobs.transition(job_id, "running")
        else:
            status = await handoff.producer_coordinator().status(ids[0])
            assert status["state"] == "ready"
        if before == "ingested":
            store_type = type(jobs)
            with mock.patch.object(store_type, "record_published", side_effect=RuntimeError("Stopped before commit")):
                with pytest.raises(RuntimeError, match="Stopped before commit"):
                    await handoff.result_services()[0].collect(ids[0], status["output_descriptor"])
            assert jobs.get_job(ids[0])["state"] == "ingested"
        jobs = reopen(scene).producer_jobs()
        original_view = scene.engine.view
        fetched = []

        async def view(ref):
            fetched.append(ref["filename"])
            return await original_view(ref)

        assert not any(t.name == "fs-image-follower" for t in threading.enumerate())
        with (mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.05),
              mock.patch.object(scene.engine, "view", view),
              mock.patch.object(api.film_events, "jobs_changed") as changed):
            try:
                startup(api)
                for job_id in ids:
                    await wait_for(lambda: jobs.get_job(job_id)["state"], "published")
                await wait_for(lambda: any(call.args == ([ids[0]], "published", scope) for call in changed.call_args_list), True)
                assert len(fetched) == (1 if before == "ingested" else 2)
                assert len(scene.engine.submits) == 2
                assert api._image_result_names(scope)[ids[0]] == first["result_name"]
            finally:
                api._vq_stop()

    asyncio.run(workflow.with_scene(run))


def test_forgotten_prompt_is_a_loss_only_on_its_answering_engine():
    async def run(scene):
        api = scene.api
        api._vq_stop()
        endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        origin = "http://127.0.0.1:39171"
        with (mock.patch.object(endpoint, "engine_in_use", return_value=origin),
              mock.patch.object(endpoint, "reachable", side_effect=lambda url: url == origin),
              mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.05),
              mock.patch.object(scene.engine, "history", return_value={})):
            try:
                job = (await submit(scene))["image_producer_job_id"]
                jobs = scene.root.scratch_operations().producer_jobs()
                await wait_for(lambda: jobs.get_job(job).get("quarantine_reason"), "job_lost")
                assert len(scene.engine.submits) == 1
            finally:
                api._vq_stop()

    asyncio.run(workflow.with_scene(run))


def test_paid_result_is_fetched_after_startup_without_a_second_provider_request(tmp_path):
    fake = subscription.FakeCodex(tmp_path)

    async def run(scene, provider):
        api = scene.api
        api._vq_stop()
        response = await scene.http.post("/projects/image-producer/workflow-submit", json=subscription.body())
        assert response.status_code == 200, response.text
        job = response.json()["image_producer_job_id"]
        coordinator = scene.root.scratch_operations().producer_coordinator()
        await coordinator.adapter.routes[subscription.CREATE].tasks[job]
        api._vq_stop()
        subscription._restart(scene, provider)
        jobs = scene.root.scratch_operations().producer_jobs()
        with mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.05):
            try:
                startup(api)
                await wait_for(lambda: jobs.get_job(job)["state"], "published")
                assert len(fake.calls) == 1
                assert scene.engine.submits == []
            finally:
                api._vq_stop()

    asyncio.run(subscription._scene(run, fake))


def test_history_survives_without_a_page_and_the_follower_then_ends():
    async def run(scene):
        api = scene.api
        api._vq_stop()
        hub = preview._module().PreviewHub("ws://unused")
        hub.ensure_started = lambda: None
        endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        with (mock.patch.object(endpoint, "engine_in_use", return_value="http://127.0.0.1:39171"),
              mock.patch.object(api, "_IMAGE_PREVIEW_HUB", hub),
              mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.1)):
            try:
                startup(api)
                active = lambda: any(t.name == "fs-image-follower" for t in threading.enumerate())
                assert not active()
                job = (await submit(scene))["image_producer_job_id"]
                pid = scene.engine.submits[0]["prompt_id"]
                hub.handle(preview.progress(pid, 1, 8))
                hub.handle(frames._jpeg_frame())
                await wait_for(lambda: api._image_step_store().has(job), True)
                await wait_for(active, False)
                answer = (await scene.http.get("/image/steps", params={"job": job, "scope": workflow.support.SCOPE})).json()
                assert answer["source"] == "stored" and [frame["step"] for frame in answer["frames"]] == [1]
            finally:
                api._vq_stop()

    asyncio.run(workflow.with_scene(run))


def test_plugin_unload_stops_the_follower_before_its_next_look():
    from types import SimpleNamespace
    from tests.backend.test_register_without_backend import _tools

    async def run(scene):
        api = scene.api
        api._vq_stop()
        callbacks = []
        _tools().register_route_tools(SimpleNamespace(register_tool=lambda **kwargs: None, on_unload=callbacks.append), api=api)
        await submit(scene)
        assert any(t.name == "fs-image-follower" for t in threading.enumerate())
        for callback in callbacks:
            callback()
        assert not any(t.name == "fs-image-follower" for t in threading.enumerate())

    asyncio.run(workflow.with_scene(run))


async def page_poll(scene, job):
    return (await scene.http.post("/projects/image-producer/status", json={
        "schema": workflow.support.OP_SCHEMA, "kind": "image_producer_status",
        "owner_scope": workflow.support.SCOPE, "image_producer_job_id": job})).json()


def image_racer(home, channel, at_fetch, barrier):
    # This process has its own collector and coordinator. Only provider I/O is replaced.
    api = workflow.support.Modules.load()
    composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
    client = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
    endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
    jobs_type = importlib.import_module(own_name("film_suite_generation") + ".image_job_store").ImageProducerJobStore
    engine = workflow.support.FakeEngine()
    published = []
    record = jobs_type.record_published

    def record_once(store, job, **kwargs):
        published.append(job)
        return record(store, job, **kwargs)

    async def view(ref):
        at_fetch.set()
        await asyncio.to_thread(barrier.wait, 15)
        return subscription._png(1024, 1024, (index, 30, 125))

    class Client:
        def __getattr__(self, name):
            return getattr(engine, name)

        async def view(self, ref):
            return await view(ref)

    with (mock.patch.object(composition, "_active_hermes_home", return_value=home),
          mock.patch.object(api, "_active_hermes_home", return_value=home),
          mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.05),
          mock.patch.object(client, "ComfyUIClient", Client),
          mock.patch.object(endpoint, "reachable", return_value=True),
          mock.patch.object(jobs_type, "record_published", record_once)):
        handoff = api._image_film_root().scratch_operations()
        jobs = handoff.producer_jobs()
        handoff.producer_coordinator()  # Neither contender should spend the race loading the backend.
        channel.send("ready")
        while work := channel.recv():
            entry, job, index = work
            engine.submits[:] = [entry]
            startup(api)
            asyncio.run(wait_for(lambda: jobs.get_job(job)["state"], "published", 20))
            api._vq_stop()
            channel.send(published[:])
            published.clear()
        api._image_film_root().close()


def test_a_page_and_a_follower_racing_publish_once_in_each_of_twenty_rounds():
    async def run(scene):
        api = scene.api
        api._vq_stop()
        endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        jobs = scene.root.scratch_operations().producer_jobs()
        collector = scene.root.scratch_operations().result_services()[0]
        collect = collector.collect
        record = type(jobs).record_published

        async def held_view(ref):
            fetched.append(ref["filename"])
            looking.set()
            assert await asyncio.to_thread(release.wait, 12)
            return subscription._png(1024, 1024, (i, 30, 125))

        async def collecting(job, descriptor):
            if threading.current_thread() is threading.main_thread():
                page_arrived.set()
            return await collect(job, descriptor)

        with (mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.05),
              mock.patch.object(endpoint, "engine_in_use", return_value="http://127.0.0.1:39171"),
              mock.patch.object(scene.engine, "view", held_view),
              mock.patch.object(collector, "collect", collecting),
              mock.patch.object(type(jobs), "record_published", autospec=True, side_effect=record) as wrote):
            for i in range(20):
                release, looking, page_arrived = (threading.Event() for _ in range(3))
                fetched = []
                wrote.reset_mock()
                try:
                    job = (await submit(scene, operation_id=f"imgop_{i:032x}"))["image_producer_job_id"]
                    assert await asyncio.to_thread(looking.wait, 12)
                    page = asyncio.create_task(page_poll(scene, job))
                    assert await asyncio.to_thread(page_arrived.wait, 12)
                    release.set()
                    assert (await page)["state"] == "published"
                    assert len(fetched) == 1 and wrote.call_count == 1
                finally:
                    release.set()
                    api._vq_stop()
        assert len(list((scene.root._image_material_root / "materials").glob("*.png"))) == 21  # fixture plus one file per job

    asyncio.run(workflow.with_scene(run))


def test_two_processes_racing_publish_once_in_each_of_twenty_rounds():
    async def run(scene):
        api = scene.api
        api._vq_stop()
        endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        jobs = scene.root.scratch_operations().producer_jobs()
        count = []
        origin = "http://127.0.0.1:39171"
        ctx = multiprocessing.get_context("spawn")
        local, remote = ctx.Pipe()
        reached, barrier = ctx.Event(), ctx.Barrier(2)
        child = ctx.Process(target=image_racer, args=(api._active_hermes_home(), remote, reached, barrier))
        save = type(jobs).record_published

        async def race(ref):
            await asyncio.to_thread(barrier.wait, 15)
            return subscription._png(1024, 1024, (i, 30, 125))

        def record(store, job, **kwargs):
            count.append(job)
            return save(store, job, **kwargs)

        async def receive():
            assert await asyncio.to_thread(local.poll, 30)
            return local.recv()

        child.start()
        remote.close()
        try:
            assert await receive() == "ready"
            with (mock.patch.object(endpoint, "engine_in_use", return_value=origin),
                  mock.patch.object(scene.engine, "view", race),
                  mock.patch.object(type(jobs), "record_published", record)):
                for i in range(20):
                    job = (await submit(scene, operation_id=f"imgop_{i:032x}"))["image_producer_job_id"]
                    api._vq_stop()
                    count.clear()
                    reached.clear()
                    local.send((scene.engine.submits[-1], job, i))
                    assert await asyncio.to_thread(reached.wait, 12), (i, child.exitcode, jobs.get_job(job)["state"])
                    assert (await page_poll(scene, job))["state"] == "published"
                    assert count + await receive() == [job]
            assert len(list((scene.root._image_material_root / "materials").glob("*.png"))) == 21
            local.send(None)
            await asyncio.to_thread(child.join, 15)
            assert child.exitcode == 0
        finally:
            if child.is_alive():
                child.terminate()
                child.join(10)
            local.close()

    asyncio.run(workflow.with_scene(run))


def test_old_running_rows_do_not_starve_the_next_picture():
    async def run(scene):
        api = scene.api
        api._vq_stop()
        endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
        with mock.patch.object(endpoint, "engine_in_use", return_value="http://127.0.0.1:39171"):
            receipts = [await submit(scene, operation_id=f"imgop_{i:032x}") for i in range(5)]
        api._vq_stop()
        entries = scene.engine.submits
        waiting = {entry["prompt_id"] for entry in entries[:-1]}
        history = scene.engine.history

        async def running(pid):
            return {} if pid in waiting else await history(pid)

        queue = {"queue_running": [[i, entry["prompt_id"], entry["graph"], entry["extra_data"]]
                                  for i, entry in enumerate(entries[:-1])], "queue_pending": []}
        jobs = scene.root.scratch_operations().producer_jobs()
        with (mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.1),
              mock.patch.object(api, "_RECONCILE_RETRY_SECONDS", 0.01),
              mock.patch.object(api, "_RECONCILE_SWEEP_MAX", 2),
              mock.patch.object(api, "_RECONCILE_PER_CALL", 1),
              mock.patch.object(scene.engine, "history", running),
              mock.patch.object(scene.engine, "queue", return_value=queue)):
            try:
                startup(api)
                await wait_for(lambda: jobs.get_job(receipts[-1]["image_producer_job_id"])["state"], "published")
                assert {jobs.get_job(row["image_producer_job_id"])["state"] for row in receipts[:-1]} == {"running"}
            finally:
                api._vq_stop()

    asyncio.run(workflow.with_scene(run))


def test_follower_keeps_the_profile_but_not_the_agent_call():
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    async def run(scene):
        api = scene.api
        api._vq_stop()
        profile = api._active_hermes_home()
        jobs = scene.root.scratch_operations().producer_jobs()
        agent = api._image_film_caller_scope_module
        real_round = api._image_follow_round
        observed = []

        async def watch(*args, **kwargs):
            observed.append((Path(get_hermes_home()), api._film_caller(), agent._AGENT_CALL.get()))
            return await real_round(*args, **kwargs)

        scene.patches[0].stop()
        scene.patches[1].stop()
        # Simulate the profile-specific mount before changing the host context for its request.
        with (mock.patch.dict(os.environ, {"HERMES_HOME": str(Path(scene.tmp.name) / "default")}),
              mock.patch.object(api, "_BACKEND_PROFILE", {}),
              mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", 0.05),
              mock.patch.object(api, "_image_follow_round", watch)):
            override = set_hermes_home_override(profile)
            caller = api._FILM_CALLER.set("hermes")
            try:
                with agent.trusted_agent_call():
                    job = (await submit(scene))["image_producer_job_id"]
            finally:
                api._FILM_CALLER.reset(caller)
                reset_hermes_home_override(override)
            try:
                await wait_for(lambda: jobs.get_job(job)["state"], "published")
                assert observed and set(observed) == {(profile, "artist", None)}
            finally:
                api._vq_stop()

    asyncio.run(workflow.with_scene(run))


def simulated_hour(size, scopes_count, *, recover_after=None, unreadable=False, current_engine=True, reset_at=None):
    """The real follower clock, reconciliation and status, over counting stand-ins."""
    import contextvars
    from collections import Counter
    from types import SimpleNamespace

    api = workflow.support.Modules.load()
    endpoint = importlib.import_module(own_name("film_suite_generation") + ".comfy_endpoint")
    coord_type = importlib.import_module(own_name("film_suite_generation") + ".image_coordinator").ImageProducerCoordinator
    counts = Counter()
    now = 0
    home = Path("profile")
    origin = "http://127.0.0.1:39171"
    current = origin if current_engine else "http://127.0.0.1:39172"
    ledger = {}
    for i in range(size):
        owner = f"film_owner:prj_{i % scopes_count:032x}"
        job = f"imgjob_{i:032x}"
        ledger[job] = {"image_producer_job_id": job, "state": "running", "owner_scope": owner,
                       "provider": {"prompt_id": job, "provider_id": "local", "target_id": "local", "client_request_id": job},
                       "request_snapshot_sha256": "a", "capability_manifest_sha256": "b", "api_graph_sha256": "c"}

    class SimClock:
        def wait(self, seconds):
            nonlocal now
            now += seconds
            if now == reset_at:
                state["wake"].add(next(iter(ledger.values()))["owner_scope"])
            return now > 3600

        def is_set(self):
            return False

    stop = SimClock()

    def read(key, answer):
        counts["ledger"] += 1
        return answer

    def list_scopes(*, detail=False):
        counts["ledger"] += 1
        if unreadable:
            raise OSError("Ledger unavailable")
        if detail:
            return [(row["owner_scope"], job, row["state"]) for job, row in ledger.items()]
        return sorted({row["owner_scope"] for row in ledger.values()})

    def select(scope, _jobs, _states, excluded, *, unfinished=False, after=None):
        return read(scope, [r for key, r in ledger.items() if unfinished and r["owner_scope"] == scope and key not in excluded])

    def online(address):
        assert address == origin
        counts["health"] += 1
        return recover_after is not None and now >= recover_after

    async def poll(*args, **kwargs):
        counts["prompt"] += 1
        if recover_after is not None and now >= recover_after:
            counts.setdefault("first_answer", now)
            return {"kind": "running"}
        return {"kind": "transport_error"}

    jobs = SimpleNamespace(accept=lambda: None, get_job=lambda job: read(job, ledger[job]),
                           engine_of=lambda job: read(job, origin), status_operation=read)
    store = SimpleNamespace(require_owned=lambda ctx: None)
    provider = SimpleNamespace(submit=poll, recover_submit=poll, poll=poll, cancel=poll)
    coord = coord_type(jobs, provider)
    # The operation validates the owned prompt; this stand-in counts that same read.
    jobs.status_operation = lambda job, prompt: read(job, None)
    handoff = SimpleNamespace(producer_coordinator=lambda: coord)
    state = dict(lock=threading.Lock(), stop=stop, thread=None, beat=0, wake=set())
    loop = asyncio.new_event_loop()
    try:
        with (mock.patch.object(api, "_image_follow_state", return_value=state),
              mock.patch.object(api, "_IMAGE_FOLLOW_SECONDS", api.SHIPPED_IMAGE_FOLLOW_SECONDS),
              mock.patch.object(api, "_active_hermes_home", return_value=home),
              mock.patch.object(api, "_image_follow_scopes", list_scopes),
              mock.patch.object(api, "_image_follow_services", return_value=(handoff, jobs, store)),
              mock.patch.object(api, "_oldest_owned_collect_rows", select),
              mock.patch.object(api, "_ready_collect_clock", side_effect=lambda: now),
              mock.patch.object(api, "time", SimpleNamespace(monotonic=lambda: now)),
              mock.patch.object(api, "_RECONCILE_LAST_TRY", {}),
              mock.patch.object(api, "_READY_COLLECT_LAST_TRY", {}),
              mock.patch.object(api, "_vq_loop_run", loop.run_until_complete),
              mock.patch.object(api, "_announce_image_jobs"),
              mock.patch.object(endpoint, "reachable", online),
              mock.patch.object(endpoint, "current_origin_hint", return_value=current)):
            contextvars.Context().run(api._image_follow_loop, stop, home)
    finally:
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
    return counts


@pytest.mark.parametrize("size,scopes_count", [(1, 1), (50, 5)])
def test_follower_backoff_counts_for_one_simulated_hour(size, scopes_count):
    counts = simulated_hour(size, scopes_count)
    print(f"{size} jobs in {scopes_count} scopes: {dict(counts)}")
    assert counts["prompt"] == 0
    assert 0 < counts["health"] <= 57 + 12 * scopes_count
    assert counts["ledger"] < 600 * scopes_count


@pytest.mark.parametrize("current_engine,latest", [(True, 1768), (False, 3600)])
def test_follower_recovers_at_the_bound_engine(current_engine, latest):
    counts = simulated_hour(1, 1, recover_after=1697, current_engine=current_engine)
    assert 1697 <= counts["first_answer"] <= latest
    assert counts["prompt"] == (3600 - counts["first_answer"]) // 8 + 1


def test_new_submit_restarts_the_scope_cadence():
    counts = simulated_hour(1, 1, recover_after=1697, current_engine=False, reset_at=1704)
    assert counts["first_answer"] == 1704


def test_follower_backs_off_an_unreadable_ledger():
    counts = simulated_hour(0, 1, unreadable=True)
    assert 0 < counts["ledger"] <= 12
    assert counts["prompt"] == counts["health"] == 0
