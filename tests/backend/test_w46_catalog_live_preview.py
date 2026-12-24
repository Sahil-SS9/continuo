"""Lane w46-eg item E-a (IMG-225): every local catalog image target gives a live picture.

ComfyUI sends progress and preview frames only to the websocket whose clientId equals the prompt's ``client_id``, and
makes a preview only when the prompt's ``extra_data.preview_method`` asks for one. The catalog runtime submitted under
the job's own request id without a method, so the plugin's one preview reader never saw a frame. Now it submits under
the reader's client id with ``latent2rgb`` (as ComfyUI's own preview), at submit only: the body the recover and poll
compare (``ImageWorkflowRuntime._body`` / ``_owned``) is unchanged, so a job sent by 1.1.x still polls ``ready``.
``GET /image/preview/live`` answers the engine's own frames (``source: progress``, ``preview: native``).
"""
import asyncio
import copy
import importlib
import io
import json
import re
import struct
from unittest import mock

from PIL import Image

from tests.backend import test_comfyui_preview as preview_tests
from tests.backend import test_image_catalog_workflow as workflow_routes
from tests.backend import test_image_edit as support
from tests.backend.helpers import load_repository_plugin_api, own_name


def _status(scene, job_id):
    return scene.http.post("/projects/image-producer/status", json={
        "schema": support.OP_SCHEMA, "kind": "image_producer_status", "owner_scope": support.SCOPE,
        "image_producer_job_id": job_id})


def _jpeg_frame(colour=(40, 120, 200)) -> bytes:
    """A binary PREVIEW_IMAGE message (event 1, format 1 = JPEG), as ComfyUI sends it."""
    out = io.BytesIO()
    Image.new("RGB", (64, 40), colour).save(out, format="JPEG", quality=80)
    return struct.pack(">II", 1, 1) + out.getvalue()


def test_a_catalog_job_is_submitted_under_the_preview_reader_with_latent2rgb():
    hub_module = preview_tests._module()

    async def run(scene):
        body = workflow_routes.workflow_body()
        answer = (await scene.http.post("/projects/image-producer/workflow-submit", json=body)).json()
        assert answer["state"] == "queued", answer
        sent = scene.engine.submits[0]
        # BCK-249 (lane l130-relcmd): the process's own reader id (filmsuite-image-preview-<16 hex>), where it was the
        # bare prefix for every process.
        assert sent["client_id"] == hub_module.PREVIEW_CLIENT_ID
        assert re.fullmatch(r"filmsuite-image-preview-[0-9a-f]{16}", sent["client_id"]), sent["client_id"]
        assert set(sent["extra_data"]) == {"studio", "preview_method"}
        assert sent["extra_data"]["preview_method"] == "latent2rgb"
        job = scene.root.scratch_operations().producer_jobs().get_job(answer["image_producer_job_id"])
        assert sent["extra_data"]["studio"]["client_request_id"] == job["provider"]["client_request_id"]
        status = (await _status(scene, answer["image_producer_job_id"])).json()
        assert status["state"] == "published", status
    asyncio.run(workflow_routes.with_scene(run))


def test_the_compared_body_is_unchanged_so_old_and_new_jobs_both_poll_ready():
    """The recover/poll body is the 1.1.x body byte for byte; only the submit call carries the preview keys."""
    load_repository_plugin_api()
    runtime = importlib.import_module(own_name("film_suite_generation") + ".image_workflow_runtime")

    async def run(scene):
        body = workflow_routes.workflow_body()
        answer = (await scene.http.post("/projects/image-producer/workflow-submit", json=body)).json()
        job_id = answer["image_producer_job_id"]
        jobs = scene.root.scratch_operations().producer_jobs()
        compared = runtime.ImageWorkflowRuntime(None, jobs, None)._body(jobs.get_job(job_id))[1]
        assert set(compared) == {"prompt", "client_id", "extra_data"}
        own = jobs.get_job(job_id)["provider"]["client_request_id"]
        assert compared["client_id"] == own and set(compared["extra_data"]) == {"studio"}
        sent = scene.engine.submits[0]
        assert sent["graph"] == compared["prompt"]
        assert sent["extra_data"] == {**compared["extra_data"], "preview_method": "latent2rgb"}
        # A job sent by 1.1.x (its own client id, no preview method) as ComfyUI 0.45 echoes it.
        sent["client_id"] = own
        sent["extra_data"] = {"studio": copy.deepcopy(compared["extra_data"]["studio"]),
                              "client_id": own, "create_time": 1792601405774}
        status = (await _status(scene, job_id)).json()
        assert status["state"] == "published", status
    asyncio.run(workflow_routes.with_scene(run))

    owned = runtime.ImageWorkflowRuntime._owned
    body = {"prompt": {"1": {"class_type": "X", "inputs": {}}}, "client_id": "imgop_" + "c" * 32,
            "extra_data": {"studio": {"image_producer_job_id": "imgjob_" + "a" * 32}}}
    new_echo = {**body["extra_data"], "preview_method": "latent2rgb", "client_id": "filmsuite-image-preview", "create_time": 1}
    old_echo = {**body["extra_data"], "client_id": body["client_id"], "create_time": 1}
    for echo in (new_echo, old_echo):
        assert owned([1, "pid", body["prompt"], echo, []], "pid", body)
        assert owned(("q", "pid", body["prompt"], echo, []), "pid", body)
    assert not owned([1, "pid", body["prompt"], {**new_echo, "studio": {}}, []], "pid", body)


def test_the_live_route_answers_the_engines_own_frames():
    hub_module = preview_tests._module()

    async def run(scene):
        api = scene.api  # the plugin instance whose routes this scene serves
        hub = hub_module.PreviewHub("ws://unused")
        hub.ensure_started = lambda: None  # frames are fed by hand; no connection is opened
        with mock.patch.object(api, "_IMAGE_PREVIEW_HUB", hub):
            answer = (await scene.http.post("/projects/image-producer/workflow-submit", json=workflow_routes.workflow_body())).json()
            job_id = answer["image_producer_job_id"]
            pid = scene.engine.submits[0]["prompt_id"]
            params = {"job": job_id, "scope": support.SCOPE}
            first = (await scene.http.get("/image/preview/live", params=params)).json()
            assert first["image_b64"] is None and first["state"] in {"queued", "connecting"}
            hub.connected = True
            hub.handle(preview_tests.progress(pid, 1, 8))
            hub.handle(_jpeg_frame())
            live = (await scene.http.get("/image/preview/live", params=params)).json()
            assert (live["state"], live["step"], live["total"], live["source"], live["preview"]) == ("running", 1, 8, "progress", "native"), live
            assert live["image_b64"] and live["mime"] == "image/jpeg"
            # A new frame of the same step is a new answer, never 'unchanged'.
            hub.handle(_jpeg_frame((200, 60, 40)))
            again = (await scene.http.get("/image/preview/live", params={**params, "since": str(live["rev"])})).json()
            assert again["unchanged"] is False and again["rev"] > live["rev"] and again["image_b64"] != live["image_b64"], again
            same = (await scene.http.get("/image/preview/live", params={**params, "since": str(again["rev"])})).json()
            assert same["unchanged"] is True and same["preview"] == "native"
            # The step history keeps the engine's frames (persisted when the take is published).
            assert hub.history(pid)["frames"]
    asyncio.run(workflow_routes.with_scene(run))


def test_ordinary_catalog_submit_collects_history_without_a_live_read_and_finished_replay_does_not_watch():
    async def run(scene):
        hub = preview_tests._module().PreviewHub("ws://unused")
        hub.ensure_started = lambda: None
        with mock.patch.object(scene.api, "_IMAGE_PREVIEW_HUB", hub), mock.patch.object(hub, "watch", wraps=hub.watch) as watch:
            body = workflow_routes.workflow_body()
            endpoint = "/projects/image-producer/workflow-submit"
            answer = (await scene.http.post(endpoint, json=body)).json()
            job = answer["image_producer_job_id"]
            pid = scene.engine.submits[0]["prompt_id"]
            hub.handle(preview_tests.progress(pid, 1, 8))
            hub.handle(_jpeg_frame())
            assert (await _status(scene, job)).json()["state"] == "published"
            steps = (await scene.http.get("/image/steps", params={"job": job, "scope": support.SCOPE})).json()
            assert steps["source"] == "stored" and [f["step"] for f in steps["frames"]] == [1]
            watch.assert_called_once_with(pid)
            replay = (await scene.http.post(endpoint, json=body)).json()
            assert replay["image_producer_job_id"] == job and replay["state"] == "published"
            watch.assert_called_once_with(pid)
            assert len(scene.engine.submits) == 1
    asyncio.run(workflow_routes.with_scene(run))


def test_a_model_without_a_picture_reads_no_preview_after_its_first_step():
    hub_module = preview_tests._module()

    async def run(scene):
        api = scene.api  # the plugin instance whose routes this scene serves
        hub = hub_module.PreviewHub("ws://unused")
        hub.ensure_started = lambda: None
        with mock.patch.object(api, "_IMAGE_PREVIEW_HUB", hub):
            answer = (await scene.http.post("/projects/image-producer/workflow-submit", json=workflow_routes.workflow_body())).json()
            pid = scene.engine.submits[0]["prompt_id"]
            params = {"job": answer["image_producer_job_id"], "scope": support.SCOPE}
            await scene.http.get("/image/preview/live", params=params)
            hub.connected = True
            hub.handle(preview_tests.progress(pid, 2, 8))
            live = (await scene.http.get("/image/preview/live", params=params)).json()
            assert (live["state"], live["image_b64"], live["source"]) == ("no_preview", None, "progress"), live
            assert live["preview"] != "native"
    asyncio.run(workflow_routes.with_scene(run))
