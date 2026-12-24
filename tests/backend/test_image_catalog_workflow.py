"""Generic Image admission over real stores and an injected, offline engine."""
import asyncio
import importlib
import json
from unittest import mock

import pytest
from tests.backend import test_image_edit as support
from tests.backend.helpers import repository_root, own_name


def workflow_body(operation="create", references=None):
    return {"schema": "studio.image-workflow-request/1", "owner_scope": support.SCOPE,
            "operation_id": "imgop_" + "a" * 32, "target_id": f"qwen-image-2.1-{operation}-pe-v3-v2",
            "prompt": "  Paint 'A  B'.\nPreserve whitespace.  ",
            "controls": {"prompt_enhancer": False, "seed": 71}, "references": references or []}


def test_owned_workflow_admission_replay_and_publication():
    async def run():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            fixture = json.loads((repository_root() / "tests/backend/fixtures/qwen-image-pe-v3/health-object-info.json").read_text())
            async def info(name=None):
                return fixture if name is None else {name: fixture[name]} if name in fixture else {}
            with mock.patch.object(scene.engine, "object_info", info):
                body = workflow_body()
                first = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
                assert first.status_code == 200, first.text
                receipt = first.json()
                assert receipt["target_id"] == body["target_id"]
                assert receipt["state"] == "queued"
                assert receipt["sent_prompt"] is None
                assert len(scene.engine.submits) == 1
                second = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
                assert second.json()["image_producer_job_id"] == receipt["image_producer_job_id"]
                assert len(scene.engine.submits) == 1
                changed = await scene.http.post("/projects/image-producer/workflow-submit", json={**body, "prompt": "changed"})
                assert changed.status_code == 409
                pid = scene.engine.submits[0]["prompt_id"]
                original_history = scene.engine.history
                async def history(prompt_id):
                    result = await original_history(prompt_id)
                    result[prompt_id]["outputs"]["506"]["text"] = ["ACTUAL enhanced text"]
                    return result
                scene.engine.history = history
                status_body = {"schema": support.OP_SCHEMA, "kind": "image_producer_status", "owner_scope": support.SCOPE,
                               "image_producer_job_id": receipt["image_producer_job_id"]}
                status = (await scene.http.post("/projects/image-producer/status", json=status_body)).json()
                assert status["state"] == "published", status
                assert status["sent_prompt"] == "ACTUAL enhanced text"
                assert status["render_spec"]["target_id"] == body["target_id"]
                assert status["render_spec"]["controls"]["seed"] == 71
                stored = scene.root.scratch_operations().producer_jobs().get_job(receipt["image_producer_job_id"])
                assert stored["sent_prompt"] == "ACTUAL enhanced text"
                assert stored["request_snapshot"]["artist_input"]["prompt"] == body["prompt"]
                assert stored["provider"]["target_id"] == body["target_id"]
        finally:
            await scene.asyncTearDown()
    asyncio.run(run())


async def with_scene(action):
    scene = support.RouteTests()
    await scene.asyncSetUp()
    try:
        fixture = json.loads((repository_root() / "tests/backend/fixtures/qwen-image-pe-v3/health-object-info.json").read_text())
        async def info(name):
            return {name: fixture[name]} if name in fixture else {}
        with mock.patch.object(scene.engine, "object_info", info), mock.patch.object(importlib.import_module(own_name("film_suite_generation") + ".comfyui_client"), "urlopen", scene.engine.opener):
            await action(scene)
    finally:
        await scene.asyncTearDown()


def test_edit_owned_roles_uploaded_after_admission_and_replayed_once():
    async def run(scene):
        body = workflow_body("edit", [{"image_producer_job_id": scene.source_job, "role": "target"},
                                      {"image_producer_job_id": scene.source_job, "role": "style"}])
        body["controls"]["prompt_enhancer"] = True
        jobs = scene.root.scratch_operations().producer_jobs()
        original = scene.engine.opener
        def upload(request, timeout=None):
            # A durable submitting job must already exist before any upload.
            assert any(j["state"] == "submitting" and j["provider"]["target_id"] == body["target_id"] for j in jobs.list_recent())
            return original(request, timeout)
        with mock.patch.object(importlib.import_module(own_name("film_suite_generation") + ".comfyui_client"), "urlopen", upload):
            ans = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
            assert ans.status_code == 200, ans.text
            assert ans.json()["state"] == "queued", ans.text
            assert len(scene.engine.uploads) == 2
            graph = scene.engine.submits[0]["graph"]
            assert "<image1>: edit target" in graph["502"]["inputs"]["value"]
            assert "<image2>: style reference" in graph["502"]["inputs"]["value"]
            assert graph["488"]["inputs"]["switch"] is False
            await scene.http.post("/projects/image-producer/workflow-submit", json=body)
            assert len(scene.engine.submits) == 1
            assert len(scene.engine.uploads) == 2
        status = (await scene.http.post("/projects/image-producer/status", json={"schema": support.OP_SCHEMA, "kind": "image_producer_status",
                  "owner_scope": support.SCOPE, "image_producer_job_id": ans.json()["image_producer_job_id"]})).json()
        assert status["state"] == "published", status
        reloaded = type(jobs)(jobs.path)
        assert reloaded.get_job(ans.json()["image_producer_job_id"])["sent_prompt"] == "Add a small blue butterfly. Keep the rest."
        reloaded.close()
    asyncio.run(with_scene(run))


@pytest.mark.parametrize("change", [
    {"target_id": "unknown-target"}, {"controls": {"steps": 0}}, {"controls": {"seed": True}},
    {"controls": {"sampler": "unknown"}}, {"controls": {"undeclared": 1}},
    {"target_id": "qwen-image-2.1-edit-pe-v3-v2", "references": []},
    {"references": [{"image": "C:/private.png", "role": "identity"}]},
    {"references": [{"image_producer_job_id": "imgjob_" + "f" * 32, "role": "style"}]},
])
def test_invalid_workflow_has_no_submit_or_upload(change):
    async def run(scene):
        body = {**workflow_body(), **change}
        result = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
        assert result.status_code in (422, 404), result.text
        assert scene.engine.submits == []
        assert scene.engine.uploads == []
    asyncio.run(with_scene(run))


def test_reference_owner_cannot_be_bypassed_by_knowing_job_id():
    async def run(scene):
        states = scene.root.scratch_operations().image_states()
        # Remove the scoped ownership, but retain the real published ledger job.
        body = workflow_body("create", [{"image_producer_job_id": scene.source_job, "role": "identity"}])
        with mock.patch.object(scene.api, "_edit_owned_job", return_value=None):
            response = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
            assert response.status_code == 404
        assert scene.engine.submits == [] and scene.engine.uploads == []
    asyncio.run(with_scene(run))


@pytest.mark.parametrize("kind", ["foreign_graph", "foreign_identity", "missing_prompt", "wrong_size"])
def test_result_authority_and_size_fail_closed(kind):
    async def run(scene):
        body = workflow_body()
        if kind == "wrong_size":
            body["controls"]["megapixels"] = 2.0
        answer = (await scene.http.post("/projects/image-producer/workflow-submit", json=body)).json()
        original = scene.engine.history
        async def history(pid):
            result = await original(pid)
            if kind == "foreign_graph":
                result[pid]["prompt"][2] = {"not": "our graph"}
            if kind == "foreign_identity":
                result[pid]["prompt"][3] = {"studio": {"target_id": "other"}}
            if kind == "missing_prompt":
                result[pid]["outputs"].pop("506")
            return result
        scene.engine.history = history
        status = (await scene.http.post("/projects/image-producer/status", json={"schema": support.OP_SCHEMA, "kind": "image_producer_status",
                  "owner_scope": support.SCOPE, "image_producer_job_id": answer["image_producer_job_id"]})).json()
        assert status["state"] == "quarantined", status
        if kind != "wrong_size":
            assert status["sent_prompt"] is None
    asyncio.run(with_scene(run))


def test_catalog_adapter_factory_needs_no_generic_compiler_branch():
    import sys
    import types
    from tests.backend.helpers import load_repository_plugin_api
    contract = load_repository_plugin_api()._image_workflow_module()
    model_catalog = contract.model_catalog
    fake_module = types.ModuleType(contract.__package__ + ".unseen_image_adapter")
    sentinel_adapter = object()
    fake_module.create_adapter = lambda: sentinel_adapter
    catalog = {"families": [{"id": "unseen_image", "variants": [{"workflow": {"descriptor": {"target_id": "unseen-image-create"}}}]}]}
    with mock.patch.object(model_catalog, "IMAGE_WORKFLOW_ADAPTERS", {"unseen_image": "unseen_image_adapter"}), \
         mock.patch.object(model_catalog, "catalog_view", return_value=catalog), \
         mock.patch.dict(sys.modules, {fake_module.__name__: fake_module}):
        assert contract.compiler("unseen-image-create") is sentinel_adapter


def test_public_health_is_branch_sensitive_and_has_no_admission_side_effect():
    async def run(scene):
        fixture = json.loads((repository_root() / "tests/backend/fixtures/qwen-image-pe-v3/health-object-info.json").read_text())
        # Main image weights remain present; only the optional enhancer is absent.
        fixture["CLIPLoader"]["input"]["required"]["clip_name"][0] = ["qwen3vl_8b_int8_convrot.safetensors"]
        async def info(name):
            return {name: fixture[name]} if name in fixture else {}
        scene.engine.object_info = info
        body = workflow_body()
        body.pop("owner_scope")
        body.pop("operation_id")
        jobs = scene.root.scratch_operations().producer_jobs()
        before = jobs.count_jobs()
        off = await scene.http.post("/projects/image-producer/workflow-health", json=body)
        assert off.status_code == 200
        assert off.json()["state"] == "ready_static", off.text
        assert off.json()["inference_tested"] is False
        body["controls"]["prompt_enhancer"] = True
        on = await scene.http.post("/projects/image-producer/workflow-health", json=body)
        assert on.json()["state"] == "missing", on.text
        assert jobs.count_jobs() == before
        assert scene.engine.submits == [] and scene.engine.uploads == []
    asyncio.run(with_scene(run))


def test_failed_static_health_does_not_admit_or_upload():
    async def run(scene):
        jobs = scene.root.scratch_operations().producer_jobs()
        before = jobs.count_jobs()
        async def info(name):
            return {}
        scene.engine.object_info = info
        answer = await scene.http.post("/projects/image-producer/workflow-submit", json=workflow_body())
        assert answer.status_code == 503
        assert jobs.count_jobs() == before
        assert scene.engine.submits == [] and scene.engine.uploads == []
    asyncio.run(with_scene(run))
