"""Catalog Image jobs must survive the ComfyUI history/queue echo of a real server.

Found by the first real render of a catalog target through the Suite (lane
img-models, ComfyUI 0.41.0): the server stores ``extra_data`` with
its own ``client_id`` and ``create_time`` added.  The generic runtime and the
catalog adapters compared ``prompt[3]`` to the sent ``extra_data`` byte for
byte, so every catalog job finished in ComfyUI and was then quarantined as
``output_invalid``.  Ownership stays strict: every key the Suite sent must come
back unchanged; only keys the server adds are allowed on top.
"""
import asyncio
import copy
import importlib.util
import json

import pytest

from tests.backend import test_image_catalog_workflow as workflow_routes
from tests.backend import test_image_edit as support
from tests.backend.helpers import repository_root, own_name

GEN = repository_root() / "backend/film-suite/dashboard/generation"


def comfy_echo(extra_data, client_id="imgop_" + "b" * 32):
    """What ComfyUI 0.41 stores as prompt[3] for a submit with this extra_data."""
    return {**copy.deepcopy(extra_data), "client_id": client_id, "create_time": 1792601405774}


def load(name):
    spec = importlib.util.spec_from_file_location("echo_" + name, GEN / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("module_name, target, prompt", [
    ("catalog_create_workflow_adapter", "flux2-klein-9b-t2i-v1", "A lighthouse."),
    ("catalog_create_workflow_adapter", "ideogram4-create-v1", json.dumps({"high_level_description": "A lighthouse."})),
    ("qwen_image_workflow_adapter", "qwen-image-2.1-create-pe-v3-v2", "A lighthouse."),
])
def test_adapter_effective_prompt_reads_a_server_echoed_history(module_name, target, prompt):
    adapter = load(module_name).create_adapter()
    request = {"schema": "studio.image-workflow-request/1", "target_id": target, "prompt": prompt, "controls": {}, "references": []}
    graph = adapter.compile(request)
    sent = {"studio": {"target_id": target, "client_request_id": "imgop_" + "b" * 32}}
    body = {"prompt": graph, "client_id": "imgop_" + "b" * 32, "extra_data": sent}
    manifest, _ = adapter.load_assets(target)
    node = manifest["outputs"]["effective_prompt"]["node_id"]
    entry = {"prompt": [0, "pid", graph, comfy_echo(sent), ["99"]], "outputs": {node: {"text": ["the sent text"]}}}
    assert adapter.effective_prompt(entry, body) == "the sent text"
    # Still strict: a changed Suite key, a dropped Suite key or a foreign graph is not ours.
    for bad in ({**comfy_echo(sent), "studio": {"target_id": "other"}}, {"client_id": "x"}, "not a mapping"):
        with pytest.raises(ValueError):
            adapter.effective_prompt({**entry, "prompt": [0, "pid", graph, bad, ["99"]]}, body)
    with pytest.raises(ValueError):
        adapter.effective_prompt({**entry, "prompt": [0, "pid", {"1": {}}, comfy_echo(sent), ["99"]]}, body)


def test_runtime_owns_a_server_echoed_queue_or_history_item():
    import importlib
    from tests.backend.helpers import load_repository_plugin_api
    load_repository_plugin_api()
    module = importlib.import_module(own_name("film_suite_generation") + ".image_workflow_runtime")
    body = {"prompt": {"1": {"class_type": "X", "inputs": {}}}, "client_id": "c",
            "extra_data": {"studio": {"image_producer_job_id": "imgjob_" + "a" * 32}}}
    owned = module.ImageWorkflowRuntime._owned
    assert owned([1, "pid", body["prompt"], comfy_echo(body["extra_data"], "c"), []], "pid", body)
    assert not owned([1, "pid", body["prompt"], {"client_id": "c"}, []], "pid", body)
    assert not owned([1, "pid", body["prompt"], {**comfy_echo(body["extra_data"], "c"), "studio": {}}, []], "pid", body)
    assert not owned([1, "other", body["prompt"], comfy_echo(body["extra_data"], "c"), []], "pid", body)
    assert not owned([1, "pid", {"2": {}}, comfy_echo(body["extra_data"], "c"), []], "pid", body)


def test_catalog_job_publishes_when_the_engine_echoes_like_comfyui():
    """Route level: submit -> status over an engine whose history/queue look like the real server's."""
    async def run(scene):
        original = scene.engine.history

        async def history(pid):
            result = await original(pid)
            entry = result.get(pid)
            if entry:
                entry["prompt"][3] = comfy_echo(entry["prompt"][3], entry["prompt"][3]["studio"]["client_request_id"])
            return result

        scene.engine.history = history
        body = workflow_routes.workflow_body()
        answer = (await scene.http.post("/projects/image-producer/workflow-submit", json=body)).json()
        assert answer["state"] == "queued", answer
        status = (await scene.http.post("/projects/image-producer/status", json={
            "schema": support.OP_SCHEMA, "kind": "image_producer_status", "owner_scope": support.SCOPE,
            "image_producer_job_id": answer["image_producer_job_id"]})).json()
        assert status["state"] == "published", status
    asyncio.run(workflow_routes.with_scene(run))
