"""Synthetic transport and ledger proofs for the public sampling fields."""
import asyncio
import base64
import importlib
import json
from unittest import mock

import pytest

from tests.backend import test_image_edit as support
from tests.backend.helpers import repository_root
from tests.backend.test_image_catalog_workflow import workflow_body
from tests.backend.test_image_sampling_graph import CURVE
from tests.backend.test_w45_s4_krea2_readiness import KreaEngine, ask

ROOT = repository_root() / "tests/backend/fixtures"
SPLIT = [{"steps": 3, "sampler": "er_sde", "noise": True}, {"steps": 3, "sampler": "lcm", "noise": False}]


@pytest.fixture(autouse=True)
def offline_models_and_preview(monkeypatch):
    api = support.Modules.load()
    pkg = api._image_contract_module().__package__
    spec = importlib.import_module(pkg + ".krea2_render_spec")
    monkeypatch.setattr(spec, "_available", lambda *_: True)
    monkeypatch.setattr(api._IMAGE_PREVIEW_HUB, "ensure_started", lambda: None)


def recorded(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def test_catalog_submit_persists_settings_and_measured_history_is_separate():
    async def run():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            info = {**recorded("h3/object_info_sampling_0.45.0.json"), **recorded("qwen-image-pe-v3/health-object-info.json")}
            pinned = recorded("h3/object_info_pinned_0.49.0.json")
            info.update({name: pinned[name] for name in ("CFGGuider", "RandomNoise")})

            async def object_info(name=None):
                return {name: info[name]} if name in info else {}

            body = {**workflow_body(), "passes": SPLIT, "sigmas": CURVE}
            body["controls"]["steps"] = 6
            with mock.patch.object(scene.engine, "object_info", object_info):
                endpoint = "/projects/image-producer/workflow-submit"
                missing = info.pop("ManualSigmas")
                answer = await scene.http.post(endpoint, json=body)
                assert answer.status_code == 503 and "ManualSigmas" in answer.text, answer.text
                assert scene.engine.submits == [] and scene.engine.uploads == []
                info["ManualSigmas"] = missing
                answer = await scene.http.post(endpoint, json=body)
                assert answer.status_code == 200, answer.text
                job_id = answer.json()["image_producer_job_id"]
                graph = scene.engine.submits[0]["graph"]
                assert {n["inputs"]["sampler_name"] for n in graph.values() if n["class_type"] == "KSamplerSelect"} == {"er_sde", "lcm"}
                from tests.backend.test_comfyui_preview import progress, preview_frame
                hub = scene.api._IMAGE_PREVIEW_HUB
                pid = scene.engine.submits[0]["prompt_id"]
                nodes = [node for node, row in graph.items() if row["class_type"] == "SamplerCustomAdvanced"]
                counts = []
                for node in nodes:
                    hub.handle(json.dumps({"type": "executing", "data": {"prompt_id": pid, "node": node}}))
                    for step in (1, 2, 3):
                        hub.handle(progress(pid, step, 3, node))
                        hub.handle(preview_frame(bytes([step])))
                        live = hub.live(pid)
                        counts.append((live["step"], live["total"]))
                assert counts == [(step, 6) for step in range(1, 7)]
                again = await scene.http.post(endpoint, json=body)
                assert again.json()["image_producer_job_id"] == job_id and len(scene.engine.submits) == 1
                assert (await scene.http.post(endpoint, json={**body, "sigmas": [1, .8, .7, .5, .3, .1, 0]})).status_code == 409
                status = (await scene.http.post("/projects/image-producer/status", json={"schema": support.OP_SCHEMA,
                          "kind": "image_producer_status", "owner_scope": support.SCOPE, "image_producer_job_id": job_id})).json()
                assert status["state"] == "published", status
                assert status["sampling"]["passes"] == SPLIT
                assert status["sampling"]["sampler_overridden"] and status["sampling"]["scheduler_overridden"]
                steps = (await scene.http.get("/image/steps", params={"job": job_id, "scope": support.SCOPE})).json()
                assert steps["sigmas"] == [] and steps["sampling"]["sigmas"] == CURVE
                assert steps["source"] == "stored" and steps["total"] == 6
                assert [frame["step"] for frame in steps["frames"]] == list(range(1, 7))
                assert steps["deltas"] == [] and len(steps["step_times"]) == 6
                job = scene.root.scratch_operations().producer_jobs().get_job(job_id)
                assert job["schema"] == "studio.image-producer-job/2"
                export = importlib.import_module(scene.api._image_contract_module().__package__ + ".image_export")
                recipe = export.recipe_for(job)
                assert recipe["settings"]["sampling"] == status["sampling"]
                assert recipe["apply"]["passes"] == SPLIT and recipe["apply"]["sigmas"] == CURVE
                from tests.backend.test_image_sampling_compatibility import _png
                png = export.encode(_png(8), export.normalize({"format": "png", "metadata": True}, (16, 16)), recipe)["data"]
                decoded = await scene.http.post("/image/recipe/read", json={"schema": "studio.image-recipe-read/1", "data_b64": base64.b64encode(png).decode("ascii")})
                assert decoded.status_code == 200 and decoded.json()["recipe"] == recipe, decoded.text
        finally:
            await scene.asyncTearDown()
    asyncio.run(run())


@pytest.mark.parametrize("fields,reason", [({"passes": SPLIT, "controls": {"denoise": .9}}, "denoise 1"),
    ({"passes": SPLIT, "controls": {"steps": 7}}, "add up to 6"), ({"sigmas": None}, "sigmas")])
def test_invalid_sampling_never_opens_the_route_root(fields, reason):
    async def run():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            with mock.patch.object(scene.api, "_image_producer_root", side_effect=AssertionError("request reached state")):
                answer = await scene.http.post("/projects/image-producer/workflow-submit", json={**workflow_body(), **fields})
            assert answer.status_code == 422 and reason in answer.text, answer.text
            assert scene.engine.submits == [] and scene.engine.uploads == []
        finally:
            await scene.asyncTearDown()
    asyncio.run(run())


def test_krea_submit_routes_the_split_to_the_transformed_graph():
    async def run():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            contract = scene.api._image_contract_module()
            adapter = importlib.import_module(contract.__package__ + ".krea2_create_adapter")
            spec = {**contract.default_render_spec(7, 1024, 1024), "steps": 6}
            submitted = []

            async def submit(self, **args):
                submitted.append(self.compile_graph(args["request_snapshot"]))
                return adapter.SubmitOutcome("accepted", provider_prompt_id="offline-krea")

            engine = KreaEngine(scene.api)
            engine.info.update(recorded("h3/object_info_sampling_0.45.0.json"))
            pinned = recorded("h3/object_info_pinned_0.49.0.json")
            engine.info.update({name: pinned[name] for name in ("CFGGuider", "RandomNoise")})
            engine.info.pop("KSampler")
            with mock.patch.object(adapter.Krea2CreateAdapter, "submit", submit), \
                    mock.patch.object(scene.api._comfy_client_module, "ComfyUIClient", return_value=engine), \
                    mock.patch.object(scene.api, "_image_model_missing_before_w45", mock.AsyncMock(return_value=None)):
                reply = await scene.http.post("/projects/image-producer/submit", json={"schema": support.OP_SCHEMA,
                    "kind": "image_producer_submit", "owner_scope": support.SCOPE, "operation_id": "imgop_" + "b" * 32,
                    "prompt": "Synthetic scarf", "seed": 7, "width": 1024, "height": 1024, "render_spec": spec, "passes": SPLIT})
            assert reply.status_code == 200 and len(submitted) == 1, reply.text
            assert reply.json()["sampling"]["passes"] == SPLIT
            assert reply.json()["sampling"]["scheduler_overridden"] is False
            graph = submitted[0]
            assert {n["inputs"]["sampler_name"] for n in graph.values() if n["class_type"] == "KSamplerSelect"} == {"er_sde", "lcm"}
            assert next(n["inputs"]["steps"] for n in graph.values() if n["class_type"] == "BasicScheduler") == 6
            from tests.backend.test_image_step_history import _pass
            from tests.backend.test_comfyui_preview import progress
            pid = "offline-krea"
            hub = scene.api._IMAGE_PREVIEW_HUB
            hub.handle(progress(pid, 0, 3))
            _pass(hub, [1, .9, .8, .7], prompt_id=pid)
            params = {"job": reply.json()["image_producer_job_id"], "scope": support.SCOPE}
            before = (await scene.http.get("/image/preview/live", params=params)).json()
            assert (before["step"], before["total"]) == (3, 6), before
            _pass(hub, [.7, .5, .2, 0], prompt_id=pid)
            live = (await scene.http.get("/image/preview/live", params=params)).json()
            assert (live["step"], live["total"]) == (6, 6), live
            history = (await scene.http.get("/image/steps", params=params)).json()
            assert history["sigmas"] == [1, .9, .8, .7, .5, .2, 0]
            assert [frame["step"] for frame in history["frames"]] == list(range(7))
        finally:
            await scene.asyncTearDown()
    asyncio.run(run())


def test_sampling_tool_schema_and_text_stay_small():
    from tests.backend.test_agent_route_tools import load_tools
    tools = load_tools()
    schema = json.loads((repository_root() / "backend/film-suite/dashboard/routes/agent_tool_schemas.v1.json").read_text(encoding="utf-8"))
    text = {name: desc for name, _, _, desc in tools.ROUTE_TOOLS}
    for name, limit, schema_limit in (("continuo_image_submit", 1494, 4204),
                                      ("continuo_image_workflow_submit", 1165, 4065),
                                      ("continuo_image_steps", 215, 277),
                                      ("continuo_image_recipe_read", 481, 1116)):
        assert len(text[name].encode("utf-8")) <= limit
        assert len(json.dumps(schema[name], ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= schema_limit
    for name in ("continuo_image_submit", "continuo_image_workflow_submit", "continuo_image_workflow_health"):
        row = schema[name]
        assert {"passes", "sigmas"} <= row["properties"].keys() and not {"passes", "sigmas"} & set(row["required"])
        assert row["$defs"]["ImageSamplingPass"]["required"] == ["steps", "sampler", "noise"]


def test_krea_health_uses_actual_sampler_options():
    from tests.backend.helpers import load_repository_plugin_api
    api = load_repository_plugin_api()
    engine = KreaEngine(api)
    engine.info.update(recorded("h3/object_info_sampling_0.45.0.json"))
    pinned = recorded("h3/object_info_pinned_0.49.0.json")
    engine.info.update({name: pinned[name] for name in ("CFGGuider", "RandomNoise")})
    engine.info.pop("KSampler")  # completely replaced by the two passes, so its availability is immaterial
    spec = {**api._image_contract_module().default_render_spec(7, 1024, 1024), "steps": 6}
    request = {"render_spec": spec, "sampling": {"passes": SPLIT, "sigmas": CURVE}}
    initial = ask(api, engine, request)
    assert initial["ready"] is True, initial
    engine.info["KSamplerSelect"]["input"]["required"]["sampler_name"][1]["options"].remove("lcm")
    result = ask(api, engine, request)
    assert not result["ready"] and "KSamplerSelect.sampler_name does not offer 'lcm'" in result["reason"], result
