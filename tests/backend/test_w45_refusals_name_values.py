"""Lane w45-s1 item 3 (HER-099, IMG-254): every refusal names what is missing; never contacts ComfyUI.

- ``aspect_ratio: "3:4"`` is read as the one option it names, "3:4 (Portrait Standard)", on every image target that
  offers it (decided: accept an unambiguous short form; the stored job holds the full option);
- every refused control answers its id and the accepted values (options, or bounds and step);
- ``image_target_not_ready`` names the missing class / file / slot (covered with the readiness in
  test_w45_image_readiness.py::test_health_catalog_and_submit_agree_when_the_engine_cannot_take_the_job).
"""
from __future__ import annotations

import asyncio
import importlib
import json
from unittest import mock

import pytest

from tests.backend import test_image_edit as support
from tests.backend.helpers import repository_root, own_name

ROOT = repository_root()


def _body(target, **controls):
    prompt = json.dumps({"caption": "A red hat."}) if target.startswith("ideogram") else "A red hat."
    return {"schema": "studio.image-workflow-request/1", "owner_scope": support.SCOPE, "operation_id": "imgop_" + "d" * 32,
            "target_id": target, "prompt": prompt, "controls": controls, "references": []}


def _scene(action):
    async def go():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            from tests.backend.test_w45_image_readiness import Engine
            engine = Engine(slots={})
            with mock.patch.object(scene.engine, "object_info", engine.object_info):
                await action(scene)
        finally:
            await scene.asyncTearDown()
    asyncio.run(go())


def _create_targets_with_ratio():
    out = []
    for path in sorted((ROOT / "workflows").glob("*/manifest.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema") != "studio.image-workflow/1" or manifest.get("operation") != "create":
            continue
        if any(c["id"] == "aspect_ratio" for c in manifest["descriptor"]["controls"]):
            out.append(manifest["id"])
    return out


@pytest.mark.parametrize("target", _create_targets_with_ratio())
def test_a_bare_ratio_is_read_as_the_option_it_names(target):
    async def action(scene):
        r = await scene.http.post("/projects/image-producer/workflow-submit", json=_body(target, aspect_ratio="3:4"))
        assert r.status_code == 200, r.text
        job = scene.root.scratch_operations().producer_jobs().get_job(r.json()["image_producer_job_id"])
        stored = job["request_snapshot"]["effective_input"]["workflow"]["controls"]["aspect_ratio"]
        assert stored == "3:4 (Portrait Standard)", stored
        assert job["request_snapshot"]["artist_input"]["height"] > job["request_snapshot"]["artist_input"]["width"]
    _scene(action)


def test_an_unknown_select_value_names_the_accepted_values():
    async def action(scene):
        r = await scene.http.post("/projects/image-producer/workflow-submit", json=_body("anima-turbo-create-v1", aspect_ratio="5:7"))
        assert r.status_code == 422, r.text
        error = r.json()["error"]
        assert error["control"] == "aspect_ratio" and "3:4 (Portrait Standard)" in error["accepted"], error
        assert "aspect_ratio" in error["message"]
    _scene(action)


def test_a_number_out_of_range_names_its_bounds():
    async def action(scene):
        r = await scene.http.post("/projects/image-producer/workflow-submit", json=_body("anima-turbo-create-v1", megapixels=9.0))
        error = r.json()["error"]
        assert r.status_code == 422 and error["control"] == "megapixels", r.text
        assert error["accepted"]["min"] == 0.1 and error["accepted"]["max"] == 4.0, error
    _scene(action)


def test_an_unoffered_control_names_the_offered_ones():
    async def action(scene):
        r = await scene.http.post("/projects/image-producer/workflow-submit", json=_body("anima-turbo-create-v1", guidance=3))
        error = r.json()["error"]
        assert r.status_code == 422 and "aspect_ratio" in error["accepted"] and "megapixels" in error["accepted"], r.text
    _scene(action)


def test_workflow_health_names_the_refused_control_like_submit():
    async def action(scene):
        body = {k: v for k, v in _body("anima-turbo-create-v1", aspect_ratio="5:7").items() if k not in ("owner_scope", "operation_id")}
        r = await scene.http.post("/projects/image-producer/workflow-health", json=body)
        error = r.json()["error"]
        assert r.status_code == 422 and error["control"] == "aspect_ratio" and error["accepted"], r.text
    _scene(action)


def test_an_ambiguous_short_form_is_not_guessed():
    shared = importlib.import_module(own_name("film_suite_generation") + ".qwen_image_workflow_adapter") if own_name("film_suite_generation") in __import__("sys").modules else None
    if shared is None:
        spec = importlib.util.spec_from_file_location("w45_alias", ROOT / "backend/film-suite/dashboard/generation/qwen_image_workflow_adapter.py")
        shared = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shared)
    control = {"id": "x", "kind": "select", "options": ["16:9 (Widescreen)", "16:9 (Cinema)", "1:1 (Square)"]}
    assert shared.control_alias(control, "16:9") == "16:9"
    assert shared.control_alias(control, "1:1") == "1:1 (Square)"
    assert shared.control_alias(control, "1:1 (square)") == "1:1 (Square)"


def test_skill_references_write_the_form_the_tool_takes():
    for name in ("ref-qwen-image.md", "ref-p-h3-image.md"):
        text = (ROOT / "backend/film-suite/skills/image-prompts/references" / name).read_text(encoding="utf-8")
        assert "3:4 (Portrait Standard)" in text or "short form" in text, name


@pytest.mark.parametrize(("control", "given", "corrected", "ambiguous"), [
    ("sampler", "euler ancestral", "euler_ancestral", "not a sampler"),
    ("scheduler", "sgm uniform", "sgm_uniform", "not a scheduler"),
    ("steps", "12", 12, 12.5),
    ("cfg", "1.5", 1.5, 101.0),
    ("megapixels", "1.2", 1.2, 17.0),
    ("denoise", "0.5", 0.5, 1.5),
])
def test_hermes_control_refusal_has_a_schema_valid_next_call(control, given, corrected, ambiguous):
    from jsonschema import validate
    from tests.backend.test_agent_route_tools import load_tools

    async def action(scene):
        tool = "continuo_image_workflow_submit"
        path = "/projects/image-producer/workflow-submit"
        tools = load_tools()
        handler = tools.handlers_for(scene.api)[tool]
        body = _body("qwen-image-2.1-create-pe-v3-v2", seed=41, aspect_ratio="3:4", **{control: given})
        body["title"] = "Test swatch"
        direct = await scene.http.post(path, json=body)
        refusal = json.loads(await handler(body))
        assert direct.status_code == refusal["http_status"] == 422 and refusal["ok"] is False
        error = refusal["data"]["error"]
        assert {k: v for k, v in error.items() if k not in {"valid", "next", "change"}} == direct.json()["error"]
        assert error["control"] == control and error["valid"] == error["accepted"]
        assert error["change"] == {"control": control, "from": given, "to": corrected}
        comparison = {**body, "controls": {**body["controls"], control: corrected}}
        assert error["next"] == {"name": tool, "arguments": comparison}
        args = error["next"]["arguments"]
        validate(args, tools.shipped_schemas()[tool]["parameters"])
        validate(args, tools.schemas_for(scene.api)[tool]["parameters"])
        not_a_choice = {**body, "controls": {**body["controls"], control: ambiguous}}
        error2 = json.loads(await handler(not_a_choice))["data"]["error"]
        assert error2["valid"] == error2["accepted"] and "next" not in error2 and "change" not in error2
        assert not scene.engine.submits and not scene.engine.uploads
        submit = await scene.http.post(path, json=args)
        assert submit.status_code == 200 and len(scene.engine.submits) == 1, submit.text
        stored = scene.root.scratch_operations().producer_jobs().get_job(submit.json()["image_producer_job_id"])
        assert stored["request_snapshot"]["effective_input"]["workflow"]["controls"][control] == corrected
    _scene(action)


def test_hermes_does_not_offer_a_call_that_still_has_an_invalid_control():
    from tests.backend.test_agent_route_tools import load_tools

    async def action(scene):
        handler = load_tools().handlers_for(scene.api)["continuo_image_workflow_submit"]
        reply = json.loads(await handler(_body("qwen-image-2.1-create-pe-v3-v2", steps="12", denoise=2.0)))
        error = reply["data"]["error"]
        assert reply["http_status"] == 422 and error["control"] == "steps" and error["valid"] == error["accepted"]
        assert "next" not in error and not scene.engine.submits
    _scene(action)


def test_hermes_health_correction_is_an_executable_read_only_call():
    from jsonschema import validate
    from tests.backend.test_agent_route_tools import load_tools

    async def action(scene):
        tools = load_tools()
        name = "continuo_image_workflow_health"
        handlers = tools.handlers_for(scene.api)
        body = {k: v for k, v in _body("qwen-image-2.1-create-pe-v3-v2", steps=12.0).items() if k not in ("owner_scope", "operation_id")}
        reply = json.loads(await handlers[name](body))
        error = reply["data"]["error"]
        assert reply["http_status"] == 422 and error["control"] == "steps" and error["valid"] == error["accepted"]
        assert error["change"] == {"control": "steps", "from": 12.0, "to": 12}
        next_call = error["next"]
        assert next_call["name"] == name
        validate(next_call["arguments"], tools.shipped_schemas()[name]["parameters"])
        health = json.loads(await handlers[next_call["name"]](next_call["arguments"]))
        assert health["http_status"] == 200 and health["data"]["state"] == "ready_static", health
        assert not scene.engine.submits and not scene.engine.uploads
    _scene(action)
