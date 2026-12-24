"""w46-c item C3 (IMG-228): MiniMax-H3-Image Create takes reference pictures (<Picture N> in the prompt, up to 9) and,
with a reference above 4 MP, says once that results turn soft there; nothing is refused.

The 4 MP fact lives once, in the run descriptor (image_workflow_run ``run.size.soft_above_mp_with_references``); the
page's line under Megapixels and the submit's warning read it from there. Offline: never contacts ComfyUI.
"""
from __future__ import annotations

import copy
import importlib.util
import json

import pytest

from tests.backend.helpers import repository_root, own_name

ROOT = repository_root()
GEN = ROOT / "backend/film-suite/dashboard/generation"
TARGET = "minimax-h3-image-create-v1"
REF = "filmsuite-ref-" + "a" * 32 + ".png [temp]"
REF2 = "filmsuite-ref-" + "b" * 32 + ".png [temp]"


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, GEN / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def adapter():
    return _load("w46_h3image_refs_adapter", "h3_image_workflow_adapter.py").create_adapter()


@pytest.fixture(scope="module")
def run():
    return _load("w46_h3image_refs_run", "image_workflow_run.py")


def request(refs=(), prompt="The target image is <Picture 1> walking through a night market.", **controls):
    return {"schema": "studio.image-workflow-request/1", "target_id": TARGET, "prompt": prompt, "controls": controls,
            "references": [dict(r) for r in refs]}


def test_the_descriptor_offers_up_to_nine_references(adapter):
    manifest, _ = adapter.load_assets(TARGET)
    roles = {r["id"]: r for r in manifest["descriptor"]["media_roles"]}
    assert roles["references"]["min"] == 0 and roles["references"]["max"] == 9 == manifest["references"]["max"]
    assert "reference" in roles["references"]["roles"] and manifest["descriptor"]["capabilities"]["multi_reference"] is True


def test_references_become_pictures_in_order_with_their_roles(adapter):
    raw = request([{"image": REF, "role": "identity"}, {"image": REF2, "role": "location"}], seed=3)
    before = copy.deepcopy(raw)
    graph = adapter.compile(raw)
    assert raw == before
    cond = graph["5"]["inputs"]
    assert graph[cond["images.image_1"][0]] == {"class_type": "LoadImage", "inputs": {"image": REF}}
    assert graph[cond["images.image_2"][0]] == {"class_type": "LoadImage", "inputs": {"image": REF2}}
    assert "images.image_3" not in cond and cond["vae"] == ["3", 0]
    # the size stays the asked one (explicit), never the first picture's
    assert (cond["width"], cond["height"]) == adapter.output_size(raw, [{"width": 512, "height": 512}] * 2)
    text = graph[cond["prompt"][0]]["inputs"]["value"]
    assert text == raw["prompt"] + " <Picture 1> is the identity reference. <Picture 2> is the location reference."


def test_a_plain_reference_role_adds_nothing_to_the_prompt(adapter):
    graph = adapter.compile(request([{"image": REF, "role": "reference"}]))
    assert graph["4"]["inputs"]["value"] == request()["prompt"]
    assert adapter.compile(request())["4"]["inputs"]["value"] == request()["prompt"]


def test_reference_count_and_shape_are_checked(adapter):
    adapter.compile(request([{"image": REF, "role": "reference"}] * 9))
    for bad in ([{"image": REF, "role": "reference"}] * 10, [{"image": "C:/x.png", "role": "reference"}],
                [{"image": REF, "role": "target"}]):
        with pytest.raises(ValueError):
            adapter.compile(request(bad))


def test_step_limits_are_advertised_only_by_the_target_that_enforces_them(run):
    block = run.run_descriptor(TARGET, "minimax_h3_image")
    assert block["before_last_step"] == ["switch_at", "second_pass_start"]
    assert "before_last_step" not in run.run_descriptor("other", "minimax_h3_image")


def test_the_soft_fact_lives_once_in_the_run_descriptor(run):
    block = run.run_descriptor(TARGET, "minimax_h3_image")
    assert block["size"] == {"soft_above_mp_with_references": 4.0}
    assert "size" not in run.run_descriptor("p-h3-image-lora-t2i-v1", "p_h3_image")


@pytest.mark.parametrize("mp, refs, warned", [(8.0, 1, True), (4.0, 1, False), (8.0, 0, False), (33.0, 2, True)])
def test_the_warning_names_the_fact_and_refuses_nothing(adapter, mp, refs, warned):
    req = request([{"image": REF, "role": "reference"}] * refs, megapixels=mp)
    adapter.compile(req)  # never refused
    facts = adapter.warnings(req)
    if warned:
        assert facts == ["reference_soft_above_4mp: with a reference picture, results turn soft above 4 MP"]
    else:
        assert facts == []


def test_hermes_reads_the_fact_in_its_submit_answer_with_a_reference():
    """continuo_image_workflow_submit with an owned published picture as reference at 8 MP: accepted, the picture goes to
    the conditioning, and the answer carries the warning (nothing refused)."""
    import asyncio
    from unittest import mock

    from tests.backend import test_image_edit as support
    from tests.backend.test_agent_route_tools import load_tools
    info = {k: v for k, v in json.loads((ROOT / "tests/backend/fixtures/h3image/object_info_0.45.0.json").read_text(encoding="utf-8")).items()
            if not k.startswith("_")}

    async def object_info(name=None):
        return info if name is None else ({name: copy.deepcopy(info[name])} if name in info else {})

    async def go():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            source = scene.source_job  # the scene's published picture
            importlib_module = __import__("importlib").import_module
            # The reference upload goes through the generation package's own urlopen; without the stand-in it would
            # open a socket to the engine's real address.
            with mock.patch.object(scene.engine, "object_info", object_info), \
                    mock.patch.object(importlib_module(own_name("film_suite_generation") + ".comfyui_client"), "urlopen", scene.engine.opener):
                importlib_module(own_name("film_suite_generation") + ".image_readiness")._CACHE.clear()
                handlers = load_tools().handlers_for(scene.api)
                body = {"schema": "studio.image-workflow-request/1", "owner_scope": support.SCOPE, "operation_id": "imgop_" + "5" * 32,
                        "target_id": TARGET, "prompt": "The target image is <Picture 1> on a pier at dusk.",
                        "controls": {"seed": 7, "megapixels": 8.0}, "references": [{"image_producer_job_id": source, "role": "identity"}]}
                out = json.loads(await handlers["continuo_image_workflow_submit"](body))
                assert out["ok"], out
                assert out["data"]["warnings"] == ["reference_soft_above_4mp: with a reference picture, results turn soft above 4 MP"]
                graph = scene.engine.submits[-1]["graph"]
                assert graph["5"]["inputs"]["images.image_1"] == ["1000", 0] and graph["1000"]["class_type"] == "LoadImage"
                assert graph["4"]["inputs"]["value"].endswith("<Picture 1> is the identity reference.")
        finally:
            await scene.asyncTearDown()
    asyncio.run(go())
