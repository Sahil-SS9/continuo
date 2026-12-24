"""Lane w45-s1 item 2: one readiness answer for image targets (catalog, health, submit); never contacts ComfyUI.

Before: the catalog said ``runnable`` / "Rendered <date>" for seven targets submit refused on ComfyUI 0.45.0, and
``/generation/health`` answered ``invalid_request: Generation request is invalid`` for every image target. Now one
function (generation/image_readiness.image_target_readiness) answers all three, and a render on record is a fact
(with its ComfyUI version), never the reason for ``runnable``.
"""
from __future__ import annotations

import asyncio
import copy
import importlib
import json
from unittest import mock

import pytest

from tests.backend import test_image_edit as support
from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name

ROOT = repository_root()
FIXTURE_045 = ROOT / "tests/backend/fixtures/h3/object_info_slots_0.45.0.json"
TARGET = "anima-turbo-create-v1"


def _recording():
    return {k: v for k, v in json.loads(FIXTURE_045.read_text(encoding="utf-8")).items() if not k.startswith("_")}


class Engine:
    """object_info of a ComfyUI that has every class and file of every image workflow, slots as ``slots`` reports."""

    def __init__(self, slots=None, *, version="0.45.0", down=False, drop=()):
        self.slots = _recording() if slots is None else slots
        self.version, self.down, self.drop = version, down, set(drop)
        self.asked: list[str] = []
        workflow = importlib.import_module(own_name("film_suite_generation") + ".image_workflow_contract")
        self.info: dict = {}
        for target in workflow.entries():
            adapter = workflow.compiler(target)
            try:
                manifest, graph = adapter.load_assets(target)
            except Exception:
                continue
            for node in graph.values():
                group = self.info.setdefault(node["class_type"], {"input": {"required": {}}})["input"].setdefault("required", {})
                for name, value in node["inputs"].items():
                    if name in ("unet_name", "clip_name", "vae_name", "lora_name"):
                        group[name] = [sorted(set(group.get(name, [[], {}])[0]) | {value}), {}]
                    else:
                        group.setdefault(name, ["STRING", {}])
            for slot in manifest.get("slots", []):
                live = (self.slots.get(slot["class_type"], {}).get("input", {}).get(slot["schema_group"]) or {}).get(slot["input_name"])
                spec = copy.deepcopy(live if live is not None else slot["schema"])
                if slot["input_name"] == "unet_name":
                    before = (self.info.get("UNETLoader", {}).get("input", {}).get("required") or {}).get("unet_name", [[], {}])[0]
                    spec = [sorted(set(spec[0]) | set(slot["schema"][0]) | set(before)), {}]
                self.info.setdefault(slot["class_type"], {"input": {}})["input"].setdefault(slot["schema_group"], {})[slot["input_name"]] = spec
        # the Qwen rewriter's checkpoints and the LoRA the qwen graph loads
        for name in ("qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors", "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors"):
            clip = self.info["CLIPLoader"]["input"]["required"]["clip_name"]
            clip[0] = sorted(set(clip[0]) | {name})

    async def system_stats(self):
        if self.down:
            raise ConnectionError("refused")
        return {"system": {"comfyui_version": self.version}}

    async def object_info(self, name):
        if self.down:
            raise ConnectionError("refused")
        self.asked.append(name)
        from tests.backend.engine_inputs import declare_sent  # w45-s19 item 1: a real engine declares what is sent
        return {} if name in self.drop or name not in self.info else {name: declare_sent(name, copy.deepcopy(self.info[name]))}


@pytest.fixture(scope="module")
def api():
    return load_repository_plugin_api()


@pytest.fixture()
def readiness(api):
    # The generation package is re-registered by other loads in the session; read it the way the routes do.
    api._load_generation_package()
    module = importlib.import_module(api._image_contract_module().__package__ + ".image_readiness")
    module._CACHE.clear()
    return module


def run(coro):
    return asyncio.run(coro)


# --- the function ---------------------------------------------------------------------------------------------------
def test_the_seven_targets_are_ready_on_045_and_carry_the_engine_version(readiness):
    for target in ("anima-turbo-create-v1", "flux2-klein-9b-t2i-v1", "flux3-klein-sd-create-v1", "ideogram4-create-v1",
                   "moss-image-sft-create-v1", "p-h3-image-lora-t2i-v1", "qwen-image-2.1-create-pe-v3-v2"):
        answer = run(readiness.image_target_readiness(target, client=Engine()))
        assert answer["ready"] is True and answer["state"] == "ready_static", {k: answer[k] for k in ("missing_files", "schema_mismatches", "schema_problems", "reason")}
        assert answer["engine"]["version"] == "0.45.0" and answer["inference_tested"] is False
        assert answer["schema"] == "studio.image-target-readiness/1"


def test_a_missing_class_is_named(readiness):
    answer = run(readiness.image_target_readiness(TARGET, client=Engine(drop={"ResolutionSelector"})))
    assert answer["ready"] is False and answer["state"] == "missing"
    assert answer["missing_classes"] == ["ResolutionSelector"]
    assert "ResolutionSelector" in answer["reason"] and "0.45.0" in answer["reason"]


def test_an_unreachable_engine_says_so_and_is_never_runnable(readiness):
    answer = run(readiness.image_target_readiness(TARGET, client=Engine(down=True)))
    assert answer["state"] == "unreachable" and answer["ready"] is False and answer["reason"]


def test_catalog_readiness_asks_each_class_once_for_every_target(readiness):
    engine = Engine()
    answers = run(readiness.catalog_readiness(client=engine))
    workflow = importlib.import_module(own_name("film_suite_generation") + ".image_workflow_contract")
    # Changed by w45-s4 item 4: the Krea 2 render-spec route is a catalog target too (exactly one more id).
    assert set(answers) == set(workflow.entries()) | {"krea2-turbo-t2i-create"}
    assert len(engine.asked) == len(set(engine.asked)), "one /object_info per class per catalog read"
    again = Engine()
    run(readiness.catalog_readiness(client=again))
    assert again.asked == [], "the same engine (address + version) within CACHE_SECONDS asks nothing again"


def test_a_render_on_record_is_never_the_reason_for_runnable(api):
    mc = api._model_catalog_module
    catalog = mc.load_catalog()
    found = {}
    for family in catalog["families"]:
        for variant in family["variants"]:
            for spec in variant["files"].values():
                found.setdefault(spec["folder"], {"names": []})["names"].extend(spec["names"])
    readiness = {TARGET: {"ready": False, "state": "missing", "reason": "ComfyUI 0.45.0 has no node ResolutionSelector"}}
    public = mc.public_catalog(catalog, found, None, "t", mc.load_evidence(), readiness=readiness)
    anima = next(v for f in public["families"] if f["id"] == "anima" for v in f["variants"] if v.get("workflow"))
    assert anima["evidence"]["state"] == "rendered", "the record is there"
    assert anima["workflow"]["availability"] == "unavailable" and anima["suite_targets"] == []
    assert anima["workflow"]["reason"] == "ComfyUI 0.45.0 has no node ResolutionSelector"
    assert anima["evidence"]["comfyui"] == "0.41.0", "the proof carries the engine version it was made on"
    ready = {TARGET: {"ready": True, "state": "ready_static", "reason": "Ready on ComfyUI 0.45.0"}}
    public = mc.public_catalog(catalog, found, None, "t", mc.load_evidence(), readiness=ready)
    anima = next(v for f in public["families"] if f["id"] == "anima" for v in f["variants"] if v.get("workflow"))
    assert anima["workflow"]["availability"] == "runnable"
    assert anima["workflow"]["reason"].startswith("Ready on ComfyUI 0.45.0 · Rendered ") and anima["workflow"]["reason"].endswith("on ComfyUI 0.41.0")


def test_an_engine_asked_and_not_answering_makes_every_target_unavailable(api, readiness):
    answers = run(readiness.catalog_readiness(client=Engine(down=True)))
    mc = api._model_catalog_module
    catalog = mc.load_catalog()
    found = {}
    for family in catalog["families"]:
        for variant in family["variants"]:
            for spec in variant["files"].values():
                found.setdefault(spec["folder"], {"names": []})["names"].extend(spec["names"])
    public = mc.public_catalog(catalog, found, None, "t", mc.load_evidence(), readiness=answers)
    for family in public["families"]:
        for variant in family["variants"]:
            wf = variant.get("workflow")
            if wf and family["id"] in mc.IMAGE_WORKFLOW_ADAPTERS and not family.get("provider_group"):
                assert wf["availability"] == "unavailable", (family["id"], wf)
                assert wf["reason"].startswith("No ComfyUI answers at"), wf["reason"]


# --- the three callers give the same answer -------------------------------------------------------------------------
def _scene_call(action):
    async def go():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            await action(scene)
        finally:
            await scene.asyncTearDown()
    asyncio.run(go())


@pytest.mark.parametrize("provider_id", ["local-comfyui", "comfyui-local"])
def test_target_health_answers_for_image_targets_with_both_provider_ids(provider_id):
    async def action(scene):
        engine = Engine()
        with mock.patch.object(importlib.import_module(own_name("film_suite_generation") + ".comfyui_client"), "ComfyUIClient", lambda *a, **k: engine), \
                mock.patch.object(scene.api._comfy_client_module, "ComfyUIClient", lambda *a, **k: engine):
            importlib.import_module(own_name("film_suite_generation") + ".image_readiness")._CACHE.clear()
            r = await scene.http.post("/generation/health", json={"provider_id": provider_id, "target_id": TARGET})
            body = r.json()
            assert body.get("state") == "ready_static" and body.get("ready") is True, body
            assert "invalid_request" not in json.dumps(body)
            r = await scene.http.post("/generation/health", json={"provider_id": "gmi-cloud-x", "target_id": TARGET})
            assert "provider_id is one of" in json.dumps(r.json())
    _scene_call(action)


@pytest.mark.parametrize(("version", "has_node", "down", "state"), [
    ("0.41.0", False, False, "missing"),
    ("0.45.0", True, False, "ready_static"),
    ("0.41.0", True, False, "ready_static"),
    ("0.41.0", False, True, "unreachable"),
])
def test_h3_image_catalog_version_is_a_missing_node_diagnostic(tmp_path, monkeypatch, version, has_node, down, state):
    target, node = "minimax-h3-image-create-v1", "MiniMaxH3ImageConditioning"
    monkeypatch.setenv("FILM_SUITE_COMFY_ROOT", str(tmp_path))

    async def action(scene):
        engine = Engine(version=version, drop=() if has_node else (node,), down=down)
        family = next(f for f in scene.api._model_catalog_module.load_catalog()["families"] if f["id"] == "minimax_h3_image")
        for spec in family["variants"][0]["files"].values():
            for name in spec["names"]:
                file = tmp_path / "models" / spec["folder"] / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
        req = {"schema": "studio.image-workflow-request/1", "target_id": target, "prompt": "A red hat.", "controls": {}, "references": []}
        with mock.patch.object(importlib.import_module(own_name("film_suite_generation") + ".comfyui_client"), "ComfyUIClient", lambda *a, **k: engine), \
                mock.patch.object(scene.api._comfy_client_module, "ComfyUIClient", lambda *a, **k: engine), \
                mock.patch.object(scene.engine, "object_info", engine.object_info), \
                mock.patch.object(scene.engine, "system_stats", engine.system_stats, create=True):
            importlib.import_module(own_name("film_suite_generation") + ".image_readiness").forget()
            response = await scene.http.post("/projects/image-producer/workflow-health", json=req)
            health = response.json()
            assert response.status_code == 200 and health["state"] == state, health
            assert health["ready"] is has_node
            if state == "missing":
                reason = f"ComfyUI {version} has no node {node}; the catalog lists ComfyUI 0.45.0 or newer for this target"
                assert health["reason"] == reason
                catalog = (await scene.http.post("/models/catalog", json={})).json()
                row = next(v for f in catalog["families"] if f["id"] == family["id"] for v in f["variants"])
                assert row["evidence"]["reason"] == reason and row["evidence"]["availability"] == "unavailable"
                submit = await scene.http.post("/projects/image-producer/workflow-submit", json={
                    **req, "owner_scope": support.SCOPE, "operation_id": "imgop_" + "3" * 32})
                assert submit.status_code == 503 and submit.json()["error"]["message"] == reason
            elif has_node:
                assert health["reason"] == f"Ready on ComfyUI {version}"
            else:
                assert health["reason"].startswith("No ComfyUI answers at") and not health["missing_classes"]
            assert not scene.engine.submits
    _scene_call(action)


def test_health_catalog_and_submit_agree_when_the_engine_cannot_take_the_job():
    async def action(scene):
        engine = Engine(drop={"ResolutionSelector"})
        with mock.patch.object(importlib.import_module(own_name("film_suite_generation") + ".comfyui_client"), "ComfyUIClient", lambda *a, **k: engine), \
                mock.patch.object(scene.api._comfy_client_module, "ComfyUIClient", lambda *a, **k: engine), \
                mock.patch.object(scene.engine, "object_info", engine.object_info):
            importlib.import_module(own_name("film_suite_generation") + ".image_readiness")._CACHE.clear()
            health = (await scene.http.post("/generation/health", json={"provider_id": "local-comfyui", "target_id": TARGET})).json()
            assert health["ready"] is False and health["missing_classes"] == ["ResolutionSelector"], health
            catalog = (await scene.http.post("/models/catalog", json={})).json()
            anima = next(v for f in catalog["families"] if f["id"] == "anima" for v in f["variants"] if v.get("workflow"))
            assert anima["workflow"]["availability"] == "unavailable", anima["workflow"]
            # the same facts and sentence (the catalog's engine stand-in may not report the version: same classes)
            assert anima["workflow"]["reason"].endswith("has no node ResolutionSelector")
            body = {"schema": "studio.image-workflow-request/1", "owner_scope": support.SCOPE, "operation_id": "imgop_" + "c" * 32,
                    "target_id": TARGET, "prompt": "A red hat.", "controls": {}, "references": []}
            submit = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
            assert submit.status_code == 503, submit.text
            error = submit.json()["error"]
            assert error["code"] == "image_target_not_ready" and error["missing_classes"] == ["ResolutionSelector"]
            assert error["message"].endswith("has no node ResolutionSelector")  # the scene engine reports no version
            assert scene.engine.submits == []
    _scene_call(action)
