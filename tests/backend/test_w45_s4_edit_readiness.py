"""Lane w45-s4 item 3: the area-edit targets answer readiness from the engine, through the one readiness function.

Before: ``/image/edit/capabilities`` read ``image_edit_capabilities.v1.json`` and never asked the engine; the release run
reported the seven area-edit targets as ``no_live_check``; ``image_target_readiness`` answered ``unknown_target`` for
them; the edit submit's own check looked at classes and five file roles only (no slot rule). Now capabilities,
``/generation/health`` and the edit submit ask ``image_target_readiness`` (s1's slot rule, never equality). A wired
operation stays offered while the engine does not answer; only "the engine answers and cannot take this" makes it
unavailable, and the reason names what is missing. Never contacts ComfyUI.
"""
from __future__ import annotations

import asyncio
import copy
import importlib

import httpx
import pytest

from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_agent_route_tools import load_tools

EDIT_TARGETS = ("qwen-image-2.1-edit-pe-v3", "flux3-klein-sd-edit-v1", "flux3-klein-box-edit-v1", "flux2-klein-9b-kv-edit-v1",
                "krea2-edit-kroma-v1", "krea2-edit-turbo-v1", "p-h3-image-lora-crop-edit-v1")
FILES = ("unet_name", "clip_name", "vae_name", "lora_name")


class EditEngine:
    """object_info of a ComfyUI that has every class, file and input of the seven pinned edit graphs."""

    def __init__(self, api, *, version="0.45.0", down=False):
        self.version, self.down, self.asked = version, down, []
        self.info: dict = {}
        for target_id in EDIT_TARGETS:
            module, adapter = api._edit_family_adapter(target_id)
            _manifest, graph = adapter(None).load_assets()
            for name in module.REQUIRED_CLASSES:
                self.info.setdefault(name, {"input": {"required": {}}})
            for node in graph.values():
                group = self.info.setdefault(node["class_type"], {"input": {"required": {}}})["input"]["required"]
                for key, value in node["inputs"].items():
                    if isinstance(value, list) or "." in key:
                        continue
                    if key in FILES:
                        group[key] = [sorted(set(group.get(key, [[], {}])[0]) | {value}), {}]
                    elif type(value) is bool:
                        group[key] = ["BOOLEAN", {}]
                    elif type(value) is int:
                        group[key] = ["INT", {"min": 0, "max": 18446744073709551615}]
                    elif type(value) is float:
                        group[key] = ["FLOAT", {"min": -100.0, "max": 100.0, "step": 0.01}]
                    else:
                        group[key] = ["STRING", {}]

    async def system_stats(self):
        if self.down:
            raise self._unreachable()
        return {"system": {"comfyui_version": self.version}}

    async def object_info(self, name):
        if self.down:
            raise self._unreachable()
        self.asked.append(name)
        from tests.backend.engine_inputs import declare_sent  # w45-s19 item 1: a real engine declares what is sent
        if name not in self.info:
            return {}
        schema = copy.deepcopy(self.info[name])
        return {name: schema if getattr(self, "declared_only", False) else declare_sent(name, schema)}

    @staticmethod
    def _unreachable():
        mod = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        return mod.ComfyClientError("ComfyUI unreachable: refused", reason_code="unreachable")


@pytest.fixture
def api():
    api = load_repository_plugin_api()
    api._EDIT_ENGINE_PROBE.update(until=0.0, error=None)
    return api


def readiness(api):
    return importlib.import_module(api._image_contract_module().__package__ + ".image_readiness")


def ask(api, target_id, engine):
    return asyncio.run(readiness(api).image_target_readiness(target_id, client=engine))


@pytest.mark.parametrize("target_id", EDIT_TARGETS)
def test_each_edit_target_is_ready_on_an_engine_that_has_its_graph(api, target_id):
    answer = ask(api, target_id, EditEngine(api))
    assert answer["state"] == "ready_static", answer
    assert answer["ready"] is True and answer["inference_tested"] is False
    assert answer["engine"]["version"] == "0.45.0"
    assert answer["reason"] == "Ready on ComfyUI 0.45.0"


def test_a_missing_node_and_a_missing_file_are_named(api):
    engine = EditEngine(api)
    del engine.info["SetLatentNoiseMask"]  # inserted by the adapter (Replace), not in the pinned graph
    answer = ask(api, "krea2-edit-kroma-v1", engine)
    assert answer["state"] == "missing" and answer["missing_classes"] == ["SetLatentNoiseMask"]
    assert "has no node SetLatentNoiseMask" in answer["reason"]
    engine = EditEngine(api)
    engine.info["LoraLoaderModelOnly"]["input"]["required"]["lora_name"] = [["other.safetensors"], {}]
    answer = ask(api, "krea2-edit-kroma-v1", engine)
    assert answer["missing_files"] == ["krea2\\krea2_general_edit_v2.safetensors"], answer
    assert "does not list krea2\\krea2_general_edit_v2.safetensors" in answer["reason"]


def test_the_slot_rule_never_compares_by_equality(api):
    engine = EditEngine(api)
    # what is not ours (tooltip, default, a finer step, a wider range) never refuses
    for spec in engine.info["KSampler"]["input"]["required"].values():
        spec[1].update(tooltip="changed", default="x")
    assert ask(api, "flux3-klein-sd-edit-v1", engine)["ready"] is True
    # a sampler the graph sends that the live node no longer offers refuses, named
    engine.info["KSampler"]["input"]["required"]["sampler_name"] = [["dpmpp_2m"], {}]
    answer = ask(api, "flux3-klein-sd-edit-v1", engine)
    assert answer["ready"] is False
    assert {"problem": "option_removed", "class_type": "KSampler", "input": "sampler_name"}.items() <= answer["schema_problems"][0].items()
    assert "KSampler.sampler_name does not offer" in answer["reason"]


def test_the_seed_is_checked_over_its_whole_range(api):
    engine = EditEngine(api)
    engine.info["RandomNoise"]["input"]["required"]["noise_seed"] = ["INT", {"min": 0, "max": 2 ** 32 - 1}]
    answer = ask(api, "p-h3-image-lora-crop-edit-v1", engine)
    assert answer["ready"] is False and answer["schema_problems"][0]["problem"] == "range_narrowed"


def test_an_engine_that_does_not_answer_is_said_as_that(api):
    answer = ask(api, "qwen-image-2.1-edit-pe-v3", EditEngine(api, down=True))
    assert answer["state"] == "unreachable" and answer["ready"] is False
    assert answer["reason"].startswith("No ComfyUI answers at ")


def _get(api, path, engine, **params):
    client_module = api._comfy_client_module
    from unittest import mock

    async def go():
        transport = httpx.ASGITransport(app=load_tools()._app_for(api))
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            if path.startswith("/generation"):
                return await http.post(path, json=params)
            return await http.get(path)
    with mock.patch.object(client_module, "ComfyUIClient", return_value=engine):
        return asyncio.run(go())


def test_capabilities_ask_the_engine_and_name_what_is_missing(api):
    engine = EditEngine(api)
    del engine.info["SplitSigmasDenoise"]  # only FLUX.2 Klein's adapter inserts it
    caps = _get(api, "/image/edit/capabilities", engine).json()
    flux2 = next(f for f in caps["families"] if f["family"] == "flux2-klein")
    for op in flux2["operations"].values():
        assert op["available"] is False and "has no node SplitSigmasDenoise" in op["reason"], op
        assert op["readiness"]["state"] == "missing"
    qwen = next(f for f in caps["families"] if f["family"] == "qwen-image-2.1")
    assert qwen["operations"]["fill"]["available"] is True
    assert qwen["operations"]["fill"]["readiness"] == {"state": "ready_static", "ready": True, "reason": "Ready on ComfyUI 0.45.0"}
    assert qwen["operations"]["replace_character"]["available"] is False  # not wired: as declared
    assert caps["engine"]["version"] == "0.45.0"


def test_capabilities_keep_every_wired_operation_offered_while_the_engine_is_down(api):
    caps = _get(api, "/image/edit/capabilities", EditEngine(api, down=True)).json()
    flux3 = next(f for f in caps["families"] if f["family"] == "flux3-klein")
    for op in flux3["operations"].values():
        assert op["available"] is True and op["readiness"]["state"] == "unreachable", op
        assert op["readiness"]["reason"].startswith("No ComfyUI answers at ")


def test_health_answers_for_an_edit_target(api):
    engine = EditEngine(api)
    out = _get(api, "/generation/health", engine, provider_id="local-comfyui", target_id="krea2-edit-turbo-v1").json()
    assert out["state"] == "ready_static" and out["target_id"] == "krea2-edit-turbo-v1", out
    del engine.info["ImageScaleToTotalPixels"]
    out = _get(api, "/generation/health", engine, provider_id="comfyui-local", target_id="p-h3-image-lora-crop-edit-v1").json()
    assert out["state"] == "missing" and out["missing_classes"] == ["ImageScaleToTotalPixels"], out


def test_submit_check_capabilities_and_health_agree(api):
    """The edit submit's engine check is the same answer: a narrowed slot refuses the job with that sentence."""
    engine = EditEngine(api)
    engine.info["KSampler"]["input"]["required"]["sampler_name"] = [["dpmpp_2m"], {}]
    target_id = "flux3-klein-sd-edit-v1"
    contract = importlib.import_module(api._image_contract_module().__package__ + ".image_edit_contract")
    problem = asyncio.run(api._edit_engine_check(engine, {**contract.EDIT_TARGETS[target_id], "target_id": target_id}))
    answer = ask(api, target_id, engine)
    caps = _get(api, "/image/edit/capabilities", engine).json()
    op = next(f for f in caps["families"] if f["family"] == "flux3-klein")["operations"]["fill"]
    assert problem == ("edit_node_schema", answer["reason"])
    assert op["available"] is False and op["reason"] == answer["reason"]
