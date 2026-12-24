"""Lane w45-s4 item 4: the Krea 2 render-spec route (krea2-turbo-t2i-create, families Krea 2 Turbo and Raw, the default
image model) answers readiness from the engine through the one readiness function.

Before (s1 report item 2, "Gap"): it is not a catalog workflow target, so its availability was "files present plus a
render on record"; ``image_target_readiness`` answered ``unknown_target``; ``/generation/health`` refused it. Now the
graph ``krea2_create_adapter`` compiles for the spec is checked against the live engine (classes, files, s1's slot
rule), used by the catalog (each family its own profile), health and the submit. Never contacts ComfyUI.
"""
from __future__ import annotations

import asyncio
import copy
import importlib
from unittest import mock

import pytest

from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_w45_s4_edit_readiness import _get

TARGET = "krea2-turbo-t2i-create"
FILES = ("unet_name", "clip_name", "vae_name", "lora_name")


def _graphs(api):
    pkg = api._image_contract_module().__package__
    spec = importlib.import_module(pkg + ".krea2_render_spec")
    adapter = importlib.import_module(pkg + ".krea2_create_adapter").Krea2CreateAdapter(None)
    return [adapter.compile_render_spec(spec.default_spec_v2(0, 1024, 1024, p), "x", check_files=False) for p in ("turbo", "raw")] \
        if "check_files" in adapter.compile_render_spec.__code__.co_varnames else []


class KreaEngine:
    def __init__(self, api, *, version="0.45.0", down=False):
        self.version, self.down, self.info = version, down, {}
        import json
        from tests.backend.helpers import repository_root
        graphs = [json.loads((repository_root() / "workflows" / name / "workflow-api.json").read_text(encoding="utf-8"))
                  for name in ("krea2-turbo-t2i-create", "krea2-raw-t2i-create")]
        for graph in graphs:
            for node in graph.values():
                group = self.info.setdefault(node["class_type"], {"input": {"required": {}}})["input"]["required"]
                for key, value in node["inputs"].items():
                    if isinstance(value, list):
                        continue
                    if key in FILES:
                        group[key] = [sorted(set(group.get(key, [[], {}])[0]) | {value}), {}]
                    elif key in ("sampler_name", "scheduler"):
                        group[key] = [["euler", "dpmpp_2m", "simple", "beta", "res_multistep"], {}]
                    elif type(value) is int:
                        group[key] = ["INT", {"min": 0, "max": 18446744073709551615}]
                    elif type(value) is float:
                        group[key] = ["FLOAT", {"min": 0.0, "max": 100.0, "step": 0.01}]
                    else:
                        group[key] = ["STRING", {}]

    async def system_stats(self):
        if self.down:
            raise self._unreachable()
        return {"system": {"comfyui_version": self.version}}

    async def object_info(self, name):
        if self.down:
            raise self._unreachable()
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
    return load_repository_plugin_api()


def readiness(api):
    return importlib.import_module(api._image_contract_module().__package__ + ".image_readiness")


def ask(api, engine, request=None):
    return asyncio.run(readiness(api).image_target_readiness(TARGET, client=engine, request=request))


def test_krea2_is_ready_on_an_engine_that_has_both_profiles(api):
    answer = ask(api, KreaEngine(api))
    assert answer["state"] == "ready_static" and answer["ready"] is True, answer
    assert answer["engine"]["version"] == "0.45.0" and answer["inference_tested"] is False
    assert answer["profiles"]["turbo"]["ready"] is True and answer["profiles"]["raw"]["ready"] is True


def test_each_profile_names_what_it_lacks(api):
    engine = KreaEngine(api)
    engine.info["UNETLoader"]["input"]["required"]["unet_name"] = [["krea2_turbo_int8_convrot.safetensors"], {}]
    answer = ask(api, engine)
    assert answer["profiles"]["turbo"]["ready"] is True
    raw = answer["profiles"]["raw"]
    assert raw["ready"] is False and raw["missing_files"] == ["krea2_raw_int8_convrot.safetensors"]
    assert "does not list krea2_raw_int8_convrot.safetensors" in raw["reason"]


def test_the_slot_rule_applies_to_the_jobs_own_spec(api):
    pkg = api._image_contract_module().__package__
    spec = importlib.import_module(pkg + ".krea2_render_spec").default_spec_v2(7, 1024, 1024, "turbo")
    spec["sampler"] = "dpmpp_2m"
    engine = KreaEngine(api)
    assert ask(api, engine, {"render_spec": spec})["ready"] is True
    engine.info["KSampler"]["input"]["required"]["sampler_name"] = [["euler", "simple", "beta"], {}]
    answer = ask(api, engine, {"render_spec": spec})
    assert answer["ready"] is False and answer["schema_problems"][0]["problem"] == "option_removed"
    assert "KSampler.sampler_name does not offer 'dpmpp_2m'" in answer["reason"]


def test_an_engine_that_does_not_answer_is_said_as_that(api):
    answer = ask(api, KreaEngine(api, down=True))
    assert answer["state"] == "unreachable" and answer["reason"].startswith("No ComfyUI answers at ")


def test_catalog_turbo_and_raw_read_their_own_answer(api):
    engine = KreaEngine(api)
    engine.info["UNETLoader"]["input"]["required"]["unet_name"] = [["krea2_turbo_int8_convrot.safetensors"], {}]
    answers = asyncio.run(readiness(api).catalog_readiness([TARGET], client=engine))
    mc = api._model_catalog_module
    catalog = mc.load_catalog()
    found = {}
    for family in catalog["families"]:
        for variant in family["variants"]:
            for spec in variant["files"].values():
                found.setdefault(spec["folder"], {"names": []})["names"].extend(spec["names"])
    public = mc.public_catalog(catalog, found, None, "t", mc.load_evidence(), readiness=answers)
    krea = {v["id"]: v for f in public["families"] if f["id"] == "krea2" for v in f["variants"]}
    assert krea["turbo"]["evidence"]["availability"] == "runnable"
    assert krea["turbo"]["evidence"]["reason"].startswith("Ready on ComfyUI 0.45.0 · ")
    assert krea["raw"]["evidence"]["availability"] == "unavailable" and krea["raw"]["suite_targets"] == []
    assert "krea2_raw_int8_convrot.safetensors" in krea["raw"]["evidence"]["reason"]


def test_catalog_readiness_covers_krea2(api):
    answers = asyncio.run(readiness(api).catalog_readiness(client=KreaEngine(api, down=True)))
    assert answers[TARGET]["state"] == "unreachable"


def test_health_answers_for_krea2(api):
    out = _get(api, "/generation/health", KreaEngine(api), provider_id="local-comfyui", target_id=TARGET).json()
    assert out["state"] == "ready_static" and out["target_id"] == TARGET, out


def test_submit_refuses_a_spec_the_engine_cannot_take_by_name(api):
    pkg = api._image_contract_module().__package__
    spec = importlib.import_module(pkg + ".krea2_render_spec").default_spec_v2(7, 1024, 1024, "turbo")
    spec["sampler"] = "dpmpp_2m"
    engine = KreaEngine(api)
    engine.info["KSampler"]["input"]["required"]["sampler_name"] = [["euler", "simple"], {}]

    async def files_fine(_spec):
        return None
    with mock.patch.object(api, "_image_model_missing_before_w45", files_fine, create=True), \
            mock.patch.object(api._comfy_client_module, "ComfyUIClient", return_value=engine):
        refused = asyncio.run(api._image_model_missing(spec))
    assert refused is not None and refused.status_code == 503
    import json
    error = json.loads(refused.body)["error"]
    assert error["code"] == "image_target_not_ready"
    assert "KSampler.sampler_name does not offer 'dpmpp_2m'" in error["message"]
    with mock.patch.object(api, "_image_model_missing_before_w45", files_fine, create=True), \
            mock.patch.object(api._comfy_client_module, "ComfyUIClient", return_value=KreaEngine(api)):
        assert asyncio.run(api._image_model_missing(spec)) is None
