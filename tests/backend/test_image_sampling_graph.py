"""Synthetic image graphs; no engine or model files."""
import json
from pathlib import Path

import pytest

from tests.backend.test_image_sampling_golden import BASIS, POLICY, catalog_request, modules

KREA = "krea2-turbo-t2i-create"
H3 = "minimax-h3-image-create-v1"
P_H3 = "p-h3-image-lora-t2i-v1"
QWEN = "qwen-image-2.1-create-pe-v3-v2"
FLUX2 = "flux2-klein-9b-t2i-v1"
REGULAR = ("anima-turbo-create-v1", "flux3-klein-sd-create-v1", "moss-image-sft-create-v1", P_H3, QWEN, H3)
PASSES = [{"steps": 3, "sampler": "er_sde", "noise": True, "s_noise": .75},
          {"steps": 3, "sampler": "lcm", "noise": False, "s_noise": .95, "s_noise_end": .9}]
CURVE = [1, .9, .7, .5, .3, .1, 0]
MEASURED = [1.0, .9404710531234741, .8633382320404053, .7595109343528748, .6123385429382324, .38717612624168396, 0.0]
DRAWN = [1.0, .940471053, .863338232, .759510934, .612338543, .387176126, 0.0]


def by_class(graph, name):
    return {i: n["inputs"] for i, n in graph.items() if n["class_type"] == name}


def one(graph, name):
    (row,) = by_class(graph, name).items()
    return row


@pytest.mark.parametrize("values,stored,text", [
    (MEASURED, DRAWN, "1.000000000, 0.940471053, 0.863338232, 0.759510934, 0.612338543, 0.387176126, 0.000000000"),
    (CURVE, CURVE, "1.000000, 0.900000, 0.700000, 0.500000, 0.300000, 0.100000, 0.000000"),
])
@pytest.mark.parametrize("target", [KREA, P_H3])
def test_image_sigma_round_trip(monkeypatch, target, values, stored, text):
    workflow, image, krea, spec = modules()
    monkeypatch.setattr(workflow.model_catalog, "model_file_bytes", lambda *_: None)
    validate = spec.validate_spec
    monkeypatch.setattr(spec, "validate_spec", lambda raw, **_: validate(raw, check_files=False))
    sampling = {"sigmas": values}
    if target == KREA:
        render = {**spec.default_spec(73, 1024, 1024), "steps": 6}
        snapshot = image.build_snapshot("Cobalt scarf", 73, 1024, 1024, BASIS, POLICY,
                                        render_spec=render, sampling=sampling)
        graph = krea.Krea2CreateAdapter(object()).compile_graph(snapshot)
    else:
        request = catalog_request(workflow, target, steps=6)
        snapshot = workflow.build_snapshot({**request, "sampling": sampling}, [], BASIS, POLICY)
        effective = snapshot["effective_input"]
        graph = workflow.run.compile_request(workflow.compiler(target), effective["workflow"], effective["sampling"])
    decoded = image.parse_canonical(image.validate_snapshot(snapshot))
    assert decoded["effective_input"]["sampling"]["sigmas"] == stored
    assert one(graph, "ManualSigmas")[1]["sigmas"] == text


def assert_native_inputs(graph, legacy):
    fixtures = Path(__file__).with_name("fixtures") / "h3"
    info = [json.loads((fixtures / name).read_text(encoding="utf-8")) for name in (
        "object_info_sampling_0.45.0.json", "object_info_pinned_0.48.0.json", "object_info_pinned_0.49.0.json")]
    for node in graph.values():
        for value in node["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int:
                assert value[0] in graph
    classes = {n["class_type"] for i, n in graph.items() if i not in legacy or n["class_type"] != legacy[i]["class_type"]}
    for name in classes:
        classes_in_fixtures = [version[name] for version in info if name in version]
        assert classes_in_fixtures, name
        for recorded in classes_in_fixtures:
            required = recorded["input"].get("required", {})
            optional = recorded["input"].get("optional", {})
            for i, inputs in by_class(graph, name).items():
                assert set(required) <= set(inputs) <= set(required) | set(optional), (name, i, inputs)


def assert_split(graph, curve):
    (first_id, first), (_, second) = by_class(graph, "SamplerCustomAdvanced").items()
    assert second["latent_image"] == [first_id, 0]
    assert first["guider"] == second["guider"]
    assert graph[first["noise"][0]]["class_type"] == "RandomNoise"
    assert graph[second["noise"][0]]["class_type"] == "DisableNoise"
    assert graph[first["sampler"][0]]["class_type"] == "SamplerER_SDE"
    assert graph[first["sampler"][0]]["inputs"]["s_noise"] == .75
    assert graph[second["sampler"][0]]["class_type"] == "SamplerLCM"
    assert graph[second["sampler"][0]]["inputs"]["s_noise_end"] == .9
    split, inputs = one(graph, "SplitSigmas")
    assert inputs["step"] == 3 and first["sigmas"] == [split, 0] and second["sigmas"] == [split, 1]
    if curve:
        manual, values = one(graph, "ManualSigmas")
        assert inputs["sigmas"] == [manual, 0]
        assert list(map(float, values["sigmas"].split(", "))) == CURVE


@pytest.mark.parametrize("target,drawn", [(target, drawn) for target in REGULAR for drawn in (False, True)] + [(FLUX2, False)])
def test_catalog_sampling_graph_and_persisted_snapshot(monkeypatch, target, drawn):
    workflow, image, _, _ = modules()
    monkeypatch.setattr(workflow.model_catalog, "model_file_bytes", lambda *_: None)
    request = catalog_request(workflow, target, steps=6)
    adapter = workflow.compiler(target)
    legacy = workflow.run.compile_request(adapter, request)
    sampling = {"passes": PASSES, **({"sigmas": CURVE} if drawn else {})}
    snapshot = workflow.build_snapshot({**request, "sampling": sampling}, [], BASIS, POLICY)
    effective = snapshot["effective_input"]
    assert effective["sampling"] == image.normalize_sampling(sampling, 6)
    assert image.validate_snapshot(snapshot) == image.canonical_bytes(snapshot)
    graph = workflow.run.compile_request(adapter, effective["workflow"], effective["sampling"])
    assert_split(graph, drawn)
    assert_native_inputs(graph, legacy)
    if target == FLUX2:
        assert by_class(graph, "Flux2Scheduler") == by_class(legacy, "Flux2Scheduler")
    if target == P_H3 and not drawn:
        assert by_class(graph, "ManualSigmas") == by_class(legacy, "ManualSigmas")
    if target == H3:
        assert not by_class(graph, "KSamplerAdvanced")


@pytest.mark.parametrize("profile", ["turbo", "raw"])
@pytest.mark.parametrize("version", [1, 2])
def test_krea_uses_native_sampling_without_a_new_render_spec(monkeypatch, profile, version):
    _, image, krea, spec = modules()
    validate = spec.validate_spec
    monkeypatch.setattr(spec, "validate_spec", lambda raw, **_: validate(raw, check_files=False))
    render = spec.default_spec_v2(73, 1024, 1024, profile) if version == 2 else {**spec.default_spec(73, 1024, 1024), "profile": profile}
    render["steps"] = 6
    adapter = krea.Krea2CreateAdapter(object())
    bare = image.build_snapshot("Cobalt scarf", 73, 1024, 1024, BASIS, POLICY, render_spec=render)
    sampled = image.build_snapshot("Cobalt scarf", 73, 1024, 1024, BASIS, POLICY, render_spec=render,
                                   sampling={"passes": PASSES, "sigmas": CURVE})
    assert sampled["effective_input"]["render_spec"] == bare["effective_input"]["render_spec"]
    legacy, graph = adapter.compile_graph(bare), adapter.compile_graph(sampled)
    assert not by_class(graph, "KSampler")
    assert one(graph, "RandomNoise")[1]["noise_seed"] == 73
    assert one(graph, "CFGGuider")[1] == {key: legacy["38"]["inputs"][key] for key in ("cfg", "model", "positive", "negative")}
    assert_split(graph, True)
    assert_native_inputs(graph, legacy)
    preview = krea.insert_live_preview(graph)
    assert one(preview, "CFGGuider")[1]["model"] == [krea.LIVE_PREVIEW_NODE_ID, 0]


@pytest.mark.parametrize("target", REGULAR)
def test_curve_only_keeps_the_native_sampler_path(monkeypatch, target):
    workflow, image, _, _ = modules()
    monkeypatch.setattr(workflow.model_catalog, "model_file_bytes", lambda *_: None)
    request = catalog_request(workflow, target, steps=6)
    adapter = workflow.compiler(target)
    legacy = workflow.run.compile_request(adapter, request)
    graph = workflow.run.compile_request(adapter, request, image.normalize_sampling({"sigmas": CURVE}, 6))
    assert_native_inputs(graph, legacy)
    assert list(map(float, one(graph, "ManualSigmas")[1]["sigmas"].split(", "))) == CURVE
    if target == H3:
        assert by_class(graph, "SamplerLCM") == by_class(legacy, "SamplerLCM")
        assert len(by_class(graph, "SamplerCustomAdvanced")) == 2
    else:
        assert len(by_class(graph, "SamplerCustomAdvanced")) == 1


@pytest.mark.parametrize("target,controls,reason,fields", [
    ("gpt-image-2-create-v1", {}, "no local sampler", ("passes", "sigmas")),
    ("ideogram4-create-v1", {}, "model's own scheduler", ("passes", "sigmas")),
    (QWEN, {"denoise": .9}, "denoise", ("passes", "sigmas")),
    (H3, {"megapixels": 20.0}, "16 MP", ("passes", "sigmas")),
    (FLUX2, {}, "Flux2Scheduler", ("sigmas",)),
])
def test_unsupported_sampling_does_not_compile(monkeypatch, target, controls, reason, fields):
    workflow, image, _, _ = modules()
    monkeypatch.setattr(workflow.model_catalog, "model_file_bytes", lambda *_: None)
    request = catalog_request(workflow, target, **controls)
    adapter = workflow.compiler(target)
    monkeypatch.setattr(adapter, "compile", lambda *_: pytest.fail("unsupported sampling reached the compiler"))
    for field in fields:
        with pytest.raises(image.ContractError, match=reason):
            workflow.run.compile_request(adapter, request, {field: []})


@pytest.mark.parametrize("controls,sampling,reason", [
    ({"steps": 6, "switch_at": 2}, {"passes": PASSES}, "replaces the model's split"),
    ({"steps": 6, "lcm_noise_end": .8}, {"passes": PASSES}, "replaces the model's split"),
    ({"steps": 6, "switch_at": 0}, {"sigmas": CURVE}, "two nonempty passes"),
    ({"steps": 1}, {"sigmas": [1, 0]}, "two nonempty passes"),
])
def test_h3_override_refuses_conflicting_or_empty_model_passes(controls, sampling, reason):
    workflow, image, _, _ = modules()
    descriptor = workflow.entries()[H3][1]["descriptor"]
    request = {"target_id": H3, "schema": descriptor["request_schema"], "prompt": "Synthetic scarf",
               "controls": controls, "references": []}
    adapter = workflow.compiler(H3)
    with pytest.raises(image.ContractError, match=reason):
        workflow.build_snapshot({**request, "sampling": sampling}, [], BASIS, POLICY)
    with pytest.raises(image.ContractError, match=reason):
        workflow.run.compile_request(adapter, request, image.normalize_sampling(sampling, controls["steps"]))


def test_one_step_h3_pass_does_not_inherit_the_model_split():
    workflow, image, _, _ = modules()
    descriptor = workflow.entries()[H3][1]["descriptor"]
    request = {"target_id": H3, "schema": descriptor["request_schema"], "prompt": "Synthetic scarf",
               "controls": {"steps": 1, "switch_at": 3, "second_pass_start": 4}, "references": []}
    sampling = {"passes": [{"steps": 1, "sampler": "euler", "noise": True}]}
    saved = workflow.build_snapshot({**request, "sampling": sampling}, [], BASIS, POLICY)
    image.validate_snapshot(saved)
    graph = workflow.run.compile_request(workflow.compiler(H3), request, image.normalize_sampling(sampling, 1))
    assert len(by_class(graph, "SamplerCustomAdvanced")) == 1 and not by_class(graph, "SplitSigmas")
