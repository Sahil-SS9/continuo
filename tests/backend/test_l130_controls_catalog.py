"""GEM-245 (lane l130-catalog): one machine-readable control catalog, generated from the real sources and kept true.

studio.controls/1 lists every value of the Video, Image, Audio and Cut pages per mode and target: key, label, kind,
range or options, default, the modes that take it, what it depends on, why it is off, the graph input it binds (node +
input, measured by compiling the pinned graph with that one value changed, never copied) and the route field and Hermes
tool argument that set it, or "unreachable". POST /generation/controls answers it per page and mode; the Hermes tool
continuo_controls is that route in-process, so Hermes reads what the pages read.

The standing check (controls_catalog.check) fails when a graph input Continuo binds has no catalog entry, or when an
entry names a route field or tool argument that does not exist. Its red proof is kept here: the same check on a
catalog with one entry removed (or one field renamed) names exactly that input or field.
"""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from tests.backend.helpers import load_repository_plugin_api
from tests.backend.test_agent_route_tools import load_tools

FRAMES = "minimax-h3-frames-v1"
REFS = "minimax-h3-references-v1"
CLASSES = {"bound", "fixed", "missing", "unreachable"}


@pytest.fixture(scope="module")
def api():
    return load_repository_plugin_api()


@pytest.fixture(scope="module")
def handlers(api):
    return load_tools().handlers_for(api)


@pytest.fixture
def chain_env(tmp_path):
    from tests.backend import test_chain_document
    generator = test_chain_document.env.__wrapped__(tmp_path)
    yield next(generator)
    next(generator, None)


@pytest.fixture(scope="module")
def full(api):
    return api._controls_catalog()


def ask(handlers, **body):
    out = json.loads(asyncio.run(handlers["continuo_controls"](body)))
    assert out["ok"], out
    return out["data"]


def rows(catalog, **match):
    return [r for r in catalog["values"] if all(r.get(k) == v for k, v in match.items())]


def one(catalog, **match):
    found = rows(catalog, **match)
    assert len(found) == 1, (match, found)
    return found[0]


def test_the_tool_answers_one_page_and_mode_from_the_route(handlers):
    data = ask(handlers, page="video", mode="keyframes")
    assert data["schema"] == "studio.controls/1"
    assert data["values"] and all(r["page"] == "video" and r["mode"] == "keyframes" for r in data["values"])
    keys = {r["key"] for r in data["values"] if r["target_id"] == FRAMES}
    # the pinned compile's values and the engine extras the same graph takes
    assert {"prompt", "seed", "duration_seconds", "aspect_ratio", "megapixels", "steps", "sampler_name", "scheduler",
            "keyframes", "turbo", "turbo_strength", "recipe", "engine", "loras", "attention", "sparse", "cache"} <= keys
    pages = ask(handlers)["pages"]
    assert [p["id"] for p in pages] == ["video", "image", "audio", "cut"]
    assert [m["id"] for m in pages[0]["modes"]] == ["text", "keyframes", "references", "continue", "finish"]
    refused = json.loads(asyncio.run(handlers["continuo_controls"]({"page": "sound"})))
    assert refused["ok"] is False and "sound" in json.dumps(refused)


def test_graph_inputs_are_measured_from_the_compile(full):
    seed = one(full, page="video", target_id=FRAMES, key="seed")
    assert {"node": "9", "input": "value", "class_type": "PrimitiveInt"} in seed["graph"]
    steps = one(full, page="video", target_id=FRAMES, key="steps")
    assert {(g["node"], g["input"]) for g in steps["graph"]} == {("12", "steps")}
    sampler = one(full, page="video", target_id=REFS, key="sampler_name")
    assert {(g["node"], g["input"]) for g in sampler["graph"]} == {("11", "sampler_name")}
    shift = one(full, page="video", target_id=FRAMES, key="sigma_shift_video")
    assert {(g["node"], g["input"]) for g in shift["graph"]} == {("5", "shift_video")}
    # a value that removes a stage names the node it removes
    turbo = one(full, page="video", target_id=FRAMES, key="turbo")
    assert any(g.get("change") == "removed" and g["node"] == "6" for g in turbo["graph"])
    # the Text target's pointers are the manifest's parameters (no module writes them otherwise)
    t2v_seed = one(full, page="video", target_id="minimax-h3-t2v", key="seed")
    assert {(g["node"], g["input"]) for g in t2v_seed["graph"]} == {("124", "value")}


def test_ranges_and_options_come_from_the_sources(api, full):
    registry = {t["id"]: t for p in api._generation_registry.catalog()["providers"] for t in p["targets"]}
    for target_id in (FRAMES, REFS, "minimax-h3-extend-mctx-v1", "minimax-h3-t2v-sampling-v2"):
        for control in registry[target_id]["controls"]:
            if control["kind"] in ("textarea", "keyframes", "image", "video", "audio"):
                continue
            row = one(full, page="video", target_id=target_id, key=control["id"])
            assert row["default"] == control.get("default"), row
            assert row.get("options") == control.get("options"), row
            assert (row.get("min"), row.get("max")) == (control.get("min"), control.get("max")), row
    voice = json.loads((api._comfy_workflow_root() / "omnivoice-clone-v1" / "manifest.json").read_text(encoding="utf-8"))
    speed = next(c for c in voice["controls"] if c["id"] == "speed")
    row = one(full, page="audio", target_id="omnivoice-clone-v1", key="speed")
    assert (row["min"], row["max"], row["default"]) == (speed["min"], speed["max"], speed["default"])
    assert row["tool"] == {"name": "continuo_voice_generate", "arg": "values.speed"}


def test_image_sampling_rows_name_the_tool_arguments_and_model_limits(full):
    turbo = one(full, page="image", target_id="krea2-turbo-t2i-create", key="passes")
    flux = one(full, page="image", target_id="flux2-klein-9b-t2i-v1", key="sigmas")
    qwen = one(full, page="image", target_id="qwen-image-2.1-create-pe-v3-v2", key="sigmas")
    gpt = one(full, page="image", target_id="gpt-image-2-create-v1", key="passes")
    assert turbo["tool"] == {"name": "continuo_image_submit", "arg": "passes"}
    assert "Flux2Scheduler" in flux["off"]["create"]
    assert qwen["depends"] == ["Denoise is 1"] and qwen["tool"]["arg"] == "sigmas"
    assert "no local sampler" in gpt["off"]["create"]


def test_every_row_carries_the_contract_fields(full):
    keys = {"page", "mode", "target_id", "key", "label", "kind", "default", "modes", "depends", "off", "graph", "route", "tool"}
    for row in full["values"]:
        assert keys <= set(row), row
        assert row["route"] == "unreachable" or {"method", "path", "field"} <= set(row["route"]), row
        assert row["tool"] == "unreachable" or {"name", "arg"} <= set(row["tool"]), row
    # dependencies are the code's own refusal, in words
    strength = one(full, page="video", target_id=FRAMES, key="turbo_strength")
    assert any("turbo" in d for d in strength["depends"]), strength
    # a value one mode does not take says why there, in words
    turbo = one(full, page="video", target_id=FRAMES, key="turbo")
    assert turbo["off"].get("continue"), turbo


def test_the_standing_check_is_clean_on_the_real_catalog(api, full):
    assert api._controls_check(full) == []


def test_the_check_names_a_bound_input_whose_entry_was_removed(api, full):
    broken = copy.deepcopy(full)
    broken["values"] = [r for r in broken["values"] if not (r["target_id"] == FRAMES and r["key"] == "seed")]
    problems = api._controls_check(broken)
    assert problems and any(FRAMES in p and "/9/inputs/value" in p for p in problems), problems


def test_the_check_names_a_route_field_or_tool_argument_that_does_not_exist(api, full):
    broken = copy.deepcopy(full)
    row = next(r for r in broken["values"] if r["target_id"] == "omnivoice-clone-v1" and r["key"] == "speed")
    row["tool"] = {"name": "continuo_voice_generate", "arg": "tempo"}
    row2 = next(r for r in broken["values"] if r["target_id"] == FRAMES and r["key"] == "steps")
    row2["route"] = {**row2["route"], "path": "/generation/no-such-route"}
    problems = api._controls_check(broken)
    assert any("tempo" in p for p in problems), problems
    assert any("/generation/no-such-route" in p for p in problems), problems


def test_the_artist_comparison_is_classified_and_counted(full):
    artist = full["artist"]
    assert {"rows", "counts", "counts_24_nov"} <= set(artist)
    assert artist["counts_24_nov"] == {"ok": 24, "limited": 29, "missing in graph": 23, "missing on page": 2,
                                       "not here": 3, "remove": 2, "rows": 83}
    assert artist["rows"] and all(r["class"] in CLASSES for r in artist["rows"])
    assert sum(artist["counts"][c] for c in CLASSES) == len(artist["rows"])
    known = {(r["page"], r["target_id"], r["key"]) for r in full["values"]}
    for r in artist["rows"]:
        if r["class"] in ("bound", "unreachable"):
            assert (r["page"], r["target_id"], r["key"]) in known, r
        if r["class"] == "fixed":
            assert r.get("fixed") is not None, r
    workflows = {r["workflow"] for r in artist["rows"]}
    assert {"H3 workbench graph RC2", "CE05 workbench graph"} <= workflows


def test_a_chain_step_takes_the_h3_controls_its_graph_binds(chain_env):
    """Item 4: a shot chain's step on H3 Frames/References takes the controls the /submit args already take (turbo,
    recipe, LoRAs ...): the same graph binds them, so Sequence reaches them through continuo_chain_apply set_step.
    The batch keys stay out (a chain shoots one take)."""
    from tests.backend.test_chain_document import REF, STEP_ARGS, new_chain
    env = chain_env
    cid = new_chain(env)["chain"]["chain_id"]
    args = {**STEP_ARGS, "turbo": False, "recipe": "sandwich", "loras": [{"file": "catalog/probe.safetensors", "strength": 0.5}]}
    out = env.call("continuo_chain_apply", chain_id=cid, expected_revision=1, by="hermes", request_id="chain-step-ctl-01",
                   ops=[{"op": "set_step", "target_id": REF, "args": args}])
    assert out["chain"]["step"] == {"target_id": REF, "args": args}
    bad = env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, by="hermes", request_id="chain-step-ctl-02",
                      ops=[{"op": "set_step", "target_id": REF, "args": {**STEP_ARGS, "turbo": False, "turbo_strength": 1.0}}])
    assert bad["code"] == "invalid_step_args" and "turbo" in bad["message"], bad
    batch = env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, by="hermes", request_id="chain-step-ctl-03",
                        ops=[{"op": "set_step", "target_id": REF, "args": {**STEP_ARGS, "count": 2}}])
    assert batch["code"] == "invalid_step_args", batch
