"""w46-c items C1+C2 (MOD-055, MOD-056, IMG-227): MiniMax-H3-Image (the official model, not PrunaAI's P-H3-Image) as an
Image Create target with the artist's proven recipe, up to 16 MP in one pass and a second pass above that (cap 33 MP).

References:
- the model card MiniMaxAI/MiniMax-H3-Image @8ced6006 ("Sizes": 16 MP table, 6 steps, no CFG; effective range 4-20 MP);
- the artist's renders (API graphs read from the PNG metadata): 16 MP = 6 steps simple, 3 er_sde then 3
  LCM (s_noise 0.95 -> 0.90) through SplitSigmas, CFG 1 with a zeroed negative; 33 MP = that picture lanczos-scaled,
  VAE-encoded and refined by KSamplerAdvanced euler/simple from step 4 of 6, same seed, same conditioning;
- ComfyUI 0.45.0 ``/object_info/<Class>`` of every class of the graph (fixture ``fixtures/h3image``, one GET per class).
Offline: never contacts ComfyUI.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib
import importlib.util
import json
from unittest import mock

import pytest

from tests.backend.helpers import repository_root, own_name

ROOT = repository_root()
GEN = ROOT / "backend/film-suite/dashboard/generation"
TARGET = "minimax-h3-image-create-v1"
FAMILY = "minimax_h3_image"
FIXTURE = ROOT / "tests/backend/fixtures/h3image/object_info_0.45.0.json"
UNET = "minimax_h3_image_pruned_int8_convrot.safetensors"
CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VAE = "minimax_h3_image_vae_fp16.safetensors"
# Model card "Sizes" (common 16 MP sizes); portrait swapped.
CARD_16MP = {"1:1 (Square)": (4096, 4096), "4:3 (Standard)": (4736, 3552), "3:4 (Portrait Standard)": (3552, 4736),
             "3:2 (Photo)": (5024, 3360), "2:3 (Portrait Photo)": (3360, 5024), "16:9 (Widescreen)": (5472, 3072),
             "9:16 (Portrait Widescreen)": (3072, 5472), "21:9 (Ultrawide)": (6272, 2688)}
PASS_TWO = ("41", "42", "43", "44")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, GEN / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def adapter():
    return _load("w46_h3image_adapter", "h3_image_workflow_adapter.py").create_adapter()


@pytest.fixture(scope="module")
def mc():
    return _load("w46_h3image_catalog", "model_catalog.py")


def request(prompt="The target image is a quiet suburban street in the 1950s, seen from the middle of the road.", refs=None, **controls):
    return {"schema": "studio.image-workflow-request/1", "target_id": TARGET, "prompt": prompt, "controls": controls,
            "references": refs or []}


def recording():
    return {k: v for k, v in json.loads(FIXTURE.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def by_class(graph):
    out = {}
    for node_id, node in graph.items():
        out.setdefault(node["class_type"], []).append(node_id)
    return out


# --- C1: the target, the recipe, the sizes ---------------------------------------------------------------------------
def test_family_is_in_the_catalog_with_the_official_files(mc):
    family = next(f for f in mc.load_catalog()["families"] if f["id"] == FAMILY)
    assert family["label"] == "MiniMax-H3-Image" and family["kind"] == "image"  # the licence's mark (IV.2), as written
    create = next(v for v in family["variants"] if v["id"] == "create")
    assert {role: spec["names"] for role, spec in create["files"].items()} == {
        "diffusion_model": [UNET], "text_encoder": [CLIP], "vae": [VAE]}
    assert create["workflow"]["descriptor"]["target_id"] == TARGET
    assert mc.IMAGE_WORKFLOW_ADAPTERS[FAMILY] == "h3_image_workflow_adapter"
    assert FAMILY in _load("w46_h3image_create_base", "catalog_create_workflow_adapter.py").FAMILIES
    reason = create["workflow"]["descriptor"]["reason"]
    assert "ComfyUI 0.45.0 or newer" in reason and "3 er_sde then 3 LCM" in reason and "second pass" in reason
    # P-H3-Image stays offered beside it (IMG-209 is the artist's word).
    assert any(f["id"] == "p_h3_image" for f in mc.load_catalog()["families"])


def test_pinned_assets_match_their_fingerprints(adapter, mc):
    manifest, graph = adapter.load_assets(TARGET)
    folder = ROOT / "workflows" / TARGET
    entry = next(v for f in mc.load_catalog()["families"] if f["id"] == FAMILY for v in f["variants"])["workflow"]
    assert hashlib.sha256((folder / "workflow-api.json").read_bytes()).hexdigest() == manifest["workflow"]["api_sha256"] == entry["api_sha256"]
    assert hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest() == entry["manifest_sha256"]
    assert manifest["descriptor"] == entry["descriptor"] and manifest["workflow"]["node_count"] == len(graph)
    assert manifest["source"]["license"] == "minimax-h3-image-community-license-agreement"


def test_the_graph_is_the_artists_16_mp_recipe(adapter):
    graph = adapter.compile(request(seed=7))
    cls = by_class(graph)
    assert graph[cls["UNETLoader"][0]]["inputs"] == {"unet_name": UNET, "weight_dtype": "default"}
    assert graph[cls["CLIPLoader"][0]]["inputs"] == {"clip_name": CLIP, "type": "minimax", "device": "default"}
    assert graph[cls["VAELoader"][0]]["inputs"] == {"vae_name": VAE}
    sched = graph[cls["BasicScheduler"][0]]["inputs"]
    assert (sched["scheduler"], sched["steps"], sched["denoise"]) == ("simple", 6, 1.0)
    split = graph[cls["SplitSigmas"][0]]["inputs"]
    assert split["step"] == 3 and split["sigmas"] == [cls["BasicScheduler"][0], 0]
    assert graph[cls["KSamplerSelect"][0]]["inputs"] == {"sampler_name": "er_sde"}
    assert graph[cls["SamplerLCM"][0]]["inputs"] == {"s_noise": 0.95, "s_noise_end": 0.9, "noise_clip_std": 0.0}
    guider = graph[cls["CFGGuider"][0]]["inputs"]
    assert guider["cfg"] == 1.0 and graph[guider["negative"][0]]["class_type"] == "ConditioningZeroOut"
    first, second = sorted(cls["SamplerCustomAdvanced"], key=lambda n: graph[n]["inputs"]["sigmas"][1])
    assert graph[first]["inputs"]["sigmas"] == [cls["SplitSigmas"][0], 0] and graph[first]["inputs"]["sampler"] == [cls["KSamplerSelect"][0], 0]
    assert graph[first]["inputs"]["noise"] == [cls["RandomNoise"][0], 0] and graph[first]["inputs"]["latent_image"] == [cls["MiniMaxH3ImageConditioning"][0], 1]
    assert graph[second]["inputs"]["sigmas"] == [cls["SplitSigmas"][0], 1] and graph[second]["inputs"]["sampler"] == [cls["SamplerLCM"][0], 0]
    assert graph[second]["inputs"]["noise"] == [cls["DisableNoise"][0], 0] and graph[second]["inputs"]["latent_image"] == [first, 0]
    assert graph[cls["RandomNoise"][0]]["inputs"]["noise_seed"] == 7
    assert not set(PASS_TWO) & set(graph) and "KSamplerAdvanced" not in cls  # one pass at 16 MP
    assert graph["9"] == {"class_type": "PreviewImage", "inputs": {"images": ["8", 0]}}


def test_prompt_is_written_verbatim_and_echoed(adapter):
    raw = request("  Two people at a table.\nKeep 'A  B'.  ")
    before = copy.deepcopy(raw)
    graph = adapter.compile(raw)
    assert raw == before
    cond = graph[by_class(graph)["MiniMaxH3ImageConditioning"][0]]["inputs"]
    assert graph[cond["prompt"][0]]["inputs"]["value"] == raw["prompt"]
    assert graph["90"] == {"class_type": "PreviewAny", "inputs": {"source": cond["prompt"]}}
    assert cond["vae"] == ["3", 0] and cond["clip"] == ["2", 0]


@pytest.mark.parametrize("aspect", sorted(CARD_16MP))
def test_sizes_are_the_card_table_at_16_mp(adapter, aspect):
    req = request(aspect_ratio=aspect, megapixels=16.0)
    assert adapter.output_size(req, []) == CARD_16MP[aspect]
    cond = adapter.compile(req)["5"]["inputs"]
    assert (cond["width"], cond["height"]) == CARD_16MP[aspect]


def test_defaults_are_the_project_frame_at_16_mp_with_the_recipe(adapter):
    manifest, _ = adapter.load_assets(TARGET)
    controls = {c["id"]: c for c in manifest["descriptor"]["controls"]}
    assert controls["aspect_ratio"]["default"] == "16:9 (Widescreen)" and "2.39:1 (Scope)" in controls["aspect_ratio"]["options"]
    assert controls["seed"]["default"] == 0 and controls["megapixels"]["default"] == 16.0
    assert (controls["megapixels"]["min"], controls["megapixels"]["max"]) == (1.0, 33.0)
    assert (controls["steps"]["default"], controls["switch_at"]["default"], controls["sampler"]["default"]) == (6, 3, "er_sde")
    assert (controls["lcm_noise"]["default"], controls["lcm_noise_end"]["default"], controls["second_pass_start"]["default"]) == (0.95, 0.9, 4)
    assert adapter.output_size(request(), []) == CARD_16MP["16:9 (Widescreen)"]


def test_every_control_is_free_and_reaches_the_graph(adapter):
    graph = adapter.compile(request(steps=8, switch_at=5, sampler="res_2m", lcm_noise=1.0, lcm_noise_end=0.8, seed=11))
    cls = by_class(graph)
    assert graph[cls["BasicScheduler"][0]]["inputs"]["steps"] == 8 and graph[cls["SplitSigmas"][0]]["inputs"]["step"] == 5
    assert graph[cls["KSamplerSelect"][0]]["inputs"]["sampler_name"] == "res_2m"
    assert graph[cls["SamplerLCM"][0]]["inputs"]["s_noise"] == 1.0 and graph[cls["SamplerLCM"][0]]["inputs"]["s_noise_end"] == 0.8
    with pytest.raises(ValueError) as refused:
        adapter.compile(request(megapixels=33.5))
    assert getattr(refused.value, "control", None) == "megapixels"


# --- C2: above 16 MP a second pass refines the 16 MP picture -----------------------------------------------------------
@pytest.mark.parametrize("mp", [1.0, 8.0, 16.0])
def test_up_to_16_mp_is_one_pass(adapter, mp):
    manifest, pinned = adapter.load_assets(TARGET)
    graph = adapter.compile(request(megapixels=mp))
    assert len(graph) == len(pinned) - len(PASS_TWO) and not set(PASS_TWO) & set(graph)
    assert (graph["5"]["inputs"]["width"], graph["5"]["inputs"]["height"]) == adapter.output_size(request(megapixels=mp), [])


def test_above_16_mp_the_second_pass_refines_the_16_mp_picture(adapter):
    req = request(aspect_ratio="2.39:1 (Scope)", megapixels=33.0, seed=7)
    graph = adapter.compile(req)
    width, height = adapter.output_size(req, [])
    first = adapter.output_size(request(aspect_ratio="2.39:1 (Scope)", megapixels=16.0), [])
    assert (graph["5"]["inputs"]["width"], graph["5"]["inputs"]["height"]) == first  # pass 1 at 16 MP, same format
    assert width * height > 16 * 2 ** 20 and abs(width / height - 2.39) < 0.02 and width % 32 == height % 32 == 0
    assert graph["41"] == {"class_type": "ImageScale", "inputs": {"image": ["8", 0], "upscale_method": "lanczos",
                                                                 "width": width, "height": height, "crop": "disabled"}}
    assert graph["42"] == {"class_type": "VAEEncode", "inputs": {"pixels": ["41", 0], "vae": ["3", 0]}}
    assert graph["43"] == {"class_type": "KSamplerAdvanced", "inputs": {
        "model": ["1", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["42", 0], "add_noise": "enable",
        "noise_seed": 7, "steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "start_at_step": 4,
        "end_at_step": 10000, "return_with_leftover_noise": "disable"}}
    assert graph["44"] == {"class_type": "VAEDecode", "inputs": {"samples": ["43", 0], "vae": ["3", 0]}}
    assert graph["9"]["inputs"]["images"] == ["44", 0]
    # the pass-2 latent is the target size / 16 (VAE 16x), the conditioning runs once (pass 1's, reused)
    assert (width // 16, height // 16) == (width / 16, height / 16)
    assert len(by_class(graph)["MiniMaxH3ImageConditioning"]) == 1 and len(by_class(graph)["CLIPLoader"]) == 1
    later = adapter.compile(request(aspect_ratio="2.39:1 (Scope)", megapixels=20.0, second_pass_start=3, steps=8))
    assert later["43"]["inputs"]["start_at_step"] == 3 and later["43"]["inputs"]["steps"] == 8


def test_the_33_mp_cap_holds_the_artists_proven_size(adapter):
    # 8896 x 3712 (a measured second pass) is inside the cap in Continuo's megapixels (2^20 pixels each).
    assert 8896 * 3712 / 2 ** 20 < 33.0
    width, height = adapter.output_size(request(aspect_ratio="2.39:1 (Scope)", megapixels=33.0), [])
    assert width <= 16384 and height <= 16384 and width * height <= 64 * 2 ** 20


# --- engine readiness against the 0.45.0 recording ---------------------------------------------------------------------
@pytest.mark.parametrize("mp", [16.0, 33.0])
def test_ready_on_comfyui_045(adapter, mp):
    answer = adapter.static_health(request(megapixels=mp), recording())
    assert answer["state"] == "ready_static", answer
    assert answer["schema_problems"] == [] and answer["missing_files"] == []


def test_an_older_engine_without_the_node_is_named(adapter):
    old = {k: v for k, v in recording().items() if k not in ("MiniMaxH3ImageConditioning",)}
    answer = adapter.static_health(request(), old)
    assert answer["state"] == "missing" and answer["missing_classes"] == ["MiniMaxH3ImageConditioning"]


def test_the_stored_request_rebuilds_at_33_mp():
    from tests.backend.helpers import load_repository_plugin_api
    api = load_repository_plugin_api()
    c = api._image_contract_module()
    workflow = importlib.import_module(c.__package__ + ".image_workflow_contract")
    basis = {"context_id": "imgctx_" + "2" * 32, "work_id": "imgwork_" + "3" * 32, "basis_kind": "draft", "revision_id": None,
             "draft_generation": 0, "basis_content_sha256": "d" * 64}
    policy = {"mode": "current", "owner_token": "tok", "expected_revision": 1}
    intent = {"schema": "studio.image-workflow-request/1", "target_id": TARGET, "prompt": "a galaxy",
              "controls": {"seed": 7, "megapixels": 33.0, "aspect_ratio": "2.39:1 (Scope)"}}
    snap = workflow.build_snapshot(intent, [], basis, policy)
    assert snap["operation"] == "workflow_create"
    assert (snap["artist_input"]["width"], snap["artist_input"]["height"]) == (9088, 3808)
    assert c.validate_snapshot(snap) == c.canonical_bytes(snap)


def test_h3_video_loras_are_listed_as_unsupported_with_the_reason():
    run = _load("w46_h3image_run", "image_workflow_run.py")
    support = run.lora_support(TARGET, FAMILY)
    assert support["state"] == "unsupported" and support["available"] is False
    assert "another transformer" in support["reason"]
    assert run.FAMILY_LABELS[FAMILY] == "MiniMax-H3-Image"


def test_model_sources_record_the_official_files_with_their_licence():
    sources = json.loads((ROOT / "workflows" / "model-sources.json").read_text(encoding="utf-8"))
    names = sources["workflows"][TARGET]["models"]
    assert names == ["diffusion_models/" + UNET, "text_encoders/" + CLIP, "vae/" + VAE]
    unet, vae = sources["models"]["diffusion_models/" + UNET], sources["models"]["vae/" + VAE]
    # Hugging Face API, Comfy-Org/MiniMax-H3-Image @0bb149f5 (LFS sha256 and size); never hashed from a local file.
    assert (unet["bytes"], unet["sha256"]) == (20979314802, "83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622")
    assert (vae["bytes"], vae["sha256"]) == (1168505312, "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af")
    for entry in (unet, vae):
        assert entry["license"] == "minimax-h3-image-community-license-agreement" and "/resolve/0bb149f51e3156ed4b90dd45d5620346bfe1df8f/" in entry["url"]
    assert "0.45.0" in sources["workflows"][TARGET]["node_packages"][0]["reason"]
    disclosures = json.loads((ROOT / "scripts" / "catalog-disclosures.json").read_text(encoding="utf-8"))
    assert disclosures["workflow_purposes"][TARGET] == "Image › Create (MiniMax-H3-Image)"


# --- Hermes: the catalog row and a submit through the agent's own tool --------------------------------------------------
def _fixture_engine(scene):
    info = recording()

    async def object_info(name=None):
        return info if name is None else ({name: copy.deepcopy(info[name])} if name in info else {})
    return mock.patch.object(scene.engine, "object_info", object_info)


def test_hermes_lists_and_submits_it_through_its_tools(tmp_path, monkeypatch):
    from tests.backend import test_image_edit as support
    from tests.backend.test_agent_route_tools import load_tools
    # The catalog row is runnable only when the three official files are in ComfyUI's model folders: placeholders in a
    # ComfyUI root of this test (presence is all the catalog reads; the session home has the Krea 2 files only).
    root = tmp_path / "ComfyUI"
    for rel in ("diffusion_models/" + UNET, "text_encoders/" + CLIP, "vae/" + VAE):
        (root / "models" / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / "models" / rel).write_bytes(b"placeholder model file for tests\n")
    monkeypatch.setenv("FILM_SUITE_COMFY_ROOT", str(root))

    async def go():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            with _fixture_engine(scene):
                importlib.import_module(own_name("film_suite_generation") + ".image_readiness")._CACHE.clear()
                handlers = load_tools().handlers_for(scene.api)
                catalog = json.loads(await handlers["continuo_models_catalog"]({}))
                assert catalog["ok"], catalog
                row = next(v for f in catalog["data"]["families"] if f["id"] == FAMILY for v in f["variants"])
                assert row["workflow"]["target_id"] == TARGET and row["workflow"]["availability"] == "runnable", row["workflow"]
                assert row["workflow"]["run"]["loras"]["state"] == "unsupported"
                body = {"schema": "studio.image-workflow-request/1", "owner_scope": support.SCOPE, "operation_id": "imgop_" + "4" * 32,
                        "target_id": TARGET, "prompt": "The target image is a red fishing boat at a stone quay at dawn.",
                        "controls": {"seed": 7, "aspect_ratio": "2.39:1", "megapixels": 20.0}, "references": []}
                out = json.loads(await handlers["continuo_image_workflow_submit"](body))
                assert out["ok"], out
                graph = scene.engine.submits[-1]["graph"]
                assert graph["43"]["inputs"]["noise_seed"] == 7 and graph["5"]["inputs"]["width"] == 6336
                assert out["data"]["target_id"] == TARGET
        finally:
            await scene.asyncTearDown()
    asyncio.run(go())
