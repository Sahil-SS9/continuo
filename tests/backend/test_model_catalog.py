"""Model & capability layer (masterplan package 1): catalog data, strict
loader, bounded file discovery and per-variant health.  Offline only: every
folder tree is a tmp_path fixture and object_info is a recorded set."""
from __future__ import annotations

import copy
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.backend.helpers import repository_root

_PACKAGE_NAME = "model_catalog_test_generation"


def _load_package() -> ModuleType:
    generation_dir = repository_root() / "backend" / "film-suite" / "dashboard" / "generation"
    spec = importlib.util.spec_from_file_location(
        _PACKAGE_NAME, generation_dir / "__init__.py", submodule_search_locations=[str(generation_dir)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[_PACKAGE_NAME] = package
    spec.loader.exec_module(package)
    return package


@pytest.fixture(scope="module")
def mc():
    _load_package()
    yield importlib.import_module(f"{_PACKAGE_NAME}.model_catalog")
    for name in list(sys.modules):
        if name == _PACKAGE_NAME or name.startswith(f"{_PACKAGE_NAME}."):
            sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def catalog(mc):
    return mc.load_catalog()


def _family(catalog, family_id):
    return next(f for f in catalog["families"] if f["id"] == family_id)


def _variant(catalog, family_id, variant_id):
    return next(v for v in _family(catalog, family_id)["variants"] if v["id"] == variant_id)


def _touch(path: Path, data: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# --- catalog data -----------------------------------------------------------

def test_catalog_has_all_families_and_variants(catalog, mc):
    assert catalog["schema"] == mc.SCHEMA == "studio.model-catalog/1"
    ids = {f["id"]: [v["id"] for v in f["variants"]] for f in catalog["families"]}
    assert ids == {
        "krea2": ["turbo", "raw", "identity_edit", "identity_edit_v2", "general_edit_v2"],
        "anima": ["create", "control", "inpaint", "i2i"],
        "ideogram4": ["create"],
        "flux2_klein": ["compose", "t2i"],
        "qwen_image_2_1": ["create", "edit"],
        "minimax_h3": ["ce_0_6"],
        "moss_image": ["sft"],
        "flux3_klein": ["sd"],
        # Lane fs-voice: the two local voice engines (kind voice, one spoken-line grammar).
        "omnivoice": ["base"],
        "drama3": ["fp8"],
        # Lane w6-gptimage: GPT Image via the ChatGPT (Codex) subscription (its own provider group).
        "gpt_image": ["create", "edit"],
        # Changed by w24-h3img: P-H3-Image (PrunaAI LoRA on the H3 FL2VA transformer).
        "p_h3_image": ["create", "edit"],
        # Changed by w46-c: MiniMax-H3-Image (the official model) as an Image Create family; its grammar is H3's own.
        "minimax_h3_image": ["create"],
    }
    grammars = {f["id"]: f["prompt_grammar"] for f in catalog["families"]}
    assert len(set(grammars.values())) == 10 and grammars["gpt_image"] == "gpt_image_prose" and grammars["omnivoice"] == grammars["drama3"] == "spoken_line"


def test_presets_match_inventory_exactly(catalog):
    def preset(family, variant, preset_id):
        return next(p for p in _variant(catalog, family, variant)["presets"] if p["id"] == preset_id)["values"]

    turbo = preset("krea2", "turbo", "turbo")
    assert turbo == {"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple", "denoise": 1.0}
    assert type(turbo["cfg"]) is float  # 1 vs 1.0 would drift persisted snapshot bytes
    assert preset("krea2", "raw", "raw") == {"steps": 52, "cfg": 3.5}
    # w41-img-a F1: Krea's CFG is cond + g*(cond - uncond), ComfyUI's uncond + s*(cond - uncond): Krea g = ComfyUI g - 1.
    # The artist's Raw preset keeps its values, its place (first = the profile default) and so its meaning; its source
    # says what it is. The official README recipe (Krea 3.5) is an added preset at ComfyUI 4.5.
    raw_presets = _variant(catalog, "krea2", "raw")["presets"]
    assert [p["id"] for p in raw_presets] == ["raw", "raw_official"]
    assert raw_presets[0]["source"].startswith("ComfyUI CFG 3.5 = Krea 2.5")
    assert raw_presets[1]["label"] == "Raw, official" and raw_presets[1]["values"] == {"steps": 52, "cfg": 4.5}
    assert raw_presets[1]["source"].startswith("Krea 3.5 = ComfyUI 4.5")
    assert preset("qwen_image_2_1", "edit", "turbo") == {
        "lora_strength": 1.0, "steps": 12, "cfg": 1.5, "sampler": "er_sde", "scheduler": "beta", "denoise": 1.0}
    assert preset("qwen_image_2_1", "create", "fastest") == {"steps": 8, "cfg": 1.0, "sampler": "er_sde", "scheduler": "beta"}
    quality = preset("qwen_image_2_1", "edit", "quality")
    assert (quality["steps"], quality["steps_max"], quality["cfg"], quality["lora_strength"]) == (40, 50, 1.0, 0.0)
    assert preset("anima", "create", "create") == {"steps": 10, "cfg": 1.0, "sampler": "euler_ancestral", "scheduler": "beta"}
    assert preset("anima", "control", "base") == {"steps": 30, "cfg": 4.0, "sampler": "euler_ancestral", "scheduler": "beta"}
    assert preset("anima", "i2i", "base")["denoise"] == 0.55
    assert preset("ideogram4", "create", "standard") == {"steps": 20, "cfg": 7.0, "mu": 0.0, "std": 1.75, "sampler": "euler"}
    assert preset("flux2_klein", "compose", "default") == {"steps": 4, "cfg": 1.0, "sampler": "euler"}
    for family in catalog["families"]:
        for variant in family["variants"]:
            assert variant["source"].strip()
            for p in variant["presets"]:
                assert p["source"].strip(), (family["id"], variant["id"], p["id"])


def test_catalog_notes_say_what_the_product_does(mc):
    """w41-img-a F21-F25, F27: each note now says what the code and the sources say (texts from the findings)."""
    full = mc.load_catalog()
    v = lambda f, i: _variant(full, f, i)
    assert v("qwen_image_2_1", "create")["notes"][0] == "Prompt enhancer is off by default; opt in per job; never for Relight."
    assert v("ideogram4", "create")["notes"][1] == ("Approximated by CFGOverride from 70 %: 3 low-CFG steps at 20, 7 at 48 "
                                                     "(official 2 and 3).")
    assert v("moss_image", "sft")["notes"][1] == "Defect tags from the MOSS user guide are prefilled (the SFT card's default is empty)."
    clip = next(s for s in v("omnivoice", "base")["inputs"] if s["id"] == "voice_clip")["notes"]
    assert "trims to 15 s when no words are given; with words the whole clip is used (slower, worse)" in clip
    assert next(p for p in v("drama3", "fp8")["presets"] if p["id"] == "space")["label"] == "Space defaults (node)"
    for variant in ("create", "edit"):
        source = v("gpt_image", variant)["source"]
        assert "Landscape 1536x1024 only; the backend chooses the returned size" in source and "1024x1536" not in source
    text = json.dumps(full)
    for stale in ("Prompt enhancer is on by default", "Per-step guidance schedule (45x7 + 3x3) is not expressed",
                  "Official negative prompt is prefilled", "over 20 s the pack trims to 15 s)", "Fish Audio defaults"):
        assert stale not in text, stale


def test_input_slots_roles_and_limits(catalog):
    def slots(f, v):
        return {s["id"]: s for s in _variant(catalog, f, v)["inputs"]}

    qwen = slots("qwen_image_2_1", "edit")
    assert (qwen["image_1"]["role"], qwen["image_1"]["min"], qwen["image_1"]["max"]) == ("target", 1, 1)
    assert qwen["image_1"]["max"] + qwen["references"]["max"] == 10
    klein = slots("flux2_klein", "compose")
    assert klein["image_1"]["min"] == 1 and klein["image_1"]["max"] + klein["references"]["max"] == 4
    assert "format" in klein["image_1"]["role"]
    krea = slots("krea2", "identity_edit")
    assert krea["image_1"]["min"] == 1 and krea["image_2"]["min"] == 0 and krea["image_2"]["max"] == 1
    inpaint = slots("anima", "inpaint")
    assert inpaint["mask"]["kind"] == "mask" and inpaint["mask"]["min"] == 1
    assert "white" in inpaint["mask"]["notes"].lower()
    h3 = slots("minimax_h3", "ce_0_6")
    assert (h3["reference_images"]["max"], h3["reference_videos"]["max"], h3["reference_audio"]["kind"]) == (9, 3, "audio")
    assert h3["first_frame"]["max"] == 1 and h3["last_frame"]["max"] == 1
    assert _variant(catalog, "krea2", "turbo")["inputs"] == []


def test_file_roles_exact_names_and_alternates(catalog):
    turbo = _variant(catalog, "krea2", "turbo")["files"]
    assert turbo["diffusion_model"]["names"] == ["krea2_turbo_int8_convrot.safetensors"]
    assert turbo["text_encoder"]["names"] == ["qwen3vl_4b_fp8_scaled.safetensors"]
    assert turbo["vae"]["names"] == ["qwen_image_vae.safetensors"]
    assert _variant(catalog, "krea2", "raw")["files"]["diffusion_model"]["names"] == ["krea2_raw_int8_convrot.safetensors"]
    anima = _variant(catalog, "anima", "create")["files"]["diffusion_model"]["names"]
    assert set(anima) == {"anima-turbo-v1.1.safetensors", "anima-base-v1.0.safetensors", "hosekiLustrousmixAnima_animaV10.safetensors"}
    assert _variant(catalog, "anima", "inpaint")["files"]["patch"]["names"] == ["anima-lllite-inpainting-v2.safetensors"]
    assert _variant(catalog, "krea2", "identity_edit")["files"]["lora"]["names"] == ["krea2_identity_edit_v1_2.safetensors"]
    ideo = _variant(catalog, "ideogram4", "create")["files"]
    assert ideo["diffusion_model_unconditional"]["names"] == ["ideogram4_unconditional_int8_convrot.safetensors"]
    h3 = _variant(catalog, "minimax_h3", "ce_0_6")["files"]
    assert h3["frame_interpolation"]["folder"] == "frame_interpolation" and h3["frame_interpolation"]["required"] is False
    assert h3["latent_upscaler"]["folder"] == "latent_upscale_models"


def test_h3_modes_stages_and_temporal_padding_note(catalog):
    h3 = _variant(catalog, "minimax_h3", "ce_0_6")
    assert h3["operations"] == ["t2v", "i2v", "fflf", "r2v"]
    stages = {s["id"]: s for s in h3["stages"]}
    assert set(stages) >= {"upscale", "temporal", "rife", "audio"}
    assert stages["temporal"]["notes"][0] == "needs_padding_fix"
    assert all("needs_padding_fix" not in s["notes"] for k, s in stages.items() if k != "temporal")


def test_h3_stage_options_continuo_does_not_offer_are_named_as_facts(catalog):
    stages = {s["id"]: s for s in _variant(catalog, "minimax_h3", "ce_0_6")["stages"]}
    assert "Not offered by Continuo: Time 2x/3x and de-rope." in stages["temporal"]["notes"]
    assert "Not offered by Continuo: Ref2V upscale and LMS sharpening." in stages["upscale"]["notes"]
    assert "Not offered by Continuo: audio refine." in stages["audio"]["notes"]
    assert not any("optional LMS" in note for note in stages["upscale"]["notes"])


def test_suite_targets_only_for_wired_krea_and_h3(catalog):
    wired = {(f["id"], v["id"]): v["suite_targets"] for f in catalog["families"] for v in f["variants"] if v["suite_targets"]}
    assert wired == {
        ("krea2", "turbo"): ["krea2-turbo-t2i-create"],
        ("krea2", "raw"): ["krea2-turbo-t2i-create"],
        # Lane fs-h3b3: the two pinned native H3 conditioning targets.
        ("minimax_h3", "ce_0_6"): ["minimax-h3-frames-v1", "minimax-h3-references-v1"],
        # Lane fs-voice: pinned voice graphs (workflows/<target>).
        ("omnivoice", "base"): ["omnivoice-clone-v1", "omnivoice-design-v1"],
        ("drama3", "fp8"): ["drama3-clone-v1"],
        # Lane w6-gptimage: the subscription targets (no files, no graph; Hermes' openai-codex provider).
        ("gpt_image", "create"): ["gpt-image-2-create-v1"],
        ("gpt_image", "edit"): ["gpt-image-2-edit-v1"],
    }


def test_h3_turbo_preset_is_the_main_pass_and_classes_are_native(catalog):
    h3 = _variant(catalog, "minimax_h3", "ce_0_6")
    turbo = next(p for p in h3["presets"] if p["id"] == "turbo")
    assert turbo["values"]["lora_strength"] == 0.8
    assert "PK_MiniMaxH3Combined" not in h3["required_classes"] and "VHS_VideoCombine" not in h3["required_classes"]
    assert {"MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo", "MiniMaxH3AddGuide", "SaveVideo"} <= set(h3["required_classes"])


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(extra=1),
    lambda c: c.update(schema="studio.model-catalog/2"),
    lambda c: c["families"][0].update(unknown=True),
    lambda c: c["families"][0]["variants"][0].update(operations=["teleport"]),
    lambda c: c["families"][0]["variants"][0]["presets"][0]["values"].update(cfg=float("nan")),
    lambda c: c["families"][0]["variants"][0]["presets"][0]["values"].update(cfg=float("inf")),
    lambda c: c["families"][0]["variants"][0]["presets"][0]["values"].update(steps=True),
    lambda c: c["families"][0]["variants"][0]["presets"][0]["values"].update(colour="red"),
    # w41-img-a F3: a preset may pick a model file only from its own variant's diffusion-model names.
    lambda c: c["families"][0]["variants"][0]["presets"][0]["values"].update(model="krea2_raw_int8_convrot.safetensors"),
    lambda c: c["families"][0]["variants"][0]["presets"][0]["values"].update(model=1),
    lambda c: c["families"][0]["variants"][0]["presets"][0].update(source=""),
    lambda c: c["families"][0]["variants"][0]["files"]["vae"].update(folder="checkpoints"),
    lambda c: c["families"][0]["variants"][0]["files"]["vae"].update(names=["../evil.safetensors"]),
    lambda c: c["families"][0]["variants"][0]["files"]["vae"].update(names=["C:/abs.safetensors"]),
    lambda c: c["families"][0]["variants"][0]["files"]["vae"].update(names=["a\\b.safetensors"]),
    lambda c: c["families"][0]["variants"][0]["files"]["vae"].update(names=[]),
    lambda c: c["families"][0]["variants"].append(copy.deepcopy(c["families"][0]["variants"][0])),
    lambda c: c["families"].append(copy.deepcopy(c["families"][0])),
    lambda c: c["families"][1]["variants"][2]["inputs"][0].update(min=2, max=1),
    lambda c: c["families"][1]["variants"][2]["inputs"][0].update(kind="hologram"),
])
def test_strict_validation_rejects(mc, catalog, mutate):
    data = copy.deepcopy(catalog)
    mutate(data)
    with pytest.raises(mc.CatalogError):
        mc.parse_catalog(data)


def test_loader_rejects_duplicate_keys_and_nonfinite_text(mc, tmp_path):
    raw = mc.CATALOG_PATH.read_text(encoding="utf-8")
    dup = tmp_path / "dup.json"
    dup.write_text(raw.replace('"schema": "studio.model-catalog/1"', '"schema": "studio.model-catalog/1", "schema": "studio.model-catalog/1"', 1), encoding="utf-8")
    with pytest.raises(mc.CatalogError):
        mc.load_catalog(dup)
    nan = tmp_path / "nan.json"
    nan.write_text(raw.replace('"cfg": 3.5', '"cfg": NaN', 1), encoding="utf-8")
    with pytest.raises(mc.CatalogError):
        mc.load_catalog(nan)


def test_catalog_file_is_lf_and_loads_identically(mc, catalog):
    data = mc.CATALOG_PATH.read_bytes()
    assert b"\r\n" not in data
    assert mc.parse_catalog(json.loads(data)) == catalog


# --- discovery --------------------------------------------------------------

def test_model_roots_reads_extra_model_paths(mc, tmp_path):
    comfy = tmp_path / "ComfyUI"
    big = tmp_path / "big"
    old = tmp_path / "old"
    (comfy).mkdir()
    (comfy / "extra_model_paths.yaml").write_text(
        "a:\n"
        f"    base_path: {big.as_posix()}\n"
        "    diffusion_models: |\n        models/diffusion_models\n        models/unet\n"
        "    loras: models/loras\n"
        "    checkpoints: models/checkpoints\n"
        "b:\n"
        f"    base_path: {old.as_posix()}\n"
        "    text_encoders: models/text_encoders\n"
        "    frame_interpolation: models/frame_interpolation\n"
        "rel:\n"
        "    base_path: relative_models\n"
        "    vae: vae\n",
        encoding="utf-8",
    )
    roots = mc.model_roots(comfy)
    assert set(roots) == set(mc.FOLDER_KINDS)
    assert roots["diffusion_models"][:2] == (comfy / "models" / "diffusion_models", comfy / "models" / "unet")
    assert big / "models" / "diffusion_models" in roots["diffusion_models"]
    assert big / "models" / "unet" in roots["diffusion_models"]
    assert roots["text_encoders"][:2] == (comfy / "models" / "text_encoders", comfy / "models" / "clip")
    assert old / "models" / "text_encoders" in roots["text_encoders"]
    assert old / "models" / "frame_interpolation" in roots["frame_interpolation"]
    assert comfy / "relative_models" / "vae" in roots["vae"]
    assert all("checkpoints" not in str(p) for paths in roots.values() for p in paths)


def test_model_roots_without_yaml_or_with_bad_yaml(mc, tmp_path):
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    roots = mc.model_roots(comfy)
    assert roots["loras"] == (comfy / "models" / "loras",)
    (comfy / "extra_model_paths.yaml").write_text("::: not yaml [", encoding="utf-8")
    assert mc.model_roots(comfy)["loras"] == (comfy / "models" / "loras",)
    (comfy / "extra_model_paths.yaml").write_bytes(b"a:\n  base_path: x\n" + b"#" * (mc.MAX_YAML_BYTES + 1))
    assert mc.model_roots(comfy)["loras"] == (comfy / "models" / "loras",)


def test_discovery_names_only_subfolders_depth_and_merge(mc, tmp_path):
    a = tmp_path / "a" / "loras"
    b = tmp_path / "b" / "loras"
    _touch(a / "top.safetensors")
    _touch(a / "krea2" / "style.safetensors")
    _touch(a / "x" / "y" / "deep.safetensors")          # 3 segments: allowed
    _touch(a / "x" / "y" / "z" / "too_deep.safetensors")  # 4 segments: not listed
    _touch(a / "notes.txt")
    _touch(b / "top.safetensors")
    _touch(b / "other.gguf")
    found = mc.discover_model_files({"loras": (a, b, tmp_path / "missing")})
    assert found["loras"]["names"] == ["krea2/style.safetensors", "other.gguf", "top.safetensors", "x/y/deep.safetensors"]
    assert found["loras"]["truncated"] is False
    assert all(not os.path.isabs(n) and "\\" not in n for n in found["loras"]["names"])


def test_discovery_is_bounded(mc, tmp_path):
    root = tmp_path / "vae"
    for index in range(30):
        _touch(root / f"m{index:02d}.safetensors")
    found = mc.discover_model_files({"vae": (root,)}, max_entries=10)
    assert len(found["vae"]["names"]) <= 10 and found["vae"]["truncated"] is True


def test_discovery_does_not_follow_symlinks(mc, tmp_path):
    outside = tmp_path / "outside"
    _touch(outside / "secret.safetensors")
    root = tmp_path / "loras"
    _touch(root / "real.safetensors")
    try:
        os.symlink(outside, root / "linked", target_is_directory=True)
        os.symlink(outside / "secret.safetensors", root / "file_link.safetensors")
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation not permitted on this host")
    found = mc.discover_model_files({"loras": (root,)})
    assert found["loras"]["names"] == ["real.safetensors"]
    # A root that is itself a link is not read either.
    linked_root = tmp_path / "linked_root"
    os.symlink(outside, linked_root, target_is_directory=True)
    assert mc.discover_model_files({"loras": (linked_root,)})["loras"]["names"] == []


# --- health -----------------------------------------------------------------

OBJECT_INFO_FIXTURE = frozenset({
    "UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "ConditioningZeroOut", "EmptyLatentImage",
    "KSampler", "VAEDecode", "PreviewImage", "LoraLoaderModelOnly",
})


def _krea_tree(root: Path) -> None:
    _touch(root / "models" / "diffusion_models" / "krea2_turbo_int8_convrot.safetensors")
    _touch(root / "models" / "text_encoders" / "qwen3vl_4b_fp8_scaled.safetensors")
    _touch(root / "models" / "vae" / "qwen_image_vae.safetensors")


def test_health_present_missing_and_classes(mc, catalog, tmp_path):
    comfy = tmp_path / "ComfyUI"
    _krea_tree(comfy)
    found = mc.discover_model_files(mc.model_roots(comfy))
    turbo = mc.variant_health(_variant(catalog, "krea2", "turbo"), found, OBJECT_INFO_FIXTURE, "2026-10-05T00:00:00Z")
    assert turbo["state"] == "ready" and turbo["selectable"] is True
    assert turbo["missing_files"] == [] and turbo["missing_classes"] == []
    raw = mc.variant_health(_variant(catalog, "krea2", "raw"), found, OBJECT_INFO_FIXTURE, "t")
    assert raw["state"] == "missing" and raw["selectable"] is False
    assert raw["missing_files"] == ["krea2_raw_int8_convrot.safetensors"]
    edit = mc.variant_health(_variant(catalog, "krea2", "identity_edit"), found, OBJECT_INFO_FIXTURE, "t")
    assert edit["missing_files"] == ["krea2_identity_edit_v1_2.safetensors"]
    assert "Krea2EditModelPatch" in edit["missing_classes"]
    unchecked = mc.variant_health(_variant(catalog, "krea2", "turbo"), found, None, "t")
    assert unchecked["state"] == "unchecked" and unchecked["missing_classes"] is None and unchecked["selectable"] is True


def test_health_alternates_and_optional_roles(mc, catalog, tmp_path):
    comfy = tmp_path / "ComfyUI"
    _touch(comfy / "models" / "unet" / "anima-base-v1.0.safetensors")  # legacy unet folder, alternate file
    _touch(comfy / "models" / "clip" / "qwen_3_06b_base.safetensors")
    _touch(comfy / "models" / "vae" / "qwen_image_vae.safetensors")
    found = mc.discover_model_files(mc.model_roots(comfy))
    health = mc.variant_health(_variant(catalog, "anima", "create"), found, None, "t")
    assert health["missing_files"] == [] and health["state"] == "unchecked"
    inpaint = mc.variant_health(_variant(catalog, "anima", "inpaint"), found, None, "t")
    assert inpaint["missing_files"] == ["anima-lllite-inpainting-v2.safetensors"]
    files = mc.variant_files(_variant(catalog, "anima", "create"), found)
    assert {"name": "anima-base-v1.0.safetensors", "present": True} in files["diffusion_model"]
    assert {"name": "anima-turbo-v1.1.safetensors", "present": False} in files["diffusion_model"]


def test_class_alternates_accept_either_name(mc, catalog):
    control = _variant(catalog, "anima", "control")
    found = {kind: {"names": [], "truncated": False} for kind in mc.FOLDER_KINDS}
    classes = set(OBJECT_INFO_FIXTURE) | {"ModelPatchLoader", "AIO_Preprocessor", "AnimaLLLiteApply"}
    assert mc.variant_health(control, found, frozenset(classes), "t")["missing_classes"] == []
    classes.discard("AnimaLLLiteApply")
    missing = mc.variant_health(control, found, frozenset(classes), "t")["missing_classes"]
    assert missing == ["AnimaLLLiteApply_sdscripts | AnimaLLLiteApply"]


def test_required_classes_is_flat_unique(mc, catalog):
    names = mc.required_classes(catalog)
    assert len(names) == len(set(names)) and "Krea2EditModelPatch" in names and "AnimaLLLiteApply" in names
    assert "MiniMaxH3AddGuide" in names and "FrameInterpolate" in names


def test_public_catalog_shape_and_no_paths(mc, catalog, tmp_path):
    comfy = tmp_path / "ComfyUI"
    _krea_tree(comfy)
    found = mc.discover_model_files(mc.model_roots(comfy))
    public = mc.public_catalog(catalog, found, OBJECT_INFO_FIXTURE, "2026-10-05T00:00:00Z")
    assert set(public) == {"schema", "families"} and public["schema"] == "studio.model-catalog/1"
    family = public["families"][0]
    assert set(family) == {"id", "label", "kind", "prompt_grammar", "variants"}
    variant = family["variants"][0]
    # img-models: every variant now carries its render evidence (state, reason, availability when offered).
    assert set(variant) == {"id", "label", "operations", "inputs", "presets", "files", "health",
                            "lora_max", "resolution", "stages", "notes", "suite_targets", "prompt_grammar", "evidence"}
    assert set(variant["evidence"]) <= {"state", "date", "seconds", "reason", "availability", "comfyui"}  # w45-s1 item 2: + the engine version of the render
    assert set(variant["health"]) == {"state", "selectable", "missing_files", "missing_classes", "checked_at"}
    assert variant["files"]["diffusion_model"] == [{"name": "krea2_turbo_int8_convrot.safetensors", "present": True}]
    text = json.dumps(public)
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text
    def keys(value):
        if isinstance(value, dict):
            for key, nested in value.items():
                yield key
                yield from keys(nested)
        elif isinstance(value, list):
            for nested in value:
                yield from keys(nested)
    all_keys = set(keys(public))
    assert not all_keys & {"source", "folder", "path", "required_classes"}


def test_variants_without_a_workflow_are_declared_not_runnable(mc, catalog):
    """w41-img-a F15/F16: FLUX.2 Klein compose, Anima control / inpaint / i2i and the legacy Krea Identity Edit v1
    row have no Suite workflow. The agent-facing catalog marks them ``declared`` with a plain reason (they listed their
    operations with no availability at all); nothing that runs today changes."""
    found = {kind: {"names": [], "truncated": False} for kind in mc.FOLDER_KINDS}
    for family in catalog["families"]:
        for variant in family["variants"]:
            for role in variant["files"].values():
                found[role["folder"]]["names"].extend(role["names"])
    evidence = mc.load_evidence()
    public = mc.public_catalog(catalog, found, None, "t", evidence)
    state = {(f["id"], v["id"]): v for f in public["families"] for v in f["variants"]}
    declared = {key for key, v in state.items() if v["evidence"].get("availability") == "declared"}
    assert declared == {("flux2_klein", "compose"), ("anima", "control"), ("anima", "inpaint"), ("anima", "i2i"),
                        ("krea2", "identity_edit")}
    for key in declared:
        v = state[key]
        assert v["suite_targets"] == [] and "workflow" not in v
        assert v["evidence"]["reason"] == "Declared only: no Suite workflow runs this variant", key
    v1 = state[("krea2", "identity_edit")]
    assert v1["label"] == "Identity Edit" and v1["notes"][0] == "Legacy v1.2 LoRA, kept for reference; Identity Edit V2 is the wired edit."
    # Everything wired keeps its answer: runnable image variants, and video stays without an image availability.
    runnable = {key for key, v in state.items() if v["evidence"].get("availability") == "runnable"}
    assert runnable >= {("krea2", "turbo"), ("krea2", "raw"), ("krea2", "identity_edit_v2"), ("krea2", "general_edit_v2"),
                        ("anima", "create"), ("flux2_klein", "t2i"), ("ideogram4", "create"), ("p_h3_image", "edit")}
    assert "availability" not in state[("minimax_h3", "ce_0_6")]["evidence"]


def test_discovery_skips_reparse_points(mc, tmp_path, monkeypatch):
    root = tmp_path / "loras"
    _touch(root / "real.safetensors")
    _touch(root / "junction" / "hidden.safetensors")
    original = mc._is_link
    monkeypatch.setattr(mc, "_is_link", lambda p: Path(p).name == "junction" or original(p))
    assert mc.discover_model_files({"loras": (root,)})["loras"]["names"] == ["real.safetensors"]
    monkeypatch.setattr(mc, "_is_link", lambda p: Path(p) == root or original(p))
    assert mc.discover_model_files({"loras": (root,)})["loras"]["names"] == []


def test_build_public_catalog_end_to_end(mc, tmp_path):
    comfy = tmp_path / "ComfyUI"
    _krea_tree(comfy)
    public = mc.build_public_catalog(None, comfy_root=comfy)
    turbo = public["families"][0]["variants"][0]
    assert turbo["health"]["state"] == "unchecked" and turbo["health"]["checked_at"].endswith("Z")


def test_probe_classes_unreachable_is_unchecked_and_reachable_filters(mc):
    import asyncio

    class Down:
        async def system_stats(self):
            raise OSError("refused")

    class Up:
        calls: list[str] = []

        async def system_stats(self):
            return {}

        async def object_info(self, name):
            self.calls.append(name)
            return {name: {}} if name in OBJECT_INFO_FIXTURE else {}

    assert asyncio.run(mc.probe_classes(Down(), ["KSampler"])) is None
    up = Up()
    assert asyncio.run(mc.probe_classes(up, ["KSampler", "Krea2EditModelPatch"])) == frozenset({"KSampler"})
    assert sorted(up.calls) == ["KSampler", "Krea2EditModelPatch"]


# --- Krea single source -----------------------------------------------------

def test_krea_profile_projection(mc):
    turbo = mc.krea_profile("turbo")
    assert turbo == {
        "model": "krea2_turbo_int8_convrot.safetensors",
        "encoder": "qwen3vl_4b_fp8_scaled.safetensors",
        "vae": "qwen_image_vae.safetensors",
        "preset": {"steps": 8, "cfg": 1.0, "sampler": "euler", "scheduler": "simple"},
    }
    assert mc.krea_profile("raw")["model"] == "krea2_raw_int8_convrot.safetensors"
    with pytest.raises(mc.CatalogError):
        mc.krea_profile("identity_edit")
