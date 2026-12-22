"""Pinned local H3 conditioning targets (lane fs-h3b3, SPEC fs-h3a §3-§6, §9, §12).

minimax-h3-frames-v1 and minimax-h3-references-v1: manifest pins, compile per
role combination with structural removal, frame mapping, limits, request
identity, live-schema health, media pre-fit, motion_activity, and the route
dispatch (submit -> temp upload -> compile -> one /prompt).
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.backend.p5_prj_roots_fixture import approve_for_test
from tests.backend.helpers import ffmpeg_path, load_repository_plugin_api, repository_root
from tests.backend.history_snapshot import h3_compile

ROOT = repository_root()
GEN = ROOT / "backend" / "film-suite" / "dashboard" / "generation"
WORKFLOWS = ROOT / "workflows"
# The full read-only capture of every pinned class (lane fs-pin; the older trimmed
# object_info_0.41.0.json emptied CLIPLoader's type/device lists, which the node
# schema fingerprint now checks).
FIXTURE = ROOT / "tests" / "backend" / "fixtures" / "h3" / "object_info_pinned_0.41.0.json"
FRAMES = "minimax-h3-frames-v1"
REFS = "minimax-h3-references-v1"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, GEN / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # request_identity defines dataclasses
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _scalars(**overrides):
    args = {
        "prompt": "[Shot 1] A red kite rises over a beach at dusk.",
        "duration_seconds": 5,
        "seed": 777,
        "aspect_ratio": "16:9 (Widescreen)",
        "megapixels": 0.5,
        "steps": 12,
        "sampler_name": "er_sde",
        "scheduler": "beta",
    }
    args.update(overrides)
    return args


# Lane p12-vid (VID-005): the H3 canvas is the official adapt_canvas size (nodes_minimax_h3.py:54-67); Draft
# (0.4, saved 0.5) at 16:9 is 864x480 where the older ResolutionSelector formula gave 960x544. The regression pins below
# guard everything else byte for byte: the new size is asserted, then the old size is put back before the comparison.
P12_DRAFT_16_9, P12_OLD_0_5_16_9 = (864, 480), (960, 544)


def _p12_old_canvas(test, compiled, graph_only=False):
    import copy as _copy
    out = _copy.deepcopy(compiled)
    graph = out if graph_only else out["graph"]
    test.assertEqual((graph["8"]["inputs"]["width"], graph["8"]["inputs"]["height"]), P12_DRAFT_16_9)
    graph["8"]["inputs"]["width"], graph["8"]["inputs"]["height"] = P12_OLD_0_5_16_9
    if not graph_only and "canvas" in out:
        test.assertEqual((out["canvas"]["width"], out["canvas"]["height"]), P12_DRAFT_16_9)
        out["canvas"] = {"width": P12_OLD_0_5_16_9[0], "height": P12_OLD_0_5_16_9[1]}
    return out


def _media_for(module, args, target):
    plan = module.validate_args(target, args)
    return {item["key"]: {"name": f"{'%064x' % i}.{'png' if item['kind'] == 'image' else 'mp4'} [temp]", "sha256": "%064x" % i}
            for i, item in enumerate(module.media_items(plan), start=1)}


def _links(graph):
    for node_id, node in graph.items():
        for name, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str):
                yield node_id, name, value


class H3ManifestPinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h3c = _load("t_h3_conditioning", "h3_conditioning.py")

    def test_both_profiles_load_pinned_and_native_only(self) -> None:
        # fs-h3aud: +LoadAudio 90 / AddGuide 91 (sound track) in both, +LoadAudio 56-58 (reference audio) in References.
        for target, nodes, unet in ((FRAMES, 41, "fl2va"), (REFS, 61, "ref2va")):
            profile = self.h3c.load_h3_profile(target, WORKFLOWS)
            manifest, graph = profile.manifest, profile.graph
            self.assertEqual(len(graph), nodes)
            self.assertEqual(manifest["runtime_compatibility"]["comfyui_versions"], ["0.41.0"])
            self.assertEqual(graph["6"]["inputs"]["strength_model"], 0.8)
            self.assertEqual(graph["6"]["inputs"]["lora_name"], "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors")
            self.assertIn(unet, graph["1"]["inputs"]["unet_name"])
            self.assertEqual(graph["19"]["class_type"], "H3TrimAndSaveVideoWithMCtx")  # fs-obvb: take pair, root take
            self.assertNotIn("pins", graph["19"]["inputs"])
            self.assertEqual(graph["20"]["class_type"], "PreviewAny")
            self.assertNotIn("18", graph)  # CreateVideo is gone
            classes = set(manifest["required_classes"])
            self.assertFalse({"INTConstant", "PK_MiniMaxH3Combined", "VHS_VideoCombine", "VHS_LoadImagesPath", "ResolutionSelector"} & classes)
            self.assertEqual(manifest["models"]["turbo_lora"]["folder"], "loras")
        refs = self.h3c.load_h3_profile(REFS, WORKFLOWS).manifest
        self.assertEqual(refs["models"]["control_patch"]["folder"], "model_patches")
        self.assertNotIn("control_patch", self.h3c.load_h3_profile(FRAMES, WORKFLOWS).manifest["models"])

    def test_changed_manifest_or_graph_byte_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for name in ("manifest.json", "workflow-api.json"):
                root = Path(directory) / name.replace(".", "_")
                (root / FRAMES).mkdir(parents=True)
                for source in (WORKFLOWS / FRAMES).iterdir():
                    (root / FRAMES / source.name).write_bytes(source.read_bytes())
                path = root / FRAMES / name
                path.write_bytes(path.read_bytes().replace(b"er_sde", b"euler", 1))
                with self.assertRaises(self.h3c.H3ConditioningError):
                    self.h3c.load_h3_profile(FRAMES, root)

    def test_unknown_target_is_refused(self) -> None:
        with self.assertRaises(self.h3c.H3ConditioningError):
            self.h3c.load_h3_profile("minimax-h3-extend-v1", WORKFLOWS)


class H3CompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h3c = _load("t_h3_conditioning_compile", "h3_conditioning.py")
        cls.frames = cls.h3c.load_h3_profile(FRAMES, WORKFLOWS)
        cls.refs = cls.h3c.load_h3_profile(REFS, WORKFLOWS)

    def _compile(self, profile, args):
        return self.h3c.compile_h3_conditioning_request(
            graph=profile.graph, manifest=profile.manifest, args=args, media=_media_for(self.h3c, args, profile.target_id)
        )

    def _assert_clean(self, compiled, manifest) -> None:
        graph = compiled["graph"]
        for node_id, name, value in _links(graph):
            self.assertIn(value[0], graph, f"{node_id}.{name} dangles")
        self.assertLessEqual({n["class_type"] for n in graph.values()}, set(manifest["required_classes"]))
        text = json.dumps(graph)
        self.assertNotIn("__", text.replace("__STUDIO", "X"))
        self.assertNotIn("__STUDIO_PROMPT__", text)

    def test_frames_without_media_is_plain_t2v_with_every_role_removed(self) -> None:
        compiled = self._compile(self.frames, _scalars())
        graph = compiled["graph"]
        self._assert_clean(compiled, self.frames.manifest)
        self.assertNotIn("30", graph)
        self.assertNotIn("31", graph)
        self.assertFalse({str(n) for n in range(60, 80)} & set(graph))
        self.assertNotIn("first_frame", graph["8"]["inputs"])
        self.assertNotIn("last_frame", graph["8"]["inputs"])
        self.assertEqual(graph["13"]["inputs"]["conditioning"], ["8", 0])
        self.assertEqual((graph["8"]["inputs"]["width"], graph["8"]["inputs"]["height"], graph["8"]["inputs"]["length"]), (864, 480, 124))  # p12-vid: official Draft size
        self.assertEqual(graph["9"]["inputs"]["value"], 777)
        self.assertEqual(len(graph), 39 - 22)

    def test_frames_first_middle_last_map_to_first_guide_last(self) -> None:
        args = _scalars(keyframes=[{"source": "C:/m/last.png", "frame": 123}, {"source": "C:/m/first.png", "frame": 0},
                                   {"source": "C:/m/mid.png", "frame": 61}])
        compiled = self._compile(self.frames, args)
        graph = compiled["graph"]
        self._assert_clean(compiled, self.frames.manifest)
        self.assertEqual(graph["8"]["inputs"]["first_frame"], ["30", 0])
        self.assertEqual(graph["8"]["inputs"]["last_frame"], ["31", 0])
        self.assertTrue(graph["30"]["inputs"]["image"].endswith(" [temp]"))
        self.assertEqual(graph["70"]["inputs"]["frame_idx"], 61)
        self.assertEqual(graph["70"]["inputs"]["positive"], ["8", 0])
        self.assertEqual(graph["13"]["inputs"]["conditioning"], ["70", 0])
        self.assertFalse({str(n) for n in (*range(61, 70), *range(71, 80))} & set(graph))
        slots = {m["frame"]: m["slot"] for m in compiled["media"]}
        self.assertEqual(slots, {0: "first_frame", 61: "guide", 123: "last_frame"})

    def test_frames_middle_guides_chain_in_frame_order(self) -> None:
        args = _scalars(duration_seconds=4, keyframes=[{"source": "C:/m/b.png", "frame": 90}, {"source": "C:/m/a.png", "frame": 30}])
        graph = self._compile(self.frames, args)["graph"]
        self.assertNotIn("30", graph)
        self.assertNotIn("31", graph)
        self.assertEqual([graph["70"]["inputs"]["frame_idx"], graph["71"]["inputs"]["frame_idx"]], [30, 90])
        self.assertEqual(graph["71"]["inputs"]["positive"], ["70", 0])
        self.assertEqual(graph["13"]["inputs"]["conditioning"], ["71", 0])
        self.assertEqual(graph["8"]["inputs"]["length"], 107)

    def test_frame_bounds_and_limits_are_refused(self) -> None:
        bad = [
            [{"source": "C:/m/a.png", "frame": -1}],
            [{"source": "C:/m/a.png", "frame": 124}],
            [{"source": "C:/m/a.png", "frame": True}],
            [{"source": "C:/m/a.png", "frame": 3}, {"source": "C:/m/b.png", "frame": 3}],
            [{"source": "C:/m/a.png", "frame": 3, "fit": "fill"}],
            [{"source": "C:/m/a.gif", "frame": 3}],
            [{"source": f"C:/m/{i}.png", "frame": i} for i in range(11)],
        ]
        for keyframes in bad:
            with self.subTest(keyframes=keyframes), self.assertRaises(self.h3c.H3ConditioningError):
                self.h3c.validate_args(FRAMES, _scalars(keyframes=keyframes))
        self.assertEqual(len(self.h3c.validate_args(FRAMES, _scalars(keyframes=[{"source": f"C:/m/{i}.png", "frame": i} for i in range(10)]))["keyframes"]), 10)

    def test_scalars_and_allowlist(self) -> None:
        for broken in (
            {**_scalars(), "reference_images": []},
            {**_scalars(), "input_image": "C:/x.png"},
            {k: v for k, v in _scalars().items() if k != "steps"},
            # l130-video item 1 (VID-005): 1.5 MP is a size now (free 0.1-16 MP); 16.5 is outside the size node's limit.
            _scalars(megapixels=16.5),
            _scalars(duration_seconds=3),
            # l130-video item 2 (VID-008): dpmpp_2m is a sampler of the engine now (h3_samplers); an unknown name stays refused.
            _scalars(sampler_name="dpmpp_9x"),
            _scalars(prompt="__STUDIO_PROMPT__"),
        ):
            with self.subTest(broken=broken), self.assertRaises(self.h3c.H3ConditioningError):
                self.h3c.validate_args(FRAMES, broken)

    def test_references_one_image_and_keyframe_at_zero(self) -> None:
        args = _scalars(reference_images=["C:/m/ref.png"], keyframes=[{"source": "C:/m/first.png", "frame": 0}])
        compiled = self._compile(self.refs, args)
        graph = compiled["graph"]
        self._assert_clean(compiled, self.refs.manifest)
        gen = graph["8"]["inputs"]
        self.assertEqual(gen["ref_images.ref_image_0"], ["40", 0])
        self.assertFalse([k for k in gen if k.startswith("ref_images.") and k != "ref_images.ref_image_0"])
        self.assertFalse([k for k in gen if k.startswith("ref_videos.")])
        self.assertFalse({"41", "48", "50", "53", "55", "80", "81", "82", "83"} & set(graph))
        self.assertEqual(graph["70"]["inputs"]["frame_idx"], 0)  # references: every keyframe via AddGuide
        self.assertNotIn("first_frame", gen)
        self.assertEqual(graph["12"]["inputs"]["model"], ["6", 0])
        self.assertEqual(graph["13"]["inputs"]["model"], ["6", 0])
        self.assertEqual(graph["13"]["inputs"]["conditioning"], ["70", 0])

    def test_references_full_roles_keep_every_branch(self) -> None:
        args = _scalars(reference_images=[f"C:/m/{i}.png" for i in range(9)], reference_videos=[f"C:/m/{i}.mp4" for i in range(3)],
                        control_video="C:/m/pose.mp4", keyframes=[{"source": "C:/m/k.png", "frame": 123}])
        compiled = self._compile(self.refs, args)
        graph = compiled["graph"]
        self._assert_clean(compiled, self.refs.manifest)
        self.assertEqual(graph["12"]["inputs"]["model"], ["82", 0])
        self.assertEqual(graph["82"]["inputs"]["strength"], 1.0)
        self.assertEqual(len([k for k in graph["8"]["inputs"] if k.startswith(("ref_images.", "ref_videos."))]), 12)
        self.assertEqual(len(graph), 56 - 9 * 2)
        for broken in (_scalars(reference_images=["C:/m/a.png"] * 10), _scalars(reference_videos=["C:/m/a.mp4"] * 4),
                       _scalars(control_video="C:/m/a.png"), _scalars(reference_videos=["C:/m/a.mov"])):
            with self.subTest(broken=broken), self.assertRaises(self.h3c.H3ConditioningError):
                self.h3c.validate_args(REFS, broken)

    def test_media_must_match_and_be_temp_names(self) -> None:
        args = _scalars(keyframes=[{"source": "C:/m/a.png", "frame": 5}])
        media = _media_for(self.h3c, args, FRAMES)
        for broken in ({}, {"keyframes/0": {"name": "a.png", "sha256": "0" * 64}}, {**media, "keyframes/9": media["keyframes/0"]}):
            with self.subTest(broken=broken), self.assertRaises(self.h3c.H3ConditioningError):
                self.h3c.compile_h3_conditioning_request(graph=self.frames.graph, manifest=self.frames.manifest, args=args, media=broken)

    def test_drifted_source_graph_is_refused(self) -> None:
        graph = self.frames.graph
        graph["6"]["inputs"]["strength_model"] = 0.7
        with self.assertRaises(self.h3c.H3ConditioningError):
            self.h3c.compile_h3_conditioning_request(graph=graph, manifest=self.frames.manifest, args=_scalars(), media={})

    def test_canvas_and_frames_rules(self) -> None:
        # p12-vid (VID-005): official adapt_canvas sizes; saved 0.5 / 1.0 read as Draft / Native (was 960x544 / 1376x768).
        self.assertEqual(self.h3c.canvas("16:9 (Widescreen)", 0.5), (864, 480))
        self.assertEqual(self.h3c.canvas("16:9 (Widescreen)", 1.0), (1344, 768))
        self.assertEqual(self.h3c.canvas("9:16 (Portrait Widescreen)", 0.5), (480, 864))
        self.assertEqual([self.h3c.effective_frames(d) for d in (4, 5, 15)], [107, 124, 362])


class H3LiveSchemaHealthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h3c = _load("t_h3_conditioning_health", "h3_conditioning.py")
        cls.info = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def _client(self, *, info=None, models=None, version="0.41.0"):
        info = info if info is not None else self.info
        models = models if models is not None else {
            "diffusion_models": ["minimax_h3_fl2va_pruned_int8_convrot.safetensors", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"],
            "text_encoders": ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
            "vae": ["minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_audio_vae_fp32.safetensors"],
            "loras": ["minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"],
            "model_patches": ["minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"],
        }

        class Client:
            async def system_stats(self):
                return {"system": {"comfyui_version": version, "required_frontend_version": "1.55.17",
                                   "installed_templates_version": "0.11.86", "required_templates_version": "0.11.86"}}

            async def features(self):
                return {}

            async def object_info(self, class_type):
                return {class_type: info[class_type]} if class_type in info else {}

            async def models(self, folder):
                return list(models.get(folder, []))

            async def submit(self, *a, **k):
                raise AssertionError("health must never submit")

        return Client()

    def _health(self, target, client):
        profile = self.h3c.load_h3_profile(target, WORKFLOWS)

        class Health(dict):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.__dict__.update(kwargs)

        return asyncio.run(self.h3c.conditioning_static_health(graph=profile.graph, manifest=profile.manifest, client=client,
                                                                health_type=Health, client_error=ConnectionError))

    def test_live_fixture_is_ready_for_both_targets(self) -> None:
        for target in (FRAMES, REFS):
            health = self._health(target, self._client())
            self.assertEqual(health["state"], "ready_static", target)
            self.assertTrue(all(health["checks"].values()))
            self.assertFalse(health["inference_tested"])

    def test_autogrow_rule_is_pinned_to_the_live_shape(self) -> None:
        rule = {"class_type": "MiniMaxH3ReferenceToVideo", "input": "ref_images", "kind": "autogrow",
                "prefix": "ref_image_", "slot": "ref_image", "max_at_least": 9}
        self.assertIsNone(self.h3c.live_schema_problem(rule, self.info))
        live = self.info["MiniMaxH3ReferenceToVideo"]["input"]["optional"]["ref_images"]
        self.assertEqual(live[0], "COMFY_AUTOGROW_V3")
        self.assertEqual((live[1]["template"]["prefix"], live[1]["template"]["max"]), ("ref_image_", 9))
        shrunk = copy.deepcopy(self.info)
        shrunk["MiniMaxH3ReferenceToVideo"]["input"]["optional"]["ref_images"][1]["template"]["max"] = 8
        self.assertEqual(self.h3c.live_schema_problem(rule, shrunk), "autogrow_max")
        flat = copy.deepcopy(self.info)
        group = flat["MiniMaxH3ReferenceToVideo"]["input"]["optional"]["ref_images"][1]
        group["prefix"] = group["template"].pop("prefix")
        self.assertEqual(self.h3c.live_schema_problem(rule, flat), "autogrow_shape")

    def test_schema_model_runtime_and_class_failures(self) -> None:
        no_idx = copy.deepcopy(self.info)
        del no_idx["MiniMaxH3AddGuide"]["input"]["required"]["frame_idx"]
        self.assertEqual(self._health(FRAMES, self._client(info=no_idx))["reason_code"], "incompatible_node_schema")
        no_ref_size = copy.deepcopy(self.info)
        del no_ref_size["MiniMaxH3ReferenceToVideo"]["input"]["required"]["ref_image_size"]
        self.assertEqual(self._health(REFS, self._client(info=no_ref_size))["reason_code"], "incompatible_node_schema")
        self.assertEqual(self._health(FRAMES, self._client(info=no_ref_size))["state"], "ready_static")
        no_class = {k: v for k, v in self.info.items() if k != "MiniMaxH3FunControlNetApply"}
        self.assertEqual(self._health(REFS, self._client(info=no_class))["reason_code"], "missing_node")
        base = self._client()
        for folder in ("loras", "model_patches"):
            models = {"diffusion_models": ["minimax_h3_ref2va_pruned_int8_convrot.safetensors"],
                      "text_encoders": ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
                      "vae": ["minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_audio_vae_fp32.safetensors"],
                      "loras": ["minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"],
                      "model_patches": ["minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors"]}
            models[folder] = []
            self.assertEqual(self._health(REFS, self._client(models=models))["reason_code"], "missing_model", folder)
        del base
        # Lane fs-pin: an unlisted runtime is runnable but untested when the schema matches;
        # the old exact policy (a manifest not migrated) still locks it.
        untested = self._health(FRAMES, self._client(version="0.40.0"))
        self.assertEqual((untested["state"], untested["runtime_tested"]), ("ready_static", False))
        profile = self.h3c.load_h3_profile(FRAMES, WORKFLOWS)
        exact = profile.manifest
        exact["runtime_compatibility"]["policy"] = "exact_tested_version_required"

        class Health(dict):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)

        locked = asyncio.run(self.h3c.conditioning_static_health(graph=profile.graph, manifest=exact, client=self._client(version="0.40.0"),
                                                                 health_type=Health, client_error=ConnectionError))
        self.assertEqual(locked["state"], "unverified_runtime")


class H3RequestIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ri = _load("t_h3_request_identity", "request_identity.py")

    def _identity(self, target, args):
        return self.ri.build_comfy_request_identity(client_request_id="cr-1", target_id=target, args=args, key=b"k" * 32)

    def test_media_identity_is_path_hmac_plus_content_sha(self) -> None:
        source = {"path": "a" * 64, "sha256": "b" * 64}
        args = _scalars(keyframes=[{"frame": 0, "source": source}])
        first = self._identity(FRAMES, args)
        changed = self._identity(FRAMES, _scalars(keyframes=[{"frame": 0, "source": {"path": "a" * 64, "sha256": "c" * 64}}]))
        self.assertNotEqual(first.request_hash, changed.request_hash)
        self.assertEqual(json.loads(first.request_json)["args"]["keyframes"][0]["source"], source)
        refs = self._identity(REFS, _scalars(reference_images=[source], control_video=source, reference_videos=[source]))
        self.assertEqual(json.loads(refs.request_json)["target_id"], REFS)

    def test_raw_paths_unknown_keys_and_foreign_targets_are_refused(self) -> None:
        for target, args in (
            (FRAMES, _scalars(keyframes=[{"frame": 0, "source": "C:/m/a.png"}])),
            (FRAMES, _scalars(keyframes=[{"frame": 0, "source": {"path": "C:/m/a.png", "sha256": "b" * 64}}])),
            (FRAMES, _scalars(reference_images=[{"path": "a" * 64, "sha256": "b" * 64}])),
            (FRAMES, {k: v for k, v in _scalars().items() if k != "scheduler"}),
            ("minimax-h3-t2v", {"prompt": "p", "duration_seconds": 5, "seed": 1, "aspect_ratio": "16:9 (Widescreen)", "megapixels": 1.0,
                                "keyframes": []}),
            ("minimax-h3-t2v-sampling-v2", {**_scalars(megapixels=1.0, sampler_name="euler", scheduler="simple"), "keyframes": []}),
        ):
            with self.subTest(target=target, args=args), self.assertRaises(self.ri.RequestIdentityError):
                self._identity(target, args)

    def test_v1_and_v2_identities_are_byte_stable(self) -> None:
        v1 = self._identity("minimax-h3-t2v", {"prompt": "p", "duration_seconds": 5, "seed": 1, "aspect_ratio": "16:9 (Widescreen)", "megapixels": 1.0})
        self.assertEqual(
            v1.request_json,
            '{"approved_roots":[],"args":{"aspect_ratio":"16:9 (Widescreen)","duration_seconds":5,"megapixels":1.0,"prompt":"p","seed":1},'
            '"client_request_id":"cr-1","provider_id":"comfyui-local","schema":"studio.generation-request/1","target_id":"minimax-h3-t2v"}',
        )
        api_sha = hashlib.sha256((WORKFLOWS / "minimax-h3-t2v" / "workflow-api.json").read_bytes()).hexdigest()
        # fs-obvb: the save node became the take-pair save (0417bf8d... -> this); the v1/v2 request identities above are unchanged.
        self.assertEqual(api_sha, "b1ac67824d04413657af1ff17dde899c5d0250a1d78aaea8a2edcf62e5af995b")


class H3MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = _load("t_h3_media", "h3_media.py")
        cls.ffmpeg = str(ffmpeg_path())

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _clip(self, name: str, source: str, frames: int = 30, size: str = "320x240") -> Path:
        path = self.dir / name
        subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"{source}{':' if '=' in source else '='}s={size}:r=24",
                        "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True, timeout=120)
        return path

    def test_cover_prefit_is_exact_canvas_and_centre(self) -> None:
        from PIL import Image

        picture = Image.new("RGB", (400, 100), (255, 0, 0))
        picture.paste((0, 255, 0), (190, 0, 210, 100))  # green centre band
        src = self.dir / "wide.png"
        picture.save(src)
        out = Image.open(__import__("io").BytesIO(self.m.prefit_image(src, 64, 64, cover=True)))
        self.assertEqual(out.size, (64, 64))
        self.assertEqual(out.getpixel((32, 32)), (0, 255, 0))
        self.assertEqual(out.getpixel((2, 32)), (255, 0, 0))  # crop 150..250 keeps red beside the band
        kept = Image.open(__import__("io").BytesIO(self.m.prefit_image(src, 64, 64, cover=False)))
        self.assertEqual(kept.size, (400, 100))
        self.assertEqual(self.m.cover_box(1920, 1080, 960, 544), (7, 0, 1913, 1080))

    def test_clip_prefit_trims_fits_and_refuses_short_clips(self) -> None:
        clip = self._clip("long.mp4", "testsrc2", frames=40, size="640x360")
        data = self.m.prefit_clip(clip, 320, 320, 22, cover=True, ffmpeg=self.ffmpeg, scratch=self.dir)
        out = self.dir / "fit.mp4"
        out.write_bytes(data)
        self.assertEqual(self.m.count_frames(out, self.ffmpeg), 22)
        probe = subprocess.run([str(Path(self.ffmpeg).with_name("ffprobe.exe" if self.ffmpeg.lower().endswith(".exe") else "ffprobe")),
                                "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(out)],
                               capture_output=True, text=True, timeout=60).stdout.strip()
        self.assertEqual(probe, "320,320")
        short = self._clip("short.mp4", "testsrc2", frames=3)
        with self.assertRaises(self.m.H3MediaError):
            self.m.prefit_clip(short, 320, 320, 124, cover=True, ffmpeg=self.ffmpeg, scratch=self.dir)

    def test_motion_activity_static_is_frozen_moving_is_not(self) -> None:
        still = self.m.motion_activity(self._clip("still.mp4", "color=c=gray"), self.ffmpeg)
        moving = self.m.motion_activity(self._clip("moving.mp4", "testsrc2"), self.ffmpeg)
        self.assertLess(still, 0.1)
        self.assertGreater(moving, 1.0)
        self.assertEqual(self.m.motion_facts(still), {"motion_activity": still, "frozen": True})
        self.assertEqual(self.m.motion_facts(moving)["frozen"], False)

    def test_take_facts_are_write_once_and_path_free(self) -> None:
        self.m.merge_take_facts(self.dir, "studio:x", {"motion_activity": 0.5, "frozen": True, "private": "C:/secret"})
        merged = self.m.merge_take_facts(self.dir, "studio:x", {"motion_activity": 9.0})
        self.assertEqual(merged["motion_activity"], 0.5)
        self.assertEqual(self.m.public_take_facts(merged), {"motion_activity": 0.5, "frozen": True})
        self.assertIsNone(self.m.read_take_facts(self.dir, "studio:other"))

    def test_prefit_refuses_a_changed_file(self) -> None:
        src = self.dir / "a.png"
        __import__("PIL.Image", fromlist=["Image"]).new("RGB", (8, 8)).save(src)
        item = {"key": "keyframes/0", "kind": "image", "fit": "cover", "path": str(src), "source_sha256": "0" * 64}
        with self.assertRaises(self.m.H3MediaError):
            self.m.prefit_media([item], width=8, height=8, frames=124, ffmpeg=self.ffmpeg, scratch=self.dir)


class H3RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        from PIL import Image
        import tests.backend.test_comfyui_provider as provider_tests

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        approve_for_test(self, self.api, self.tmp.name)  # lane p5-prj: the artist approved the test folder
        base = Path(self.tmp.name)
        self.root = base / "approved"
        self.root.mkdir()
        self.out = self.root / "out"
        self.out.mkdir()
        self.api._comfy_job_store = self.api._comfy_job_store_module.JobStore(base / "ledger" / "jobs.sqlite3")
        self.addCleanup(setattr, self.api, "_comfy_job_store", None)
        self.addCleanup(setattr, self.api, "_private_operations", None)
        self.addCleanup(setattr, self.api, "_private_operations_store_marker", None)
        for name, colour, size in (("first.png", (200, 10, 10), (1920, 1080)), ("mid.png", (10, 200, 10), (800, 800)),
                                   ("last.png", (10, 10, 200), (1080, 1920))):
            Image.new("RGB", size, colour).save(self.root / name)
        self.uploads: list[tuple[str, bytes]] = []

        def upload(data, filename):
            self.uploads.append((filename, data))
            return f"{filename} [temp]"

        self.addCleanup(setattr, self.api, "_h3_media_upload", None)
        self.api._h3_media_upload = upload
        self.client = provider_tests.LifecycleFakeClient()
        patcher = mock.patch.object(self.api._comfy_client_module, "ComfyUIClient", return_value=self.client)
        patcher.start()
        self.addCleanup(patcher.stop)

        async def ready(**kwargs):
            manifest = kwargs["manifest"]
            return self.api.generation.StaticHealth(provider_id="comfyui-local", target_id=manifest["id"], state="ready_static",
                                                    checks={n: True for n in self.api.generation.contract.STATIC_HEALTH_CHECKS},
                                                    inference_tested=False)

        self.health = mock.patch.object(self.api, "_comfy_static_health", side_effect=ready)
        self.health.start()
        self.addCleanup(self.health.stop)
        self.addCleanup(self.api._vq_stop)

    def _submit(self, target, args, crid):
        return asyncio.run(self.api.submit(self.api.SubmitRequest(
            schema="studio.generation-request/1", provider_id="comfyui-local", target_id=target, args=args,
            client_request_id=crid, save_to=str(self.out), requested_basename="take.mp4", approved_roots=[str(self.root)])))

    def test_v1_and_v2_never_take_an_injected_compiled_graph(self) -> None:
        for target in ("minimax-h3-t2v", "minimax-h3-t2v-sampling-v2"):
            profile, graph = self.api._comfy_assets(target)
            outcome = asyncio.run(self.api._comfy_provider_module.comfy_submit_v4(
                client=self.client, manifest=profile.manifest, graph=graph, args={}, studio_job_id="studio:x",
                client_request_id="cr-x", workflow_hash="h", compiled_graph={"1": {"class_type": "SaveVideo", "inputs": {}}}))
            self.assertEqual(outcome.kind, "refused", target)
        self.assertEqual(self.client.submit_bodies, [])

    def test_comfy_assets_dispatches_per_target(self) -> None:
        for target, count in ((FRAMES, 41), (REFS, 61)):
            profile, graph = self.api._comfy_assets(target)
            self.assertEqual(profile.manifest["id"], target)
            self.assertEqual(len(graph), count)
        self.assertEqual(self.api._comfy_assets("minimax-h3-unknown")[0].manifest["id"], "minimax-h3-t2v")

    def test_a_keyframe_image_staged_for_the_shot_is_accepted_and_nothing_else_inside_hermes_home(self) -> None:
        """Image stages a kept picture for the shot in prepared/opening-frames (inside HERMES_HOME) and the page puts
        that path into the keyframe row (keyframe drop, Frame -> Keyframe, the shot chain). The H3 submit must take
        exactly that backend-chosen folder, as the GMI submit does, and still refuse any other file in HERMES_HOME."""
        from PIL import Image

        home = Path(self.tmp.name) / "home"
        prepared = home / "film-suite" / "prepared"
        staged = prepared / "opening-frames"
        staged.mkdir(parents=True)
        picture = staged / ("e" * 64 + ".png")
        Image.new("RGB", (640, 360), (200, 120, 10)).save(picture)
        private = prepared / "private.png"
        Image.new("RGB", (64, 64), (1, 2, 3)).save(private)
        for name, value in (("_active_hermes_home", home), ("prepared_cache_dir", prepared)):
            patcher = mock.patch.object(self.api, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        args = _scalars(keyframes=[{"source": str(picture), "frame": 0}, {"source": str(self.root / "last.png"), "frame": 123}])
        result = self._submit(FRAMES, args, "cr-h3-staged")
        self.assertIn("details", result, result)
        self.assertEqual(len(self.client.submit_bodies), 1)
        self.assertEqual(len(self.uploads), 2)
        refused = self._submit(FRAMES, _scalars(keyframes=[{"source": str(private), "frame": 0}]), "cr-h3-private")
        self.assertNotIn("details", refused, refused)
        self.assertEqual(len(self.client.submit_bodies), 1, "a file elsewhere in HERMES_HOME never reaches ComfyUI")

    def test_frames_route_prefits_uploads_compiles_and_submits_once(self) -> None:
        from PIL import Image

        args = _scalars(keyframes=[{"source": str(self.root / "first.png"), "frame": 0},
                                   {"source": str(self.root / "mid.png"), "frame": 61},
                                   {"source": str(self.root / "last.png"), "frame": 123}])
        result = self._submit(FRAMES, args, "cr-h3-frames")
        self.assertIn("details", result, result)
        self.assertEqual(len(self.client.submit_bodies), 1)
        graph = self.client.submit_bodies[0]["prompt"]
        names = {node["inputs"]["image"] for nid, node in graph.items() if node["class_type"] == "LoadImage"}
        self.assertEqual(names, {f"{name} [temp]" for name, _ in self.uploads})
        self.assertEqual(len(self.uploads), 3)
        for name, data in self.uploads:
            self.assertEqual(name, hashlib.sha256(data).hexdigest() + ".png")
            self.assertEqual(Image.open(__import__("io").BytesIO(data)).size, (864, 480))  # p12-vid: official Draft size
        self.assertEqual(graph["70"]["inputs"]["frame_idx"], 61)
        self.assertIn("first_frame", graph["8"]["inputs"])
        self.assertEqual(self.client.submit_bodies[0]["extra_data"]["studio"]["target_id"], FRAMES)
        row = self.api._comfy_store().get_scoped(studio_job_id=result["details"]["id"], expected_project_id=None, field_present=True)
        self.assertNotIn(str(self.root), row.request_json)
        stored = row.request["args"]["keyframes"]
        self.assertEqual([k["frame"] for k in stored], [0, 61, 123])
        self.assertEqual(stored[1]["source"]["sha256"], hashlib.sha256((self.root / "mid.png").read_bytes()).hexdigest())
        self.assertEqual(result["details"]["effective_frames"], 124)
        self.assertEqual(result["details"]["canvas"], {"width": 864, "height": 480})  # p12-vid: official Draft size
        self.assertEqual({m["slot"] for m in result["details"]["media"]}, {"first_frame", "guide", "last_frame"})
        self.assertNotIn(str(self.root), json.dumps(result))

    def test_invalid_media_never_reaches_the_ledger_or_comfy(self) -> None:
        store = self.api._comfy_store()
        outside = Path(self.tmp.name) / "outside.png"
        outside.write_bytes((self.root / "mid.png").read_bytes())
        cases = (
            _scalars(keyframes=[{"source": str(self.root / "mid.png"), "frame": 124}]),
            _scalars(keyframes=[{"source": str(outside), "frame": 3}]),
            _scalars(keyframes=[{"source": str(self.root / "missing.png"), "frame": 3}]),
            {**_scalars(), "reference_images": [str(self.root / "mid.png")]},
        )
        with mock.patch.object(store, "create_or_get_v4", wraps=store.create_or_get_v4) as create:
            for index, args in enumerate(cases):
                with self.subTest(args=args):
                    result = self._submit(FRAMES, args, f"cr-bad-{index}")
                    self.assertIn("error", result)
            create.assert_not_called()
        self.assertEqual(self.uploads, [])
        self.assertEqual(self.client.submit_bodies, [])

    def test_retry_with_a_changed_file_is_a_different_request(self) -> None:
        args = _scalars(keyframes=[{"source": str(self.root / "mid.png"), "frame": 10}])
        self.assertIn("details", self._submit(FRAMES, args, "cr-retry"))
        again = self._submit(FRAMES, args, "cr-retry")
        self.assertIn("details", again)
        self.assertEqual(len(self.client.submit_bodies), 1)
        from PIL import Image

        Image.new("RGB", (800, 800), (1, 2, 3)).save(self.root / "mid.png")
        changed = self._submit(FRAMES, args, "cr-retry")
        # p12-shl (1df7a482) named this refusal on purpose (generation/contract.py:230); the plain text is asserted too.
        self.assertEqual(changed.get("reason_code"), "request_id_conflict", changed)
        self.assertEqual(changed.get("reason_text"), "This id was already used for another take", changed)

    def test_references_route_removes_absent_roles(self) -> None:
        args = _scalars(reference_images=[str(self.root / "mid.png")], keyframes=[{"source": str(self.root / "first.png"), "frame": 0}])
        result = self._submit(REFS, args, "cr-refs")
        self.assertIn("details", result, result)
        graph = self.client.submit_bodies[0]["prompt"]
        self.assertEqual([k for k in graph["8"]["inputs"] if k.startswith(("ref_images.", "ref_videos."))], ["ref_images.ref_image_0"])
        self.assertNotIn("80", graph)
        from PIL import Image

        sizes = sorted(Image.open(__import__("io").BytesIO(data)).size for _, data in self.uploads)
        self.assertEqual(sizes, [(800, 800), (864, 480)])  # the reference keeps its own aspect; p12-vid: official Draft canvas

    def test_references_route_delivers_sound_and_writes_the_audio_prompt(self) -> None:
        ffmpeg = str(ffmpeg_path())
        for name, seconds in (("voice.wav", 10), ("bed.mp3", 12), ("line.wav", 7)):
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"sine=f=330:d={seconds}",
                            str(self.root / name)], check=True, timeout=60)
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=24",
                        "-f", "lavfi", "-i", "sine=f=220:d=3", "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                        str(self.root / "walk.mp4")], check=True, timeout=120)
        args = _scalars(prompt=PROMPT, reference_images=[str(self.root / "mid.png")], reference_videos=[str(self.root / "walk.mp4")],
                        reference_video_sound=[0],
                        reference_audios=[{"source": str(self.root / "voice.wav"), "role": "voice_of", "subject": 1, "start": 0, "end": 9.4},
                                          {"source": str(self.root / "bed.mp3"), "role": "music_bed", "start": 2, "end": 7.6}],
                        sound_track={"source": str(self.root / "line.wav")})
        result = self._submit(REFS, args, "cr-refs-sound")
        self.assertIn("details", result, result)
        graph = self.client.submit_bodies[0]["prompt"]
        gen = graph["8"]["inputs"]
        self.assertEqual(gen["ref_video_audios.ref_video_audio_0"], ["53", 1])
        self.assertEqual([k for k in gen if k.startswith("ref_audios.")], ["ref_audios.ref_audio_0", "ref_audios.ref_audio_1"])
        self.assertEqual(graph["91"]["inputs"]["frame_idx"], 0)
        wavs = [name for name, data in self.uploads if name.endswith(".wav")]
        self.assertEqual(len(wavs), 3)
        for name, data in self.uploads:
            self.assertEqual(name, hashlib.sha256(data).hexdigest() + Path(name).suffix)
        self.assertEqual({graph[n]["inputs"]["audio"] for n in ("56", "57", "90")}, {f"{w} [temp]" for w in wavs})
        self.assertIn("<Audio 1> is the soundtrack of <Video 1>.", gen["prompt"])
        self.assertIn("<Audio 2> is the voice-timbre reference for <Subject 1> (S1).", gen["prompt"])
        self.assertIn("<Audio 3>: partially_copy", gen["prompt"])
        row = self.api._comfy_store().get_scoped(studio_job_id=result["details"]["id"], expected_project_id=None, field_present=True)
        self.assertNotIn(str(self.root), row.request_json)
        stored = row.request["args"]
        self.assertEqual(stored["reference_audios"][1]["role"], "music_bed")
        self.assertEqual(stored["sound_track"]["source"]["sha256"], hashlib.sha256((self.root / "line.wav").read_bytes()).hexdigest())
        self.assertEqual(result["details"].get("prompt_sent"), gen["prompt"])

    def test_sound_over_fifteen_seconds_never_reaches_the_ledger(self) -> None:
        ffmpeg = str(ffmpeg_path())
        for name in ("a.wav", "b.wav"):
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=330:d=9",
                            str(self.root / name)], check=True, timeout=60)
        args = _scalars(reference_images=[str(self.root / "mid.png")],
                        reference_audios=[{"source": str(self.root / n), "role": "music_bed"} for n in ("a.wav", "b.wav")])
        store = self.api._comfy_store()
        with mock.patch.object(store, "create_or_get_v4", wraps=store.create_or_get_v4) as create:
            self.assertIn("error", self._submit(REFS, args, "cr-too-long"))
            create.assert_not_called()
        self.assertEqual(self.uploads, [])

    def test_sound_check_route_measures_what_a_submit_would_refuse(self) -> None:
        ffmpeg = str(ffmpeg_path())
        for name, seconds in (("voice.wav", 9.4), ("bed.wav", 9), ("line.wav", 8)):
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"sine=f=330:d={seconds}",
                            str(self.root / name)], check=True, timeout=60)
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=24",
                        "-frames:v", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(self.root / "mute.mp4")], check=True, timeout=120)

        def check(target, args, roots=None):
            return asyncio.run(self.api.h3_sound_check(self.api.H3SoundCheckRequest(
                target_id=target, args=args, approved_roots=[str(self.root)] if roots is None else roots)))

        voice = {"source": str(self.root / "voice.wav"), "role": "voice_of", "subject": 1}
        ok = check(REFS, {"reference_images": [str(self.root / "mid.png")], "reference_audios": [voice]})
        self.assertIsNone(ok["problem"], ok)
        self.assertEqual((ok["total_seconds"], ok["limit_seconds"]), (9.4, 15.0))
        self.assertEqual(ok["items"][0]["label"], "<Audio 1>")
        over = check(REFS, {"reference_images": [str(self.root / "mid.png")],
                            "reference_audios": [voice, {"source": str(self.root / "bed.wav"), "role": "music_bed"}]})
        self.assertEqual(over["total_seconds"], 18.4)
        self.assertEqual(over["problem"], "Voice and music are 3.4 s too long")
        typed = check(REFS, {"reference_images": [str(self.root / "mid.png")],
                             "reference_audios": [{**voice, "end": 9.4}, {"source": str(self.root / "bed.wav"), "role": "music_bed", "start": 1, "end": 9}]})
        self.assertEqual(typed["problem"], "Voice and music are 2.4 s too long")
        cut = check(REFS, {"reference_images": [str(self.root / "mid.png")],
                           "reference_audios": [voice, {"source": str(self.root / "bed.wav"), "role": "music_bed", "start": 1, "end": 6.6}]})
        self.assertIsNone(cut["problem"], cut)
        self.assertEqual(cut["total_seconds"], 15.0)
        track = check(FRAMES, {"duration_seconds": 5, "sound_track": {"source": str(self.root / "line.wav")}})
        self.assertEqual(track["items"][0]["used_seconds"], round(124 / 24, 3))
        self.assertIsNone(track["problem"])
        mute = check(REFS, {"reference_videos": [str(self.root / "mute.mp4")], "reference_video_sound": [0]})
        self.assertEqual(mute["items"][0]["has_sound"], False)
        self.assertEqual(mute["problem"], "A reference clip has no sound to use")
        outside = check(REFS, {"reference_images": [str(self.root / "mid.png")], "reference_audios": [voice]}, roots=[])
        self.assertTrue(outside["problem"])
        self.assertIn("error", check(REFS, {"prompt": "x"}))
        alone = check(REFS, {"reference_audios": [voice]})
        self.assertEqual(alone["problem"], "Voice and music need a reference picture or clip")
        self.assertEqual(self.uploads, [])
        self.assertEqual(self.client.submit_bodies, [])

    def test_health_route_uses_the_conditioning_health(self) -> None:
        self.health.stop()
        info = json.loads(FIXTURE.read_text(encoding="utf-8"))

        class Client:
            async def system_stats(self):
                return {"system": {"comfyui_version": "0.41.0", "required_frontend_version": "1.55.17",
                                   "installed_templates_version": "0.11.86", "required_templates_version": "0.11.86"}}

            async def features(self):
                return {}

            async def object_info(self, class_type):
                return {class_type: info[class_type]}

            async def models(self, folder):
                return {"diffusion_models": ["minimax_h3_ref2va_pruned_int8_convrot.safetensors"],
                        "text_encoders": ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
                        "vae": ["minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_audio_vae_fp32.safetensors"],
                        "loras": ["minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors"], "model_patches": []}[folder]

        with mock.patch.object(self.api._comfy_client_module, "ComfyUIClient", return_value=Client()):
            health = asyncio.run(self.api.generation_health(self.api.GenerationHealthRequest(provider_id="comfyui-local", target_id=REFS)))
        self.assertEqual((health["state"], health["reason_code"]), ("misconfigured", "missing_model"))
        self.health.start()

    def test_motion_activity_lands_in_the_receipt_and_jobs_list(self) -> None:
        args = _scalars(keyframes=[{"source": str(self.root / "mid.png"), "frame": 10}])
        result = self._submit(FRAMES, args, "cr-motion")
        row = self.api._comfy_store().get_scoped(studio_job_id=result["details"]["id"], expected_project_id=None, field_present=True)
        clip = Path(self.tmp.name) / "still.mp4"
        subprocess.run([str(ffmpeg_path()), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=24",
                        "-frames:v", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True, timeout=120)
        ready = mock.Mock(wraps=row)
        ready.state = "ready"
        ready.studio_job_id, ready.provider_id, ready.target_id = row.studio_job_id, row.provider_id, row.target_id

        class Ops:
            def saved_path_for_receipt(self, operation):
                return str(clip)

        with mock.patch.object(self.api, "_private_ops", return_value=Ops()):
            asyncio.run(self.api._h3_measure_take(ready, object()))
        facts = self.api._h3_public_facts(row.studio_job_id)
        self.assertEqual(facts["frozen"], True)
        self.assertLess(facts["motion_activity"], 1.0)
        receipt = self.api._receipt_from_job(row)
        self.assertEqual(receipt["details"]["frozen"], True)
        listed = [job for job in self.api._video_jobs_for_scope(None, 10) if job["job_id"] == row.studio_job_id]
        self.assertEqual(listed[0]["frozen"], True)

    def test_v1_take_is_measured_too(self) -> None:
        row = type("Row", (), {"provider_id": "comfyui-local", "target_id": "minimax-h3-t2v", "state": "ready", "studio_job_id": "studio:v1take"})()
        clip = Path(self.tmp.name) / "move.mp4"
        subprocess.run([str(ffmpeg_path()), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=24",
                        "-frames:v", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True, timeout=120)

        class Ops:
            def saved_path_for_receipt(self, operation):
                return str(clip)

        with mock.patch.object(self.api, "_private_ops", return_value=Ops()):
            asyncio.run(self.api._h3_measure_take(row, object()))
        facts = self.api._h3_public_facts("studio:v1take")
        self.assertEqual((facts["frozen"], facts["motion_activity"] > 1.0), (False, True))


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------- sound (lane fs-h3aud)

PRE_SOUND = "d99f234"  # fs/h3pin: the graphs before sound was wired


def _sound_media(module, args, target):
    plan = module.validate_args(target, args)
    ext = {"image": "png", "video": "mp4", "audio": "wav"}
    return {item["key"]: {"name": f"{'%064x' % i}.{ext[item['kind']]} [temp]", "sha256": "%064x" % i}
            for i, item in enumerate(module.media_items(plan), start=1)}


PROMPT = ("subject_definitions:\n<Subject 1> is the woman from <Picture 1>.\n\nsummary:\nShe speaks.\n\n"
          "retention_analysis:\n<Picture 1>: fully_preserved - identity.\n\ndetailed_description:\n"
          "[Shot 1] (S1) says, <d>[English] The tide is turning.</d>")


class H3SoundCompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h3c = _load("t_h3_conditioning_sound", "h3_conditioning.py")
        cls.frames = cls.h3c.load_h3_profile(FRAMES, WORKFLOWS)
        cls.refs = cls.h3c.load_h3_profile(REFS, WORKFLOWS)

    def _compile(self, profile, args):
        return self.h3c.compile_h3_conditioning_request(graph=profile.graph, manifest=profile.manifest, args=args,
                                                       media=_sound_media(self.h3c, args, profile.target_id))

    def test_without_sound_the_graph_equals_the_pre_sound_compile(self) -> None:
        """Every earlier role combination compiles to exactly the graph the d99f234 graph compiled to."""
        # What d99f234's h3_conditioning compiled from its own graphs and manifests (and the media map it asked for),
        # recorded once from the history (fixtures/history_snapshot.v1.json), so this holds in any history.
        cases = (
            (FRAMES, _scalars()),
            (FRAMES, _scalars(keyframes=[{"source": "C:/m/a.png", "frame": 0}, {"source": "C:/m/b.png", "frame": 61}, {"source": "C:/m/c.png", "frame": 123}])),
            (REFS, _scalars(reference_images=["C:/m/r.png"], keyframes=[{"source": "C:/m/a.png", "frame": 0}])),
            (REFS, _scalars(reference_images=[f"C:/m/{i}.png" for i in range(9)], reference_videos=[f"C:/m/{i}.mp4" for i in range(3)],
                            control_video="C:/m/pose.mp4", keyframes=[{"source": "C:/m/k.png", "frame": 123}])),
        )
        for target, args in cases:
            with self.subTest(target=target, args=sorted(args)):
                new_profile = self.frames if target == FRAMES else self.refs
                recorded = h3_compile("d99f234b:sound", target, args)
                media, before = recorded["media"], recorded["before"]
                after = self.h3c.compile_h3_conditioning_request(graph=new_profile.graph, manifest=new_profile.manifest, args=args, media=media)
                after = {**after, "graph": _p12_old_canvas(self, after["graph"], graph_only=True)}
                # fs-obvb replaced only the save tail (CreateVideo 18 + SaveVideo 19 -> take-pair save 19 + PreviewAny 20).
                tail = ("18", "19", "20")
                self.assertEqual(json.dumps({k: v for k, v in after["graph"].items() if k not in tail}, sort_keys=True),
                                 json.dumps({k: v for k, v in before["graph"].items() if k not in tail}, sort_keys=True))
                self.assertEqual((before["graph"]["18"]["class_type"], before["graph"]["19"]["class_type"]), ("CreateVideo", "SaveVideo"))
                self.assertNotIn("18", after["graph"])
                self.assertEqual(after["graph"]["19"]["class_type"], "H3TrimAndSaveVideoWithMCtx")
                self.assertEqual({k: after["graph"]["19"]["inputs"][k] for k in ("samples", "images", "audio")},
                                 {"samples": ["14", 0], "images": before["graph"]["18"]["inputs"]["images"],
                                  "audio": before["graph"]["18"]["inputs"]["audio"]})
                self.assertEqual(after["graph"]["20"], {"class_type": "PreviewAny", "inputs": {"source": ["19", 0]}})
                self.assertEqual(after["graph"]["8"]["inputs"]["prompt"], args["prompt"])

    def test_voice_reference_wires_ref_audio_and_writes_the_voice_lines(self) -> None:
        args = _scalars(prompt=PROMPT, reference_images=["C:/m/face.png"],
                        reference_audios=[{"source": "C:/m/voice.wav", "role": "voice_of", "subject": 1, "start": 0, "end": 10}])
        compiled = self._compile(self.refs, args)
        graph, gen = compiled["graph"], compiled["graph"]["8"]["inputs"]
        self.assertEqual(gen["ref_audios.ref_audio_0"], ["56", 0])
        self.assertTrue(graph["56"]["inputs"]["audio"].endswith(".wav [temp]"))
        self.assertFalse({"57", "58", "90", "91"} & set(graph))
        self.assertFalse([k for k in gen if k.startswith("ref_video_audios.") or k in ("ref_audios.ref_audio_1", "ref_audios.ref_audio_2")])
        prompt = gen["prompt"]
        self.assertIn("<Audio 1> is the voice-timbre reference for <Subject 1> (S1).", prompt)
        self.assertIn("<Audio 1>: reference - <Subject 1> speaks with <Audio 1>'s voice timbre without copying the original signal or words.", prompt)
        self.assertLess(prompt.index("voice-timbre"), prompt.index("summary:"))
        self.assertLess(prompt.index("retention_analysis:"), prompt.index("<Audio 1>: reference"))
        self.assertLess(prompt.index("<Audio 1>: reference"), prompt.index("detailed_description:"))
        self.assertIn("<d>[English] The tide is turning.</d>", prompt)
        self.assertEqual(compiled["prompt_sent"], prompt)
        self.assertEqual([m.get("audio") for m in compiled["media"] if m["role"] == "reference_audios"], ["<Audio 1>"])

    def test_music_bed_is_partially_copy(self) -> None:
        args = _scalars(prompt=PROMPT, reference_images=["C:/m/face.png"], reference_audios=[{"source": "C:/m/bed.wav", "role": "music_bed"}])
        prompt = self._compile(self.refs, args)["graph"]["8"]["inputs"]["prompt"]
        self.assertIn("<Audio 1> is the background music of this shot.", prompt)
        self.assertIn("<Audio 1>: partially_copy - the source audio is reused purely as the background music layer", prompt)

    def test_clip_sound_is_numbered_before_its_video_and_before_standalone_audio(self) -> None:
        args = _scalars(prompt=PROMPT, reference_videos=["C:/m/a.mp4", "C:/m/b.mp4"], reference_video_sound=[1],
                        reference_audios=[{"source": "C:/m/voice.wav", "role": "voice_of", "subject": 1},
                                          {"source": "C:/m/bed.wav", "role": "music_bed"}])
        compiled = self._compile(self.refs, args)
        gen = compiled["graph"]["8"]["inputs"]
        self.assertEqual(gen["ref_video_audios.ref_video_audio_1"], ["54", 1])
        self.assertNotIn("ref_video_audios.ref_video_audio_0", gen)
        self.assertEqual((gen["ref_audios.ref_audio_0"], gen["ref_audios.ref_audio_1"]), (["56", 0], ["57", 0]))
        self.assertEqual([(i["key"], i["label"]) for i in self.h3c.audio_labels(self.h3c.validate_args(REFS, args))],
                         [("reference_videos/1", "<Audio 1>"), ("reference_audios/0", "<Audio 2>"), ("reference_audios/1", "<Audio 3>")])
        prompt = gen["prompt"]
        self.assertIn("<Audio 1> is the soundtrack of <Video 2>.", prompt)
        self.assertIn("<Audio 1>: fully_copy - the soundtrack of <Video 2> is reused unchanged", prompt)
        self.assertIn("<Audio 2> is the voice-timbre reference for <Subject 1> (S1).", prompt)
        self.assertIn("<Audio 3>: partially_copy", prompt)
        clip = [m for m in compiled["media"] if m["key"] == "reference_videos/1"][0]
        self.assertEqual(clip["audio"], "<Audio 1>")

    def test_clip_sound_off_by_default_leaves_no_audio_link(self) -> None:
        graph = self._compile(self.refs, _scalars(reference_videos=["C:/m/a.mp4"]))["graph"]
        self.assertFalse([k for k in graph["8"]["inputs"] if "audio" in k and k != "audio_vae"])
        self.assertFalse([1 for n in graph.values() for v in n["inputs"].values() if v == ["53", 1]])

    def test_sound_track_anchors_at_frame_zero_after_the_keyframe_guides(self) -> None:
        for profile in (self.frames, self.refs):
            with self.subTest(target=profile.target_id):
                args = _scalars(prompt=PROMPT, keyframes=[{"source": "C:/m/a.png", "frame": 30}], sound_track={"source": "C:/m/line.wav"})
                if profile is self.refs:
                    args["reference_images"] = ["C:/m/face.png"]
                compiled = self._compile(profile, args)
                graph = compiled["graph"]
                self.assertEqual(graph["91"]["inputs"]["frame_idx"], 0)
                self.assertEqual(graph["91"]["inputs"]["audio"], ["90", 0])
                self.assertEqual(graph["91"]["inputs"]["positive"], ["70", 0])
                self.assertEqual(graph["13"]["inputs"]["conditioning"], ["91", 0])
                self.assertNotIn("image", graph["91"]["inputs"])
                self.assertEqual(graph["8"]["inputs"]["prompt"], PROMPT)  # the line stays in <d>; no audio line added
                track = [m for m in compiled["media"] if m["role"] == "sound_track"][0]
                self.assertEqual(track["frame"], 0)
                self.assertEqual(self.h3c.media_items(self.h3c.validate_args(profile.target_id, args))[-1]["limit_seconds"], 124 / 24)

    def test_sound_track_alone_chains_straight_from_the_generator(self) -> None:
        graph = self._compile(self.frames, _scalars(sound_track={"source": "C:/m/drums.wav", "start": 1.5}))["graph"]
        self.assertEqual(graph["91"]["inputs"]["positive"], ["8", 0])
        self.assertEqual(len(graph), 41 - 22)

    def test_the_artist_written_audio_line_is_not_repeated(self) -> None:
        own = PROMPT.replace("<Subject 1> is the woman from <Picture 1>.", "<Subject 1> is the woman from <Picture 1>. <Audio 1> is her voice.")
        args = _scalars(prompt=own, reference_images=["C:/m/f.png"], reference_audios=[{"source": "C:/m/v.wav", "role": "voice_of", "subject": 1}])
        prompt = self._compile(self.refs, args)["graph"]["8"]["inputs"]["prompt"]
        self.assertNotIn("voice-timbre reference", prompt)
        self.assertIn("<Audio 1>: reference -", prompt)

    def test_a_prompt_without_sections_gets_the_lines_at_its_head(self) -> None:
        args = _scalars(prompt="[Shot 1] She sings.", reference_images=["C:/m/f.png"],
                        reference_audios=[{"source": "C:/m/v.wav", "role": "voice_of", "subject": 2}])
        prompt = self._compile(self.refs, args)["graph"]["8"]["inputs"]["prompt"]
        self.assertTrue(prompt.startswith("subject_definitions:\n<Audio 1> is the voice-timbre reference for <Subject 2> (S2).\n\nretention_analysis:\n"))
        self.assertTrue(prompt.endswith("[Shot 1] She sings."))

    def test_sound_limits_and_allowlist(self) -> None:
        v = {"source": "C:/m/v.wav", "role": "voice_of", "subject": 1}
        bad = [
            (REFS, _scalars(reference_audios=[v])),  # needs a picture or clip (AUD-15)
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[v] * 4)),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{**v, "role": "dialogue"}])),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{**v, "subject": 0}])),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{"source": "C:/m/v.wav", "role": "voice_of"}])),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{"source": "C:/m/b.wav", "role": "music_bed", "subject": 1}])),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{**v, "start": 0, "end": 1.5}])),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{**v, "start": 0, "end": 16}])),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{**v, "start": 0, "end": 9}, {**v, "start": 0, "end": 7}])),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{**v, "source": "C:/m/v.png"}])),
            (REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{**v, "start": 5, "end": 4}])),
            (REFS, _scalars(reference_videos=["C:/m/a.mp4"], reference_video_sound=[1])),
            (REFS, _scalars(reference_videos=["C:/m/a.mp4", "C:/m/b.mp4"], reference_video_sound=[1, 0])),
            (REFS, _scalars(reference_videos=["C:/m/a.mp4"], reference_video_sound=[True])),
            (FRAMES, _scalars(reference_audios=[v])),
            (FRAMES, _scalars(reference_video_sound=[])),
            (FRAMES, _scalars(sound_track={"source": "C:/m/t.wav", "frame": 36})),
            (FRAMES, _scalars(sound_track={"source": "C:/m/t.wav", "role": "music_bed"})),
            (FRAMES, _scalars(sound_track="C:/m/t.wav")),
            (FRAMES, _scalars(sound_track={"source": "C:/m/t.wav", "start": 2, "end": 2.2})),
        ]
        for target, args in bad:
            with self.subTest(target=target, args=args), self.assertRaises(self.h3c.H3ConditioningError):
                self.h3c.validate_args(target, args)
        ok = self.h3c.validate_args(REFS, _scalars(reference_images=["C:/m/f.png"], reference_audios=[{**v, "start": 0, "end": 9.4}, {"source": "C:/m/b.mp3", "role": "music_bed", "start": 2, "end": 7.6}]))
        self.assertEqual([a["role"] for a in ok["reference_audios"]], ["voice_of", "music_bed"])


class H3SoundMediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.m = _load("t_h3_media_sound", "h3_media.py")
        cls.ffmpeg = str(ffmpeg_path())

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _tone(self, name: str, seconds: float, rate: int = 44100) -> Path:
        path = self.dir / name
        subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"sine=f=440:r={rate}:d={seconds}",
                        str(path)], check=True, timeout=60)
        return path

    def _seconds(self, data: bytes) -> float:
        out = self.dir / ("probe-%d.wav" % len(data))
        out.write_bytes(data)
        return self.m.audio_seconds(out, self.ffmpeg)

    def _item(self, path: Path, **extra):
        return {"key": extra.pop("key", "reference_audios/0"), "kind": "audio", "path": str(path),
                "source_sha256": self.m.sha256_file(path), **extra}

    def test_reference_audio_is_cut_to_its_span_as_pcm_wav(self) -> None:
        src = self._tone("voice.mp3", 12)
        [prepared] = self.m.prefit_media([self._item(src, fit="reference", start=1.0, end=9.0)], width=8, height=8, frames=124,
                                         ffmpeg=self.ffmpeg, scratch=self.dir)
        self.assertEqual(prepared["ext"], ".wav")
        self.assertEqual(prepared["data"][:4], b"RIFF")
        self.assertAlmostEqual(self._seconds(prepared["data"]), 8.0, delta=0.05)
        self.assertEqual(prepared["seconds"], 8.0)

    def test_sound_track_is_cut_to_the_shot_length(self) -> None:
        src = self._tone("track.wav", 10)
        [prepared] = self.m.prefit_media([self._item(src, key="sound_track/0", fit="track", start=0.0, end=None, limit_seconds=124 / 24)],
                                         width=8, height=8, frames=124, ffmpeg=self.ffmpeg, scratch=self.dir)
        self.assertAlmostEqual(self._seconds(prepared["data"]), 124 / 24, delta=0.05)

    def test_reference_lengths_are_measured_not_trusted(self) -> None:
        short, long_ = self._tone("short.wav", 1.5), self._tone("long.wav", 16)
        a, b = self._tone("a.wav", 9), self._tone("b.wav", 7)
        for items in ([self._item(short, fit="reference")], [self._item(long_, fit="reference")],
                      [self._item(a, fit="reference"), self._item(b, key="reference_audios/1", fit="reference")]):
            with self.subTest(items=[i["path"] for i in items]), self.assertRaises(self.m.H3MediaError):
                self.m.prefit_media(items, width=8, height=8, frames=124, ffmpeg=self.ffmpeg, scratch=self.dir)

    def test_clip_sound_keeps_the_audio_stream_and_off_drops_it(self) -> None:
        clip = self.dir / "clip.mp4"
        subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=24",
                        "-f", "lavfi", "-i", "sine=f=220:d=3", "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)],
                       check=True, timeout=120)
        with_sound = self.dir / "s.mp4"
        with_sound.write_bytes(self.m.prefit_clip(clip, 320, 240, 39, cover=False, ffmpeg=self.ffmpeg, scratch=self.dir, sound=True))
        silent = self.dir / "n.mp4"
        silent.write_bytes(self.m.prefit_clip(clip, 320, 240, 39, cover=False, ffmpeg=self.ffmpeg, scratch=self.dir))
        self.assertEqual(self.m.audio_streams(with_sound, self.ffmpeg), 1)
        self.assertEqual(self.m.audio_streams(silent, self.ffmpeg), 0)
        self.assertAlmostEqual(self.m.audio_seconds(with_sound, self.ffmpeg), 39 / 24, delta=0.06)
        mute = self.dir / "mute.mp4"
        subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=24",
                        "-frames:v", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mute)], check=True, timeout=120)
        with self.assertRaises(self.m.H3MediaError):
            self.m.prefit_clip(mute, 320, 240, 22, cover=False, ffmpeg=self.ffmpeg, scratch=self.dir, sound=True)

    def test_identity_args_hash_audio_sources_and_keep_roles(self) -> None:
        args = {"reference_audios": [{"source": "C:/m/v.wav", "role": "voice_of", "subject": 1, "start": 0, "end": 9}],
                "sound_track": {"source": "C:/m/t.wav"}, "reference_video_sound": [0], "seed": 1}
        resolved = [{"key": "reference_audios/0", "path_hmac": "a" * 64, "source_sha256": "b" * 64},
                    {"key": "sound_track/0", "path_hmac": "c" * 64, "source_sha256": "d" * 64}]
        identity = self.m.identity_args(args, resolved)
        self.assertEqual(identity["reference_audios"], [{"source": {"path": "a" * 64, "sha256": "b" * 64}, "role": "voice_of", "subject": 1, "start": 0, "end": 9}])
        self.assertEqual(identity["sound_track"], {"source": {"path": "c" * 64, "sha256": "d" * 64}})
        self.assertEqual(identity["reference_video_sound"], [0])
        self.assertNotIn("C:/m", json.dumps(identity))
