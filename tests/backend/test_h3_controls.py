"""H3 Video inspector controls (lane w2-h3ctl): sampling, user LoRAs, performance, Generate x N.

The controls compile structurally into the two pinned conditioning graphs (nodes added,
removed, rewired; never a second graph); a request without them submits the graph of
70544bc byte for byte.  Live admission refuses what the engine lacks with the reason.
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
from tests.backend.helpers import load_repository_plugin_api, repository_root
from tests.backend.history_snapshot import SNAPSHOT, h3_compile

ROOT = repository_root()
GEN = ROOT / "backend" / "film-suite" / "dashboard" / "generation"
WORKFLOWS = ROOT / "workflows"
INFO = json.loads((ROOT / "tests" / "backend" / "fixtures" / "h3" / "object_info_controls_0.41.0.json").read_text(encoding="utf-8"))
FRAMES = "minimax-h3-frames-v1"
REFS = "minimax-h3-references-v1"
BASE = "70544bc"
H3_LORA = "H3-motion-style-a.safetensors"
KREA_LORA = "krea2/krea2-style-d.safetensors"


def _load(name: str, filename: str, path: Path | None = None):
    spec = importlib.util.spec_from_file_location(name, path or GEN / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def _scalars(**overrides):
    args = {"prompt": "[Shot 1] A red kite rises over a beach at dusk.", "duration_seconds": 5, "seed": 777,
            "aspect_ratio": "16:9 (Widescreen)", "megapixels": 0.5, "steps": 12, "sampler_name": "er_sde", "scheduler": "beta"}
    args.update(overrides)
    return args


def _media(module, args, target):
    plan = module.validate_args(target, args)
    ext = {"image": "png", "video": "mp4", "audio": "wav"}
    return {item["key"]: {"name": f"{'%064x' % i}.{ext[item['kind']]} [temp]", "sha256": "%064x" % i}
            for i, item in enumerate(module.media_items(plan), start=1)}


def _canon(graph) -> str:
    return json.dumps(graph, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


CASES = (
    (FRAMES, _scalars()),
    (FRAMES, _scalars(keyframes=[{"source": "C:/m/a.png", "frame": 0}, {"source": "C:/m/b.png", "frame": 61},
                                 {"source": "C:/m/c.png", "frame": 123}], camera={"move": "push_in"})),
    (REFS, _scalars(reference_images=["C:/m/r.png"], keyframes=[{"source": "C:/m/a.png", "frame": 0}])),
    (REFS, _scalars(reference_images=[f"C:/m/{i}.png" for i in range(9)], reference_videos=[f"C:/m/{i}.mp4" for i in range(3)],
                    control_video="C:/m/pose.mp4", keyframes=[{"source": "C:/m/k.png", "frame": 123}])),
)
# sha256 of the canonical submitted graph of each CASE, compiled by 70544bc (before this lane).
PINNED = (
    "1da38fd88a25b88801b390cebcc910fc1260b5dfe04d26d745bbcfee0a663bfa",
    "da93115162317ffcff14db12fb83ea6eca48e3edb509d2e46b87865a2c00e389",
    "a75e949e657f75053621035484d469d936b419ddac83c7aaab1f5e5bec1234a0",
    "ec5e9f153694e264126e9be5d0a9f98d32c2a97c9f43dc63f1368c3a288c54eb",
)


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


def _links(graph):
    for node_id, node in graph.items():
        for name, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int:
                yield node_id, name, value


def _consumers(graph, node_id):
    return sorted((nid, name) for nid, name, value in _links(graph) if value[0] == node_id)


class H3ControlsCompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h3c = _load("t_h3c_ctl", "h3_conditioning.py")
        cls.h3k = cls.h3c._h3_controls()
        cls.profiles = {t: cls.h3c.load_h3_profile(t, WORKFLOWS) for t in (FRAMES, REFS)}

    def _compile(self, target, args):
        p = self.profiles[target]
        media = _media(self.h3c, {k: v for k, v in args.items() if k not in self.h3k.CONTROL_KEYS | self.h3k.BATCH_KEYS}, target)
        return self.h3c.compile_h3_conditioning_request(graph=p.graph, manifest=p.manifest, args=args, media=media)

    def _assert_closed(self, graph) -> None:
        for node_id, name, value in _links(graph):
            self.assertIn(value[0], graph, f"{node_id}.{name}")
        for node in graph.values():
            info = INFO.get(node["class_type"])
            if info is None:
                continue
            spec = {**info["input"].get("required", {}), **info["input"].get("optional", {})}
            for name in node["inputs"]:
                self.assertIn(name.split(".")[0], spec, f"{node['class_type']}.{name}")

    def test_without_controls_the_submitted_graph_is_byte_identical_to_70544bc(self) -> None:
        # What 70544bc's h3_conditioning compiled from its own graphs and manifests, recorded once from the history
        # (fixtures/history_snapshot.v1.json), so this holds in any history.
        for (target, args), pin in zip(CASES, PINNED):
            with self.subTest(target=target, args=sorted(args)):
                before = h3_compile("70544bc5:controls", target, args)["before"]
                after = _p12_old_canvas(self, self._compile(target, args))
                self.assertEqual(json.dumps(after["graph"]), json.dumps(before["graph"]))  # same bytes, same key order
                self.assertEqual(after, before)
                self.assertEqual(hashlib.sha256(_canon(after["graph"]).encode()).hexdigest(), pin)
                self.assertNotIn("controls", after["requested"])

    def test_pinned_graphs_and_manifests_are_unchanged_and_no_second_graph_exists(self) -> None:
        for target in (FRAMES, REFS):
            for name in ("workflow-api.json", "manifest.json"):
                self.assertEqual(hashlib.sha256((WORKFLOWS / target / name).read_bytes()).hexdigest(),
                                 SNAPSHOT["h3"]["70544bc5:file_sha256"][f"{target}/{name}"], f"{target}/{name}")
        listed = SNAPSHOT["h3"]["70544bc5:workflows"]  # the workflows/ folders of 70544bc, recorded
        # The property: no second H3 graph per control combination. Other lanes add their own workflows
        # (e.g. flux3-klein-box-edit-v1), so only the minimax-h3-* directories are compared exactly.
        # minimax-h3-image-create-v1 (lane w46-c, MiniMax H3-Image) is an image model, not a second H3 video graph: named, not skipped by prefix.
        h3 = lambda names: sorted(n for n in names if n.startswith("minimax-h3-") and n != "minimax-h3-image-create-v1")
        self.assertEqual(h3(p.name for p in WORKFLOWS.iterdir() if p.is_dir()), h3(Path(p).name for p in listed))

    def test_defaults_spelled_out_compile_to_the_pinned_graph(self) -> None:
        """Every control at its pinned value changes nothing but the take facts."""
        plain = self._compile(FRAMES, _scalars())
        spelled = self._compile(FRAMES, _scalars(turbo=True, turbo_strength=0.8, recipe="native", sigma_shift_video=12.0,
                                                 sigma_shift_audio=3.0, loras=[], sparse="off", cache="none", engine="native"))
        self.assertEqual(_canon(spelled["graph"]), _canon(plain["graph"]))
        self.assertEqual(spelled["requested"]["controls"], {})

    def test_turbo_off_removes_the_turbo_lora_and_feeds_sigma_shift(self) -> None:
        for target in (FRAMES, REFS):
            with self.subTest(target=target):
                before = self._compile(target, _scalars())["graph"]
                after = self._compile(target, _scalars(turbo=False))["graph"]
                self.assertNotIn("6", after)
                self.assertEqual(set(before) - set(after), {"6"})
                moved = _consumers(before, "6")
                self.assertTrue(moved)
                for nid, name in moved:
                    self.assertEqual(after[nid]["inputs"][name], ["5", 0])
                self._assert_closed(after)

    def test_turbo_strength_and_sigma_shift_write_the_pinned_nodes(self) -> None:
        g = self._compile(REFS, _scalars(reference_images=["C:/m/r.png"], turbo_strength=0.55, sigma_shift_video=9.5,
                                         sigma_shift_audio=2.0))["graph"]
        self.assertEqual(g["6"]["inputs"]["strength_model"], 0.55)
        self.assertEqual((g["5"]["inputs"]["shift_video"], g["5"]["inputs"]["shift_audio"]), (9.5, 2.0))
        self.assertEqual(g["5"]["inputs"]["model"], ["1", 0])

    def test_sandwich_splits_the_curve_into_three_passes(self) -> None:
        g = self._compile(FRAMES, _scalars(recipe="sandwich", steps=15))["graph"]
        self.assertNotIn("14", g)
        runs = {nid: n for nid, n in g.items() if n["class_type"] == "SamplerCustomAdvanced"}
        self.assertEqual(len(runs), 3)
        splits = {nid: n for nid, n in g.items() if n["class_type"] == "SplitSigmas"}
        self.assertEqual(sorted(n["inputs"]["step"] for n in splits.values()), [3, 9])  # A 3 | B 15-3-3 | C 3
        a = next(nid for nid, n in runs.items() if n["inputs"]["noise"] == ["10", 0])
        c = next(nid for nid, n in runs.items() if n["inputs"]["latent_image"][0] in runs and n["inputs"]["latent_image"][0] != a)
        for nid in ("15", "16", "19"):
            self.assertEqual(g[nid]["inputs"]["samples"], [c, 0])
        self.assertEqual(g["12"]["inputs"]["steps"], 15)
        self._assert_closed(g)

    def test_fast_0903_upscales_between_b_and_c_and_doubles_the_canvas(self) -> None:
        out = self._compile(FRAMES, _scalars(recipe="fast_0903", steps=15))
        g = out["graph"]
        classes = sorted(n["class_type"] for n in g.values())
        self.assertEqual(classes.count("MinimaxH3LatentUpscaler3D"), 1)
        self.assertEqual(classes.count("SamplerCustomAdvanced"), 3)
        manual = next(n for n in g.values() if n["class_type"] == "ManualSigmas")
        self.assertEqual(manual["inputs"]["sigmas"], "0.9035, 0.6316, 0.3158, 0.0000")
        self.assertEqual(out["canvas"], {"width": 1728, "height": 960})  # p12-vid: 2 x the official Draft 864x480 (was 2 x 960x544)
        self._assert_closed(g)

    def test_user_loras_chain_before_sigma_shift_with_the_adaln_fix(self) -> None:
        g = self._compile(FRAMES, _scalars(loras=[{"file": H3_LORA, "strength": 0.7}, {"file": "h3/second.safetensors", "strength": 1.2}]))["graph"]
        chain = [nid for nid, n in sorted(g.items(), key=lambda kv: int(kv[0])) if n["class_type"] == "LoraLoaderModelOnly" and nid != "6"]
        self.assertEqual(len(chain), 2)
        self.assertEqual(g[chain[0]]["inputs"]["model"], ["1", 0])
        self.assertEqual(g[chain[1]]["inputs"]["model"], [chain[0], 0])
        self.assertEqual(g["5"]["inputs"]["model"], [chain[1], 0])
        self.assertEqual([g[n]["inputs"]["strength_model"] for n in chain], [0.7, 1.2])
        fix = next(nid for nid, n in g.items() if n["class_type"] == "H3AdaLNLoRAFix")
        self.assertEqual(g[fix]["inputs"], {"model": ["6", 0], "mode": "port"})
        self.assertEqual(g["12"]["inputs"]["model"], [fix, 0])
        self.assertEqual(g["13"]["inputs"]["model"], [fix, 0])
        self._assert_closed(g)

    def test_attention_sparse_and_cache_patch_the_model_in_rc2_order(self) -> None:
        expect = {
            ("comfy_kitchen", "off", "none"): ["ModelAttentionBackend"],
            ("pytorch", "off", "t8"): ["ModelAttentionBackend", "MiniMaxH3BlockCacheT8"],
            ("sage", "off", "spectrum"): ["PathchSageAttentionKJ", "MiniMaxH3MemoryEfficientSageAttentionPatch", "SpectrumApplyMiniMaxH3"],
            ("sage", "sla", "t8"): ["H3SLAAttention", "MiniMaxH3BlockCacheT8"],
            (None, "native", "none"): ["BlockSparseAttention"],
        }
        for (attention, sparse, cache), chain in expect.items():
            with self.subTest(attention=attention, sparse=sparse, cache=cache):
                args = _scalars(sparse=sparse, cache=cache, **({"attention": attention} if attention else {}))
                g = self._compile(FRAMES, args)["graph"]
                walk, node = [], g["5"]["inputs"]["model"][0]
                while node != "1":
                    walk.append(g[node]["class_type"])
                    node = g[node]["inputs"]["model"][0]
                self.assertEqual(list(reversed(walk)), chain)
                self._assert_closed(g)
        g = self._compile(FRAMES, _scalars(attention="sage", sparse="sla", sparsity=0.9))["graph"]
        sla = next(n for n in g.values() if n["class_type"] == "H3SLAAttention")["inputs"]
        self.assertEqual((sla["sparsity_ratio"], sla["dense_backend"], sla["block_size"]), (0.9, "sage:auto", "64"))
        g = self._compile(FRAMES, _scalars(sparse="native"))["graph"]
        native = next(n for n in g.values() if n["class_type"] == "BlockSparseAttention")["inputs"]
        self.assertEqual((native["selection"], native["selection.tau"]), ("sol-attn", 1.3))

    def test_shark_engine_replaces_the_native_sampler(self) -> None:
        g = self._compile(FRAMES, _scalars(engine="shark", steps=10))["graph"]
        for nid in ("10", "11", "13", "14"):
            self.assertNotIn(nid, g)
        chain = next(nid for nid, n in g.items() if n["class_type"] == "ClownsharkChainsampler_Beta")
        first = next(nid for nid, n in g.items() if n["class_type"] == "ClownsharKSampler_Beta")
        self.assertEqual(g["19"]["inputs"]["samples"], [chain, 0])
        self.assertEqual(g[first]["inputs"]["steps_to_run"], 9)
        self.assertEqual(g[first]["inputs"]["seed"], ["9", 0])
        self._assert_closed(g)

    def test_invalid_controls_are_refused_before_compile(self) -> None:
        bad = (
            {"turbo": "yes"}, {"turbo": False, "turbo_strength": 0.5}, {"turbo_strength": 3.0}, {"recipe": "custom_single"},
            {"recipe": "sandwich", "steps": 6}, {"recipe": "sandwich", "engine": "shark"}, {"sigma_shift_video": 0},
            {"loras": [{"file": "a.safetensors"}]}, {"loras": [{"file": "../x.safetensors", "strength": 1}]},
            {"loras": [{"file": "minimax_h3_turbo_v4_step600_ema_pruned_comfyui.safetensors", "strength": 1}]},
            # l130-video item 4 (VID-009 "Liste ... Add LoRA"): any number up to 64 (was 8); 65 stays refused.
            {"loras": [{"file": f"{i}.safetensors", "strength": 1} for i in range(65)]},
            {"attention": "flash"}, {"sparsity": 0.9}, {"sparse": "sla", "sparsity": 0.3}, {"sparse": "native", "attention": "sage"},
            {"cache": "both"}, {"engine": "turbo"}, {"count": 9}, {"count": 0}, {"count": True}, {"take_index": 1},
            {"count": 2, "take_index": 2},
        )
        for extra in bad:
            with self.subTest(extra=extra), self.assertRaises(self.h3c.H3ConditioningError):
                self.h3c.validate_args(FRAMES, {**_scalars(), **extra})

    def test_count_alone_never_changes_the_graph(self) -> None:
        plain = self._compile(FRAMES, _scalars())
        take = self._compile(FRAMES, _scalars(count=3, take_index=2))
        self.assertEqual(_canon(take["graph"]), _canon(plain["graph"]))


class H3ControlsHealthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h3k = _load("t_h3k_health", "h3_controls.py")

    def test_every_need_is_met_by_the_live_capture(self) -> None:
        for key, needs in self.h3k.NEEDS.items():
            for need in needs:
                with self.subTest(key=key, need=need):
                    self.assertIsNone(self.h3k.class_problem(need, INFO))

    def test_a_missing_node_makes_its_option_unavailable_with_the_reason(self) -> None:
        info = {k: v for k, v in INFO.items() if k not in ("ClownsharKSampler_Beta", "MiniMaxH3BlockCacheT8")}
        self.assertEqual(self.h3k.class_problem(("MiniMaxH3BlockCacheT8", None, None), info), "the engine has no MiniMaxH3BlockCacheT8 node")
        sage = copy.deepcopy(INFO)
        sage["PathchSageAttentionKJ"]["input"]["required"]["sage_attention"][0] = ["disabled"]
        self.assertEqual(self.h3k.class_problem(("PathchSageAttentionKJ", "sage_attention", "auto"), sage),
                         "PathchSageAttentionKJ does not offer auto")
        problems = {k: next((p for p in (self.h3k.class_problem(n, info) for n in rows) if p), None) for k, rows in self.h3k.NEEDS.items()}
        d = self.h3k.descriptor(problems)
        by = {c["id"]: c for c in d["controls"]}
        engine = {o["value"]: o for o in by["engine"]["options"]}
        self.assertEqual(engine["shark"]["state"], "unavailable")
        self.assertIn("ClownsharKSampler_Beta", engine["shark"]["reason"])
        self.assertEqual(engine["native"]["state"], "available")
        cache = {o["value"]: o for o in by["cache"]["options"]}
        self.assertEqual((cache["t8"]["state"], cache["spectrum"]["state"]), ("unavailable", "available"))

    def test_descriptor_offers_the_sections_and_marks_unproven_controls_untested(self) -> None:
        d = self.h3k.descriptor(None)
        self.assertEqual({c["section"] for c in d["controls"]}, {"sampling", "loras", "performance"})
        self.assertEqual({c["id"] for c in d["controls"]} | {"count"},
                         {"turbo", "turbo_strength", "recipe", "passes", "sigmas", "sigma_shift_video", "sigma_shift_audio", "engine", "loras",
                          "attention", "sparse", "sparsity", "cache", "count",
                          "turbo_split"})  # w46-b: passes (custom recipe), sigmas (drawn curve); l130-video: turbo_split (VID-008)
        for control in d["controls"]:
            self.assertIn(control["proof"], ("rendered", "untested"))
            for option in control.get("options", ()):
                self.assertEqual(option["state"], "unchecked")
                self.assertIn(option["evidence"]["state"], ("rendered", "untested"))
        self.assertEqual((d["count"]["min"], d["count"]["max"]), (1, 8))

    def test_evidence_entries_name_a_real_prompt(self) -> None:
        for key, proof in self.h3k.EVIDENCE.items():
            with self.subTest(key=key):
                self.assertRegex(proof["prompt_id"], r"^[0-9a-f-]{36}$")
                self.assertRegex(proof["date"], r"^2026-\d\d-\d\d$")
                self.assertGreater(proof["seconds"], 0)

    def test_item_4_renders_mark_exactly_these_controls_rendered(self) -> None:
        d = self.h3k.descriptor(None)
        by = {c["id"]: c for c in d["controls"]}
        rendered = {(c["id"], o["value"]) for c in d["controls"] for o in c.get("options", ()) if o["evidence"]["state"] == "rendered"}
        self.assertEqual(rendered, {("recipe", "sandwich"), ("attention", "sage"), ("attention", "comfy_kitchen"), ("cache", "t8")})
        self.assertEqual({cid for cid, c in by.items() if c["proof"] == "rendered"}, {"turbo", "recipe", "loras", "attention", "cache"})
        self.assertEqual({cid for cid, c in by.items() if c["proof"] == "untested"},
                         {"turbo_strength", "passes", "sigmas", "sigma_shift_video", "sigma_shift_audio", "engine", "sparse", "sparsity",
                          "turbo_split"})  # w46-b: passes, sigmas; l130-video: turbo_split (no render on record yet)
        self.assertEqual(d["count"]["proof"], "rendered")
        self.assertIn("0 of 8", self.h3k.EVIDENCE[("cache", "t8")]["note"])  # executed, no cache hit: said, not hidden

    def test_lora_family_rule(self) -> None:
        lib = _load("t_lora_library", "lora_library.py")
        fam = lambda name, base="": self.h3k.lora_family(base, name, lib.base_family)  # noqa: E731
        self.assertEqual(fam(H3_LORA), "MiniMax H3")
        self.assertEqual(fam("x.safetensors", "minimax_h3"), "MiniMax H3")
        self.assertEqual(fam(KREA_LORA), "Krea 2")
        self.assertEqual(fam("mystery.safetensors"), "mystery.safetensors")
        with self.assertRaises(self.h3k.H3ControlError):
            self.h3k.admit_loras([{"file": KREA_LORA, "strength": 1.0}], [KREA_LORA], lambda n: fam(n))
        with self.assertRaises(self.h3k.H3ControlError):
            self.h3k.admit_loras([{"file": H3_LORA, "strength": 1.0}], ["other.safetensors"], lambda n: fam(n))
        self.h3k.admit_loras([{"file": H3_LORA, "strength": 1.0}], [H3_LORA], lambda n: fam(n))


class H3ControlsIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ri = _load("t_ri_ctl", "request_identity.py")

    def _identity(self, args):
        return self.ri.build_comfy_request_identity(client_request_id="cr-1", target_id=FRAMES, args=args, key=b"k" * 32)

    def test_identity_without_controls_is_byte_stable_and_controls_change_it(self) -> None:
        plain = self._identity(_scalars())
        self.assertEqual(plain.request_json,
                         '{"approved_roots":[],"args":{"aspect_ratio":"16:9 (Widescreen)","duration_seconds":5,"megapixels":0.5,'
                         '"prompt":"[Shot 1] A red kite rises over a beach at dusk.","sampler_name":"er_sde","scheduler":"beta","seed":777,'
                         '"steps":12},"client_request_id":"cr-1","provider_id":"comfyui-local","schema":"studio.generation-request/1",'
                         '"target_id":"minimax-h3-frames-v1"}')
        seen = {plain.request_hash}
        for extra in ({"turbo": False}, {"recipe": "sandwich"}, {"loras": [{"file": H3_LORA, "strength": 0.7}]},
                      {"attention": "sage"}, {"cache": "t8"}, {"count": 2, "take_index": 1}):
            with self.subTest(extra=extra):
                identity = self._identity({**_scalars(), **extra})
                self.assertNotIn(identity.request_hash, seen)
                seen.add(identity.request_hash)
        with self.assertRaises(self.ri.RequestIdentityError):
            self._identity({**_scalars(), "loras": [{"file": H3_LORA}]})


class H3ControlsRouteTests(unittest.TestCase):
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
        Image.new("RGB", (800, 800), (10, 200, 10)).save(self.root / "mid.png")
        self.api._h3_media_upload = lambda data, filename: f"{filename} [temp]"
        self.addCleanup(setattr, self.api, "_h3_media_upload", None)
        self.client = provider_tests.LifecycleFakeClient()
        self.info = copy.deepcopy(INFO)

        async def object_info(class_type):
            return {class_type: self.info[class_type]} if class_type in self.info else {}

        self.client.object_info = object_info
        submit = self.client.submit

        async def unique_submit(prompt, *, client_id=None, extra_data=None):
            self.client.submit_result = {"prompt_id": f"comfy-p-{len(self.client.submit_bodies) + 1}", "number": 1, "node_errors": []}
            return await submit(prompt, client_id=client_id, extra_data=extra_data)

        self.client.submit = unique_submit
        for target, value in ((self.api._comfy_client_module, "ComfyUIClient"),):
            patcher = mock.patch.object(target, value, return_value=self.client)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.live = [H3_LORA, KREA_LORA]

        async def live(refresh=False):
            return list(self.live)

        for name, value in (("_image_live_loras", live), ("_h3k_lora_family", lambda n: "MiniMax H3" if "H3" in n else "Krea 2")):
            patcher = mock.patch.object(self.api, name, side_effect=value)
            patcher.start()
            self.addCleanup(patcher.stop)

        async def ready(**kwargs):
            manifest = kwargs["manifest"]
            return self.api.generation.StaticHealth(provider_id="comfyui-local", target_id=manifest["id"], state="ready_static",
                                                    checks={n: True for n in self.api.generation.contract.STATIC_HEALTH_CHECKS},
                                                    inference_tested=False)

        patcher = mock.patch.object(self.api, "_comfy_static_health", side_effect=ready)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.api._vq_stop)

    def _submit(self, args, crid, target=FRAMES, basename="take.mp4"):
        return asyncio.run(self.api.submit(self.api.SubmitRequest(
            schema="studio.generation-request/1", provider_id="comfyui-local", target_id=target, args=args,
            client_request_id=crid, save_to=str(self.out), requested_basename=basename, approved_roots=[str(self.root)])))

    def test_controls_reach_the_submitted_graph_and_the_take_facts(self) -> None:
        args = _scalars(turbo=False, attention="sage", cache="t8", loras=[{"file": H3_LORA, "strength": 0.7}])
        result = self._submit(args, "cr-ctl")
        self.assertIn("details", result, result)
        graph = self.client.submit_bodies[0]["prompt"]
        self.assertNotIn("6", graph)
        self.assertEqual({n["class_type"] for n in graph.values()} >= {"PathchSageAttentionKJ", "MiniMaxH3BlockCacheT8", "H3AdaLNLoRAFix"}, True)
        self.assertEqual(result["details"]["controls"], {"turbo": False, "attention": "sage", "cache": "t8",
                                                         "loras": [{"file": H3_LORA, "strength": 0.7}]})

    def test_live_admission_refuses_missing_nodes_unlisted_and_foreign_loras_before_the_ledger(self) -> None:
        del self.info["MiniMaxH3BlockCacheT8"]
        store = self.api._comfy_store()
        cases = ((_scalars(cache="t8"), "missing_node", "MiniMaxH3BlockCacheT8"),
                 (_scalars(loras=[{"file": "h3_unlisted.safetensors", "strength": 1.0}]), "invalid_request", "does not list"),
                 (_scalars(loras=[{"file": KREA_LORA, "strength": 1.0}]), "invalid_request", "not a MiniMax H3 LoRA"))
        with mock.patch.object(store, "create_or_get_v4", wraps=store.create_or_get_v4) as create:
            for index, (args, reason, words) in enumerate(cases):
                with self.subTest(args=sorted(args)):
                    result = self._submit(args, f"cr-refuse-{index}")
                    self.assertEqual(result.get("reason_code"), reason, result)
                    self.assertIn(words, result["error"])
            create.assert_not_called()
        self.assertEqual(self.client.submit_bodies, [])

    def _finish(self, studio_job_id: str) -> None:
        store = self.api._comfy_store()
        row = store.get_scoped(studio_job_id=studio_job_id, expected_project_id=None, field_present=True)
        store.transition_scoped(studio_job_id=studio_job_id, expected_project_id=None, allowed_from=(row.state,),
                                new_status="failed", reason_code="execution_failed")

    def test_generate_count_makes_n_takes_with_seed_plus_i_and_one_batch_id(self) -> None:
        result = self._submit(_scalars(count=3, seed=4294967295), "cr-batch")
        batch = result["batch"]
        self.assertEqual(batch["count"], 3)
        self.assertEqual([t["seed"] for t in batch["takes"]], [4294967295, 0, 1], batch)
        # One local job at a time: take 2 waits until take 1 ended; a poll of the ended take submits it.
        self.assertEqual([t["status"] for t in batch["takes"]][1:], ["waiting", "waiting"])
        self.assertEqual(len(self.client.submit_bodies), 1)
        for step in (1, 2):
            self._finish(batch["takes"][step - 1]["id"] if step == 1 else nxt)
            polled = {"details": {"target_id": FRAMES, "status": "failed", "batch": {"id": batch["id"]}}}
            asyncio.run(self.api._h3k_advance_after(polled))
            self.assertEqual(len(self.client.submit_bodies), step + 1)
            again = self._submit(_scalars(count=3, seed=4294967295), "cr-batch")  # a retry replays, never duplicates
            self.assertEqual(len(self.client.submit_bodies), step + 1)
            nxt = again["batch"]["takes"][step]["id"]
            self.assertIsNotNone(nxt)
        batch = again["batch"]
        self.assertEqual(len({t["id"] for t in batch["takes"]}), 3)
        self.assertEqual(len(self.client.submit_bodies), 3)
        self.assertEqual([b["prompt"]["9"]["inputs"]["value"] for b in self.client.submit_bodies], [4294967295, 0, 1])
        facts = [self.api._h3_public_facts(t["id"])["batch"] for t in batch["takes"]]
        self.assertEqual({f["id"] for f in facts}, {batch["id"]})
        self.assertEqual([f["index"] for f in facts], [0, 1, 2])
        rows = [self.api._comfy_store().get_scoped(studio_job_id=t["id"], expected_project_id=None, field_present=True) for t in batch["takes"]]
        self.assertEqual([r.requested_basename for r in rows], ["take.mp4", "take-take2.mp4", "take-take3.mp4"])
        # A retry replays every take; nothing is made twice.
        again = self._submit(_scalars(count=3, seed=4294967295), "cr-batch")
        self.assertEqual([t["id"] for t in again["batch"]["takes"]], [t["id"] for t in batch["takes"]])
        self.assertEqual(len(self.client.submit_bodies), 3)
        self.assertNotIn(batch["id"], self.api._H3K_PENDING)

    def test_generate_count_advances_on_its_own_without_a_page_poll(self) -> None:
        """Wave 3: a batch of 3 completes 3 takes with no /poll after the submit (the backend runs it)."""
        store = self.api._comfy_store()
        polled: list[str] = []

        async def engine_poll(request):  # the fake engine: a polled take has finished and is published
            row = store.get_scoped(studio_job_id=request.id, expected_project_id=None, field_present=True)
            polled.append(request.id)
            if not row.is_terminal:
                row = store.complete_v4_delivery(studio_job_id=row.studio_job_id, expected_project_id=None,
                                                 published_identity=hashlib.sha256(row.studio_job_id.encode()).hexdigest(),
                                                 output_sha256="e" * 64, output_bytes=1)
            return self.api._receipt_from_job(row)

        async def scenario():
            with mock.patch.object(self.api, "_poll_route", side_effect=engine_poll), \
                    mock.patch.object(self.api, "_H3K_RUNNER_POLL_SECONDS", 0.01, create=True):
                first = await self.api.submit(self.api.SubmitRequest(
                    schema="studio.generation-request/1", provider_id="comfyui-local", target_id=FRAMES, args=_scalars(count=3, seed=10),
                    client_request_id="cr-self", save_to=str(self.out), requested_basename="take.mp4", approved_roots=[str(self.root)]))
                self.assertEqual([t["status"] for t in first["batch"]["takes"]][1:], ["waiting", "waiting"])
                self.assertEqual(len(self.client.submit_bodies), 1)
                for _ in range(500):  # no page poll: only time passes
                    if self.api._H3K_PENDING.get(first["batch"]["id"]) is None and len(self.client.submit_bodies) == 3:
                        rows = [self.api._read_client_row(c) for c in ("cr-self", "cr-self:take-1", "cr-self:take-2")]
                        if all(r is not None and r.state == "ready" for r in rows):
                            return first, rows
                    await asyncio.sleep(0.02)
                self.fail(f"batch did not finish on its own: {len(self.client.submit_bodies)} submitted")

        first, rows = asyncio.run(scenario())
        self.assertEqual(len(self.client.submit_bodies), 3)
        self.assertEqual([b["prompt"]["9"]["inputs"]["value"] for b in self.client.submit_bodies], [10, 11, 12])
        self.assertEqual(len({r.studio_job_id for r in rows}), 3)
        self.assertEqual(self.api._H3K_RUNNERS, {})
        self.assertEqual(sorted(set(polled)), sorted(r.studio_job_id for r in rows))  # the backend polled every take itself

    def test_count_one_is_the_request_without_count(self) -> None:
        one = self._submit(_scalars(count=1), "cr-one")
        self.assertNotIn("batch", one)
        self._finish(one["details"]["id"])
        plain = self._submit(_scalars(), "cr-plain", basename="plain.mp4")
        self.assertIn("details", plain, plain)
        a, b = (self.api._comfy_store().get_scoped(studio_job_id=r["details"]["id"], expected_project_id=None, field_present=True)
                for r in (one, plain))
        self.assertEqual(json.loads(a.request_json)["args"], json.loads(b.request_json)["args"])
        self.assertEqual(_canon(self.client.submit_bodies[0]["prompt"]), _canon(self.client.submit_bodies[1]["prompt"]))

    def test_custom_passes_reach_the_submitted_graph_and_an_absent_pass_sampler_is_refused_before_the_ledger(self) -> None:
        self.info.update(copy.deepcopy(INFO_SAMPLING))
        passes = [{"steps": 3, "sampler": "er_sde", "noise": True}, {"steps": 3, "sampler": "lcm", "noise": False, "s_noise": 0.95, "s_noise_end": 0.9}]
        result = self._submit(_scalars(steps=6, scheduler="simple", recipe="custom", passes=passes), "cr-passes")
        self.assertIn("details", result, result)
        graph = self.client.submit_bodies[0]["prompt"]
        self.assertEqual(sorted(n["class_type"] for n in graph.values() if n["class_type"] in ("SamplerLCM", "KSamplerSelect", "SamplerCustomAdvanced")),
                         ["KSamplerSelect", "SamplerCustomAdvanced", "SamplerCustomAdvanced", "SamplerLCM"])
        self.assertEqual(result["details"]["controls"], {"recipe": "custom", "passes": passes})
        self._finish(result["details"]["id"])
        spec = self.info["KSamplerSelect"]["input"]["required"]["sampler_name"]
        spec[1]["options"] = [o for o in spec[1]["options"] if o != "er_sde"]
        store = self.api._comfy_store()
        with mock.patch.object(store, "create_or_get_v4", wraps=store.create_or_get_v4) as create:
            refused = self._submit(_scalars(steps=6, recipe="custom", passes=passes), "cr-passes-refused", basename="b.mp4")
            create.assert_not_called()
        self.assertEqual(refused.get("reason_code"), "missing_node", refused)
        self.assertIn("er_sde", refused["error"])
        self.assertEqual(len(self.client.submit_bodies), 1)

    def test_hermes_sends_custom_passes_through_its_tool_and_gets_the_pages_graph(self) -> None:
        """w46-b item 5 (HER-096, video half): continuo_h3_controls tells a stranger's agent the pass form, and one
        continuo_video_submit call through agent_tools.handlers_for compiles to the graph of the page's same args."""
        spec = importlib.util.spec_from_file_location("t_agent_tools_passes", ROOT / "backend" / "film-suite" / "agent_tools.py")
        tools = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tools)
        text = next(d for n, _m, _p, d in tools.ROUTE_TOOLS if n == "continuo_h3_controls")
        for words in ("recipe native|sandwich|fast_0903|custom", "passes [{steps, sampler, noise, s_noise?, s_noise_end?}]",
                      "add up to steps", "first pass", "at most 4"):
            self.assertIn(words, text)
        self.info.update(copy.deepcopy(INFO_SAMPLING))
        handlers = tools.handlers_for(self.api)
        read = json.loads(asyncio.run(handlers["continuo_h3_controls"]({})))
        passes_row = next(c for c in read["data"]["controls"] if c["id"] == "passes")
        self.assertIn("lcm", passes_row["samplers"])
        passes = [{"steps": 3, "sampler": "er_sde", "noise": True}, {"steps": 3, "sampler": "lcm", "noise": False}]
        args = _scalars(steps=6, scheduler="simple", recipe="custom", passes=passes)
        body = {"schema": "studio.generation-request/1", "provider_id": "comfyui-local", "target_id": FRAMES, "args": args,
                "client_request_id": "cr-hermes-passes", "save_to": str(self.out), "requested_basename": "hermes.mp4",
                "approved_roots": [str(self.root)]}
        sent = json.loads(asyncio.run(handlers["continuo_video_submit"](body)))
        self.assertTrue(sent["ok"], sent)
        self.assertEqual(sent["data"]["details"]["controls"], {"recipe": "custom", "passes": passes})
        self._finish(sent["data"]["details"]["id"])
        page = self._submit(dict(args), "cr-page-passes", basename="page.mp4")
        self.assertIn("details", page, page)
        hermes_graph, page_graph = (self.client.submit_bodies[i]["prompt"] for i in (0, 1))
        strip = lambda g: _canon({k: v for k, v in g.items() if v["class_type"] != "H3TrimAndSaveVideoWithMCtx"})  # noqa: E731 - output name differs
        self.assertEqual(strip(hermes_graph), strip(page_graph))
        refused = json.loads(asyncio.run(handlers["continuo_video_submit"]({**body, "client_request_id": "cr-hermes-bad",
                                                                            "args": {**args, "steps": 7}})))
        self.assertFalse(refused["ok"])
        # Changed by w47-r2 item 4 (cold review M2): Hermes is answered in the artist's words, no parameter name.
        self.assertIn("The passes add up to 6 steps; the shot has 7", json.dumps(refused["data"]))


    def test_the_controls_route_answers_the_schedulers_curve_to_start_from(self) -> None:
        h3k = _load("t_h3k_route_curve", "h3_controls.py")
        answer = asyncio.run(self.api.h3_controls(self.api.H3ControlsRequest(steps=12, scheduler="beta", sigma_shift_video=12.0)))
        self.assertEqual(answer["curve"], {"steps": 12, "scheduler": "beta", "sigma_shift_video": 12.0,
                                           "sigmas": h3k.sigma_curve("beta", 12, 12.0)})
        self.assertEqual(len(answer["curve"]["sigmas"]), 13)
        self.assertNotIn("curve", asyncio.run(self.api.h3_controls(self.api.H3ControlsRequest())))
        spec = importlib.util.spec_from_file_location("t_agent_tools_curve", ROOT / "backend" / "film-suite" / "agent_tools.py")
        tools = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tools)
        text = next(d for n, _m, _p, d in tools.ROUTE_TOOLS if n == "continuo_h3_controls")
        self.assertIn("sigmas [steps + 1 numbers falling from at most 1 to 0]", text)
        self.assertIn("{steps, scheduler simple|beta, sigma_shift_video?}", text)
        via = json.loads(asyncio.run(tools.handlers_for(self.api)["continuo_h3_controls"]({"steps": 12, "scheduler": "beta"})))
        self.assertEqual(via["data"]["curve"], answer["curve"])  # Hermes reads the same curve the page draws from
        half = json.loads(asyncio.run(tools.handlers_for(self.api)["continuo_h3_controls"]({"steps": 12})))
        self.assertFalse(half["ok"])
        self.assertEqual(half["data"]["expected"]["scheduler"], "simple|beta")
        with self.assertRaises(Exception):
            self.api.H3ControlsRequest(steps=12, scheduler="karras")
        self.info.update(copy.deepcopy(INFO_SAMPLING))
        curve = list(answer["curve"]["sigmas"])
        curve[6] = round((curve[5] + curve[7]) / 2, 6)  # one middle point moved, still falling
        result = self._submit(_scalars(steps=12, sigmas=curve), "cr-curve")
        self.assertIn("details", result, result)
        manual = next(n for n in self.client.submit_bodies[0]["prompt"].values() if n["class_type"] == "ManualSigmas")
        self.assertEqual(manual["inputs"]["sigmas"], ", ".join(f"{v:.6f}" for v in curve))
        self.assertEqual(result["details"]["controls"], {"sigmas": curve})

    def test_controls_route_reports_live_availability(self) -> None:
        del self.info["ClownsharKSampler_Beta"]
        answer = asyncio.run(self.api.h3_controls(self.api.H3ControlsRequest()))
        self.assertEqual(answer["engine"], "checked")
        by = {c["id"]: c for c in answer["controls"]}
        shark = next(o for o in by["engine"]["options"] if o["value"] == "shark")
        self.assertEqual(shark["state"], "unavailable")
        self.assertIn("ClownsharKSampler_Beta", shark["reason"])
        self.assertEqual(by["loras"]["files"], [H3_LORA])
        self.assertTrue(all(o["state"] == "available" for o in by["attention"]["options"]))
        self.assertEqual(by["passes"]["samplers"], INFO["KSamplerSelect"]["input"]["required"]["sampler_name"][1]["options"])  # w46-b


# --------------------------------------------------------------------------- w46-b item 1: custom passes (VID-182)
# The pass classes as ComfyUI 0.45.0 offers them: a GET-only capture of /object_info/<Class> (w46-b).
INFO_SAMPLING = json.loads((ROOT / "tests" / "backend" / "fixtures" / "h3" / "object_info_sampling_0.45.0.json").read_text(encoding="utf-8"))
PASSES_3_3 = [{"steps": 3, "sampler": "er_sde", "noise": True}, {"steps": 3, "sampler": "lcm", "noise": False}]


def _runs_in_order(graph):
    """The SamplerCustomAdvanced chain from the one fed by the empty latent to the one the decoders read."""
    runs = {nid: n for nid, n in graph.items() if n["class_type"] == "SamplerCustomAdvanced"}
    first = [nid for nid, n in runs.items() if n["inputs"]["latent_image"][0] not in runs]
    order = list(first)
    while True:
        nxt = [nid for nid, n in runs.items() if n["inputs"]["latent_image"] == [order[-1], 0]]
        if not nxt:
            return order
        order.append(nxt[0])


class H3PassesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h3c = _load("t_h3c_passes", "h3_conditioning.py")
        cls.h3k = cls.h3c._h3_controls()
        cls.profiles = {t: cls.h3c.load_h3_profile(t, WORKFLOWS) for t in (FRAMES, REFS)}

    def _compile(self, target, args):
        p = self.profiles[target]
        media = _media(self.h3c, {k: v for k, v in args.items() if k not in self.h3k.CONTROL_KEYS | self.h3k.BATCH_KEYS}, target)
        return self.h3c.compile_h3_conditioning_request(graph=p.graph, manifest=p.manifest, args=args, media=media)

    def _assert_045(self, graph) -> None:
        """Every added pass node carries exactly the inputs ComfyUI 0.45.0 declares (required ones all present)."""
        for node in graph.values():
            info = INFO_SAMPLING.get(node["class_type"])
            if info is None:
                continue
            required, optional = info["input"].get("required", {}), info["input"].get("optional", {})
            self.assertEqual(set(node["inputs"]) - set(required) - set(optional), set(), node["class_type"])
            self.assertEqual(set(required) - set(node["inputs"]), set(), node["class_type"])

    def test_three_er_sde_then_three_lcm_split_the_curve_into_two_passes(self) -> None:
        for target, extra in ((FRAMES, {}), (REFS, {"reference_images": ["C:/m/r.png"]})):
            with self.subTest(target=target):
                g = self._compile(target, _scalars(steps=6, scheduler="simple", recipe="custom", passes=PASSES_3_3, **extra))["graph"]
                self.assertNotIn("14", g)
                order = _runs_in_order(g)
                self.assertEqual(len(order), 2)
                a, b = (g[n]["inputs"] for n in order)
                split = g[a["sigmas"][0]]
                self.assertEqual((split["class_type"], split["inputs"]), ("SplitSigmas", {"sigmas": ["12", 0], "step": 3}))
                self.assertEqual(b["sigmas"], [a["sigmas"][0], 1])
                self.assertEqual([g[x["sampler"][0]]["inputs"] for x in (a, b)], [{"sampler_name": "er_sde"}, {"sampler_name": "lcm"}])
                self.assertEqual(a["noise"], ["10", 0])
                self.assertEqual(g[b["noise"][0]]["class_type"], "DisableNoise")
                self.assertEqual(b["latent_image"], [order[0], 0])
                self.assertEqual(g["12"]["inputs"]["steps"], 6)
                self.assertEqual(g["12"]["inputs"]["scheduler"], "simple")
                for nid in ("15", "16", "19"):
                    self.assertEqual(g[nid]["inputs"]["samples"], [order[1], 0])
                self.assertNotIn("11", g)  # the artist's single sampler has no consumer left in a custom run
                self._assert_closed(g)

    def _assert_closed(self, graph) -> None:
        for node_id, name, value in _links(graph):
            self.assertIn(value[0], graph, f"{node_id}.{name}")
        self._assert_045(graph)

    def test_four_passes_cascade_the_split_and_a_later_pass_may_add_noise(self) -> None:
        passes = [{"steps": 2, "sampler": "er_sde", "noise": True}, {"steps": 3, "sampler": "euler", "noise": False},
                  {"steps": 4, "sampler": "res_multistep", "noise": True}, {"steps": 3, "sampler": "lcm", "noise": False}]
        g = self._compile(FRAMES, _scalars(steps=12, recipe="custom", passes=passes))["graph"]
        order = _runs_in_order(g)
        self.assertEqual([g[g[n]["inputs"]["sampler"][0]]["inputs"]["sampler_name"] for n in order], ["er_sde", "euler", "res_multistep", "lcm"])
        self.assertEqual([g[n]["inputs"]["noise"] == ["10", 0] for n in order], [True, False, True, False])
        steps, source = [], ["12", 0]
        for n in order[:-1]:
            split = g[g[n]["inputs"]["sigmas"][0]]
            self.assertEqual(split["inputs"]["sigmas"], source)
            steps.append(split["inputs"]["step"])
            source = [g[n]["inputs"]["sigmas"][0], 1]
        self.assertEqual(g[order[-1]]["inputs"]["sigmas"], source)
        self.assertEqual(steps, [2, 3, 4])
        self._assert_closed(g)

    def test_a_pass_noise_value_compiles_to_the_samplers_own_noise_node(self) -> None:
        passes = [{"steps": 3, "sampler": "er_sde", "noise": True, "s_noise": 0.9},
                  {"steps": 3, "sampler": "lcm", "noise": False, "s_noise": 0.95, "s_noise_end": 0.9}]
        g = self._compile(FRAMES, _scalars(steps=6, scheduler="simple", recipe="custom", passes=passes))["graph"]
        a, b = (g[g[n]["inputs"]["sampler"][0]] for n in _runs_in_order(g))
        # SamplerER_SDE(ER-SDE, max_stage 3, eta 1) is what KSamplerSelect er_sde runs (nodes_custom_sampler.py:585-631,
        # k_diffusion/sampling.py:1593-1607); only s_noise differs.
        self.assertEqual((a["class_type"], a["inputs"]), ("SamplerER_SDE", {"solver_type": "ER-SDE", "max_stage": 3, "eta": 1.0, "s_noise": 0.9}))
        # SamplerLCM ramps s_noise to s_noise_end over the pass (nodes_advanced_samplers.py:89-117, sampling.py:1083-1097).
        self.assertEqual((b["class_type"], b["inputs"]), ("SamplerLCM", {"s_noise": 0.95, "s_noise_end": 0.9, "noise_clip_std": 0.0}))
        self._assert_closed(g)
        one = self._compile(FRAMES, _scalars(steps=6, recipe="custom", passes=[{"steps": 6, "sampler": "dpmpp_3m_sde_gpu", "noise": True, "s_noise": 1.1}]))["graph"]
        node = g_ = next(n for n in one.values() if n["class_type"] == "SamplerDPMPP_3M_SDE")
        self.assertEqual(node["inputs"], {"eta": 1.0, "s_noise": 1.1, "noise_device": "gpu"})
        self.assertFalse(any(n["class_type"] == "SplitSigmas" for n in one.values()))
        self._assert_closed(one)

    def test_pass_refusals_name_what_is_missing(self) -> None:
        bad = (
            ({"passes": PASSES_3_3}, "recipe custom"),
            ({"recipe": "custom"}, "passes"),
            ({"recipe": "custom", "passes": PASSES_3_3, "steps": 7}, "add up to 6 steps; steps is 7"),
            ({"recipe": "custom", "passes": [{"steps": 1, "sampler": "er_sde", "noise": True}] * 5, "steps": 5}, "at most 4"),
            ({"recipe": "custom", "passes": [{"steps": 3, "sampler": "er_sde", "noise": False}, PASSES_3_3[1]]}, "first pass"),
            ({"recipe": "custom", "passes": PASSES_3_3, "engine": "shark"}, "Native"),
            ({"recipe": "custom", "passes": [{"steps": 3, "sampler": "er_sde"}, PASSES_3_3[1]]}, "passes[0] lacks noise"),
            ({"recipe": "custom", "passes": [PASSES_3_3[0], {"steps": 3, "sampler": "lcm", "noise": False, "eta": 1}]}, "passes[1]"),
            ({"recipe": "custom", "passes": [{"steps": 0, "sampler": "er_sde", "noise": True}, {"steps": 6, "sampler": "lcm", "noise": False}]}, "passes[0].steps"),
            ({"recipe": "custom", "passes": [PASSES_3_3[0], {"steps": 3, "sampler": "LCM sampler!", "noise": False}]}, "passes[1].sampler"),
            ({"recipe": "custom", "passes": [{"steps": 3, "sampler": "euler", "noise": True, "s_noise": 0.9}, PASSES_3_3[1]]}, "er_sde"),
            ({"recipe": "custom", "passes": [{"steps": 3, "sampler": "er_sde", "noise": True, "s_noise_end": 0.9}, PASSES_3_3[1]]}, "lcm"),
            ({"recipe": "custom", "passes": [{"steps": 3, "sampler": "er_sde", "noise": True, "s_noise": 99}, PASSES_3_3[1]]}, "s_noise"),
            ({"recipe": "custom", "passes": "3 er_sde, 3 lcm"}, "passes must be a list"),
        )
        for extra, words in bad:
            with self.subTest(extra=extra):
                with self.assertRaises(self.h3c.H3ConditioningError) as caught:
                    self.h3c.validate_args(FRAMES, {**_scalars(steps=6), **extra})
                self.assertIn(words, str(caught.exception))

    def test_a_custom_run_needs_each_pass_sampler_live(self) -> None:
        passes = [{"steps": 3, "sampler": "er_sde", "noise": True}, {"steps": 3, "sampler": "lcm", "noise": False, "s_noise": 0.95, "s_noise_end": 0.9}]
        controls = self.h3k.validate_controls(FRAMES, {"recipe": "custom", "passes": passes}, 6)
        needs = self.h3k.needs(controls)
        for need in (("SplitSigmas", None, None), ("DisableNoise", None, None), ("SamplerCustomAdvanced", None, None),
                     ("KSamplerSelect", "sampler_name", "er_sde"), ("SamplerLCM", None, None)):
            self.assertIn(need, needs)
        self.assertNotIn(("KSamplerSelect", "sampler_name", "dpmpp_3m_sde_gpu"), needs)
        for need in needs:
            self.assertIsNone(self.h3k.class_problem(need, INFO_SAMPLING), need)
        info = copy.deepcopy(INFO_SAMPLING)
        spec = info["KSamplerSelect"]["input"]["required"]["sampler_name"]
        spec[1]["options"] = [o for o in spec[1]["options"] if o != "er_sde"]
        self.assertEqual(self.h3k.class_problem(("KSamplerSelect", "sampler_name", "er_sde"), info), "KSamplerSelect does not offer er_sde")
        self.assertEqual(self.h3k.class_problem(("SamplerLCM", None, None), {}), "the engine has no SamplerLCM node")

    def test_passes_are_take_facts_and_without_them_nothing_changes(self) -> None:
        out = self._compile(FRAMES, _scalars(steps=6, recipe="custom", passes=PASSES_3_3))
        self.assertEqual(out["requested"]["controls"], {"recipe": "custom", "passes": [{"steps": 3, "sampler": "er_sde", "noise": True},
                                                                                       {"steps": 3, "sampler": "lcm", "noise": False}]})
        plain = self._compile(FRAMES, _scalars(recipe="native"))
        self.assertEqual(_canon(plain["graph"]), _canon(self._compile(FRAMES, _scalars())["graph"]))

    def test_the_conditioning_module_keeps_no_second_copy_of_the_control_keys(self) -> None:
        source = (GEN / "h3_conditioning.py").read_text(encoding="utf-8")
        self.assertNotIn('"turbo_strength"', source)  # one fact, one place: h3_controls.CONTROL_KEYS | BATCH_KEYS
        for key in sorted(self.h3k.CONTROL_KEYS | self.h3k.BATCH_KEYS):
            with self.subTest(key=key):
                self.assertTrue(self.h3c._controls_requested({key: None}))
        self.assertFalse(self.h3c._controls_requested(_scalars()))

    def test_descriptor_offers_custom_and_the_pass_list(self) -> None:
        d = self.h3k.descriptor(None)
        by = {c["id"]: c for c in d["controls"]}
        self.assertIn("custom", [o["value"] for o in by["recipe"]["options"]])
        passes = by["passes"]
        self.assertEqual((passes["section"], passes["kind"], passes["max"], passes["default"]), ("sampling", "pass_list", 4, []))
        self.assertEqual(passes["state"], "unchecked")
        self.assertNotIn("samplers", passes)  # the live list only when the engine was asked
        self.assertEqual(passes["noise"], {"min": 0.0, "max": 64.0, "default": 1.0})
        self.assertIn("lcm", passes["noise_samplers"])
        self.assertEqual(passes["noise_end_samplers"], ["lcm"])
        live = self.h3k.descriptor({}, samplers=["er_sde", "lcm"])
        self.assertEqual({c["id"]: c for c in live["controls"]}["passes"]["samplers"], ["er_sde", "lcm"])


# --------------------------------------------------------------------------- w46-b item 3: the drawn noise curve (VID-181)
def _comfy_curve_reference(scheduler, steps, shift):
    """ComfyUI 0.45.0's own curve, written here from its sources (never from a recorded answer):
    comfy/model_sampling.py:289-292 time_snr_shift, :312-317,327-328 sigmas[i] = shift((i+1)/1000);
    comfy/samplers.py:645-652 simple_scheduler, :696-709 beta_scheduler (alpha = beta = 0.6, scipy.stats.beta.ppf)."""
    import numpy
    import scipy.stats

    t = (numpy.arange(1, 1001, dtype=numpy.float32) / numpy.float32(1000)) * numpy.float32(1000) / numpy.float32(1000)
    sig = (shift * t / (1 + (shift - 1) * t)).astype(numpy.float32) if shift != 1.0 else t
    if scheduler == "simple":
        ss = len(sig) / steps
        out = [float(sig[-(1 + int(x * ss))]) for x in range(steps)]
    else:
        ts = numpy.rint(scipy.stats.beta.ppf(1 - numpy.linspace(0, 1, steps, endpoint=False), 0.6, 0.6) * (len(sig) - 1))
        out, last = [], -1
        for v in ts:
            if v != last:
                out.append(float(sig[int(v)]))
            last = v
    return out + [0.0]


class H3SigmaCurveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.h3c = _load("t_h3c_sigmas", "h3_conditioning.py")
        cls.h3k = cls.h3c._h3_controls()
        cls.profiles = {t: cls.h3c.load_h3_profile(t, WORKFLOWS) for t in (FRAMES, REFS)}

    def _compile(self, target, args):
        p = self.profiles[target]
        media = _media(self.h3c, {k: v for k, v in args.items() if k not in self.h3k.CONTROL_KEYS | self.h3k.BATCH_KEYS}, target)
        return self.h3c.compile_h3_conditioning_request(graph=p.graph, manifest=p.manifest, args=args, media=media)

    def test_the_default_curve_is_comfyuis_own_for_simple_and_beta(self) -> None:
        try:
            import scipy.stats  # noqa: F401 - the reference only; the product never imports it
        except ImportError:
            self.skipTest("scipy is not installed here: the reference curve cannot be computed")
        for scheduler in ("simple", "beta"):
            for steps in (1, 2, 3, 6, 8, 12, 19, 25, 40, 60, 100):
                for shift in (12.0, 3.0, 1.0):
                    with self.subTest(scheduler=scheduler, steps=steps, shift=shift):
                        mine = self.h3k.sigma_curve(scheduler, steps, shift)
                        ref = _comfy_curve_reference(scheduler, steps, shift)
                        self.assertEqual(len(mine), len(ref))
                        for a, b in zip(mine, ref):
                            self.assertAlmostEqual(a, b, delta=2e-6)
        import re
        self.assertNotRegex((GEN / "h3_controls.py").read_text(encoding="utf-8"), re.compile(r"^\s*(import|from)\s+(scipy|numpy|torch)\b", re.M))  # scipy is not declared (plugin.yaml)

    def test_a_drawn_curve_replaces_the_scheduler_for_every_pass_as_fixed_decimals(self) -> None:
        curve = [1.0, 0.99, 0.97, 0.9, 0.5, 0.00001, 0.0]
        g = self._compile(FRAMES, _scalars(steps=6, scheduler="simple", recipe="custom", passes=PASSES_3_3, sigmas=curve))["graph"]
        manual = [nid for nid, n in g.items() if n["class_type"] == "ManualSigmas"]
        self.assertEqual(len(manual), 1)
        text = g[manual[0]]["inputs"]["sigmas"]
        self.assertEqual(text, "1.000000, 0.990000, 0.970000, 0.900000, 0.500000, 0.000010, 0.000000")
        self.assertNotRegex(text, r"[eE]")  # ManualSigmas parses [-+]?(?:\d*\.*\d+) (nodes_custom_sampler.py:1139): 1e-05 would break
        self.assertNotIn("12", g)  # nothing reads the scheduler any more
        split = next(n for n in g.values() if n["class_type"] == "SplitSigmas")
        self.assertEqual(split["inputs"]["sigmas"], [manual[0], 0])
        self._assert_closed(g)
        native = self._compile(REFS, _scalars(reference_images=["C:/m/r.png"], steps=6, sigmas=curve))["graph"]
        manual = next(nid for nid, n in native.items() if n["class_type"] == "ManualSigmas")
        self.assertEqual(native["14"]["inputs"]["sigmas"], [manual, 0])
        self._assert_closed(native)
        for recipe in ("sandwich", "fast_0903"):
            with self.subTest(recipe=recipe):
                g = self._compile(FRAMES, _scalars(steps=7, recipe=recipe, sigmas=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.25, 0.0]))["graph"]
                self.assertNotIn("12", g)
                manual = [n["inputs"]["sigmas"] for n in g.values() if n["class_type"] == "ManualSigmas"]
                self.assertIn("1.000000, 0.900000, 0.800000, 0.700000, 0.600000, 0.500000, 0.250000, 0.000000", manual)
                if recipe == "fast_0903":
                    self.assertIn(self.h3k.FAST_0903_C_SIGMAS, manual)  # its own C tail stays
                self._assert_closed(g)
        shark = self._compile(FRAMES, _scalars(steps=6, engine="shark", sigmas=curve))["graph"]
        first = next(n for n in shark.values() if n["class_type"] == "ClownsharKSampler_Beta")
        self.assertEqual(shark[first["inputs"]["sigmas"][0]]["class_type"], "ManualSigmas")

    def _assert_closed(self, graph) -> None:
        for node_id, name, value in _links(graph):
            self.assertIn(value[0], graph, f"{node_id}.{name}")

    def test_curve_refusals_name_what_is_wrong(self) -> None:
        bad = (
            ([1.0, 0.5, 0.0], "7 values (steps + 1)"),
            ([1.0, 0.9, 0.95, 0.5, 0.4, 0.2, 0.0], "fall"),
            ([1.0, 0.9, 0.8, 0.5, 0.4, 0.2, 0.1], "end at 0"),
            ([1.5, 0.9, 0.8, 0.5, 0.4, 0.2, 0.0], "at most 1"),
            ([1.0, 0.9, 0.8, "x", 0.4, 0.2, 0.0], "sigmas[3]"),
            ([1.0, 0.9, 0.8, float("nan"), 0.4, 0.2, 0.0], "sigmas[3]"),
            ("1, 0.5, 0", "a list"),
        )
        for value, words in bad:
            with self.subTest(value=value):
                with self.assertRaises(self.h3c.H3ConditioningError) as caught:
                    self.h3c.validate_args(FRAMES, {**_scalars(steps=6), "sigmas": value})
                self.assertIn(words, str(caught.exception))

    def test_a_curve_needs_manual_sigmas_live_and_is_a_take_fact(self) -> None:
        curve = [1.0, 0.95, 0.9, 0.7, 0.4, 0.1, 0.0]
        controls = self.h3k.validate_controls(FRAMES, {"sigmas": curve}, 6)
        self.assertIn(("ManualSigmas", None, None), self.h3k.needs(controls))
        self.assertIsNone(self.h3k.class_problem(("ManualSigmas", None, None), INFO_SAMPLING))
        out = self._compile(FRAMES, _scalars(steps=6, sigmas=curve))
        self.assertEqual(out["requested"]["controls"], {"sigmas": curve})
        by = {c["id"]: c for c in self.h3k.descriptor(None)["controls"]}
        self.assertEqual((by["sigmas"]["section"], by["sigmas"]["kind"], by["sigmas"]["default"]), ("sampling", "sigma_curve", None))


if __name__ == "__main__":
    unittest.main()
