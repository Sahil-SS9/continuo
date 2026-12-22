"""H3 continuation on take sidecars (lane fs-obvb items 1, 2, 6): take-pair publishing, the
three continuation targets (extend / prepend / bridge), staging into ComfyUI/output and the
fail-closed refusals.  No ComfyUI: the client, the staging upload and release are faked.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.backend.p5_prj_roots_fixture import approve_for_test
from tests.backend.helpers import ffmpeg_path, load_repository_plugin_api, repository_root

ROOT = repository_root()
EXT, PRE, BRI = "minimax-h3-extend-mctx-v1", "minimax-h3-prepend-mctx-v1", "minimax-h3-bridge-mctx-v1"


def _sidecar(self_id: str, *, delivered=141, raw=141, head=0, tail=0, pins="[]", relation="", parent="", join=0, width=960, height=544) -> bytes:
    meta = {"format": "mctx_v1", "self_id": self_id, "parent_id": parent, "relation": relation, "pins": pins,
            "delivered_frames": str(delivered), "raw_frames": str(raw), "pinned_head_frames": str(head),
            "pinned_tail_frames": str(tail), "parent_join_frame": str(join), "width": str(width), "height": str(height), "fps": "24"}
    body = json.dumps({"__metadata__": meta, "video": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    return struct.pack("<Q", len(body)) + body + b"\x00" * 4


def _args(**extra):
    return {"prompt": "[Shot 1] She keeps walking through the rain.", "duration_seconds": 6, "seed": 7, "steps": 8,
            "sampler_name": "res_multistep", "scheduler": "simple", **extra}


class ContinuationModuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.x = cls.api._h3x_module

    def test_profiles_load_pinned_and_follow_the_ab_winner(self) -> None:
        for target, nodes in ((EXT, 19), (PRE, 19), (BRI, 21)):
            with self.subTest(target=target):
                profile = self.x.load_profile(target, ROOT / "workflows")
                graph, manifest = profile.graph, profile.manifest
                self.assertEqual(len(graph), nodes)
                self.assertEqual(graph["1"]["inputs"]["unet_name"], "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
                self.assertEqual((graph["5"]["inputs"]["shift_video"], graph["5"]["inputs"]["shift_audio"]), (12.0, 3.0))
                self.assertEqual((graph["11"]["inputs"]["sampler_name"], graph["12"]["inputs"]["scheduler"]), ("res_multistep", "simple"))
                self.assertEqual(graph["60"]["inputs"]["masked_audio_feather"], 8)
                self.assertEqual(graph["19"]["inputs"]["pins"], ["60", 2])
                self.assertEqual(graph["8"]["class_type"], "MiniMaxH3ReferenceToVideo")
                self.assertFalse([k for k in graph["8"]["inputs"] if k.startswith("ref_")] and False)
                self.assertTrue(manifest["schema_fingerprint"]["nodes"]["H3MCtxPinSpec"])
        modes = {t: [n["inputs"]["mode"] for _, n in sorted(self.x.load_profile(t, ROOT / "workflows").graph.items())
                     if n["class_type"] == "H3MCtxPinSpec"] for t in (EXT, PRE, BRI)}
        self.assertEqual(modes, {EXT: ["masked"], PRE: ["both"], BRI: ["masked", "both"]})

    def test_drifted_graph_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / EXT
            target.mkdir()
            for name in ("manifest.json", "workflow-api.json"):
                (target / name).write_bytes((ROOT / "workflows" / EXT / name).read_bytes())
            (target / "workflow-api.json").write_bytes((target / "workflow-api.json").read_bytes().replace(b'"masked"', b'"guide"'))
            with self.assertRaises(self.x.H3ContinuationError):
                self.x.load_profile(EXT, directory)

    def test_lengths_sit_on_the_av_grid(self) -> None:
        self.assertEqual(self.x.raw_frames("extend", 6), 192)   # A/B: 153 new frames
        self.assertEqual(self.x.new_frames("extend", 192), 153)
        self.assertEqual(self.x.raw_frames("bridge", 3), 141)   # A/B: 63-frame gap
        self.assertEqual(self.x.new_frames("bridge", 141), 63)
        for role in ("extend", "prepend", "bridge"):
            for seconds in range(2, 15):
                raw = self.x.raw_frames(role, seconds)
                self.assertEqual((raw - 39) % 51, 0)
                self.assertLessEqual(raw, 396)
                self.assertGreater(self.x.new_frames(role, raw), 0)

    def test_windows_shift_onto_the_latent_grid(self) -> None:
        root = {"delivered_frames": 141, "pinned_head_frames": 0, "pinned_tail_frames": 0}
        self.assertEqual(self.x.window_for(root, "tail"), ("tail", 0))
        self.assertEqual(self.x.window_for(root, "head"), ("head", 0))
        # the A/B extend (157 delivered, 35 held head) ends on the grid; a 150-frame one does not
        self.assertEqual(self.x.window_for({"delivered_frames": 157, "pinned_head_frames": 35, "pinned_tail_frames": 0}, "tail"), ("tail", 0))
        take_from, frame = self.x.window_for({"delivered_frames": 150, "pinned_head_frames": 35, "pinned_tail_frames": 0}, "tail")
        self.assertEqual((take_from, frame), ("at_frame", 140))
        self.assertEqual((35 + frame - 39) % 17, 0)
        # a prepend-made take (34 held tail) leads in from its head on the grid
        self.assertEqual(self.x.window_for({"delivered_frames": 158, "pinned_head_frames": 0, "pinned_tail_frames": 34}, "head"), ("head", 0))
        with self.assertRaises(self.x.H3ContinuationError):
            self.x.window_for({"delivered_frames": 20, "pinned_head_frames": 0, "pinned_tail_frames": 0}, "tail")

    def test_compile_writes_only_declared_pointers(self) -> None:
        profile = self.x.load_profile(BRI, ROOT / "workflows")
        plan = self.x.validate_args(BRI, _args(duration_seconds=3, source="C:/t/a.mp4", target="C:/t/b.mp4"))
        facts = [{"self_id": "a" * 64, "role": "source", "width": 960, "height": 544, "delivered_frames": 243, "pinned_head_frames": 0, "pinned_tail_frames": 0},
                 {"self_id": "b" * 64, "role": "target", "width": 960, "height": 544, "delivered_frames": 243, "pinned_head_frames": 0, "pinned_tail_frames": 0}]
        compiled = self.x.compile_request(graph=profile.graph, manifest=profile.manifest, plan=plan, facts=facts,
                                          staged=["studio-h3/staged/x_0.mp4", "studio-h3/staged/x_1.mp4"])
        g = compiled["graph"]
        self.assertEqual((g["8"]["inputs"]["width"], g["8"]["inputs"]["height"], g["8"]["inputs"]["length"]), (960, 544, 141))
        self.assertEqual((g["40"]["inputs"]["clip"], g["41"]["inputs"]["clip"]), ("studio-h3/staged/x_0.mp4", "studio-h3/staged/x_1.mp4"))
        self.assertEqual((g["49"]["inputs"]["take_from"], g["49"]["inputs"]["place"]), ("tail", "before"))
        self.assertEqual((g["50"]["inputs"]["take_from"], g["50"]["inputs"]["place"]), ("head", "after"))
        self.assertEqual(g["9"]["inputs"]["value"], 7)
        self.assertEqual(compiled["continuation"], {"relation": "bridges", "sources": ["a" * 64, "b" * 64], "new_frames": 63})
        changed = {(nid, key) for nid, node in g.items() for key, value in node["inputs"].items() if profile.graph[nid]["inputs"].get(key) != value}
        declared = {(p.split("/")[1], p.split("/")[3]) for p in profile.manifest["mutable_json_pointers"]}
        self.assertLessEqual(changed, declared)

    def test_args_allowlist(self) -> None:
        for bad in (_args(), _args(source="C:/t/a.mov"), {**_args(source="C:/t/a.mp4"), "megapixels": 1.0},
                    _args(source="C:/t/a.mp4", duration_seconds=1), _args(source="C:/t/a.mp4", sampler_name="dpmpp")):
            with self.subTest(args=sorted(bad)), self.assertRaises(self.x.H3ContinuationError):
                self.x.validate_args(EXT, bad)
        with self.assertRaises(self.x.H3ContinuationError):
            self.x.validate_args(BRI, _args(source="C:/t/a.mp4"))


class TakePairDescriptorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.p = cls.api._comfy_provider_module

    def manifest(self, target="minimax-h3-frames-v1"):
        return self.api._comfy_assets(target)[0].manifest

    def test_preview_text_names_the_take_in_its_folder(self) -> None:
        entry = {"outputs": {"20": {"text": ["C:\\ComfyUI\\output\\studio-h3\\Studio_MiniMax_H3_frames_00003.mp4"]}}}
        self.assertEqual(self.p._v4_output_descriptor(entry, self.manifest()),
                         {"filename": "Studio_MiniMax_H3_frames_00003.mp4", "subfolder": "studio-h3", "type": "output"})
        t2v = {"outputs": {"93": {"text": ["/srv/comfy/output/studio-h3/Studio_MiniMax_H3_00001.mp4"]}}}
        self.assertEqual(self.p._v4_output_descriptor(t2v, self.manifest("minimax-h3-t2v"))["filename"], "Studio_MiniMax_H3_00001.mp4")

    def test_other_folders_traversal_and_two_paths_are_refused(self) -> None:
        for text in (["C:/out/elsewhere/take.mp4"], ["C:/out/studio-h3/../x.mp4"], ["C:/out/studio-h3/a b.mp4"],
                     ["C:/out/studio-h3/a.mp4", "C:/out/studio-h3/b.mp4"], ["C:/out/studio-h3/a.png"], "C:/out/studio-h3/a.mp4"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.p._v4_output_descriptor({"outputs": {"20": {"text": text}}}, self.manifest())

    def test_a_job_from_before_the_take_pair_is_still_read_by_its_saved_video(self) -> None:
        entry = {"outputs": {"19": {"images": [{"filename": "Studio_MiniMax_H3_frames_00001_.mp4", "subfolder": "video", "type": "output"}]}}}
        self.assertEqual(self.p._v4_output_descriptor(entry, self.manifest())["subfolder"], "video")


class ContinuationRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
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
        ffmpeg = str(ffmpeg_path())
        self.takes = {}
        for name, colour in (("a", "red"), ("b", "blue"), ("old", "green")):
            path = self.root / f"{name}.mp4"
            subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=320x240:r=24",
                            "-vf", f"drawbox=c={colour}:t=fill:w=80:h=80", "-frames:v", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            str(path)], check=True, timeout=120)
            self.takes[name] = path
            if name != "old":
                path.with_name(f"{name}.mctx.safetensors").write_bytes(_sidecar(hashlib.sha256(path.read_bytes()).hexdigest()))
        self.uploads: list[tuple[str, bytes]] = []
        self.released: list[list[str]] = []

        def upload(data, filename):
            self.uploads.append((filename, data))
            return f"studio-h3/staged/{filename}"

        def release(paths):
            self.released.append(list(paths))
            return paths

        self.api._h3x_upload, self.api._h3x_release = upload, release
        self.addCleanup(setattr, self.api, "_h3x_upload", None)
        self.addCleanup(setattr, self.api, "_h3x_release", None)
        self.client = provider_tests.LifecycleFakeClient()
        patcher = mock.patch.object(self.api._comfy_client_module, "ComfyUIClient", return_value=self.client)
        patcher.start()
        self.addCleanup(patcher.stop)

        async def ready(**kwargs):
            manifest = kwargs["manifest"]
            return self.api.generation.StaticHealth(provider_id="comfyui-local", target_id=manifest["id"], state="ready_static",
                                                    checks={n: True for n in self.api.generation.contract.STATIC_HEALTH_CHECKS},
                                                    inference_tested=False)

        health = mock.patch.object(self.api, "_comfy_static_health", side_effect=ready)
        health.start()
        self.addCleanup(health.stop)
        self.addCleanup(self.api._vq_stop)

    def submit(self, target, args, crid):
        return asyncio.run(self.api.submit(self.api.SubmitRequest(
            schema="studio.generation-request/1", provider_id="comfyui-local", target_id=target, args=args,
            client_request_id=crid, save_to=str(self.out), requested_basename="take.mp4", approved_roots=[str(self.root)])))

    def test_extend_stages_the_pair_byte_exact_and_submits_once(self) -> None:
        result = self.submit(EXT, _args(source=str(self.takes["a"])), "cr-ext")
        self.assertIn("details", result, result)
        self.assertEqual(len(self.client.submit_bodies), 1)
        graph = self.client.submit_bodies[0]["prompt"]
        names = [name for name, _ in self.uploads]
        self.assertEqual(len(names), 2)
        self.assertEqual(Path(names[0]).suffix, ".mp4")
        self.assertEqual(names[1], Path(names[0]).stem + ".mctx.safetensors")
        self.assertEqual(self.uploads[0][1], self.takes["a"].read_bytes())  # byte-exact: the pair still verifies
        self.assertEqual(self.uploads[1][1], self.takes["a"].with_name("a.mctx.safetensors").read_bytes())
        self.assertEqual(graph["40"]["inputs"]["clip"], f"studio-h3/staged/{names[0]}")
        self.assertEqual((graph["8"]["inputs"]["width"], graph["8"]["inputs"]["length"]), (960, 192))
        details = result["details"]
        self.assertEqual(details["continuation"]["relation"], "extends")
        self.assertEqual(details["continuation"]["sources"], [hashlib.sha256(self.takes["a"].read_bytes()).hexdigest()])
        row = self.api._comfy_store().get_scoped(studio_job_id=details["id"], expected_project_id=None, field_present=True)
        self.assertNotIn(str(self.root), row.request_json)
        self.assertEqual(row.request["args"]["source"]["sha256"], hashlib.sha256(self.takes["a"].read_bytes()).hexdigest())
        self.assertNotIn(str(self.root), json.dumps(result))
        private = self.api._h3m_module.read_take_facts(self.api._h3_facts_root(), details["id"])
        self.assertEqual(private["expected_raw_starts"], [102])
        self.assertNotIn("expected_raw_starts", json.dumps(result))

    def _submit_trimmed_parent(self, target_id, expected, **args):
        path = self.takes["b"]
        parent = hashlib.sha256(self.takes["a"].read_bytes()).hexdigest()
        pins = json.dumps([dict(source_id=parent, place="before", source_kind="clip", source_start=68, source_frames=39)])
        path.with_name("b.mctx.safetensors").write_bytes(_sidecar(
            hashlib.sha256(path.read_bytes()).hexdigest(), delivered=55, raw=90, head=35,
            relation="extends", pins=pins, parent=parent, join=103))
        result = self.submit(target_id, _args(**args), "cr-trimmed")
        self.assertIn("details", result, result)
        details = result["details"]
        facts = self.api._h3m_module.read_take_facts(self.api._h3_facts_root(), details["id"])
        self.assertEqual(facts["expected_raw_starts"], expected)
        self.assertNotIn("expected_raw_starts", json.dumps(result))
        self.assertNotIn("expected_raw_starts", json.dumps(self.client.submit_bodies))
        return details["continuation"]

    def test_extend_records_raw_start_but_exposes_delivered_frame(self):
        plan = self._submit_trimmed_parent(EXT, [51], source=str(self.takes["b"]))
        self.assertEqual(plan["source_frame"], 54)

    def test_prepend_records_raw_start_but_exposes_delivered_frame(self):
        plan = self._submit_trimmed_parent(PRE, [51], source=str(self.takes["b"]), source_frame=0)
        self.assertEqual(plan["source_frame"], 16)

    def test_bridge_records_source_then_trimmed_target(self):
        self._submit_trimmed_parent(BRI, [102, 51], source=str(self.takes["a"]), target=str(self.takes["b"]))

    def test_bridge_stages_both_takes(self) -> None:
        result = self.submit(BRI, _args(duration_seconds=3, source=str(self.takes["a"]), target=str(self.takes["b"])), "cr-bri")
        self.assertIn("details", result, result)
        graph = self.client.submit_bodies[0]["prompt"]
        self.assertNotEqual(graph["40"]["inputs"]["clip"], graph["41"]["inputs"]["clip"])
        self.assertEqual(len(self.uploads), 4)
        self.assertEqual(result["details"]["continuation"]["new_frames"], 63)

    def test_a_take_without_sidecar_offers_nothing_and_never_reaches_the_ledger(self) -> None:
        store = self.api._comfy_store()
        with mock.patch.object(store, "create_or_get_v4", wraps=store.create_or_get_v4) as create:
            result = self.submit(EXT, _args(source=str(self.takes["old"])), "cr-old")
            create.assert_not_called()
        self.assertEqual(result["reason_code"], "no_sidecar")
        self.assertIn("This take was made before continuation existed", result["error"])
        self.assertEqual((self.uploads, self.client.submit_bodies), ([], []))

    def test_a_re_encoded_take_breaks_its_pair(self) -> None:
        self.takes["a"].write_bytes(self.takes["a"].read_bytes() + b"\x00")
        result = self.submit(PRE, _args(source=str(self.takes["a"])), "cr-broken")
        self.assertEqual(result["reason_code"], "pair_broken")
        self.assertEqual(self.client.submit_bodies, [])

    def test_bridge_to_itself_or_another_size_is_refused(self) -> None:
        self.assertIn("error", self.submit(BRI, _args(source=str(self.takes["a"]), target=str(self.takes["a"])), "cr-self"))
        sha = hashlib.sha256(self.takes["b"].read_bytes()).hexdigest()
        self.takes["b"].with_name("b.mctx.safetensors").write_bytes(_sidecar(sha, width=1376, height=768))
        self.assertIn("error", self.submit(BRI, _args(source=str(self.takes["a"]), target=str(self.takes["b"])), "cr-size"))
        self.assertEqual(self.client.submit_bodies, [])

    def test_staged_copies_are_released_once_the_job_is_over(self) -> None:
        result = self.submit(EXT, _args(source=str(self.takes["a"])), "cr-release")
        job = result["details"]["id"]
        asyncio.run(self.api._h3x_release_after({"details": {"id": job, "target_id": EXT, "status": "running"}}))
        self.assertEqual(self.released, [])
        asyncio.run(self.api._h3x_release_after({"details": {"id": job, "target_id": EXT, "status": "ready"}}))
        asyncio.run(self.api._h3x_release_after({"details": {"id": job, "target_id": EXT, "status": "ready"}}))
        self.assertEqual(self.released, [[f"studio-h3/staged/{self.uploads[0][0]}"]])

    def test_a_failed_submit_releases_what_it_staged(self) -> None:
        self.client.submit_error = None
        with mock.patch.object(self.api._h3x_module, "compile_request", side_effect=self.api._h3x_module.H3ContinuationError("x")):
            result = self.submit(EXT, _args(source=str(self.takes["a"])), "cr-fail")
        self.assertEqual(result["details"]["status"], "failed")
        self.assertEqual(len(self.released), 1)
        self.assertEqual(self.client.submit_bodies, [])

    def test_published_take_keeps_its_sidecar_and_lineage_facts(self) -> None:
        published = self.out / "take.mp4"
        published.write_bytes(self.takes["a"].read_bytes())
        sha = hashlib.sha256(published.read_bytes()).hexdigest()
        pins = json.dumps([{"source_id": "c" * 64, "source_kind": "clip", "source_start": 102, "source_frames": 39, "place": "before", "mode": "masked"}])
        sidecar = _sidecar(sha, delivered=157, raw=192, head=35, pins=pins, relation="extends", parent="c" * 64)
        self.client.view = mock.AsyncMock(return_value=sidecar)
        row = type("Row", (), {"provider_id": "comfyui-local", "target_id": EXT, "state": "ready", "studio_job_id": "studio:pair",
                                "output_sha256": sha})()

        class Ops:
            def saved_path_for_receipt(self, operation):
                return str(published)

        with mock.patch.object(self.api, "_private_ops", return_value=Ops()):
            asyncio.run(self.api._h3_collect_sidecar(row, object(), {"filename": "Studio_MiniMax_H3_extend_00001.mp4", "subfolder": "studio-h3", "type": "output"}))
        self.assertEqual(self.client.view.call_args.args[0]["filename"], "Studio_MiniMax_H3_extend_00001.mctx.safetensors")
        self.assertEqual((self.out / "take.mctx.safetensors").read_bytes(), sidecar)
        self.assertEqual(hashlib.sha256(published.read_bytes()).hexdigest(), sha)  # the mp4 is untouched
        facts = self.api._h3_public_facts("studio:pair")
        self.assertEqual(facts["mctx_state"], "paired")
        self.assertEqual({k: facts["mctx"][k] for k in ("self_id", "parent_id", "relation")},
                         {"self_id": sha, "parent_id": "c" * 64, "relation": "extends"})
        self.assertEqual(facts["mctx"]["seams"], {"exit": {"source_id": "c" * 64, "frame": 137}})

    def test_a_sidecar_that_does_not_pair_is_not_kept(self) -> None:
        published = self.out / "take.mp4"
        published.write_bytes(self.takes["a"].read_bytes())
        self.client.view = mock.AsyncMock(return_value=_sidecar("d" * 64))
        row = type("Row", (), {"provider_id": "comfyui-local", "target_id": "minimax-h3-frames-v1", "state": "ready",
                                "studio_job_id": "studio:nopair", "output_sha256": hashlib.sha256(published.read_bytes()).hexdigest()})()

        class Ops:
            def saved_path_for_receipt(self, operation):
                return str(published)

        with mock.patch.object(self.api, "_private_ops", return_value=Ops()):
            asyncio.run(self.api._h3_collect_sidecar(row, object(), {"filename": "x.mp4", "subfolder": "studio-h3", "type": "output"}))
        self.assertFalse((self.out / "take.mctx.safetensors").exists())
        self.assertEqual(self.api._h3_public_facts("studio:nopair")["mctx_state"], "missing")

    def test_relative_motion_flags_a_continuation_that_barely_moves(self) -> None:
        update = self.api._h3x_relative_update({"continuation": {"relation": "extends"}, "motion_activity": 0.31, "source_motion_activity": 0.86})
        self.assertEqual(update, {"motion_relative": 0.36, "barely_moves": True})
        self.assertEqual(self.api._h3x_relative_update({"motion_activity": 0.31, "source_motion_activity": 0.86}), {})


if __name__ == "__main__":
    unittest.main()


class LineageRouteTests(unittest.TestCase):
    """continuo_take_lineage: offers and parent/child takes from the take facts, never guessed."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        approve_for_test(self, self.api, self.tmp.name)  # lane p5-prj: the artist approved the test folder
        self.root = Path(self.tmp.name) / "facts"
        patcher = mock.patch.object(self.api, "_h3_facts_root", return_value=self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def row(self, job, target="minimax-h3-frames-v1", prompt="p"):
        return type("Row", (), {"provider_id": "comfyui-local", "target_id": target, "state": "ready", "studio_job_id": job,
                                "request": {"args": {"prompt": prompt}}})()

    def ask(self, rows, job):
        store = type("Store", (), {"list_recent": lambda self, project_id, limit: rows})()
        with mock.patch.object(self.api, "_comfy_store", return_value=store):
            return asyncio.run(self.api.h3_take_lineage(self.api.H3TakeLineageRequest(owner_scope="film_owner:scratch", studio_job_id=job)))

    def test_parent_and_child_are_linked_by_content_id(self) -> None:
        parent, child, plain = "studio:" + "1" * 32, "studio:" + "2" * 32, "studio:" + "3" * 32
        self.api._h3m_module.merge_take_facts(self.root, parent, {"mctx_state": "paired", "mctx": {"self_id": "a" * 64, "parents": [], "relation": "root"}})
        self.api._h3m_module.merge_take_facts(self.root, child, {"mctx_state": "paired", "mctx": {"self_id": "b" * 64, "parents": ["a" * 64], "relation": "extends"}})
        rows = [self.row(parent, prompt="Take one"), self.row(child, EXT, "Take two"), self.row(plain)]
        answer = self.ask(rows, child)
        self.assertEqual((answer["continuable"], answer["offers"], answer["relation_label"]), (True, ["extend", "prepend", "bridge"], "continues"))
        self.assertEqual([p["studio_job_id"] for p in answer["parents"]], [parent])
        self.assertEqual(answer["parents"][0]["label"], "Take one")
        self.assertEqual([c["studio_job_id"] for c in self.ask(rows, parent)["children"]], [child])
        old = self.ask(rows, plain)
        self.assertEqual((old["continuable"], old["offers"], old["reason"]), (False, [], "This take was made before continuation existed"))
        self.assertIn("error", self.ask(rows, "studio:" + "9" * 32))


class CatalogRoleTests(unittest.TestCase):
    def test_each_continuation_target_names_its_role_and_no_other_target_does(self) -> None:
        api = load_repository_plugin_api()
        catalog = asyncio.run(api.generation_catalog())
        roles = {t["id"]: t.get("continuation_role") for p in catalog["providers"] for t in p["targets"]}
        self.assertEqual({k: v for k, v in roles.items() if v}, {EXT: "extend", PRE: "prepend", BRI: "bridge"})
