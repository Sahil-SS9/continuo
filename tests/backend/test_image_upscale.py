"""Upscale with the local SeedVR2 7B (``operation: "upscale"``, lane w1-imgout).

- contract: the snapshot rebuilds byte-identically and the ledger accepts it; the graph is the
  SeedVR2 image graph (7B int8 convrot + its VAE, tile and colour settings in the nodes);
  the output size follows the nodes' own rules; tampering and bad settings are refused
- adapter: submits the snapshot's graph with the studio identity, reads its one temp output
- route on a REAL composition root with an engine that hands back an upscaled PNG: the
  result is a NEW published picture of the source's work (the Original's bytes unchanged),
  keepable, with a History row and the recipe; replay is idempotent, a changed request under
  the same id conflicts; owner 404, engine down 503, missing model 503 with the file named
- a 4x result above the old 32 MiB ledger limit is published (the limit was raised)
- the agent tool continuo_image_upscale reaches the same route
"""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib
import io
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
from fastapi import FastAPI
from PIL import Image

from tests.backend.test_image_edit import OP_SCHEMA, SCOPE, FakeEngine, Modules, _picture, _png_rgb
from tests.backend.helpers import own_name


def _basis():
    return ({"context_id": "imgctx_" + "2" * 32, "work_id": "imgwork_" + "3" * 32, "basis_kind": "draft", "revision_id": None,
             "draft_generation": 0, "basis_content_sha256": "d" * 64},
            {"mode": "current", "owner_token": "tok_abc", "expected_revision": 1})


def _module():
    api = Modules.load()
    return importlib.import_module(api._image_contract_module().__package__ + ".image_upscale")


def _intent(m, **over):
    sha = "a" * 64
    e = {"schema": m.SCHEMA, "source_job_id": "imgjob_" + "1" * 32, "source_sha256": sha, "source_size": [1024, 768],
         "image": m.upload_name(sha), "mode": "factor", "factor": 2, "long_edge": None, "tile_size": 512, "tile_overlap": 128,
         "color_correction": "lab", "model": m.MODEL_FILE, "vae": m.VAE_FILE}
    e.update(over)
    return e


class UpscaleContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ic = Modules.load()._image_contract_module()
        cls.m = _module()

    def test_snapshot_rebuilds_and_the_ledger_accepts_it(self) -> None:
        basis, policy = _basis()
        snap = self.m.build_snapshot(_intent(self.m), 42, 2048, 1536, basis, policy)
        self.assertEqual((snap["operation"], snap["target_id"]), ("upscale", "filmsuite-seedvr2-upscale-v1"))
        self.assertEqual(snap["artist_input"], {"prompt": "Upscale 2x", "seed": 42, "width": 2048, "height": 1536})
        g = snap["effective_input"]["graph"]
        self.assertEqual(g["4"], {"class_type": "UNETLoader", "inputs": {"unet_name": "seedvr2_7b_int8_convrot.safetensors", "weight_dtype": "default"}})
        self.assertEqual(g["5"]["inputs"]["vae_name"], "seedvr2_ema_vae_fp16.safetensors")
        self.assertEqual(g["2"]["inputs"]["resize_type.multiplier"], 2.0)
        self.assertEqual((g["6"]["inputs"]["tile_size"], g["9"]["inputs"]["overlap"]), (512, 128))
        self.assertEqual(g["10"]["inputs"]["color_correction_method"], "lab")
        self.assertEqual({n["class_type"] for n in g.values()}, set(self.m.CLASSES))
        self.assertEqual(self.ic.validate_snapshot(snap), self.ic.canonical_bytes(snap))
        self.assertEqual(self.ic.snapshot_target_id(snap), "filmsuite-seedvr2-upscale-v1")

    def test_output_size_follows_the_nodes(self) -> None:
        self.assertEqual(self.m.output_size((1024, 1024), "factor", 4, None), (4096, 4096))
        self.assertEqual(self.m.output_size((1023, 767), "factor", 2, None), (2046, 1534))
        self.assertEqual(self.m.output_size((1000, 600), "long_edge", None, 3000), (3000, 1800))
        self.assertEqual(self.m.output_size((600, 1001), "long_edge", None, 3000), (1798, 3000))

    def test_settings_are_checked(self) -> None:
        n = self.m.normalize_request
        self.assertEqual(n({"factor": 4}, (1024, 1024))["width"], 4096)
        long = n({"long_edge": 3000, "tile_size": 1024, "color_correction": "wavelet", "seed": 7}, (1024, 768))
        self.assertEqual((long["mode"], long["width"], long["height"], long["tile_size"]), ("long_edge", 3000, 2250, 1024))
        for bad in ({}, {"factor": 3}, {"factor": 2, "long_edge": 3000}, {"long_edge": 900}, {"long_edge": 3001},
                    {"factor": 2, "tile_size": 300}, {"factor": 2, "color_correction": "hsv"}, {"factor": True},
                    {"factor": 2, "seed": -1}):
            with self.assertRaises(self.m.UpscaleError, msg=bad):
                n(bad, (1024, 1024))
        with self.assertRaises(self.m.UpscaleError) as caught:
            n({"factor": 4}, (4096, 2048))
        self.assertEqual(caught.exception.code, "upscale_too_large")

    def test_tampering_is_refused(self) -> None:
        basis, policy = _basis()
        snap = self.m.build_snapshot(_intent(self.m), 42, 2048, 1536, basis, policy)
        for mutate in (lambda s: s["effective_input"]["graph"]["4"]["inputs"].update(unet_name="other.safetensors"),
                       lambda s: s["effective_input"]["graph"]["8"]["inputs"].update(steps=4),
                       lambda s: s["artist_input"].update(width=4096),
                       lambda s: s["effective_input"]["upscale"].update(model="other.safetensors"),
                       lambda s: s["effective_input"]["upscale"].update(image="filmsuite-upscale-" + "b" * 32 + ".png [temp]")):
            bad = copy.deepcopy(snap)
            mutate(bad)
            with self.assertRaises(self.ic.ContractError):
                self.ic.validate_snapshot(bad)

    def test_static_health_names_the_missing_model(self) -> None:
        info = {name: {"input": {"required": {}}} for name in self.m.CLASSES}
        info["UNETLoader"] = {"input": {"required": {"unet_name": [["x.safetensors"], {}]}}}
        info["VAELoader"] = {"input": {"required": {"vae_name": [[self.m.VAE_FILE], {}]}}}
        health = self.m.static_health(info)
        self.assertEqual((health["state"], health["missing_files"]), ("missing", [self.m.MODEL_FILE]))
        del info["SeedVR2Conditioning"]
        self.assertIn("SeedVR2Conditioning", self.m.static_health(info)["missing_classes"])


class UpscaleEngine(FakeEngine):
    """Answers SeedVR2 upscale graphs with an upscaled PNG of the uploaded source (bicubic stand-in)."""

    def __init__(self) -> None:
        super().__init__()
        self.temp: dict[str, bytes] = {}
        self.model_present = True

    async def object_info(self, name):
        if self.down:
            raise self._unreachable()
        from tests.backend.engine_inputs import declare_sent  # w45-s19 item 1: a real engine declares what is sent
        if name == "UNETLoader":
            # Changed by w24-models: the engine's list decides model availability (ComfyUI's view), so the stand-in also
            # lists the Krea 2 default file the setUp's source submit names, as the real engine does.
            return {name: declare_sent(name, {"input": {"required": {"unet_name": [(["seedvr2_7b_int8_convrot.safetensors"] if self.model_present else []) + ["krea2_turbo_int8_convrot.safetensors"], {}]}}})}
        if name == "VAELoader":
            return {name: declare_sent(name, {"input": {"required": {"vae_name": [["seedvr2_ema_vae_fp16.safetensors", "qwen_image_vae.safetensors"], {}]}}})}  # Changed by w24-models (as UNETLoader)
        return await super().object_info(name)

    def opener(self, request, timeout=None):
        body = request.data
        start = body.index(b'filename="') + len(b'filename="')
        name = body[start: body.index(b'"', start)].decode()
        self.temp[name] = body[body.index(b"\x89PNG"):body.rindex(b"IEND") + 8]
        return super().opener(request, timeout)

    async def history(self, pid):
        s = self._entry(pid)
        if s is None or s["graph"].get("7", {}).get("class_type") != "SeedVR2Conditioning":
            return await super().history(pid)
        g = s["graph"]
        src = Image.open(io.BytesIO(self.temp[g["1"]["inputs"]["image"][: -len(" [temp]")]])).convert("RGB")
        factor = g["2"]["inputs"].get("resize_type.multiplier")
        w, h = (round(src.width * factor), round(src.height * factor)) if factor else (0, 0)
        out = f"ComfyUI_temp_upscale_{pid}.png"
        big = src.resize((w - w % 2, h - h % 2), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        big.save(buf, "PNG", compress_level=getattr(self, "compress", 6))
        self.outputs[out] = buf.getvalue()
        return {pid: {"prompt": [1, pid, s["graph"], s["extra_data"], ["11"]],
                      "status": {"status_str": "success", "completed": True, "messages": []},
                      "outputs": {"11": {"images": [{"filename": out, "subfolder": "", "type": "temp"}]}}}}


class UpscaleAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_submit_and_poll(self) -> None:
        m = _module()
        engine = UpscaleEngine()
        engine.temp[m.upload_name("a" * 64)[: -len(" [temp]")]] = _png_rgb(_picture(64, 48))
        basis, policy = _basis()
        snap = m.build_snapshot(_intent(m, source_size=[64, 48]), 42, 128, 96, basis, policy)
        adapter = m.UpscaleAdapter(engine)
        out = await adapter.submit(image_producer_job_id="imgjob_" + "5" * 32, request_snapshot=snap, client_request_id="imgop_" + "6" * 32,
                                   request_snapshot_sha256="7" * 64)
        self.assertEqual(out["kind"], "accepted")
        self.assertEqual(engine.submits[0]["graph"], snap["effective_input"]["graph"])
        identity = engine.submits[0]["extra_data"]["studio"]
        self.assertEqual(identity["target_id"], m.TARGET_ID)
        polled = await adapter.poll(out["provider_prompt_id"], expected_identity=identity)
        self.assertEqual((polled["kind"], polled["output_identity"]["type"]), ("ready", "temp"))
        foreign = await adapter.poll(out["provider_prompt_id"], expected_identity={**identity, "image_producer_job_id": "imgjob_" + "8" * 32})
        self.assertEqual(foreign["kind"], "malformed")
        tampered = copy.deepcopy(snap); tampered["effective_input"]["graph"]["8"]["inputs"]["steps"] = 9
        self.assertEqual((await adapter.submit(image_producer_job_id="imgjob_" + "5" * 32, request_snapshot=tampered,
                                               client_request_id="imgop_" + "9" * 32))["kind"], "malformed")
        self.assertEqual(len(engine.submits), 1)


class UpscaleRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = Modules.load()
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name) / "home"
        self.composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        krea = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        self.engine = engine = UpscaleEngine()
        self.source = _picture(1024, 1024)
        source_png = self.source_png = _png_rgb(self.source)

        async def fake_submit(adapter_self, **kwargs):
            return krea.SubmitOutcome("accepted", provider_prompt_id="krea-" + secrets.token_hex(6))

        async def fake_poll(adapter_self, pid, **kwargs):
            return krea.PollOutcome("ready", "ready", output_identity={"filename": "ComfyUI_temp_src_.png", "subfolder": "", "type": "temp",
                                                                       "mime_type": "image/png", "extension": ".png"})

        class Client:
            origin = FakeEngine.origin

            def __init__(self, *a, **k):
                pass

            def __getattr__(self, name):
                return getattr(engine, name)

            async def view(self, ref):
                if ref["filename"] == "ComfyUI_temp_src_.png":
                    return source_png
                return await engine.view(ref)

        self.patches = [
            mock.patch.object(self.api, "_active_hermes_home", return_value=home),
            mock.patch.object(self.composition, "_active_hermes_home", return_value=home),
            mock.patch.object(krea.Krea2CreateAdapter, "submit", fake_submit),
            mock.patch.object(krea.Krea2CreateAdapter, "poll", fake_poll),
            mock.patch.object(client_module, "ComfyUIClient", Client),
            mock.patch.object(self.api._comfy_client_module, "ComfyUIClient", Client),
            mock.patch.object(self.api._comfy_client_module, "urlopen", engine.opener),
        ]
        for p in self.patches:
            p.start()
        self.api._UPSCALE_ENGINE_PROBE.update(until=0.0, health=None)
        self.root = self.composition.ImageFilmCompositionRoot.open()
        self.root_patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        self.root_patch.start()
        app = FastAPI(); app.include_router(self.api.router)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=120)
        sub = (await self.http.post("/projects/image-producer/submit", json={"schema": OP_SCHEMA, "kind": "image_producer_submit", "owner_scope": SCOPE,
                                                                           "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a red apple",
                                                                           "seed": 1, "width": 1024, "height": 1024})).json()
        self.source_job = sub["image_producer_job_id"]
        st = await self._status(self.source_job)
        self.assertEqual(st["state"], "published")

    async def asyncTearDown(self) -> None:
        await self.http.aclose()
        self.root_patch.stop()
        self.root.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    async def _status(self, job):
        return (await self.http.post("/projects/image-producer/status", json={"schema": OP_SCHEMA, "kind": "image_producer_status",
                                                                            "owner_scope": SCOPE, "image_producer_job_id": job})).json()

    async def _picture(self, job):
        r = (await self.http.post("/projects/image-producer/picture", json={"schema": OP_SCHEMA, "kind": "image_producer_picture",
                                                                          "owner_scope": SCOPE, "image_producer_job_id": job})).json()
        return base64.b64decode(r["data_base64"]) if "data_base64" in r else r

    def body(self, **over):
        b = {"schema": "studio.image-upscale-request/1", "owner_scope": SCOPE, "operation_id": "imgop_" + secrets.token_hex(16),
             "source": {"image_producer_job_id": self.source_job}, "factor": 2, "profile": "default"}
        b.update(over)
        return b

    async def test_upscale_makes_a_new_published_version_and_keeps_the_original(self) -> None:
        before = await self._picture(self.source_job)
        r = await self.http.post("/image/upscale", json=self.body())
        self.assertEqual(r.status_code, 200, r.text)
        ans = r.json()
        self.assertEqual((ans["width"], ans["height"], ans["replayed"]), (2048, 2048, False))
        self.assertEqual(ans["history"]["label"], "Upscale 2x · SeedVR2 7B")
        self.assertEqual(ans["upscale"]["parent_sha256"], hashlib.sha256(before).hexdigest())
        job = ans["image_producer_job_id"]
        self.assertNotEqual(job, self.source_job)
        sent = self.engine.submits[-1]["graph"]
        self.assertEqual(sent["4"]["inputs"]["unet_name"], "seedvr2_7b_int8_convrot.safetensors")
        self.assertEqual(self.engine.temp[sent["1"]["inputs"]["image"][: -len(" [temp]")]], before)
        st = await self._status(job)
        self.assertEqual(st["state"], "published", st)
        self.assertIsNone(st["render_spec"])
        big = Image.open(io.BytesIO(await self._picture(job)))
        self.assertEqual(big.size, (2048, 2048))
        self.assertEqual(await self._picture(self.source_job), before)  # the Original is untouched
        kept = (await self.http.post("/projects/image-producer/keep", json={"schema": OP_SCHEMA, "kind": "image_producer_keep",
                                                                          "owner_scope": SCOPE, "image_producer_job_id": job,
                                                                          "name": "Lighthouse 2x"})).json()
        self.assertNotIn("error", kept, kept)

    async def test_a_4x_result_above_32_mib_is_published(self) -> None:
        noisy = (np.random.default_rng(3).integers(0, 256, (1024, 1024, 3))).astype(np.uint8)
        self.source_png = _png_rgb(noisy)
        imp = (await self.http.post("/projects/image-producer/import", json={"schema": "studio.image-import-request/1", "owner_scope": SCOPE,
               "operation_id": "imgop_" + secrets.token_hex(16), "data_b64": base64.b64encode(self.source_png).decode(), "file_name": "noise.png"})).json()
        self.engine.compress = 0
        ans = (await self.http.post("/image/upscale", json=self.body(source={"image_producer_job_id": imp["image_producer_job_id"]}, factor=4))).json()
        st = await self._status(ans["image_producer_job_id"])
        self.assertEqual(st["state"], "published", st)
        data = await self._picture(ans["image_producer_job_id"])
        self.assertGreater(len(data), 33_554_432)
        self.assertEqual(Image.open(io.BytesIO(data)).size, (4096, 4096))

    async def test_replay_and_conflict(self) -> None:
        body = self.body()
        first = (await self.http.post("/image/upscale", json=body)).json()
        again = (await self.http.post("/image/upscale", json=body)).json()
        self.assertEqual((again["image_producer_job_id"], again["replayed"]), (first["image_producer_job_id"], True))
        self.assertEqual(len([s for s in self.engine.submits if "7" in s["graph"]]), 1)
        conflict = await self.http.post("/image/upscale", json={**body, "factor": 4})
        self.assertEqual((conflict.status_code, conflict.json()["error"]["code"]), (409, "idempotency_conflict"))

    async def test_refusals_are_finite(self) -> None:
        r = await self.http.post("/image/upscale", json=self.body(source={"image_producer_job_id": "imgjob_" + "0" * 32}))
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (404, "picture_unknown"))
        r = await self.http.post("/image/upscale", json=self.body(factor=3))
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "invalid_upscale"))
        r = await self.http.post("/image/upscale", json=self.body(factor=None, long_edge=20000))
        self.assertEqual(r.status_code, 422)
        r = await self.http.post("/image/upscale", json=self.body(source={"image_producer_job_id": self.source_job, "sha256": "f" * 64}))
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (409, "source_changed"))
        self.engine.model_present = False
        r = await self.http.post("/image/upscale", json=self.body())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (503, "upscale_not_ready"))
        self.assertIn("seedvr2_7b_int8_convrot.safetensors", r.json()["error"]["message"])
        self.api._UPSCALE_ENGINE_PROBE.update(until=0.0, health=None)
        self.engine.model_present, self.engine.down = True, True
        r = await self.http.post("/image/upscale", json=self.body())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (503, "comfyui_unreachable"))
        self.assertFalse([s for s in self.engine.submits if "7" in s["graph"]])

    async def test_capabilities_and_the_long_edge(self) -> None:
        caps = (await self.http.get("/image/upscale/capabilities")).json()
        self.assertEqual((caps["available"], caps["factors"], caps["model"]), (True, [2, 4], "SeedVR2 7B"))
        self.assertEqual(caps["tile_size"]["options"], [256, 512, 768, 1024])
        ans = (await self.http.post("/image/upscale", json=self.body(factor=None, long_edge=3000, color_correction="wavelet"))).json()
        self.assertEqual((ans["width"], ans["height"], ans["upscale"]["label"]), (3000, 3000, "Upscale to 3000 px"))
        g = self.engine.submits[-1]["graph"]
        self.assertEqual((g["2"]["inputs"]["resize_type"], g["2"]["inputs"]["resize_type.longer_size"]), ("scale longer dimension", 3000))
        self.assertEqual(g["10"]["inputs"]["color_correction_method"], "wavelet")


class UpscaleAgentToolTests(unittest.TestCase):
    def test_the_agent_tool_names_the_route(self) -> None:
        tools = importlib.import_module("tests.backend.helpers").repository_root() / "backend/film-suite/agent_tools.py"
        text = tools.read_text(encoding="utf-8")
        self.assertIn('("continuo_image_upscale", "POST", "/image/upscale"', text)
        self.assertIn('("continuo_image_upscale_capabilities", "GET", "/image/upscale/capabilities"', text)


if __name__ == "__main__":
    unittest.main()
