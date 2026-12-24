"""A picture the Suite composed becomes a picture of the ledger (``operation: "compose"``).

- contract: the compose snapshot rebuilds byte-identically, the ledger accepts it,
  tampering (pixels hash, graph, size, recipe) is refused, Krea create is untouched
- adapter: submits exactly LoadImage -> PreviewImage with the studio identity,
  reads its one temp output, refuses foreign correlation
- route on a REAL composition root with an engine that hands the uploaded PNG back
  (as the real engine does, measured pixel-identical): the composed picture is
  published, readable through the picture route byte-identically, keepable as a
  version of the source's work, editable as a source, shows in Recent; owner 404,
  bad PNG / hash mismatch 422, engine down 503, replay idempotent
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

from tests.backend.test_image_edit import OP_SCHEMA, SCOPE, FakeEngine, Modules, _disc_mask, _picture, _png_l, _png_rgb
from tests.backend.helpers import own_name


def _basis():
    return ({"context_id": "imgctx_" + "2" * 32, "work_id": "imgwork_" + "3" * 32, "basis_kind": "draft", "revision_id": None,
             "draft_generation": 0, "basis_content_sha256": "d" * 64},
            {"mode": "current", "owner_token": "tok_abc", "expected_revision": 1})


class ComposeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        api = Modules.load()
        cls.ic = api._image_contract_module()
        cls.m = importlib.import_module(cls.ic.__package__ + ".image_compose")

    def _compose(self, **over):
        sha = "a" * 64
        c = {"schema": self.m.SCHEMA, "kind": "accept", "source_job_id": "imgjob_" + "1" * 32, "picture_sha256": sha,
             "image": self.m.upload_name(sha), "recipe": {"layers": [{"op": "fill", "edit_id": "imgedit_" + "4" * 32}]}}
        c.update(over)
        return c

    def test_snapshot_rebuilds_byte_identically_and_ledger_accepts_it(self) -> None:
        basis, policy = _basis()
        snap = self.m.build_snapshot(self._compose(), 1280, 720, basis, policy)
        self.assertEqual((snap["operation"], snap["target_id"]), ("compose", "filmsuite-compose-v1"))
        self.assertEqual(snap["artist_input"], {"prompt": "Accepted edit", "seed": 0, "width": 1280, "height": 720})
        self.assertEqual(snap["effective_input"]["graph"]["1"], {"class_type": "LoadImage", "inputs": {"image": self.m.upload_name("a" * 64)}})
        raw = self.ic.validate_snapshot(copy.deepcopy(snap))
        self.assertEqual(raw, self.ic.canonical_bytes(snap))
        self.assertEqual(self.ic.snapshot_target_id(snap), "filmsuite-compose-v1")
        expand = self.m.build_snapshot(self._compose(kind="expand"), 1600, 900, basis, policy)
        self.assertEqual(expand["artist_input"]["prompt"], "Expanded picture")

    def test_tampering_is_refused(self) -> None:
        basis, policy = _basis()
        snap = self.m.build_snapshot(self._compose(), 1280, 720, basis, policy)
        for path, value in ((("effective_input", "graph", "1", "inputs", "image"), "evil.png [temp]"),
                            (("effective_input", "compose", "picture_sha256"), "b" * 64),
                            (("artist_input", "prompt"), "something else"),
                            (("api_graph_sha256",), "0" * 64)):
            bad = copy.deepcopy(snap)
            node = bad
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.assertRaises(self.ic.ContractError, msg=str(path)):
                self.ic.validate_snapshot(bad)
        for bad in (self._compose(kind="restyle"), self._compose(image="other.png [temp]"), self._compose(source_job_id="x"),
                    self._compose(recipe={"x": "y" * 5000}), {**self._compose(), "extra": 1}):
            with self.assertRaises(self.m.ComposeError):
                self.m.build_snapshot(bad, 1280, 720, basis, policy)
        with self.assertRaises(self.m.ComposeError):
            self.m.build_snapshot(self._compose(), 8, 720, basis, policy)

    def test_create_snapshot_is_unchanged(self) -> None:
        basis, policy = _basis()
        snap = self.ic.build_snapshot("a red apple", 1, 1024, 1024, basis, policy)
        self.assertEqual(self.ic.snapshot_target_id(snap), "krea2-turbo-t2i-create")
        self.ic.validate_snapshot(snap)


class PassthroughEngine(FakeEngine):
    """Hands the uploaded PNG back on node 2 for compose graphs (the real engine does, pixel-identical)."""

    def __init__(self) -> None:
        super().__init__()
        self.temp: dict[str, bytes] = {}

    def opener(self, request, timeout=None):
        body = request.data
        start = body.index(b'filename="') + len(b'filename="')
        name = body[start: body.index(b'"', start)].decode()
        png = body[body.index(b"\x89PNG"):body.rindex(b"IEND") + 8]
        self.temp[name] = png
        return super().opener(request, timeout)

    async def history(self, pid):
        s = self._entry(pid)
        if s is None or "2" not in s["graph"] or s["graph"]["2"].get("class_type") != "PreviewImage":
            return await super().history(pid)
        name = s["graph"]["1"]["inputs"]["image"][: -len(" [temp]")]
        out = f"ComfyUI_temp_compose_{pid}.png"
        self.outputs[out] = self.temp[name]
        return {pid: {"prompt": [1, pid, s["graph"], s["extra_data"], ["2"]],
                      "status": {"status_str": "success", "completed": True, "messages": []},
                      "outputs": {"2": {"images": [{"filename": out, "subfolder": "", "type": "temp"}]}}}}


class ComposeAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_submit_and_poll(self) -> None:
        api = Modules.load()
        ic = api._image_contract_module()
        m = importlib.import_module(ic.__package__ + ".image_compose")
        engine = PassthroughEngine()
        sha = hashlib.sha256(b"x").hexdigest()
        engine.temp[m.upload_name(sha)[: -len(" [temp]")]] = b"png"
        basis, policy = _basis()
        snap = m.build_snapshot({"schema": m.SCHEMA, "kind": "accept", "source_job_id": "imgjob_" + "1" * 32, "picture_sha256": sha,
                                 "image": m.upload_name(sha), "recipe": {}}, 64, 64, basis, policy)
        adapter = m.ComposeAdapter(engine)
        out = await adapter.submit(image_producer_job_id="imgjob_" + "5" * 32, request_snapshot=snap, client_request_id="imgop_" + "6" * 32,
                                   request_snapshot_sha256="7" * 64)
        self.assertEqual(out["kind"], "accepted")
        sent = engine.submits[0]
        self.assertEqual(sent["graph"], m.graph(m.upload_name(sha)))
        identity = sent["extra_data"]["studio"]
        self.assertEqual(identity["target_id"], "filmsuite-compose-v1")
        polled = await adapter.poll(out["provider_prompt_id"], expected_identity=identity)
        self.assertEqual(polled["kind"], "ready")
        self.assertEqual(polled["output_identity"]["type"], "temp")
        foreign = await adapter.poll(out["provider_prompt_id"], expected_identity={**identity, "image_producer_job_id": "imgjob_" + "8" * 32})
        self.assertEqual(foreign["kind"], "malformed")
        tampered = copy.deepcopy(snap); tampered["effective_input"]["graph"]["2"]["class_type"] = "SaveImage"
        self.assertEqual((await adapter.submit(image_producer_job_id="imgjob_" + "5" * 32, request_snapshot=tampered,
                                               client_request_id="imgop_" + "9" * 32))["kind"], "malformed")
        self.assertEqual(len(engine.submits), 1)


class ComposeRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = Modules.load()
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name) / "home"
        self.composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        krea = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
        client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
        self.engine = PassthroughEngine()
        self.apple = _picture(1024, 1024)
        apple_png = _png_rgb(self.apple)
        engine = self.engine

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
                    return apple_png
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
        self.api._EDIT_ENGINE_PROBE.update(until=0.0, error=None)
        self.api._EDIT_STORES.clear()
        self.api._EDIT_RESULT_CACHE.clear()
        self.api._edit_adapter_import()._probe.update(until=0.0, present=None, tiny_vae=None)
        self.root = self.composition.ImageFilmCompositionRoot.open()
        self.root_patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        self.root_patch.start()
        app = FastAPI(); app.include_router(self.api.router)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=60)
        sub = (await self.http.post("/projects/image-producer/submit", json={"schema": OP_SCHEMA, "kind": "image_producer_submit", "owner_scope": SCOPE,
                                                                           "operation_id": "imgop_" + secrets.token_hex(16), "prompt": "a red apple",
                                                                           "seed": 1, "width": 1024, "height": 1024})).json()
        self.source_job = sub["image_producer_job_id"]
        st = (await self.http.post("/projects/image-producer/status", json={"schema": OP_SCHEMA, "kind": "image_producer_status", "owner_scope": SCOPE,
                                                                          "image_producer_job_id": self.source_job})).json()
        self.assertEqual(st["state"], "published")
        composed = self.apple.copy()
        composed[400:600, 400:600] = (20, 60, 220)
        self.composed = np.zeros((1024, 1400, 3), dtype=np.uint8) + 90
        self.composed[:, :1024] = composed
        self.composed_png = _png_rgb(self.composed)

    async def asyncTearDown(self) -> None:
        await self.http.aclose()
        self.root_patch.stop()
        self.root.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def body(self, **over):
        b = {"schema": "studio.image-compose-request/1", "owner_scope": SCOPE, "operation_id": "imgop_" + secrets.token_hex(16),
             "source": {"image_producer_job_id": self.source_job}, "kind": "expand",
             "png_b64": base64.b64encode(self.composed_png).decode(), "recipe": {"canvas": [0, 0, 1400, 1024]}, "profile": "default"}
        b.update(over)
        return b

    async def _picture(self, job):
        r = (await self.http.post("/projects/image-producer/picture", json={"schema": OP_SCHEMA, "kind": "image_producer_picture", "owner_scope": SCOPE,
                                                                          "image_producer_job_id": job})).json()
        return r

    async def test_composed_picture_is_published_keepable_and_editable(self) -> None:
        r = await self.http.post("/image/compose", json=self.body(sha256=hashlib.sha256(self.composed_png).hexdigest()))
        self.assertEqual(r.status_code, 200, r.text)
        ans = r.json()
        self.assertEqual((ans["state"], ans["width"], ans["height"], ans["compose_kind"]), ("published", 1400, 1024, "expand"), ans)
        job = ans["image_producer_job_id"]
        self.assertEqual(len(self.engine.submits), 1)
        self.assertEqual(self.engine.submits[0]["graph"]["2"]["class_type"], "PreviewImage")
        pic = await self._picture(job)
        self.assertEqual((pic["width"], pic["height"]), (1400, 1024))
        got = np.asarray(Image.open(io.BytesIO(base64.b64decode(pic["data_base64"]))).convert("RGB"))
        self.assertTrue(np.array_equal(got, self.composed))
        st = (await self.http.post("/projects/image-producer/status", json={"schema": OP_SCHEMA, "kind": "image_producer_status", "owner_scope": SCOPE,
                                                                          "image_producer_job_id": job})).json()
        self.assertIsNone(st["render_spec"])
        kept = (await self.http.post("/projects/image-producer/keep", json={"schema": OP_SCHEMA, "kind": "image_producer_keep", "owner_scope": SCOPE,
                                                                          "image_producer_job_id": job, "name": "Apple wide"})).json()
        self.assertEqual(kept.get("kind"), "image_producer_keep_result", kept)
        # A composed picture is a picture like any other: it can be the source of a Generative edit.
        mask = _disc_mask(1400, 1024, 1200, 500, 80, soft=6)
        edit = await self.http.post("/image/edit", json={"schema": "studio.image-edit-request/1", "owner_scope": SCOPE, "operation_id": "imgop_" + secrets.token_hex(16),
                                                         "source": {"image_producer_job_id": job}, "mask": {"png_b64": base64.b64encode(_png_l(mask)).decode()},
                                                         "operation": "fill", "prompt": "a small blue butterfly", "variants": 1, "seed": 3})
        self.assertEqual(edit.status_code, 200, edit.text)
        self.assertEqual(edit.json()["source"]["width"], 1400)

    async def test_from_a_kept_revision_the_version_continues_that_work(self) -> None:
        kept = (await self.http.post("/projects/image-producer/keep", json={"schema": OP_SCHEMA, "kind": "image_producer_keep", "owner_scope": SCOPE,
                                                                          "image_producer_job_id": self.source_job, "name": "Apple"})).json()
        ans = (await self.http.post("/image/compose", json=self.body(kind="accept", source={"image_producer_job_id": self.source_job,
                                                                                           "revision_id": kept["revision_id"]}))).json()
        self.assertEqual(ans["state"], "published", ans)
        second = (await self.http.post("/projects/image-producer/keep", json={"schema": OP_SCHEMA, "kind": "image_producer_keep", "owner_scope": SCOPE,
                                                                            "image_producer_job_id": ans["image_producer_job_id"], "name": "Apple"})).json()
        self.assertEqual(second.get("work_id"), kept["work_id"], second)
        self.assertNotEqual(second["revision_id"], kept["revision_id"])
        ctx = (await self.http.post("/projects/image-producer/contexts", json={"schema": OP_SCHEMA, "kind": "image_producer_contexts", "owner_scope": SCOPE})).json()
        revs = [r for c in ctx.get("contexts", []) for w in c.get("works", []) if w.get("work_id") == kept["work_id"] for r in w.get("revisions", w.get("saved_revisions", []))]
        parents = {r["revision_id"]: r.get("parent_revision_id") for r in revs}
        self.assertEqual(parents.get(second["revision_id"]), kept["revision_id"], ctx)

    async def test_replay_is_idempotent(self) -> None:
        body = self.body()
        first = (await self.http.post("/image/compose", json=body)).json()
        again = (await self.http.post("/image/compose", json=body)).json()
        self.assertEqual(first["image_producer_job_id"], again["image_producer_job_id"])
        self.assertEqual(len(self.engine.submits), 1)

    async def test_refusals_are_finite(self) -> None:
        r = await self.http.post("/image/compose", json=self.body(source={"image_producer_job_id": "imgjob_" + "0" * 32}))
        self.assertEqual(r.status_code, 404)
        r = await self.http.post("/image/compose", json=self.body(sha256="0" * 64))
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "picture_hash_mismatch"))
        r = await self.http.post("/image/compose", json=self.body(png_b64=base64.b64encode(self.composed_png[:200]).decode()))
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "invalid_picture"))
        r = await self.http.post("/image/compose", json=self.body(png_b64=base64.b64encode(b"GIF89a" + b"0" * 64).decode()))
        self.assertEqual(r.status_code, 422)
        r = await self.http.post("/image/compose", json=self.body(kind="restyle"))
        self.assertEqual(r.status_code, 422)
        self.assertEqual(self.engine.submits, [])
        self.engine.down = True
        r = await self.http.post("/image/compose", json=self.body())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (503, "comfyui_unreachable"))
        self.assertEqual(self.engine.submits, [])

    async def test_an_engine_that_changes_the_picture_is_caught(self) -> None:
        # The ledger can only check the snapshot is self-consistent; the route checks the published
        # pixels are the ones it sent (the engine re-encodes, so bytes may differ, pixels may not).
        real = self.engine.history

        async def tampered(pid):
            out = await real(pid)
            name = out[pid]["outputs"]["2"]["images"][0]["filename"]
            self.engine.outputs[name] = _png_rgb(np.zeros((1024, 1400, 3), dtype=np.uint8))
            return out
        self.engine.history = tampered
        r = await self.http.post("/image/compose", json=self.body())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (502, "compose_mismatch"))




class ComposeAlphaTests(unittest.IsolatedAsyncioTestCase):
    """Remove background: a composed picture with transparency keeps its alpha end to end.

    The PNG carries alpha, so the snapshot says ``alpha: true`` and the graph is the alpha-keeping
    passthrough (LoadImage -> SolidMask/MaskComposite -> JoinImageWithAlpha -> PreviewImage, whose
    exact 256-level alpha was measured on the real engine); the published picture keeps the alpha.
    A picture without transparency keeps the plain two-node graph (unchanged fingerprint).
    """

    asyncSetUp = ComposeRouteTests.asyncSetUp
    asyncTearDown = ComposeRouteTests.asyncTearDown
    body = ComposeRouteTests.body
    _picture = ComposeRouteTests._picture

    def _rgba(self):
        rgba = np.zeros((256, 320, 4), dtype=np.uint8)
        rgba[..., :3] = (200, 40, 40)
        rgba[..., 3] = np.tile(np.arange(256, dtype=np.uint8)[:, None], (1, 320))
        buf = io.BytesIO(); Image.fromarray(rgba, "RGBA").save(buf, "PNG")
        return rgba, buf.getvalue()

    def test_alpha_snapshot_and_graph(self) -> None:
        ic = self.api._image_contract_module()
        m = importlib.import_module(ic.__package__ + ".image_compose")
        basis, policy = _basis()
        sha = "a" * 64
        base = {"schema": m.SCHEMA, "kind": "accept", "source_job_id": "imgjob_" + "1" * 32, "picture_sha256": sha, "image": m.upload_name(sha), "recipe": {}}
        plain = m.build_snapshot(base, 64, 48, basis, policy)
        self.assertEqual(plain["api_graph_sha256"], m.GRAPH_SHA256)
        self.assertEqual(sorted(plain["effective_input"]["graph"]), ["1", "2"])
        snap = m.build_snapshot({**base, "alpha": True}, 64, 48, basis, policy)
        g = snap["effective_input"]["graph"]
        self.assertEqual(snap["api_graph_sha256"], m.GRAPH_ALPHA_SHA256)
        self.assertNotEqual(m.GRAPH_ALPHA_SHA256, m.GRAPH_SHA256)
        self.assertEqual(g["5"], {"class_type": "JoinImageWithAlpha", "inputs": {"image": ["1", 0], "alpha": ["4", 0]}})
        self.assertEqual(g["3"]["inputs"], {"value": m.ALPHA_EPSILON, "width": 64, "height": 48})
        self.assertEqual(g["2"]["inputs"], {"images": ["5", 0]})
        self.assertEqual(sorted({n["class_type"] for n in g.values()}), sorted(m.ALPHA_CLASSES))
        self.assertEqual(ic.validate_snapshot(copy.deepcopy(snap)), ic.canonical_bytes(snap))
        for bad in ({**base, "alpha": False}, {**base, "alpha": 1}):
            with self.assertRaises(m.ComposeError):
                m.build_snapshot(bad, 64, 48, basis, policy)
        tampered = copy.deepcopy(snap); tampered["api_graph_sha256"] = m.GRAPH_SHA256
        with self.assertRaises(ic.ContractError):
            ic.validate_snapshot(tampered)

    async def test_rgba_picture_is_published_with_its_alpha(self) -> None:
        rgba, png = self._rgba()
        body = self.body(kind="accept", png_b64=base64.b64encode(png).decode(), sha256=hashlib.sha256(png).hexdigest(),
                         recipe={"layers": [{"cutout": "b" * 64, "invert": False, "feather": 0, "density": 100}]})
        r = await self.http.post("/image/compose", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        ans = r.json()
        self.assertEqual(ans["state"], "published", ans)
        sent = self.engine.submits[-1]
        self.assertEqual(sent["graph"]["5"]["class_type"], "JoinImageWithAlpha")
        self.assertEqual(sent["extra_data"]["studio"]["api_graph_sha256"], importlib.import_module(self.api._image_contract_module().__package__ + ".image_compose").GRAPH_ALPHA_SHA256)
        pic = await self._picture(ans["image_producer_job_id"])
        got = Image.open(io.BytesIO(base64.b64decode(pic["data_base64"])))
        self.assertEqual(got.mode, "RGBA")
        self.assertTrue(np.array_equal(np.asarray(got)[..., 3], rgba[..., 3]), "the alpha equals the mask")
        self.assertTrue(np.array_equal(np.asarray(got)[..., :3], rgba[..., :3]))

    async def test_an_engine_that_flattens_the_alpha_is_caught(self) -> None:
        rgba, png = self._rgba()
        flat = io.BytesIO(); Image.fromarray(rgba[..., :3], "RGB").save(flat, "PNG")
        engine = self.engine
        real = engine.history

        async def flattening(pid):
            out = await real(pid)
            for entry in out.values():
                for node in entry.get("outputs", {}).values():
                    for im in node.get("images", []):
                        engine.outputs[im["filename"]] = flat.getvalue()
            return out
        with mock.patch.object(engine, "history", flattening):
            r = await self.http.post("/image/compose", json=self.body(kind="accept", png_b64=base64.b64encode(png).decode()))
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (502, "compose_mismatch"))

if __name__ == "__main__":
    unittest.main()
