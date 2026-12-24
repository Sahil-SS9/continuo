"""A picture from disk or the clipboard becomes an owned picture of the ledger (``operation: "import"``).

Every test runs the mounted route on a REAL composition root (ledger, image states, ingestor):
- a local file inside an approved root is published write-once under its sha256, readable
  through the picture route, keepable, listed in the Media feed, with an ``imported``
  provenance and no render spec; the original file is never referenced again
- pasted bytes take the same path; the same bytes twice give the same job, never a second one
- refusals are plain and write nothing: outside every root, traversal out of a root, not a
  picture, too many pixels, too many bytes
- decoding: EXIF orientation applied, alpha kept, an embedded colour profile converted to sRGB
  and recorded, 16-bit PNG and TIFF reduced to 8 bit, WebP and JPEG accepted
"""
from __future__ import annotations

import base64
import hashlib
import importlib
import io
import secrets
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
from fastapi import FastAPI
from PIL import Image, ImageCms

from tests.backend.p5_prj_roots_fixture import approve_for_test
from tests.backend.test_image_edit import OP_SCHEMA, SCOPE, Modules
from tests.backend.helpers import own_name


def _import_module(api):
    return importlib.import_module(api._image_contract_module().__package__ + ".image_import")

ROUTE = "/projects/image-producer/import"


def _png(arr: np.ndarray, mode: str = "RGB", **save) -> bytes:
    out = io.BytesIO(); Image.fromarray(arr.astype("uint8"), mode).save(out, format="PNG", **save); return out.getvalue()


def _jpeg_with_orientation(arr: np.ndarray, orientation: int) -> bytes:
    image = Image.fromarray(arr.astype("uint8"), "RGB")
    exif = image.getexif(); exif[0x0112] = orientation
    out = io.BytesIO(); image.save(out, format="JPEG", quality=95, exif=exif.tobytes()); return out.getvalue()


def _swapped_rg_profile() -> bytes:
    """An sRGB profile whose red and green primaries are swapped: (255, 0, 0) in it is sRGB green."""
    raw = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    count = struct.unpack(">I", raw[128:132])[0]
    tags = {bytes(raw[132 + 12 * i:136 + 12 * i]): 132 + 12 * i for i in range(count)}
    r, g = tags[b"rXYZ"], tags[b"gXYZ"]
    raw[r + 4:r + 12], raw[g + 4:g + 12] = bytes(raw[g + 4:g + 12]), bytes(raw[r + 4:r + 12])
    raw[84:100] = b"\0" * 16  # profile id (md5) no longer matches; zero means "not computed"
    return bytes(raw)


def _tiff16_rgb(arr16: np.ndarray) -> bytes:
    """A minimal uncompressed big-endian 16-bit RGB TIFF (Pillow writes no 16-bit RGB TIFF itself)."""
    h, w, _ = arr16.shape
    data = arr16.astype(">u2").tobytes()
    entries = [(256, 3, 1, w), (257, 3, 1, h), (258, 3, 3, None), (259, 3, 1, 1), (262, 3, 1, 2), (273, 4, 1, None),
               (277, 3, 1, 3), (278, 3, 1, h), (279, 4, 1, len(data)), (284, 3, 1, 1)]
    ifd = 8; bps = ifd + 2 + len(entries) * 12 + 4; start = bps + 6
    out = b"MM\x00\x2a" + struct.pack(">I", ifd) + struct.pack(">H", len(entries))
    for tag, kind, count, value in entries:
        if tag == 258:
            out += struct.pack(">HHII", tag, kind, count, bps)
        elif tag == 273:
            out += struct.pack(">HHII", tag, kind, count, start)
        elif kind == 3:
            out += struct.pack(">HHIHH", tag, kind, count, value, 0)
        else:
            out += struct.pack(">HHII", tag, kind, count, value)
    return out + b"\0\0\0\0" + struct.pack(">HHH", 16, 16, 16) + data


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()} if root.exists() else {}


class ImportRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.api = Modules.load()
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        approve_for_test(self, self.api, base)  # lane p5-prj: the artist approved the test folder
        self.home = base / "home"
        self.approved = base / "approved"; self.approved.mkdir()
        self.outside = base / "outside"; self.outside.mkdir()
        self.composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
        self.patches = [mock.patch.object(self.api, "_active_hermes_home", return_value=self.home),
                        mock.patch.object(self.composition, "_active_hermes_home", return_value=self.home)]
        for p in self.patches:
            p.start()
        self.root = self.composition.ImageFilmCompositionRoot.open()
        self.root_patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        self.root_patch.start()
        app = FastAPI(); app.include_router(self.api.router)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=60)
        rng = np.random.default_rng(7)
        self.pixels = rng.integers(0, 256, size=(48, 80, 3), dtype=np.uint8)

    async def asyncTearDown(self) -> None:
        await self.http.aclose()
        self.root_patch.stop()
        self.root.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def body(self, **over):
        b = {"schema": "studio.image-import-request/1", "owner_scope": SCOPE, "operation_id": "imgop_" + secrets.token_hex(16)}
        b.update(over)
        return b

    def write(self, name: str, data: bytes, folder: Path | None = None) -> Path:
        path = (folder or self.approved) / name
        path.write_bytes(data)
        return path

    async def local(self, path: Path, roots=None):
        return await self.http.post(ROUTE, json=self.body(path=str(path), approved_roots=[str(self.approved)] if roots is None else roots))

    async def pasted(self, data: bytes, **over):
        return await self.http.post(ROUTE, json=self.body(data_b64=base64.b64encode(data).decode(), **over))

    async def picture(self, job: str) -> tuple[dict, np.ndarray]:
        r = (await self.http.post("/projects/image-producer/picture", json={"schema": OP_SCHEMA, "kind": "image_producer_picture",
                                                                           "owner_scope": SCOPE, "image_producer_job_id": job})).json()
        with Image.open(io.BytesIO(base64.b64decode(r["data_base64"]))) as image:
            return r, np.asarray(image.convert(image.mode if image.mode in ("RGB", "RGBA") else "RGB"))

    # --- the picture becomes an owned, published, ordinary picture -----------------------------------
    async def test_local_file_is_published_owned_and_ordinary(self) -> None:
        png = _png(self.pixels)
        path = self.write("Street at night.png", png)
        r = await self.local(path)
        self.assertEqual(r.status_code, 200, r.text)
        ans = r.json()
        job = ans["image_producer_job_id"]
        self.assertRegex(job, r"^imgjob_[0-9a-f]{32}$")
        self.assertEqual((ans["state"], ans["width"], ans["height"], ans["render_spec"]), ("published", 80, 48, None))
        prov = ans["imported"]
        self.assertEqual((prov["file_name"], prov["source_sha256"], prov["source_format"]),
                         ("Street at night.png", hashlib.sha256(png).hexdigest(), "PNG"))
        meta, got = await self.picture(job)
        self.assertTrue(np.array_equal(got, self.pixels))
        self.assertEqual(meta["sha256"], prov["picture_sha256"])
        # The copy lives in the profile under its sha256; the original is not referenced.
        materials = list(self.home.rglob(f"materials/{prov['picture_sha256']}.png"))
        self.assertEqual(len(materials), 1, materials)
        path.unlink()
        _meta, again = await self.picture(job)
        self.assertTrue(np.array_equal(again, self.pixels))
        status = (await self.http.post("/projects/image-producer/status", json={"schema": OP_SCHEMA, "kind": "image_producer_status",
                                                                              "owner_scope": SCOPE, "image_producer_job_id": job})).json()
        self.assertEqual((status["state"], status["render_spec"], status["target_id"]), ("published", None, "filmsuite-import-v1"))
        kept = (await self.http.post("/projects/image-producer/keep", json={"schema": OP_SCHEMA, "kind": "image_producer_keep",
                                                                          "owner_scope": SCOPE, "image_producer_job_id": job,
                                                                          "name": "Street"})).json()
        self.assertEqual(kept.get("kind"), "image_producer_keep_result", kept)
        feed = (await self.http.post("/media/feed", json={"schema": "studio.media-feed/1", "owner_scope": SCOPE})).json()
        items = [i for i in feed.get("items", []) if i.get("item_id") == job]
        self.assertEqual(len(items), 1, feed)
        self.assertEqual((items[0]["label"], items[0]["width"], items[0]["render_spec"]), ("Street", 80, None))

    async def test_same_bytes_twice_are_the_same_job(self) -> None:
        png = _png(self.pixels)
        first = (await self.local(self.write("a.png", png))).json()
        tree = _tree(self.home)
        second = (await self.local(self.write("copy of a.png", png))).json()
        pasted = (await self.pasted(png, file_name="clipboard.png")).json()
        self.assertEqual(first["image_producer_job_id"], second["image_producer_job_id"])
        self.assertEqual(first["image_producer_job_id"], pasted["image_producer_job_id"])
        self.assertEqual((first["replayed"], second["replayed"], pasted["replayed"]), (False, True, True))
        self.assertEqual(second["imported"]["file_name"], "a.png")
        self.assertEqual(_tree(self.home).keys(), tree.keys())
        recent = self.root.scratch_operation_handoff().producer_jobs().list_recent(limit=50) \
            if hasattr(self.root, "scratch_operation_handoff") else None
        if recent is not None:
            self.assertEqual(sum(1 for j in recent if j["request_snapshot"]["operation"] == "import"), 1)

    async def test_pasted_bytes_are_published(self) -> None:
        png = _png(self.pixels)
        ans = (await self.pasted(png)).json()
        self.assertEqual((ans["state"], ans["imported"]["file_name"]), ("published", "Pasted picture"), ans)
        _meta, got = await self.picture(ans["image_producer_job_id"])
        self.assertTrue(np.array_equal(got, self.pixels))

    # --- refusals: plain reasons, nothing written ---------------------------------------------------
    async def test_outside_every_root_is_refused(self) -> None:
        path = self.write("a.png", _png(self.pixels), self.outside)
        tree = _tree(self.home)
        r = await self.local(path)
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "path_refused"), r.text)
        self.assertEqual(r.json()["error"]["message"], "The file is outside the folders Continuo may read")
        # Changed by w45-s1 item 5 (MED-107): an empty list reads the server's own folders (here the Loose-work list,
        # whose test folder holds self.outside, so it is a folder the artist approved). A file outside every server
        # folder is refused by name (403 folder_not_approved, as on the media routes) and writes nothing.
        with tempfile.TemporaryDirectory() as elsewhere:
            stray = self.write("a.png", _png(self.pixels), Path(elsewhere))
            r = await self.local(stray, roots=[])
            self.assertEqual((r.status_code, r.json()["reason_code"]), (403, "folder_not_approved"), r.text)
        self.assertEqual(_tree(self.home), tree)

    async def test_traversal_out_of_a_root_is_refused(self) -> None:
        self.write("a.png", _png(self.pixels), self.outside)
        tree = _tree(self.home)
        for text in (str(self.approved / ".." / "outside" / "a.png"), str(self.approved) + "/../outside/a.png",
                     "\\\\server\\share\\a.png"):
            r = await self.http.post(ROUTE, json=self.body(path=text, approved_roots=[str(self.approved)]))
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "path_refused"), text)
        r = await self.local(self.approved / "missing.png")
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "file_missing"))
        self.assertEqual(_tree(self.home), tree)

    async def test_non_image_is_refused(self) -> None:
        tree = _tree(self.home)
        for name, data in (("notes.png", b"just some text, not a picture" * 4), ("clip.gif", b"GIF89a" + b"\0" * 64)):
            r = await self.local(self.write(name, data))
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "not_a_picture"), name)
            self.assertIn("PNG, JPEG, WebP or TIFF", r.json()["error"]["message"])
        gif = io.BytesIO(); Image.fromarray(self.pixels).save(gif, format="GIF")
        r = await self.pasted(gif.getvalue())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "not_a_picture"))
        r = await self.pasted(_png(self.pixels)[:300])
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "not_a_picture"))
        r = await self.http.post(ROUTE, json=self.body(data_b64="not base64 at all!!"))
        self.assertEqual(r.status_code, 422)
        r = await self.http.post(ROUTE, json=self.body())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "invalid_import"))
        self.assertEqual(_tree(self.home), tree)

    async def test_oversize_is_refused(self) -> None:
        imported = _import_module(self.api)
        tree = _tree(self.home)
        # Too many pixels: 9000 x 8000 = 72 MP is over the 67 MP limit (a tiny PNG of one colour).
        big = _png(np.zeros((8000, 9000), dtype=np.uint8), "L")
        r = await self.pasted(big)
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "picture_too_large"), r.text)
        # Too many bytes: the cap is checked before anything is decoded.
        with mock.patch.object(imported, "MAX_SOURCE_BYTES", 1000):
            r = await self.local(self.write("big.png", _png(self.pixels)))
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "picture_too_large"))
            r = await self.pasted(_png(self.pixels))
            self.assertEqual((r.status_code, r.json()["error"]["code"]), (422, "picture_too_large"))
        self.assertEqual(_tree(self.home), tree)

    # --- decoding ------------------------------------------------------------------------------------
    async def test_exif_orientation_is_applied(self) -> None:
        arr = np.zeros((40, 64, 3), dtype=np.uint8); arr[:, :32] = (250, 10, 10); arr[:, 32:] = (10, 10, 250)
        ans = (await self.local(self.write("phone.jpg", _jpeg_with_orientation(arr, 6)))).json()
        self.assertEqual((ans["state"], ans["width"], ans["height"]), ("published", 40, 64), ans)
        self.assertEqual((ans["imported"]["orientation"], ans["imported"]["source_format"]), (6, "JPEG"))
        _meta, got = await self.picture(ans["image_producer_job_id"])
        # Orientation 6 = rotate 90 degrees clockwise: the left (red) half lands on top.
        self.assertEqual(got.shape, (64, 40, 3))
        self.assertGreater(int(got[5, 20, 0]), 200); self.assertLess(int(got[5, 20, 2]), 60)
        self.assertGreater(int(got[58, 20, 2]), 200); self.assertLess(int(got[58, 20, 0]), 60)

    async def test_alpha_is_kept(self) -> None:
        rgba = np.zeros((32, 32, 4), dtype=np.uint8); rgba[..., :3] = (30, 140, 220)
        rgba[..., 3] = np.arange(32, dtype=np.uint8)[None, :] * 8
        ans = (await self.pasted(_png(rgba, "RGBA"), file_name="cutout.png")).json()
        self.assertEqual((ans["state"], ans["imported"]["alpha"]), ("published", True), ans)
        _meta, got = await self.picture(ans["image_producer_job_id"])
        self.assertEqual(got.shape, (32, 32, 4))
        self.assertTrue(np.array_equal(got[..., 3], rgba[..., 3]))
        self.assertTrue(np.array_equal(got[..., :3], rgba[..., :3]))
        opaque = np.dstack([self.pixels, np.full(self.pixels.shape[:2], 255, np.uint8)])
        ans = (await self.pasted(_png(opaque, "RGBA"))).json()
        self.assertFalse(ans["imported"]["alpha"])
        _meta, got = await self.picture(ans["image_producer_job_id"])
        self.assertEqual(got.shape, self.pixels.shape)

    async def test_icc_profile_is_converted_to_srgb_and_recorded(self) -> None:
        profile = _swapped_rg_profile()
        arr = np.zeros((16, 16, 3), dtype=np.uint8); arr[...] = (255, 0, 0)
        tagged = _png(arr, icc_profile=profile)
        ans = (await self.local(self.write("wide.png", tagged))).json()
        self.assertEqual(ans["state"], "published", ans)
        self.assertEqual(ans["imported"]["icc"], {"source": "sRGB built-in", "converted_to": "sRGB",
                                                  "source_sha256": hashlib.sha256(profile).hexdigest()})
        _meta, got = await self.picture(ans["image_producer_job_id"])
        r, g, b = (int(v) for v in got[8, 8])
        self.assertLess(r, 20); self.assertGreater(g, 235); self.assertLess(b, 20)
        plain = (await self.pasted(_png(self.pixels))).json()
        self.assertIsNone(plain["imported"]["icc"])

    async def test_sixteen_bit_png_and_tiff_and_webp(self) -> None:
        arr16 = np.zeros((4, 6, 3), dtype=np.uint16); arr16[...] = (65535, 32896, 0); arr16[0, 0] = (2570, 5140, 7710)
        ans = (await self.local(self.write("scan.tif", _tiff16_rgb(arr16)))).json()
        self.assertEqual((ans["state"], ans["imported"]["source_format"], ans["imported"]["bit_depth"]), ("published", "TIFF", 16), ans)
        _meta, got = await self.picture(ans["image_producer_job_id"])
        self.assertEqual(tuple(int(v) for v in got[0, 0]), (10, 20, 30))
        self.assertEqual(tuple(int(v) for v in got[2, 3]), (255, 128, 0))
        gray16 = io.BytesIO(); Image.fromarray(np.full((8, 8), 40000, np.uint16)).save(gray16, format="PNG")
        ans = (await self.pasted(gray16.getvalue())).json()
        self.assertEqual((ans["state"], ans["imported"]["bit_depth"]), ("published", 16), ans)
        _meta, got = await self.picture(ans["image_producer_job_id"])
        self.assertEqual(tuple(int(v) for v in got[0, 0]), (156, 156, 156))
        webp = io.BytesIO(); Image.fromarray(self.pixels).save(webp, format="WEBP", lossless=True)
        ans = (await self.pasted(webp.getvalue())).json()
        self.assertEqual((ans["state"], ans["imported"]["source_format"]), ("published", "WEBP"), ans)
        _meta, got = await self.picture(ans["image_producer_job_id"])
        self.assertTrue(np.array_equal(got, self.pixels))


class ImportContractTests(unittest.TestCase):
    def test_snapshot_rebuilds_and_tampering_is_refused(self) -> None:
        api = Modules.load()
        ic = api._image_contract_module()
        m = _import_module(api)
        basis = {"context_id": "imgctx_" + "2" * 32, "work_id": "imgwork_" + "3" * 32, "basis_kind": "draft", "revision_id": None,
                 "draft_generation": 0, "basis_content_sha256": "d" * 64}
        policy = {"mode": "current", "owner_token": "tok_abc", "expected_revision": 1}
        prov = {"schema": m.SCHEMA, "file_name": "a.png", "source_sha256": "a" * 64, "picture_sha256": "b" * 64,
                "source_format": "PNG", "bit_depth": 8, "orientation": 1, "icc": None, "alpha": False}
        snap = m.build_snapshot(prov, 80, 48, basis, policy)
        self.assertEqual(ic.validate_snapshot(dict(snap)), ic.canonical_bytes(snap))
        self.assertEqual(ic.snapshot_target_id(snap), "filmsuite-import-v1")
        self.assertNotIn("render_spec", snap["effective_input"])
        for bad in ({**snap, "artist_input": {**snap["artist_input"], "prompt": "something else"}},
                    {**snap, "artist_input": {**snap["artist_input"], "seed": 1}},
                    {**snap, "effective_input": {**snap["effective_input"], "render_spec": {}}},
                    {**snap, "api_graph_sha256": "0" * 64}):
            with self.assertRaises(ic.ContractError):
                ic.validate_snapshot(bad)
        for over in ({"file_name": "../x.png"}, {"source_format": "GIF"}, {"bit_depth": 12}, {"extra": 1}):
            with self.assertRaises(m.ImageImportError, msg=str(over)):
                m.build_snapshot({**prov, **over}, 80, 48, basis, policy)


if __name__ == "__main__":
    unittest.main()
