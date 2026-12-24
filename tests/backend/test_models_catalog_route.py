"""POST /models/catalog: path-free read route over the model & capability
layer.  Real ASGI app, tmp_path ComfyUI tree, fake object_info client; never
contacts ComfyUI."""
from __future__ import annotations

import asyncio
import json
import re
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name


class _FakeClient:
    def __init__(self, classes: set[str] | None) -> None:
        self.classes = classes
        self.paths: list[str] = []

    async def system_stats(self):
        self.paths.append("/system_stats")
        if self.classes is None:
            raise OSError("connection refused")
        return {}

    async def object_info(self, name: str):
        self.paths.append(f"/object_info/{name}")
        return {name: {}} if name in self.classes else {}


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


class ModelsCatalogRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name) / "ComfyUI"
        _touch(self.root / "models" / "diffusion_models" / "krea2_turbo_int8_convrot.safetensors")
        _touch(self.root / "models" / "text_encoders" / "qwen3vl_4b_fp8_scaled.safetensors")
        _touch(self.root / "models" / "vae" / "qwen_image_vae.safetensors")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _post(self, body, client: _FakeClient):
        app = FastAPI()
        app.include_router(self.api.router)

        async def run():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
                return await http.post("/models/catalog", json=body)

        with mock.patch.object(self.api, "_MODEL_CATALOG_COMFY_ROOT", self.root), \
                mock.patch.object(self.api, "_model_catalog_client", lambda: client):
            return asyncio.run(run())

    def test_route_returns_path_free_catalog_with_health(self) -> None:
        client = _FakeClient({"UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "ConditioningZeroOut",
                              "EmptyLatentImage", "KSampler", "VAEDecode", "PreviewImage", "LoraLoaderModelOnly"})
        response = self._post({}, client)
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(set(payload), {"schema", "families", "engine"})
        # ``engine`` (w39-p2-tester 123575a6): whether an engine answered and where. Path-free like the rest:
        # the address and every tried address are ``host:port`` only (no scheme, credentials, path, query).
        engine = payload["engine"]
        self.assertEqual(set(engine), {"reachable", "address", "tried", "reason"})
        self.assertIs(engine["reachable"], True)
        self.assertIsNone(engine["reason"])
        host_port = re.compile(r"[A-Za-z0-9.\-\[\]:]+:[0-9]{1,5}")
        self.assertTrue(engine["tried"])
        for label in [engine["address"], *engine["tried"]]:
            self.assertIsInstance(label, str)
            self.assertRegex(label, rf"\A{host_port.pattern}\Z")
            for forbidden in ("/", "\\", "@", "?", "#"):
                self.assertNotIn(forbidden, label)
        self.assertIn(engine["address"], engine["tried"])
        self.assertEqual(payload["schema"], "studio.model-catalog/1")
        krea = payload["families"][0]
        self.assertEqual(krea["id"], "krea2")
        turbo, raw = krea["variants"][0], krea["variants"][1]
        self.assertEqual(turbo["health"]["state"], "ready")
        self.assertEqual(turbo["files"]["vae"], [{"name": "qwen_image_vae.safetensors", "present": True}])
        self.assertEqual(raw["health"]["state"], "missing")
        self.assertEqual(raw["health"]["missing_files"], ["krea2_raw_int8_convrot.safetensors"])
        text = response.text
        self.assertNotIn(self.tmp.name, text)
        self.assertNotIn(Path(self.tmp.name).as_posix(), text)
        self.assertNotIn("ComfyUI-Easy-Install", text)
        # Read-only: only GET-style probes, never /prompt.
        self.assertTrue(all(p == "/system_stats" or p.startswith("/object_info/") for p in client.paths))

    def test_unreachable_comfy_reports_unchecked_not_missing(self) -> None:
        response = self._post({}, _FakeClient(None))
        turbo = response.json()["families"][0]["variants"][0]
        self.assertEqual(turbo["health"]["state"], "unchecked")
        self.assertIsNone(turbo["health"]["missing_classes"])
        self.assertTrue(turbo["health"]["selectable"])

    def test_check_classes_false_skips_comfy(self) -> None:
        client = _FakeClient(set())
        response = self._post({"check_classes": False}, client)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(client.paths, [])
        self.assertEqual(response.json()["families"][0]["variants"][0]["health"]["state"], "unchecked")

    def test_strict_request_model(self) -> None:
        for body in ({"extra": 1}, {"check_classes": "yes"}, [], {"check_classes": 1}):
            response = self._post(body, _FakeClient(set()))
            self.assertEqual(response.status_code, 422, body)
            self.assertEqual(response.json(), {"error": {"code": "invalid_model_catalog_request",
                                                         "message": "Model catalog request is invalid"}})

    def test_scan_runs_off_the_event_loop(self) -> None:
        loop_threads: list[bool] = []
        original = self.api._model_catalog_module.build_public_catalog

        def spy(*args, **kwargs):
            loop_threads.append(threading.current_thread() is threading.main_thread())
            return original(*args, **kwargs)

        with mock.patch.object(self.api._model_catalog_module, "build_public_catalog", spy):
            response = self._post({"check_classes": False}, _FakeClient(set()))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(loop_threads, [False])

    def test_failure_is_finite_and_path_free(self) -> None:
        def boom(*_args, **_kwargs):
            raise OSError(f"cannot read {self.root}")

        with mock.patch.object(self.api._model_catalog_module, "build_public_catalog", boom):
            response = self._post({"check_classes": False}, _FakeClient(set()))
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"error": {"code": "model_catalog_unavailable",
                                                     "message": "Model catalog is unavailable"}})
        self.assertNotIn(self.tmp.name, response.text)

    def test_model_catalog_module_is_not_registered_in_generation_tree(self) -> None:
        import sys
        self.assertNotIn(own_name("film_suite_generation") + ".model_catalog", sys.modules)
        self.assertEqual(json.loads(json.dumps(self.api._model_catalog_module.SCHEMA)), "studio.model-catalog/1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
