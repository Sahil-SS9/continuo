from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

from tests.backend.p5_prj_roots_fixture import approve_for_test
from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_p5_vid_local_only import offer_paid_targets


def run_async(awaitable):
    return asyncio.run(awaitable)


class SubmitPollRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.api_generation_package = sys.modules.get(own_name("film_suite_generation"))
        self._clear_generation_modules()
        paid = offer_paid_targets(self.api)  # lane p5-vid: kept legacy FLUX logic, on a test-only registry
        paid.start()
        self.addCleanup(paid.stop)

    def tearDown(self) -> None:
        self._clear_generation_modules()

    @staticmethod
    def _clear_generation_modules() -> None:
        for name in list(sys.modules):
            if name == own_name("film_suite_generation") or name.startswith(own_name("film_suite_generation") + "."):
                sys.modules.pop(name, None)

    def _submit(self, mode: str, args: dict):
        return run_async(self.api.submit(self.api.SubmitRequest(mode=mode, args=args)))

    def test_submit_unknown_mode_returns_legacy_error(self) -> None:
        result = self._submit("not_a_mode", {"prompt": "x"})
        self.assertEqual(result, {"error": "Generation mode not supported."})

    def test_submit_validation_error_returns_legacy_message(self) -> None:
        result = self._submit("text_to_video", {"prompt": ""})
        self.assertEqual(result, {"error": "A prompt is required."})

    def test_submit_dispatches_through_provider_to_exact_handler(self) -> None:
        captured: dict = {}
        expected = json.dumps({"id": "job-route", "status": "queued", "retry_after": 3})

        async def fake_handler(args: dict, **kwargs: object) -> str:
            captured.update(args)
            return expected

        with mock.patch.object(self.api.flux3, "_handle_text_to_video", fake_handler):
            result = self._submit("text_to_video", {"prompt": "  exact prompt  ", "duration": 5})

        self.assertEqual(captured, {"prompt": "  exact prompt  ", "duration": 5})
        self.assertEqual(result, {"id": "job-route", "status": "queued", "retry_after": 3})

    def test_poll_missing_id_returns_legacy_error(self) -> None:
        result = run_async(self.api.poll(self.api.PollRequest(id="   ")))
        self.assertEqual(result, {"error": "A job id is required."})

    def test_poll_dispatches_through_provider_to_result_handler(self) -> None:
        captured: dict = {}
        expected = json.dumps({"id": "job-poll", "status": "completed"})

        async def fake_get_result(args: dict, **kwargs: object) -> str:
            captured.update(args)
            return expected

        with mock.patch.object(self.api.flux3, "_handle_get_result", fake_get_result):
            result = run_async(self.api.poll(self.api.PollRequest(id=" job-poll ")))

        self.assertEqual(captured, {"id": "job-poll"})
        self.assertEqual(result, {"id": "job-poll", "status": "completed"})

    def test_poll_route_uses_provider_save_destination_resolution(self) -> None:
        import tempfile
        from pathlib import Path

        captured: dict = {}

        async def fake_get_result(args: dict, **kwargs: object) -> str:
            captured.update(args)
            return json.dumps({"id": "job-save", "status": "completed"})

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "video.mp4").write_bytes(b"existing")
            with mock.patch.object(self.api.flux3, "_handle_get_result", fake_get_result):
                result = run_async(
                    self.api.poll(self.api.PollRequest(id="job-save", save_to=str(root)))
                )
            self.assertEqual(captured["save_to"], str(root / "video-2.mp4"))
        self.assertEqual(result["id"], "job-save")


class GenerationCatalogHealthRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self._clear_generation_modules()

    def tearDown(self) -> None:
        self._clear_generation_modules()

    @staticmethod
    def _clear_generation_modules() -> None:
        for name in list(sys.modules):
            if name == own_name("film_suite_generation") or name.startswith(own_name("film_suite_generation") + "."):
                sys.modules.pop(name, None)

    def test_catalog_returns_schema_and_both_providers_with_public_capabilities(self) -> None:
        result = run_async(self.api.generation_catalog())

        self.assertEqual(result["schema"], "studio.generation-catalog/1")
        provider_ids = [provider["id"] for provider in result["providers"]]
        # Lane p5-vid (VID-020): paid video targets are not offered; the catalog is local only.
        self.assertEqual(provider_ids, ["comfyui-local"])

        all_targets = {target["id"] for provider in result["providers"] for target in provider["targets"]}
        self.assertEqual(
            all_targets & {"text-to-video", "image-to-video", "keyframes-to-video", "video-continuation", "wan3-video"},
            set(),
        )
        comfy = result["providers"][0]
        self.assertEqual(comfy["endpoint_label"], "127.0.0.1:8188")
        self.assertEqual(comfy["targets"][0]["id"], "minimax-h3-t2v")
        self.assertEqual(comfy["targets"][0]["health_policy"], "static_only")

    def test_catalog_contains_no_secrets_paths_or_workflow_metadata(self) -> None:
        serialized = json.dumps(run_async(self.api.generation_catalog()))
        for forbidden in ("C:\\", "workflow-api.json", "manifest.json", "http://", "https://", "api_key", "secret"):
            self.assertNotIn(forbidden, serialized)

    def test_catalog_unexpected_failure_is_finite_and_private(self) -> None:
        with mock.patch.object(
            self.api._generation_registry,
            "catalog",
            side_effect=RuntimeError("D:/private/registry.db"),
        ):
            result = run_async(self.api.generation_catalog())
        self.assertEqual(result, {"error": "Generation catalog is unavailable"})
        serialized = json.dumps(result)
        self.assertNotIn("D:/private/registry.db", serialized)
        self.assertNotIn("RuntimeError", serialized)

    def test_catalog_does_not_swallow_cancellation(self) -> None:
        with mock.patch.object(
            self.api._generation_registry,
            "catalog",
            side_effect=asyncio.CancelledError(),
        ):
            with self.assertRaises(asyncio.CancelledError):
                run_async(self.api.generation_catalog())

    def test_health_flux_ready_static_when_requirements_met(self) -> None:
        paid = offer_paid_targets(self.api)  # lane p5-vid: kept FLUX logic, test-only registry
        paid.start()
        self.addCleanup(paid.stop)
        with mock.patch.object(self.api.flux3, "check_bfl_requirements", return_value=True):
            result = run_async(
                self.api.generation_health(
                    self.api.GenerationHealthRequest(
                        provider_id="flux3-managed",
                        target_id="text-to-video",
                    )
                )
            )
        self.assertEqual(result["provider_id"], "flux3-managed")
        self.assertEqual(result["target_id"], "text-to-video")
        self.assertEqual(result["state"], "ready_static")
        self.assertFalse(result["inference_tested"])
        self.assertIsNone(result["reason_code"])
        self.assertTrue(all(result["checks"].values()))

    def test_health_flux_unreachable_when_requirements_missing(self) -> None:
        paid = offer_paid_targets(self.api)  # lane p5-vid: kept FLUX logic, test-only registry
        paid.start()
        self.addCleanup(paid.stop)
        with mock.patch.object(self.api.flux3, "check_bfl_requirements", return_value=False):
            result = run_async(
                self.api.generation_health(
                    self.api.GenerationHealthRequest(
                        provider_id="flux3-managed",
                        target_id="text-to-video",
                    )
                )
            )
        self.assertEqual(result["state"], "unreachable")
        self.assertFalse(result["inference_tested"])
        self.assertEqual(result["reason_code"], "unreachable")
        self.assertFalse(any(result["checks"].values()))

    def test_health_flux_unexpected_failures_are_finite_and_private(self) -> None:
        paid = offer_paid_targets(self.api)  # lane p5-vid: kept FLUX logic, test-only registry
        paid.start()
        self.addCleanup(paid.stop)
        request = self.api.GenerationHealthRequest(
            provider_id="flux3-managed",
            target_id="text-to-video",
        )
        probes = (
            (self.api._generation_registry, "resolve", RuntimeError("private registry")),
            (self.api.flux3, "check_bfl_requirements", OSError(r"C:\private\key")),
        )
        for owner, attribute, error in probes:
            result = None
            with self.subTest(attribute=attribute), mock.patch.object(
                owner, attribute, side_effect=error
            ):
                result = run_async(self.api.generation_health(request))
            if result is None:
                continue
            self.assertEqual(result["provider_id"], "flux3-managed")
            self.assertEqual(result["target_id"], "text-to-video")
            self.assertEqual(result["state"], "unreachable")
            self.assertEqual(result["reason_code"], "unreachable")
            self.assertFalse(result["inference_tested"])
            self.assertFalse(any(result["checks"].values()))
            serialized = json.dumps(result)
            self.assertNotIn("private registry", serialized)
            self.assertNotIn(r"C:\private\key", serialized)

    def test_health_flux_does_not_swallow_cancellation(self) -> None:
        paid = offer_paid_targets(self.api)  # lane p5-vid: kept FLUX logic, test-only registry
        paid.start()
        self.addCleanup(paid.stop)
        request = self.api.GenerationHealthRequest(
            provider_id="flux3-managed",
            target_id="text-to-video",
        )
        probes = (
            (self.api._generation_registry, "resolve"),
            (self.api.flux3, "check_bfl_requirements"),
        )
        for owner, attribute in probes:
            with self.subTest(attribute=attribute), mock.patch.object(
                owner, attribute, side_effect=asyncio.CancelledError()
            ):
                with self.assertRaises(asyncio.CancelledError):
                    run_async(self.api.generation_health(request))

    def test_health_comfy_never_claims_inference_or_readiness(self) -> None:
        # The comfyui-local health route must run the real static checks
        # against the pinned runtime and never claim inference was tested.
        # With all static checks passing the truthful state is ready_static
        # (inference_tested stays False); an unreachable client reports
        # unreachable.  It must never return the unconditional stub.
        with mock.patch.object(
            self.api._comfy_provider_module,
            "static_health",
            new=mock.AsyncMock(
                return_value=self.api.generation.StaticHealth(
                    provider_id="comfyui-local",
                    target_id="minimax-h3-t2v",
                    state="ready_static",
                    checks={name: True for name in self.api.generation.contract.STATIC_HEALTH_CHECKS},
                    inference_tested=False,
                )
            ),
        ), mock.patch.object(self.api, "_comfy_assets", return_value=({}, {})):
            result = run_async(
                self.api.generation_health(
                    self.api.GenerationHealthRequest(
                        provider_id="comfyui-local",
                        target_id="minimax-h3-t2v",
                    )
                )
            )
        self.assertEqual(result["provider_id"], "comfyui-local")
        self.assertEqual(result["target_id"], "minimax-h3-t2v")
        self.assertFalse(result["inference_tested"])
        self.assertEqual(result["state"], "ready_static")
        self.assertTrue(all(result["checks"].values()))

    def test_health_comfy_unreachable_reports_truthfully(self) -> None:
        with mock.patch.object(
            self.api._comfy_provider_module,
            "static_health",
            new=mock.AsyncMock(
                return_value=self.api.generation.StaticHealth(
                    provider_id="comfyui-local",
                    target_id="minimax-h3-t2v",
                    state="unreachable",
                    checks={name: False for name in self.api.generation.contract.STATIC_HEALTH_CHECKS},
                    inference_tested=False,
                    reason_code="unreachable",
                )
            ),
        ), mock.patch.object(self.api, "_comfy_assets", return_value=({}, {})):
            result = run_async(
                self.api.generation_health(
                    self.api.GenerationHealthRequest(
                        provider_id="comfyui-local",
                        target_id="minimax-h3-t2v",
                    )
                )
            )
        self.assertEqual(result["state"], "unreachable")
        self.assertFalse(result["inference_tested"])
        self.assertEqual(result["reason_code"], "unreachable")

    def test_health_comfy_unexpected_failures_are_finite_and_private(self) -> None:
        request = self.api.GenerationHealthRequest(
            provider_id="comfyui-local",
            target_id="minimax-h3-t2v",
        )
        for error in (
            OSError(r"C:\private\secret.db"),
            RuntimeError("vendor traceback"),
        ):
            with self.subTest(error=type(error).__name__), mock.patch.object(
                self.api, "_comfy_assets", side_effect=error
            ):
                try:
                    result = run_async(self.api.generation_health(request))
                except Exception as exc:
                    self.fail(f"public health route leaked {type(exc).__name__}")
                    continue
            self.assertEqual(result["state"], "unreachable")
            self.assertEqual(result["reason_code"], "unreachable")
            self.assertFalse(result["inference_tested"])
            self.assertFalse(any(result["checks"].values()))
            serialized = json.dumps(result)
            self.assertNotIn("secret.db", serialized)
            self.assertNotIn("vendor traceback", serialized)

    def test_comfy_workflow_root_resolves_installed_sibling(self) -> None:
        # The installed layout places workflow dirs at dashboard/workflows
        # (the drift-safe installer's destination), not generation/workflows.
        # _comfy_workflow_root must resolve that sibling when parents[3]
        # (the repo-root candidate) is absent.
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            installed_dashboard = base / "plugins" / "film-suite" / "dashboard"
            installed_dashboard.mkdir(parents=True)
            workflow_dir = installed_dashboard / "workflows" / "minimax-h3-t2v"
            workflow_dir.mkdir(parents=True)
            (workflow_dir / "manifest.json").write_text("{}", encoding="utf-8")
            fake_api = installed_dashboard / "plugin_api.py"
            fake_api.write_text("", encoding="utf-8")
            with mock.patch.object(self.api, "__file__", str(fake_api)):
                root = self.api._comfy_workflow_root()
            self.assertEqual(root, installed_dashboard / "workflows")

    def test_comfy_assets_serves_v1_and_the_sampling_v2_projection_of_one_graph(self) -> None:
        v1, graph_v1 = self.api._comfy_assets("minimax-h3-t2v")
        v2, graph_v2 = self.api._comfy_assets("minimax-h3-t2v-sampling-v2")
        other, _graph = self.api._comfy_assets("minimax-h3-unknown")
        self.assertEqual(v1.manifest["id"], "minimax-h3-t2v")
        self.assertNotIn("sampling", v1.manifest)
        self.assertEqual(v2.manifest["id"], "minimax-h3-t2v-sampling-v2")
        self.assertEqual(sorted(v2.manifest["sampling"]), ["megapixels", "sampler_name", "scheduler", "steps"])
        self.assertIs(graph_v1, graph_v2)
        # Unknown ids get v1, so every caller's manifest-id check still refuses them.
        self.assertEqual(other.manifest["id"], "minimax-h3-t2v")
        self.assertEqual(self.api._comfy_assets()[0].manifest["id"], "minimax-h3-t2v")

    def test_health_comfy_passes_manifest_dict_to_static_health(self) -> None:
        # _comfy_assets returns a WorkflowProfile object; the route must pass
        # its .manifest dict to static_health (which requires a Mapping), not
        # the object itself.  A TypeError there must surface as the truthful
        # unreachable state rather than crash — and a healthy client must
        # reach ready_static with the real static_health running.
        class FakeClient:
            calls: list = []

            async def system_stats(self):
                # The manifest pins exact_tested_version_required with
                # comfyui 0.30.0; report the pinned version so the truthful
                # static health can reach ready_static.
                return {
                    "system": {
                        "comfyui_version": "0.30.0",
                        "required_frontend_version": "1.47.12",
                        "installed_templates_version": "0.11.27",
                        "required_templates_version": "0.11.27",
                    }
                }

            async def features(self):
                return {"supports_preview_metadata": True}

            async def object_info(self, class_type: str):
                manifest = json.loads(
                    (self._repo_root / "minimax-h3-t2v" / "manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                if class_type == "ResolutionSelector":
                    # Live selector must expose the manifest's enums/bounds
                    # in the ComfyUI wire format: [default, [options]].
                    required = {}
                    aspect_enum = manifest.get("parameters", {}).get("aspect_ratio", {}).get("enum", [])
                    megapixels = manifest.get("parameters", {}).get("megapixels", {}).get("enum", [])
                    if aspect_enum:
                        required["aspect_ratio"] = [aspect_enum[0], list(aspect_enum)]
                    if megapixels:
                        required["megapixels"] = ["FLOAT", {"min": min(megapixels), "max": max(megapixels)}]
                    # Lane fs-pin: the graph also sets `multiple` (32); the fingerprint checks it.
                    required["multiple"] = ["INT", {"default": 8, "min": 8, "max": 128, "step": 4}]
                    # The graph links the selector's width and height; its outputs are the pinned ones.
                    pinned = json.loads((self._repo_root.parent / "tests" / "backend" / "fixtures" / "h3"
                                         / "object_info_pinned_0.41.0.json").read_text(encoding="utf-8"))
                    return {class_type: {**pinned[class_type], "input": {"required": required}}}
                required_classes = manifest.get("required_classes", [])
                if isinstance(required_classes, list) and class_type in required_classes:
                    # Lane fs-pin: the real read-only capture (health compares the node schema).
                    pinned = json.loads((self._repo_root.parent / "tests" / "backend" / "fixtures" / "h3"
                                         / "object_info_pinned_0.41.0.json").read_text(encoding="utf-8"))
                    return {class_type: pinned[class_type]}
                return {}

            async def models(self, folder: str):
                manifest = json.loads(
                    (self._repo_root / "minimax-h3-t2v" / "manifest.json").read_text(
                        encoding="utf-8"
                    )
                )
                return [
                    model.get("filename")
                    for model in manifest.get("models", {}).values()
                    if model.get("folder") == folder
                ]

            @property
            def _repo_root(self):
                return self.api_root

        class FakeProfile:
            """Shape like WorkflowProfile: .manifest is a property -> dict."""

            def __init__(self, manifest: dict):
                self._manifest = manifest

            @property
            def manifest(self) -> dict:
                return self._manifest

        repo_root = self.api._comfy_workflow_root()
        manifest = json.loads(
            (repo_root / "minimax-h3-t2v" / "manifest.json").read_text(encoding="utf-8")
        )
        profile = FakeProfile(manifest)
        graph = json.loads(
            (repo_root / "minimax-h3-t2v" / "workflow-api.json").read_text(encoding="utf-8")
        )
        client = FakeClient()
        client.api_root = repo_root

        with mock.patch.object(self.api, "_comfy_assets", return_value=(profile, graph)), mock.patch.object(
            self.api._comfy_client_module, "ComfyUIClient", return_value=client
        ):
            result = run_async(
                self.api.generation_health(
                    self.api.GenerationHealthRequest(
                        provider_id="comfyui-local",
                        target_id="minimax-h3-t2v",
                    )
                )
            )
        self.assertEqual(result["state"], "ready_static")
        self.assertFalse(result["inference_tested"])

    def test_health_unknown_provider_or_target_returns_stable_error(self) -> None:
        paid = offer_paid_targets(self.api)  # lane p5-vid: unknown-target logic of a kept provider, test-only registry
        paid.start()
        self.addCleanup(paid.stop)
        for provider_id, target_id in (
            ("flux3-managed", "not-a-target"),
            ("not-a-provider", "text-to-video"),
        ):
            with self.subTest(provider_id=provider_id, target_id=target_id):
                result = run_async(
                    self.api.generation_health(
                        self.api.GenerationHealthRequest(
                            provider_id=provider_id,
                            target_id=target_id,
                        )
                    )
                )
                self.assertIn("error", result)
                self.assertIn("invalid_request", result["error"])


class ComfyLifecycleRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.api_generation_package = sys.modules.get(own_name("film_suite_generation"))
        self._clear_generation_modules()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        approve_for_test(self, self.api, self.temp_dir.name)  # lane p5-prj: the artist approved the test folder
        self.api._comfy_job_store = self.api._comfy_job_store_module.JobStore(
            Path(self.temp_dir.name) / "jobs.sqlite3"
        )
        self.addCleanup(self.api._comfy_job_store.close)
        self.addCleanup(self._reset_comfy_store)
        self.addCleanup(self.api._vq_stop)  # the watcher of open takes holds the store: it ends before the folder goes
        self.submit_bodies: list[dict] = []
        self.submit_result: dict = {"prompt_id": "comfy-p-1", "number": 1, "node_errors": []}
        self.history_result: dict = {}
        self.queue_result: dict = {"queue_running": [], "queue_pending": []}
        self.recent_history_result: dict = {}
        self.comfy_error: Exception | None = None
        self._patch_client()
        self.health_result = self.api.generation.StaticHealth(
            provider_id="comfyui-local",
            target_id="minimax-h3-t2v",
            state="ready_static",
            checks={name: True for name in self.api.generation.contract.STATIC_HEALTH_CHECKS},
            inference_tested=False,
        )

        async def fake_static_health(**kwargs):
            return self.health_result

        health_patcher = mock.patch.object(
            self.api._comfy_provider_module,
            "static_health",
            new=fake_static_health,
        )
        health_patcher.start()
        self.addCleanup(health_patcher.stop)

    def tearDown(self) -> None:
        self._clear_generation_modules()

    @staticmethod
    def _clear_generation_modules() -> None:
        for name in list(sys.modules):
            if name == own_name("film_suite_generation") or name.startswith(own_name("film_suite_generation") + "."):
                sys.modules.pop(name, None)

    def _reset_comfy_store(self) -> None:
        self.api._comfy_job_store = None

    def _patch_client(self) -> None:
        import tests.backend.test_comfyui_provider as provider_tests

        class RouteLifecycleClient(provider_tests.LifecycleFakeClient):
            pass

        fake = RouteLifecycleClient()
        fake.submit_result = self.submit_result
        fake.history_result = self.history_result
        fake.queue_result = self.queue_result
        fake.recent_history_result = self.recent_history_result
        fake.submit_error = self.comfy_error
        self.fake_client = fake
        patcher = mock.patch.object(
            self.api._comfy_client_module,
            "ComfyUIClient",
            return_value=fake,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _v4_comfy_submit(
        self,
        args: dict | None = None,
        client_request_id: str = "cr-route",
        target_id: str = "minimax-h3-t2v",
    ):
        return run_async(
            self.api.submit(
                self.api.SubmitRequest(
                    schema="studio.generation-request/1",
                    provider_id="comfyui-local",
                    target_id=target_id,
                    args=args if args is not None else {
                        "prompt": "exact artist prompt",
                        "duration_seconds": 5,
                        "seed": 1,
                        "aspect_ratio": "16:9 (Widescreen)",
                        "megapixels": 1.0,
                    },
                    client_request_id=client_request_id,
                )
            )
        )

    def _comfy_submit(
        self,
        args: dict | None = None,
        client_request_id: str = "cr-route",
        target_id: str = "minimax-h3-t2v",
    ):
        """Seed an existing Contract-3 Comfy row through its frozen handler."""
        return run_async(
            self.api._comfy_submit_route(
                self.api.SubmitRequest(
                    schema="studio.generation-request/1",
                    provider_id="comfyui-local",
                    target_id=target_id,
                    args=args if args is not None else {
                        "prompt": "exact artist prompt",
                        "duration_seconds": 5,
                        "seed": 1,
                        "aspect_ratio": "16:9 (Widescreen)",
                        "megapixels": 1.0,
                    },
                    client_request_id=client_request_id,
                )
            )
        )

    def test_v4_comfy_request_never_dispatches_to_contract3(self) -> None:
        # A V4 schema/provider request must reach the V4 coordinator even when
        # its destination fields are omitted. Contract-3 is an incompatible
        # implementation seam and is deliberately hostile in this fixture.
        with mock.patch.object(
            self.api._comfy_provider_module,
            "comfy_submit",
            side_effect=AssertionError("Contract-3 submit must not run"),
        ), mock.patch.object(
            self.api._comfy_job_store_module.JobStore,
            "create_or_get_job",
            side_effect=AssertionError("Contract-3 ledger must not run"),
        ):
            result = self._v4_comfy_submit(client_request_id="cr-v4-dispatch")

        self.assertIn("details", result)
        self.assertEqual(result["details"]["row_contract"], 4)
        self.assertEqual(result["details"]["provider_id"], "comfyui-local")
        self.assertEqual(len(self.fake_client.submit_bodies), 1)

    def test_v4_h3_sampling_v2_route_submits_and_freezes_all_sampling_values(self) -> None:
        self.health_result = self.api.generation.StaticHealth(
            provider_id="comfyui-local", target_id="minimax-h3-t2v-sampling-v2",
            state="ready_static", checks={name: True for name in self.api.generation.contract.STATIC_HEALTH_CHECKS},
            inference_tested=False,
        )
        args = {
            "prompt": "exact artist prompt", "duration_seconds": 5, "seed": 1,
            "aspect_ratio": "16:9 (Widescreen)", "megapixels": 0.5,
            "steps": 37, "sampler_name": "euler", "scheduler": "beta",
        }
        result = self._v4_comfy_submit(args=args, client_request_id="cr-v2-route", target_id="minimax-h3-t2v-sampling-v2")
        self.assertIn("details", result)
        self.assertEqual(self.fake_client.submit_bodies[0]["prompt"]["105:9"]["inputs"]["steps"], 37)
        self.assertEqual(self.fake_client.submit_bodies[0]["prompt"]["105:9"]["inputs"]["scheduler"], "beta")
        self.assertEqual(self.fake_client.submit_bodies[0]["prompt"]["105:17"]["inputs"]["sampler_name"], "euler")
        # Lane p13b-vid item 0 (STALE value, VID-005 commit 8fd5b231): 1.5 MP is no H3 size any more (refused as
        # megapixels_not_offered); the offered Draft value 0.5 is submitted and frozen exactly like 1.5 was.
        row = self.api._comfy_store().get_scoped(studio_job_id=result["details"]["id"], expected_project_id=result["details"].get("project_id"), field_present="project_id" in result["details"])
        self.assertEqual(row.request["args"], args)
        self.assertEqual(row.target_id, "minimax-h3-t2v-sampling-v2")

    def test_v4_h3_sampling_v2_invalid_controls_reject_before_ledger_write(self) -> None:
        args = {
            "prompt": "exact artist prompt", "duration_seconds": 5, "seed": 1,
            "aspect_ratio": "16:9 (Widescreen)", "megapixels": 1.0,
            "steps": True, "sampler_name": "euler", "scheduler": "beta",
        }
        store = self.api._comfy_store()
        with mock.patch.object(store, "create_or_get_v4", wraps=store.create_or_get_v4) as create:
            result = self._v4_comfy_submit(args=args, client_request_id="cr-v2-invalid", target_id="minimax-h3-t2v-sampling-v2")
        self.assertIn("error", result)
        create.assert_not_called()
        self.assertEqual(self.fake_client.submit_bodies, [])

    def test_v4_identity_uses_hmac_projection_for_approved_roots(self) -> None:
        store = self.api._comfy_store()
        captured: dict[str, str] = {}
        original_create = store.create_or_get_v4

        def capture_create(**kwargs):
            captured.update(kwargs)
            return original_create(**kwargs)

        with mock.patch.object(store, "create_or_get_v4", side_effect=capture_create):
            result = run_async(
                self.api.submit(
                    self.api.SubmitRequest(
                        schema="studio.generation-request/1",
                        client_request_id="cr-identity-roots",
                        provider_id="comfyui-local",
                        target_id="minimax-h3-t2v",
                        args={
                            "prompt": "exact artist prompt",
                            "duration_seconds": 5,
                            "seed": 1,
                            "aspect_ratio": "16:9 (Widescreen)",
                            "megapixels": 1.0,
                        },
                        save_to=self.temp_dir.name,
                        requested_basename="take.mp4",
                        approved_roots=[self.temp_dir.name],
                    )
                )
            )

        self.assertIn("details", result)
        self.assertNotIn(self.temp_dir.name, captured["request_json"])
        self.assertNotIn("save_to", captured["request_json"])
        identity_payload = json.loads(captured["request_json"])
        self.assertRegex(identity_payload["approved_roots"][0], r"^[0-9a-f]{64}$")
        self.assertNotEqual(identity_payload["approved_roots"], [])

    def test_v4_exact_retry_rejects_changed_destination_or_basename_before_provider(self) -> None:
        first_dir = Path(self.temp_dir.name) / "first"
        second_dir = Path(self.temp_dir.name) / "second"
        first_dir.mkdir()
        second_dir.mkdir()
        common = dict(
            schema="studio.generation-request/1",
            client_request_id="cr-retry-destination",
            provider_id="comfyui-local",
            target_id="minimax-h3-t2v",
            args={
                "prompt": "exact artist prompt",
                "duration_seconds": 5,
                "seed": 1,
                "aspect_ratio": "16:9 (Widescreen)",
                "megapixels": 1.0,
            },
            approved_roots=[self.temp_dir.name],
        )
        first = run_async(
            self.api.submit(
                self.api.SubmitRequest(
                    **common, save_to=str(first_dir), requested_basename="take.mp4"
                )
            )
        )
        self.assertIn("details", first)
        provider_calls = len(self.fake_client.submit_bodies)
        for save_to, basename in (
            (str(second_dir), "take.mp4"),
            (str(first_dir), "other.mp4"),
        ):
            with self.subTest(save_to=save_to, basename=basename):
                rejected = run_async(
                    self.api.submit(
                        self.api.SubmitRequest(
                            **common,
                            save_to=save_to,
                            requested_basename=basename,
                        )
                    )
                )
                self.assertEqual(rejected["reason_code"], "invalid_request")
                self.assertEqual(len(self.fake_client.submit_bodies), provider_calls)

    def test_v4_invalid_basename_maps_invalid_request_before_admission(self) -> None:
        with mock.patch.object(
            self.api.PrivateOperations,
            "prepare",
            side_effect=AssertionError("admission must not run"),
        ):
            result = run_async(
                self.api.submit(
                    self.api.SubmitRequest(
                        schema="studio.generation-request/1",
                        client_request_id="cr-invalid-basename",
                        provider_id="comfyui-local",
                        target_id="minimax-h3-t2v",
                        args={"prompt": "x"},
                        save_to=self.temp_dir.name,
                        requested_basename="../escape.mp4",
                        approved_roots=[self.temp_dir.name],
                    )
                )
            )
        self.assertEqual(result["reason_code"], "output_name_invalid")  # lane p12-shl (BCK-023): its own code
        self.assertEqual(self.fake_client.submit_bodies, [])

    def test_comfy_submit_returns_studio_id_and_correlations(self) -> None:
        result = self._comfy_submit()
        self.assertIn("details", result)
        details = result["details"]
        self.assertTrue(details["id"].startswith("studio:"))
        self.assertEqual(details["provider_id"], "comfyui-local")
        self.assertEqual(details["target_id"], "minimax-h3-t2v")
        self.assertEqual(details["provider_job_id"], "comfy-p-1")
        self.assertEqual(details["status"], "queued")
        self.assertEqual(details["requested_basename"], "generation.mp4")
        self.assertIsInstance(details["queued_at"], float)
        self.assertIsNone(details["running_at"])
        self.assertIsNone(details["completed_at"])
        self.assertEqual(len(self.fake_client.submit_bodies), 1)
        body = self.fake_client.submit_bodies[0]
        self.assertEqual(body["extra_data"]["studio"]["client_request_id"], "cr-route")

    def test_comfy_submit_static_health_failure_never_calls_prompt(self) -> None:
        self.health_result = self.api.generation.StaticHealth(
            provider_id="comfyui-local",
            target_id="minimax-h3-t2v",
            state="unverified_runtime",
            checks={
                "reachable": True,
                "runtime_version": False,
                "required_classes": False,
                "input_schema": False,
                "required_models": False,
                "workflow_integrity": True,
            },
            inference_tested=False,
            reason_code="unverified_runtime",
        )

        result = self._comfy_submit(client_request_id="cr-health-blocked")

        self.assertEqual(result["reason_code"], "unverified_runtime")
        self.assertEqual(result["error"], "Runtime not verified")
        self.assertEqual(self.fake_client.submit_bodies, [])

    def test_comfy_submit_exact_retry_recovers_when_runtime_is_no_longer_ready(self) -> None:
        first = self._comfy_submit(client_request_id="cr-health-retry")
        self.health_result = self.api.generation.StaticHealth(
            provider_id="comfyui-local",
            target_id="minimax-h3-t2v",
            state="unverified_runtime",
            checks={
                "reachable": True,
                "runtime_version": False,
                "required_classes": False,
                "input_schema": False,
                "required_models": False,
                "workflow_integrity": True,
            },
            inference_tested=False,
            reason_code="unverified_runtime",
        )

        retried = self._comfy_submit(client_request_id="cr-health-retry")

        self.assertEqual(retried["details"]["id"], first["details"]["id"])
        self.assertEqual(len(self.fake_client.submit_bodies), 1)

    def test_comfy_submit_missing_client_request_id_rejected(self) -> None:
        result = self._comfy_submit(client_request_id="")
        self.assertIn("error", result)

    def test_comfy_submit_wrong_provider_rejected(self) -> None:
        store = self.api._comfy_store()
        with mock.patch.object(store, "create_or_get_v4", wraps=store.create_or_get_v4) as create_row, mock.patch.object(
            self.api.PrivateOperations, "prepare", autospec=True
        ) as prepare_admission, mock.patch.object(
            self.api.flux3_provider, "submit_managed", new=mock.AsyncMock()
        ) as provider_submit:
            result = run_async(
                self.api.submit(
                    self.api.SubmitRequest(
                        schema="studio.generation-request/1",
                        provider_id="flux3-managed",
                        target_id="minimax-h3-t2v",
                        args={"prompt": "x"},
                        client_request_id="cr-x",
                    )
                )
            )
        self.assertIn("error", result)
        self.assertEqual(create_row.call_count, 0)
        self.assertEqual(prepare_admission.call_count, 0)
        self.assertEqual(provider_submit.call_count, 0)

    def test_comfy_submit_wrong_target_never_calls_prompt(self) -> None:
        result = self._comfy_submit(
            client_request_id="cr-wrong-target",
            target_id="foreign-target",
        )

        self.assertEqual(result["reason_code"], "invalid_request")
        self.assertEqual(result["error"], "Generation request is invalid")
        self.assertEqual(self.fake_client.submit_bodies, [])

    def test_comfy_submit_foreign_health_identity_never_calls_prompt(self) -> None:
        self.health_result = self.api.generation.StaticHealth(
            provider_id="comfyui-local",
            target_id="foreign-target",
            state="ready_static",
            checks={name: True for name in self.api.generation.contract.STATIC_HEALTH_CHECKS},
            inference_tested=False,
        )

        result = self._comfy_submit(client_request_id="cr-foreign-health")

        self.assertEqual(result["reason_code"], "invalid_request")
        self.assertEqual(result["error"], "Generation request is invalid")
        self.assertEqual(self.fake_client.submit_bodies, [])

    def test_comfy_submit_foreign_health_provider_never_calls_prompt(self) -> None:
        self.health_result = self.api.generation.StaticHealth(
            provider_id="foreign-provider",
            target_id="minimax-h3-t2v",
            state="ready_static",
            checks={name: True for name in self.api.generation.contract.STATIC_HEALTH_CHECKS},
            inference_tested=False,
        )

        result = self._comfy_submit(client_request_id="cr-foreign-health-provider")

        self.assertEqual(result["reason_code"], "invalid_request")
        self.assertEqual(result["error"], "Generation request is invalid")
        self.assertEqual(self.fake_client.submit_bodies, [])

    def test_comfy_submit_unknown_provider_falls_back_legacy_error(self) -> None:
        # provider_id set but not comfyui-local: the route rejects it cleanly
        # instead of pretending the legacy FLUX route understands versioning.
        result = run_async(
            self.api.submit(
                self.api.SubmitRequest(
                    provider_id="not-a-provider",
                    args={"prompt": "x"},
                )
            )
        )
        self.assertIn("error", result)

    def test_comfy_submit_error_does_not_echo_internal_paths(self) -> None:
        # A catastrophic ledger failure must not leak file paths into the
        # response; the route maps to a stable generic message.
        def explode(*args, **kwargs):
            raise OSError("C:\\Users\\artist\\AppData\\Local\\hermes\\secret.db is locked")

        self.api._comfy_job_store = None
        with mock.patch.object(self.api._comfy_job_store_module, "JobStore", side_effect=explode):
            result = self._comfy_submit()
        self.assertIn("error", result)
        self.assertNotIn("secret.db", result["error"])
        self.assertNotIn("AppData", result["error"])

    def test_legacy_flux_submit_unchanged(self) -> None:
        paid = offer_paid_targets(self.api)  # lane p5-vid: kept FLUX logic, test-only registry
        paid.start()
        self.addCleanup(paid.stop)
        captured: dict = {}

        async def fake_handler(args: dict, **kwargs: object) -> str:
            captured.update(args)
            return json.dumps({"id": "flux-1", "status": "queued", "retry_after": 3})

        with mock.patch.object(self.api.flux3, "_handle_text_to_video", fake_handler):
            result = run_async(
                self.api.submit(self.api.SubmitRequest(mode="text_to_video", args={"prompt": "x"}))
            )
        self.assertEqual(captured, {"prompt": "x"})
        self.assertEqual(result["id"], "flux-1")

    def test_comfy_poll_returns_studio_row(self) -> None:
        submitted = self._comfy_submit()
        studio_id = submitted["details"]["id"]
        self.queue_result = {"queue_running": [], "queue_pending": []}
        self.fake_client.queue_result = self.queue_result
        result = run_async(self.api.poll(self.api.PollRequest(id=studio_id)))
        self.assertEqual(result["details"]["id"], studio_id)
        self.assertEqual(result["details"]["status"], "queued")

    def test_comfy_poll_still_fails_a_contract3_video_submit_with_no_answer(self) -> None:
        store = self.api._comfy_store()
        request = self.api.generation.GenerationRequest(
            client_request_id="lost-contract3-video", provider_id="comfyui-local",
            target_id="minimax-h3-t2v", args={"prompt": "A test video"},
        )
        job = store.create_or_get_job(request, state="submitting", now=1000.0)
        self.fake_client.calls.clear()
        for timestamp in (1039.0, 1078.0, 1113.0):
            with mock.patch.object(self.api._comfy_provider_module.time, "time", return_value=timestamp):
                result = run_async(self.api.poll(self.api.PollRequest(id=job.studio_job_id)))
            if timestamp < 1113.0:
                self.assertIsNone(result["reason_code"], result)
        self.assertEqual(result["details"]["status"], "failed")
        self.assertEqual(result["reason_code"], "submission_unknown")
        self.assertEqual(store.get_job(job.studio_job_id).reason_code, "submission_unknown")
        self.assertEqual(self.fake_client.calls, [])

    def test_v4_missing_is_recovery_only_until_durable_sixty_second_age(self) -> None:
        store = self.api._comfy_store()
        submitted = self._v4_comfy_submit(client_request_id="cr-missing-grace")
        studio_id = submitted["details"]["id"]
        connection = store._connect()
        try:
            connection.execute(
                "UPDATE studio_jobs SET updated_at = ? WHERE studio_job_id = ?",
                (1000.0, studio_id),
            )
            connection.commit()
        finally:
            connection.close()
        missing = self.api._comfy_provider_module.ComfyPollOutcome(
            "missing", "missing", reason_code="job_lost"
        )
        with mock.patch.object(
            self.api._comfy_provider_module,
            "comfy_poll_v4",
            new=mock.AsyncMock(return_value=missing),
        ), mock.patch.object(self.api.time, "time", return_value=1059.0):
            within_grace = run_async(self.api.poll(self.api.PollRequest(id=studio_id)))
        self.assertEqual(within_grace["details"]["status"], "queued")
        self.assertIsNone(within_grace["reason_code"])

        with mock.patch.object(
            self.api._comfy_provider_module,
            "comfy_poll_v4",
            new=mock.AsyncMock(return_value=missing),
        ), mock.patch.object(self.api.time, "time", return_value=1060.0):
            expired = run_async(self.api.poll(self.api.PollRequest(id=studio_id)))
        self.assertEqual(expired["details"]["status"], "failed")
        self.assertEqual(expired["reason_code"], "job_lost")

    def test_v4_transport_is_recovery_only_even_after_grace_age(self) -> None:
        store = self.api._comfy_store()
        submitted = self._v4_comfy_submit(client_request_id="cr-transport-grace")
        studio_id = submitted["details"]["id"]
        connection = store._connect()
        try:
            connection.execute(
                "UPDATE studio_jobs SET updated_at = ? WHERE studio_job_id = ?",
                (1000.0, studio_id),
            )
            connection.commit()
        finally:
            connection.close()
        transport = self.api._comfy_provider_module.ComfyPollOutcome(
            "transport_error", "missing", reason_code="unreachable"
        )
        with mock.patch.object(
            self.api._comfy_provider_module,
            "comfy_poll_v4",
            new=mock.AsyncMock(return_value=transport),
        ), mock.patch.object(self.api.time, "time", return_value=5000.0):
            result = run_async(self.api.poll(self.api.PollRequest(id=studio_id)))
        self.assertEqual(result["details"]["status"], "queued")
        self.assertIsNone(result["reason_code"])

    def test_comfy_cancel_queued_returns_cancelled_receipt_and_exact_provider_call(self) -> None:
        submitted = self._comfy_submit(client_request_id="cr-route-cancel")
        studio_id = submitted["details"]["id"]
        self.fake_client.calls.clear()

        result = run_async(self.api.cancel(self.api.CancelRequest(id=studio_id)))

        self.assertEqual(result["details"]["id"], studio_id)
        self.assertEqual(result["details"]["status"], "cancelled")
        self.assertEqual(result["reason_code"], "cancelled")
        self.assertEqual(self.fake_client.calls, [("cancel_prompt", "comfy-p-1")])

    def test_cancel_rejects_non_studio_id_without_provider_call(self) -> None:
        self.fake_client.calls.clear()

        result = run_async(self.api.cancel(self.api.CancelRequest(id="flux-foreign-job")))

        self.assertEqual(result["error"], "Generation request is invalid")
        self.assertEqual(self.fake_client.calls, [])

    def test_cancel_terminal_replay_is_finite_and_does_not_call_provider_twice(self) -> None:
        submitted = self._comfy_submit(client_request_id="cr-route-cancel-replay")
        studio_id = submitted["details"]["id"]
        first = run_async(self.api.cancel(self.api.CancelRequest(id=studio_id)))
        self.assertEqual(first["details"]["status"], "cancelled")
        calls_after_first = list(self.fake_client.calls)

        second = run_async(self.api.cancel(self.api.CancelRequest(id=studio_id)))

        self.assertEqual(second["error"], "Comfy cancellation failed: Generation request is invalid")
        self.assertEqual(self.fake_client.calls, calls_after_first)

    def test_cancel_client_failure_is_finite_and_leaves_ledger_queued(self) -> None:
        submitted = self._comfy_submit(client_request_id="cr-route-cancel-error")
        studio_id = submitted["details"]["id"]
        self.fake_client.cancel_error = self.api._comfy_provider_module.ComfyClientError(
            r"C:\Users\artist\secret\comfy.sock failed",
            reason_code="unreachable",
        )

        result = run_async(self.api.cancel(self.api.CancelRequest(id=studio_id)))

        self.assertEqual(result["error"], "Comfy cancellation failed: ComfyUI is unreachable")
        self.assertNotIn("secret", result["error"])
        self.assertEqual(self.api._comfy_store().get_job(studio_id).state, "queued")

    def test_comfy_poll_passes_manifest_to_enable_publication(self) -> None:
        # comfy_poll only captures output identity and publishes when a
        # manifest is provided; the poll route must pass profile.manifest so
        # a ready job actually publishes instead of stalling unpublished.
        submitted = self._comfy_submit()
        studio_id = submitted["details"]["id"]
        captured: list[tuple] = []

        async def fake_comfy_poll(**kwargs):
            captured.append(kwargs)
            from types import SimpleNamespace as _SNS

            return _SNS(studio_job_id=studio_id, state="queued", request={}, provider_job_id="p")

        from types import SimpleNamespace

        with mock.patch.object(
            self.api._comfy_provider_module, "comfy_poll", new=fake_comfy_poll
        ), mock.patch.object(
            self.api, "_comfy_assets", return_value=(SimpleNamespace(manifest={"id": "minimax-h3-t2v"}), {})
        ):
            result = run_async(self.api.poll(self.api.PollRequest(id=studio_id)))
        self.assertTrue(captured, "comfy_poll was not called")
        self.assertIn("manifest", captured[0])
        self.assertEqual(captured[0]["manifest"]["id"], "minimax-h3-t2v")

    def test_comfy_poll_publishes_ready_job_with_identity(self) -> None:
        # A ready job with captured output identity must proceed to safe
        # publication on poll; the route calls publish_job_output with the
        # frozen destination.
        submitted = self._comfy_submit()
        studio_id = submitted["details"]["id"]
        published: list[dict] = []
        # Make the ledger record ready with an identity (as comfy_poll would).
        self.api._comfy_store().transition(studio_id, "ready", now=1000.0)
        self.api._comfy_store().set_output_identity(
            studio_id,
            {"filename": "out.mp4", "subfolder": "video", "type": "output"},
        )
        ready_record = self.api._comfy_store().get_job(studio_id)

        async def fake_publish(**kwargs):
            published.append(kwargs)
            return self.api._comfy_store().get_job(studio_id)

        from types import SimpleNamespace

        with mock.patch.object(
            self.api._comfy_provider_module, "comfy_poll", new=mock.AsyncMock(return_value=ready_record)
        ), mock.patch.object(
            self.api, "_comfy_assets", return_value=(SimpleNamespace(manifest={"id": "minimax-h3-t2v"}), {})
        ), mock.patch.object(
            self.api._comfy_provider_module, "publish_job_output", new=fake_publish
        ):
            result = run_async(self.api.poll(self.api.PollRequest(id=studio_id)))
        self.assertTrue(published, "publish_job_output was not called")
        self.assertEqual(published[0]["studio_job_id"], studio_id)
        self.assertEqual(published[0]["manifest"]["id"], "minimax-h3-t2v")
        self.assertEqual(result["details"]["status"], "ready")

    def test_legacy_flux_poll_unchanged(self) -> None:
        captured: dict = {}
        expected = json.dumps({"id": "flux-1", "status": "running"})

        async def fake_poll(args: dict, **kwargs: object) -> str:
            captured.update(args)
            return expected

        with mock.patch.object(self.api.flux3, "_handle_get_result", fake_poll):
            result = run_async(self.api.poll(self.api.PollRequest(id="flux-1")))
        self.assertEqual(captured, {"id": "flux-1"})
        self.assertEqual(result["id"], "flux-1")


class ManagedMediaRouteTests(unittest.TestCase):
    """Managed V4 media must be pinned, consumed, uploaded, then submitted."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        paid = offer_paid_targets(self.api)  # lane p5-vid: kept managed FLUX media logic, test-only registry
        paid.start()
        self.addCleanup(paid.stop)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        approve_for_test(self, self.api, self.temp_dir.name)  # lane p5-prj: the artist approved the test folder
        self.api._comfy_job_store = self.api._comfy_job_store_module.JobStore(
            Path(self.temp_dir.name) / "jobs.sqlite3"
        )
        self.addCleanup(self.api._comfy_job_store.close)
        self.addCleanup(self._reset_comfy_store)
        self.addCleanup(self.api._vq_stop)  # the watcher of open takes holds the store: it ends before the folder goes
        self.events: list[tuple] = []
        self.raw_path = str(Path(self.temp_dir.name) / "opening.png")
        self.pinned = type(
            "Pinned",
            (),
            {
                "field": "input_image",
                "index": 0,
                "canonical_identity": "1" * 64,
                "safe_suffix": ".png",
            },
        )()

        class Boundary:
            def canonical_handle_identity(_self, value):
                return "root-identity"

            def profile_identity_key(_self):
                return b"k" * 32

            def validate_input(_self, value, roots):
                return type("Identity", (), {"canonical_path": value})()

            def pin_local_media(_self, value, *, approved_roots, field, index):
                self.events.append(("pin", value, tuple(approved_roots), field, index))
                return self.pinned

            def consume_pinned_media(_self, pinned, max_bytes=None):
                self.events.append(("consume", pinned))
                return b"pinned-image-bytes"

            def abort_pinned_media(_self, pinned):
                self.events.append(("abort", pinned))

        self.boundary = Boundary()
        self.boundary_patcher = mock.patch.object(self.api, "_v4_path_boundary", return_value=self.boundary)
        self.boundary_patcher.start()
        self.addCleanup(self.boundary_patcher.stop)

        class Operations:
            def prepare(_self, **kwargs):
                return type("Prepared", (), {"destination_identity": "a" * 64})()

            def abort_prepared(_self, op):
                self.events.append(("abort_prepared", op))

            def mark_ledgered(_self, op, row):
                return type("Operation", (), {})()

            def mark_submit_started(_self, op):
                self.events.append(("mark_submit_started",))

            def mark_submit_result(_self, op, row):
                self.events.append(("mark_submit_result",))

            def validate_exact_retry(_self, row, *, destination, requested_basename):
                self.events.append(("validate_exact_retry",))

        self.operations = Operations()
        self.api._private_operations = self.operations
        self.api._private_operations_store_marker = self.api._comfy_store().path
        self.addCleanup(self._reset_private_operations)

        self.upload = mock.AsyncMock(return_value="nous-upload:image")
        self.submit_managed = mock.AsyncMock(
            return_value=self.api._flux3_provider_module.ManagedSubmitOutcome(
                "accepted", "managed-job-1", status="Queued"
            )
        )
        self.upload_patcher = mock.patch.object(
            self.api.flux3_provider, "upload_managed_media", new=self.upload
        )
        self.submit_patcher = mock.patch.object(
            self.api.flux3_provider, "submit_managed", new=self.submit_managed
        )
        self.upload_patcher.start()
        self.submit_patcher.start()
        self.addCleanup(self.upload_patcher.stop)
        self.addCleanup(self.submit_patcher.stop)

        original_pin = self.boundary.pin_local_media
        original_consume = self.boundary.consume_pinned_media
        self.boundary.pin_local_media = original_pin
        self.boundary.consume_pinned_media = original_consume

    def _reset_comfy_store(self) -> None:
        self.api._comfy_job_store = None

    def _reset_private_operations(self) -> None:
        self.api._private_operations = None
        self.api._private_operations_store_marker = None

    def _request(
        self,
        *,
        args: dict,
        client_request_id: str = "managed-media-image",
        target_id: str = "image-to-video",
    ):
        return self.api.SubmitRequest(
            schema="studio.generation-request/1",
            provider_id="flux3-managed",
            target_id=target_id,
            args=args,
            client_request_id=client_request_id,
            save_to=self.temp_dir.name,
            requested_basename="take.mp4",
            approved_roots=[self.temp_dir.name],
        )

    def test_managed_media_preparation_accepts_real_pinned_media_shape(self) -> None:
        root = Path(self.temp_dir.name)
        media_root = root / "media"
        media_root.mkdir()
        source = media_root / "opening.png"
        source.write_bytes(b"\x89PNG\r\n\x1a\nreal-pinned-media")
        boundary = self.api.studio_core.PathBoundary(hermes_home=root / "hermes")
        request = self.api.SubmitRequest(
            schema="studio.generation-request/1",
            provider_id="flux3-managed",
            target_id="image-to-video",
            args={"prompt": "move", "input_image": str(source)},
            client_request_id="managed-real-pinned-shape",
            save_to=self.temp_dir.name,
            requested_basename="take.mp4",
            approved_roots=[str(media_root)],
        )

        with mock.patch.object(self.api, "_v4_path_boundary", return_value=boundary):
            identity_args, operational_args, returned_boundary, pinned = (
                self.api._v4_prepare_managed_media(request)
            )
        try:
            self.assertIs(returned_boundary, boundary)
            self.assertEqual(len(pinned), 1)
            lease = pinned[0][2]
            self.assertRegex(lease.canonical_identity, r"^[0-9a-f]{64}$")
            expected_identity = self.api._request_identity_module.path_identity(
                boundary.validate_input(str(source), (str(media_root),)).canonical_path,
                boundary.profile_identity_key(),
            )
            self.assertEqual(identity_args["input_image"], expected_identity)
            self.assertNotIn(str(source), repr(identity_args))
            self.assertEqual(operational_args["input_image"], str(source))
        finally:
            for _field, _index, lease in pinned:
                boundary.abort_pinned_media(lease)

    def test_managed_local_image_pins_consumes_uploads_and_submits_only_opaque_ref(self) -> None:
        request = self._request(
            args={"prompt": "move", "input_image": self.raw_path},
        )
        self.boundary.pin_local_media = mock.Mock(side_effect=self.boundary.pin_local_media)
        self.boundary.consume_pinned_media = mock.Mock(side_effect=self.boundary.consume_pinned_media)

        result = run_async(self.api.submit(request))

        self.assertEqual(result["details"]["provider_job_id"], "managed-job-1")
        self.assertEqual(
            [event[0] for event in self.events if event[0] in {"pin", "consume", "abort"}],
            ["pin", "consume"],
        )
        self.boundary.pin_local_media.assert_called_once_with(
            self.raw_path,
            approved_roots=(self.temp_dir.name,),
            field="input_image",
            index=0,
        )
        self.boundary.consume_pinned_media.assert_called_once_with(self.pinned, max_bytes=10 * 1024 * 1024)
        self.upload.assert_awaited_once_with(
            data=b"pinned-image-bytes",
            permitted=("image",),
            safe_suffix=".png",
            client_request_id="managed-media-image",
        )
        self.submit_managed.assert_awaited_once()
        submitted_args = self.submit_managed.await_args.kwargs["args"]
        self.assertEqual(submitted_args["input_image"], "nous-upload:image")
        self.assertNotIn(self.raw_path, repr(submitted_args))

    def test_managed_local_video_uses_video_bound_and_opaque_ref(self) -> None:
        self.pinned.field = "input_video"
        self.pinned.safe_suffix = ".mp4"
        request = self._request(
            args={"prompt": "continue", "input_video": self.raw_path},
            client_request_id="managed-media-video",
            target_id="video-continuation",
        )
        self.boundary.pin_local_media = mock.Mock(side_effect=self.boundary.pin_local_media)
        self.boundary.consume_pinned_media = mock.Mock(side_effect=self.boundary.consume_pinned_media)
        self.upload.reset_mock()
        self.upload.return_value = "nous-upload:video"

        result = run_async(self.api.submit(request))

        self.assertEqual(result["details"]["provider_job_id"], "managed-job-1")
        self.boundary.pin_local_media.assert_called_once_with(
            self.raw_path,
            approved_roots=(self.temp_dir.name,),
            field="input_video",
            index=0,
        )
        self.boundary.consume_pinned_media.assert_called_once_with(self.pinned, max_bytes=50 * 1024 * 1024)
        self.upload.assert_awaited_once_with(
            data=b"pinned-image-bytes",
            permitted=("video",),
            safe_suffix=".mp4",
            client_request_id="managed-media-video",
        )
        submitted_args = self.submit_managed.await_args.kwargs["args"]
        self.assertEqual(submitted_args["input_video"], "nous-upload:video")
        self.assertNotIn(self.raw_path, repr(submitted_args))

    def test_managed_keyframe_list_uploads_each_local_medium_sequentially(self) -> None:
        first_path = str(Path(self.temp_dir.name) / "first.png")
        second_path = str(Path(self.temp_dir.name) / "second.png")
        leases = []
        for index, path in enumerate((first_path, second_path)):
            leases.append(
                type(
                    "Pinned",
                    (),
                    {
                        "field": "input_images",
                        "index": index,
                        "canonical_identity": f"{index + 1:064x}",
                        "safe_suffix": ".png",
                    },
                )()
            )

        def pin(value, *, approved_roots, field, index):
            self.events.append(("pin", value, field, index))
            return leases[index]

        def consume(lease, max_bytes=None):
            self.events.append(("consume", lease.index, max_bytes))
            return f"bytes-{lease.index}".encode()

        self.boundary.pin_local_media = mock.Mock(side_effect=pin)
        self.boundary.consume_pinned_media = mock.Mock(side_effect=consume)
        self.upload.side_effect = ["nous-upload:key1", "nous-upload:key2"]
        request = self._request(
            args={
                "prompt": "move between frames",
                "input_images": [first_path, second_path],
                "keyframe_indices": [0, 24],
            },
            client_request_id="managed-media-keyframes",
            target_id="keyframes-to-video",
        )

        result = run_async(self.api.submit(request))

        self.assertEqual(result["details"]["provider_job_id"], "managed-job-1")
        self.assertEqual(
            [event[0] for event in self.events if event[0] in {"pin", "consume"}],
            ["pin", "pin", "consume", "consume"],
        )
        self.assertEqual(self.upload.await_count, 2)
        self.assertEqual(
            [call.kwargs["data"] for call in self.upload.await_args_list],
            [b"bytes-0", b"bytes-1"],
        )
        submitted_args = self.submit_managed.await_args.kwargs["args"]
        self.assertEqual(
            submitted_args["input_images"], ["nous-upload:key1", "nous-upload:key2"]
        )
        self.assertNotIn(first_path, repr(submitted_args))
        self.assertNotIn(second_path, repr(submitted_args))

    def test_managed_second_upload_failure_closes_each_consumed_lease_and_never_submits(self) -> None:
        paths = [
            str(Path(self.temp_dir.name) / "fail-first.png"),
            str(Path(self.temp_dir.name) / "fail-second.png"),
        ]
        leases = [
            type(
                "Pinned",
                (),
                {
                    "field": "input_images",
                    "index": index,
                    "canonical_identity": f"{index + 1:064x}",
                    "safe_suffix": ".png",
                },
            )()
            for index, path in enumerate(paths)
        ]

        def pin(value, *, approved_roots, field, index):
            self.events.append(("pin", index))
            return leases[index]

        def consume(lease, max_bytes=None):
            self.events.append(("consume", lease.index))
            self.events.append(("close", lease.index))
            return f"failure-bytes-{lease.index}".encode()

        async def upload(*, data, permitted, safe_suffix, client_request_id):
            index = int(data.rsplit(b"-", 1)[1])
            self.events.append(("upload", index))
            if index == 1:
                raise RuntimeError("second upload failed")
            return "nous-upload:first"

        self.boundary.pin_local_media = mock.Mock(side_effect=pin)
        self.boundary.consume_pinned_media = mock.Mock(side_effect=consume)
        self.upload.side_effect = upload
        request = self._request(
            args={"prompt": "fail second", "input_images": paths, "keyframe_indices": [0, 24]},
            client_request_id="managed-media-failure",
            target_id="keyframes-to-video",
        )

        result = run_async(self.api.submit(request))

        self.assertIn("error", result)
        self.assertEqual(self.submit_managed.await_count, 0)
        self.assertEqual(
            [event[0:2] for event in self.events if event[0] in {"pin", "consume", "close", "upload"}],
            [
                ("pin", 0),
                ("pin", 1),
                ("consume", 0),
                ("close", 0),
                ("upload", 0),
                ("consume", 1),
                ("close", 1),
                ("upload", 1),
            ],
        )

    def test_managed_cancellation_aborts_current_and_remaining_pinned_leases(self) -> None:
        paths = [
            str(Path(self.temp_dir.name) / "cancel-first.png"),
            str(Path(self.temp_dir.name) / "cancel-second.png"),
        ]
        leases = [
            type(
                "Pinned",
                (),
                {
                    "field": "input_images",
                    "index": index,
                    "canonical_identity": f"{index + 1:064x}",
                    "safe_suffix": ".png",
                },
            )()
            for index, path in enumerate(paths)
        ]

        def pin(value, *, approved_roots, field, index):
            self.events.append(("pin", index))
            return leases[index]

        def consume(lease, max_bytes=None):
            self.events.append(("consume", lease.index))
            if lease.index == 1:
                raise asyncio.CancelledError()
            self.events.append(("close", lease.index))
            return b"cancel-first-bytes"

        def abort(lease):
            self.events.append(("abort", lease.index))

        self.boundary.pin_local_media = mock.Mock(side_effect=pin)
        self.boundary.consume_pinned_media = mock.Mock(side_effect=consume)
        self.boundary.abort_pinned_media = mock.Mock(side_effect=abort)
        request = self._request(
            args={"prompt": "cancel", "input_images": paths, "keyframe_indices": [0, 24]},
            client_request_id="managed-media-cancel",
            target_id="keyframes-to-video",
        )

        with self.assertRaises(asyncio.CancelledError):
            run_async(self.api.submit(request))

        self.assertEqual(self.upload.await_count, 1)
        self.assertEqual(self.submit_managed.await_count, 0)
        self.assertEqual(
            [event for event in self.events if event[0] in {"pin", "consume", "close", "abort"}],
            [
                ("pin", 0),
                ("pin", 1),
                ("consume", 0),
                ("close", 0),
                ("consume", 1),
                ("abort", 1),
            ],
        )


    def test_managed_remote_media_stays_untouched_without_pin_or_upload(self) -> None:
        remote = "https://media.example/opening.png"
        request = self._request(
            args={"prompt": "remote", "input_image": remote},
            client_request_id="managed-media-remote",
        )
        self.boundary.pin_local_media = mock.Mock(side_effect=AssertionError("remote media must not pin"))
        self.boundary.consume_pinned_media = mock.Mock(side_effect=AssertionError("remote media must not consume"))

        result = run_async(self.api.submit(request))

        self.assertEqual(result["details"]["provider_job_id"], "managed-job-1")
        self.assertEqual(self.upload.await_count, 0)
        self.submit_managed.assert_awaited_once()
        self.assertEqual(
            self.submit_managed.await_args.kwargs["args"]["input_image"], remote
        )

    def test_managed_text_to_video_removes_irrelevant_media_before_pin_or_submit(self) -> None:
        self.boundary.pin_local_media = mock.Mock(side_effect=AssertionError("text mode must not pin media"))
        request = self._request(
            args={"prompt": "text only", "input_image": self.raw_path},
            client_request_id="managed-media-text",
            target_id="text-to-video",
        )

        result = run_async(self.api.submit(request))

        self.assertEqual(result["details"]["provider_job_id"], "managed-job-1")
        self.assertEqual(self.upload.await_count, 0)
        submitted_args = self.submit_managed.await_args.kwargs["args"]
        self.assertEqual(submitted_args, {"prompt": "text only"})
        self.assertNotIn(self.raw_path, repr(submitted_args))

    def test_managed_exact_retry_reuses_accepted_row_without_pin_upload_or_submit(self) -> None:
        self.boundary.pin_local_media = mock.Mock(side_effect=self.boundary.pin_local_media)
        self.boundary.consume_pinned_media = mock.Mock(side_effect=self.boundary.consume_pinned_media)
        request = self._request(
            args={"prompt": "retry", "input_image": self.raw_path},
            client_request_id="managed-media-retry",
        )

        first = run_async(self.api.submit(request))
        pin_calls = self.boundary.pin_local_media.call_count
        upload_calls = self.upload.await_count
        submit_calls = self.submit_managed.await_count
        second = run_async(self.api.submit(request))

        self.assertEqual(first["details"]["id"], second["details"]["id"])
        self.assertEqual(self.boundary.pin_local_media.call_count, pin_calls)
        self.assertEqual(self.upload.await_count, upload_calls)
        self.assertEqual(self.submit_managed.await_count, submit_calls)

    def test_managed_local_media_without_approved_root_fails_before_admission(self) -> None:
        request = self._request(
            args={"prompt": "confined", "input_image": self.raw_path},
            client_request_id="managed-media-no-root",
        )
        request.approved_roots = []
        self.operations.prepare = mock.Mock(side_effect=AssertionError("admission must not run"))

        result = run_async(self.api.submit(request))

        self.assertEqual(result["reason_code"], "output_folder_not_approved")  # lane p12-shl (BCK-023): its own code
        self.assertEqual(self.upload.await_count, 0)
        self.assertEqual(self.submit_managed.await_count, 0)
        self.assertEqual(self.operations.prepare.call_count, 0)

    def test_managed_poll_maps_normalized_terminal_status_without_unknown_error(self) -> None:
        submitted = run_async(self.api.submit(self._request(
            args={"prompt": "moderated"},
            client_request_id="managed-terminal-status",
            target_id="text-to-video",
        )))
        studio_id = submitted["details"]["id"]
        operation = object()
        self.operations.load_for_job = mock.Mock(return_value=operation)
        self.operations.recover_delivery_before_provider = mock.Mock(return_value=None)
        self.operations.release_terminal_without_output = mock.Mock()
        outcome = self.api._flux3_provider_module.ManagedPollOutcome(
            "accepted", "moderated"
        )
        with mock.patch.object(
            self.api.flux3_provider,
            "poll_managed",
            new=mock.AsyncMock(return_value=outcome),
        ):
            result = run_async(self.api.poll(self.api.PollRequest(
                id=studio_id,
                expected_project_id=None,
            )))

        self.assertEqual(result["details"]["status"], "failed")
        self.assertEqual(result["reason_code"], "moderated")
        self.operations.release_terminal_without_output.assert_called_once()


class ManagedDownloadRouteTests(unittest.TestCase):
    """Contract-4 Managed sample download uses the approved client seam."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def _new_sink(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        sink = self.api._private_operations_module.ExclusiveSink(
            Path(temporary.name) / "sample.partial"
        )
        self.addCleanup(self._cleanup_sink, sink)
        return sink

    def test_v4_delivery_failure_releases_private_delivery_lock(self) -> None:
        events: list[str] = []

        class Sink:
            def request_abort(self):
                events.append("request_abort")

            def worker_finished(self):
                events.append("worker_finished")

            def abort_owned(self):
                events.append("abort_owned")

        delivery = object()
        sink = Sink()

        class Operations:
            def open_delivery(self, operation):
                return delivery

            def open_sink(self, opened):
                self.asserted = opened
                return sink

            def abort_delivery(self, opened):
                events.append("abort_delivery")
                self.asserted = opened

        operations = Operations()
        row = type("Row", (), {"studio_job_id": "job", "project_id": None})()
        with mock.patch.object(self.api, "_private_ops", return_value=operations), mock.patch.object(
            self.api,
            "_stream_managed_v4",
            new=mock.AsyncMock(side_effect=RuntimeError("stream failed")),
        ):
            with self.assertRaises(RuntimeError):
                run_async(self.api._v4_deliver_ready(row, object(), "https://media.example/x", "flux3-managed"))

        self.assertEqual(
            events,
            ["request_abort", "worker_finished", "abort_owned", "abort_delivery"],
        )

    def test_v4_delivery_cleanup_failure_still_releases_private_delivery_lock(self) -> None:
        events: list[str] = []

        class Sink:
            def request_abort(self):
                events.append("request_abort")

            def worker_finished(self):
                events.append("worker_finished")

            def abort_owned(self):
                events.append("abort_owned")
                raise RuntimeError("cleanup failed")

        delivery = object()

        class Operations:
            def open_delivery(self, operation):
                return delivery

            def open_sink(self, opened):
                return Sink()

            def abort_delivery(self, opened):
                events.append("abort_delivery")

        with mock.patch.object(self.api, "_private_ops", return_value=Operations()), mock.patch.object(
            self.api,
            "_stream_managed_v4",
            new=mock.AsyncMock(side_effect=ValueError("stream failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
                run_async(
                    self.api._v4_deliver_ready(
                        type("Row", (), {"studio_job_id": "job", "project_id": None})(),
                        object(),
                        "https://media.example/x",
                        "flux3-managed",
                    )
                )

        self.assertEqual(
            events,
            ["request_abort", "worker_finished", "abort_owned", "abort_delivery"],
        )

    def test_v4_open_sink_failure_releases_private_delivery_lock(self) -> None:
        events: list[str] = []
        delivery = object()

        class Operations:
            def open_delivery(self, operation):
                events.append("open_delivery")
                return delivery

            def open_sink(self, opened):
                events.append("open_sink")
                raise RuntimeError("sink rejected marker phase")

            def abort_delivery(self, opened):
                events.append("abort_delivery")

        with mock.patch.object(self.api, "_private_ops", return_value=Operations()):
            with self.assertRaisesRegex(RuntimeError, "sink rejected marker phase"):
                run_async(
                    self.api._v4_deliver_ready(
                        type("Row", (), {"studio_job_id": "job", "project_id": None})(),
                        object(),
                        "https://media.example/x",
                        "flux3-managed",
                    )
                )

        self.assertEqual(events, ["open_delivery", "open_sink", "abort_delivery"])

    @staticmethod
    def _cleanup_sink(sink) -> None:
        try:
            sink.request_abort()
        except BaseException:
            pass
        try:
            sink.worker_finished()
            sink.abort_owned()
        except BaseException:
            pass

    def test_managed_download_uses_injected_ssrf_client_without_auth_headers(self) -> None:
        sink = self._new_sink()
        calls: list[tuple] = []

        class Response:
            headers = {"Content-Length": str(65536)}

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, traceback):
                calls.append(("response-close",))
                return False

            async def aiter_bytes(self, chunk_size):
                self.assert_chunk_size = chunk_size
                yield b"x" * 65536

        response = Response()

        class Client:
            async def __aenter__(self):
                calls.append(("client-open",))
                return self

            async def __aexit__(self, exc_type, exc, traceback):
                calls.append(("client-close",))
                return False

            def stream(self, method, url, **kwargs):
                calls.append(("stream", method, url, kwargs))
                return response

        def approved_factory(**kwargs):
            calls.append(("factory", kwargs))
            return Client()

        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("direct urllib opener is forbidden"),
        ):
            result = run_async(
                self.api._stream_managed_v4(
                    "https://media.example/sample.mp4",
                    sink,
                    client_factory=approved_factory,
                )
            )

        self.assertEqual(result.bytes_written, 65536)
        self.assertEqual(sink.state, "closed")
        factory_kwargs = next(item[1] for item in calls if item[0] == "factory")
        self.assertEqual(factory_kwargs["follow_redirects"], True)
        self.assertEqual(factory_kwargs["max_redirects"], 5)
        stream_call = next(item for item in calls if item[0] == "stream")
        self.assertEqual(stream_call[1:3], ("GET", "https://media.example/sample.mp4"))
        self.assertNotIn("headers", stream_call[3])
        self.assertEqual(
            [item[0] for item in calls],
            ["factory", "client-open", "stream", "response-close", "client-close"],
        )

    def test_managed_download_rejects_non_https_and_cleans_partial(self) -> None:
        sink = self._new_sink()
        factory = mock.Mock(side_effect=AssertionError("invalid URL must not reach client"))

        with self.assertRaises(ValueError):
            run_async(
                self.api._stream_managed_v4(
                    "http://127.0.0.1/private.mp4",
                    sink,
                    client_factory=factory,
                )
            )

        self.assertEqual(sink.state, "aborted")
        self.assertFalse(sink.partial_path.exists())
        factory.assert_not_called()

    def test_managed_download_uses_approved_seam_for_redirect_and_local_rejection(self) -> None:
        for rejected_url in (
            "https://media.example/redirect-to-local.mp4",
            "https://127.0.0.1/private.mp4",
        ):
            with self.subTest(rejected_url=rejected_url):
                sink = self._new_sink()
                calls: list[tuple] = []

                class Client:
                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, exc_type, exc, traceback):
                        calls.append(("client-close",))
                        return False

                    def stream(self, method, url, **kwargs):
                        calls.append((method, url, kwargs))
                        raise RuntimeError("approved SSRF seam rejected target")

                def approved_factory(**kwargs):
                    calls.append(("factory", kwargs))
                    return Client()

                with self.assertRaises(ValueError) as caught:
                    run_async(
                        self.api._stream_managed_v4(
                            rejected_url,
                            sink,
                            client_factory=approved_factory,
                        )
                    )

                self.assertEqual(str(caught.exception), "managed sample download failed")
                self.assertEqual(sink.state, "aborted")
                self.assertFalse(sink.partial_path.exists())
                factory_kwargs = next(item[1] for item in calls if item[0] == "factory")
                self.assertEqual(factory_kwargs["max_redirects"], 5)
                stream_call = next(item for item in calls if item[0] in {"GET", "POST"})
                self.assertEqual(stream_call[0:2], ("GET", rejected_url))
                self.assertNotIn("headers", stream_call[2])

    def test_managed_download_rejects_malformed_declared_length_before_read(self) -> None:
        for declared in ("-1", "abc"):
            with self.subTest(declared=declared):
                sink = self._new_sink()

                class Response:
                    headers = {"Content-Length": declared}

                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, exc_type, exc, traceback):
                        return False

                    async def aiter_bytes(self, chunk_size):
                        raise AssertionError("malformed length must fail before read")
                        yield b""

                class Client:
                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, exc_type, exc, traceback):
                        return False

                    def stream(self, method, url, **kwargs):
                        return Response()

                with self.assertRaises(ValueError) as caught:
                    run_async(self.api._stream_managed_v4(
                        "https://media.example/bad-length.mp4",
                        sink,
                        client_factory=lambda **kwargs: Client(),
                    ))

                self.assertEqual(str(caught.exception), "generation output length is invalid")
                self.assertEqual(sink.state, "aborted")
                self.assertFalse(sink.partial_path.exists())

    def test_managed_download_failure_finishes_worker_before_owned_abort(self) -> None:
        sink = self._new_sink()

        class Response:
            headers = {"Content-Length": str(65536)}

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, traceback):
                return False

            async def aiter_bytes(self, chunk_size):
                yield b"x" * 65536
                raise RuntimeError("stream failed")

        class Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, traceback):
                return False

            def stream(self, method, url, **kwargs):
                return Response()

        with self.assertRaises(ValueError) as caught:
            run_async(
                self.api._stream_managed_v4(
                    "https://media.example/failure.mp4",
                    sink,
                    client_factory=lambda **kwargs: Client(),
                )
            )

        self.assertEqual(str(caught.exception), "managed sample download failed")
        self.assertEqual(sink.state, "aborted")
        self.assertTrue(sink._worker_done)
        self.assertFalse(sink.partial_path.exists())

    def test_managed_download_cancellation_joins_blocking_worker_and_removes_partial(self) -> None:
        sink = self._new_sink()
        started = threading.Event()
        release = threading.Event()

        class Response:
            headers = {"Content-Length": str(65536)}

            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, traceback):
                return False

            async def aiter_bytes(self, chunk_size):
                started.set()
                while not release.wait(0.01):
                    await asyncio.sleep(0)
                yield b"x" * 65536

        class Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, traceback):
                return False

            def stream(self, method, url, **kwargs):
                return Response()

        async def exercise() -> None:
            task = asyncio.create_task(
                self.api._stream_managed_v4(
                    "https://media.example/cancel.mp4",
                    sink,
                    client_factory=lambda **kwargs: Client(),
                )
            )
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2), "download worker did not start")

                task.cancel()
                await asyncio.sleep(0.02)
                self.assertFalse(task.done())
                self.assertEqual(sink.state, "abort_requested")
                caught_late = None
                try:
                    sink.write(b"late write")
                except BaseException as exc:
                    caught_late = exc
                self.assertIsNotNone(caught_late)
                self.assertEqual(type(caught_late).__name__, "DownloadError")

                task.cancel()
                await asyncio.sleep(0.02)
                self.assertFalse(task.done())
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task

        run_async(exercise())
        self.assertEqual(sink.state, "aborted")
        self.assertTrue(sink._worker_done)
        self.assertFalse(sink.partial_path.exists())


class ProjectScopeRouteTests(unittest.TestCase):
    """V4 wire models must freeze project ownership and reject extra keys."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def test_v4_submit_model_preserves_project_and_transient_reference_fields(self) -> None:
        project_id = "prj_" + "a" * 32
        request = self.api.SubmitRequest(
            schema="studio.generation-request/1",
            client_request_id="client-scope",
            provider_id="flux3-managed",
            target_id="text-to-video",
            args={"prompt": "x"},
            save_to="C:" + chr(92) + "renders",
            requested_basename="shot.mp4",
            approved_roots=["C:" + chr(92) + "renders"],
            project_id=project_id,
            project_ref={
                "project_id": project_id,
                "directory": "C:" + chr(92) + "film",
            },
        )
        self.assertEqual(request.project_id, project_id)
        self.assertEqual(request.requested_basename, "shot.mp4")
        self.assertEqual(request.project_ref.project_id, request.project_id)

    def test_followup_models_require_expected_project_scope_and_forbid_wire_extras(self) -> None:
        expected = "prj_" + "b" * 32
        poll = self.api.PollRequest(id="studio_scope", expected_project_id=expected)
        cancel = self.api.CancelRequest(id="studio_scope", expected_project_id=None)
        self.assertEqual(poll.expected_project_id, expected)
        self.assertIsNone(cancel.expected_project_id)
        with self.assertRaises(Exception):
            self.api.PollRequest(id="studio_scope", provider_id="flux3-managed")
        with self.assertRaises(Exception):
            self.api.CancelRequest(id="studio_scope", save_to="C:" + chr(92) + "renders")


if __name__ == "__main__":
    unittest.main(verbosity=2)
