from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name


_PROJECT_ID = "prj_99999999999999999999999999999999"
_BINDING_ID = "imgbind_12121212121212121212121212121212"
_FILM_REFERENCE_ID = "filmref_13131313131313131313131313131313"


class _FakeProducerJobs:
    """Minimal stand-in for the project-owned generation ledger."""

    def __init__(self) -> None:
        self.get_calls: list[str] = []
        self.job_state = "ready"
        self.job: dict[str, object] = {
            "image_producer_job_id": "imgjob_" + "a" * 32,
            "state": "ready",
            "provider": {"provider_id": "comfyui-local", "prompt_id": "p-1", "target_id": "krea2-turbo-t2i-create"},
            "publication_path": "materials/secret.png",
            # The ledger stores the whole request, so the origin of a job is a
            # backend fact - a caller never has to name it back at us.
            "request_snapshot": {
                "context_basis": {
                    "context_id": "imgctx_" + "2" * 32,
                    "work_id": "imgwork_" + "3" * 32,
                    "basis_kind": "draft",
                    "revision_id": None,
                },
            },
        }

    def get_job(self, job_id: str) -> dict[str, object]:
        self.get_calls.append(job_id)
        if job_id != self.job["image_producer_job_id"]:
            raise KeyError(job_id)
        job = copy.deepcopy(self.job)
        job["state"] = self.job_state
        return job


class _FakeImageStates:
    """Stand-in for the project's image state store."""

    def __init__(self) -> None:
        self.claims: list[tuple] = []
        self.ensured: list[str] = []
        self.kept: list[tuple] = []

    def enumerate_contexts(self):
        return [{
            "schema": "studio.image-state/2",
            "context_id": "imgctx_" + "2" * 32,
            "revision": 1,
            "state": {"works": [{
                "work_id": "imgwork_" + "3" * 32,
                "name": "Lead character",
                "saved_revisions": [{
                    "revision_id": "imgrev_" + "4" * 32,
                    "work_id": "imgwork_" + "3" * 32,
                    "parent_revision_id": None,
                    "saved_at": "2026-09-20T10:00:00Z",
                    "content": {"prompt": "a face"},
                    "selected_artifact": None,
                    "material_ids": [],
                    # must never reach the renderer
                    "owner_token": "imgtok_" + "9" * 32,
                }],
            }],
            "materials": [{"material_id": "imgmat_" + "7" * 32,
                           "publication_path": "materials/secret.png"}],
            "receipts": []},
        }]

    def require_owned(self, context_id):
        """The fake scope owns the one context it hands out."""
        if context_id != "imgctx_" + "2" * 32:
            raise ValueError("context-not-owned")
        return context_id

    def keep_draft_as_revision(self, context_id, work_id, name, operation_id):
        self.kept.append((context_id, work_id, name, operation_id))
        return {"revision_id": "imgrev_" + "4" * 32, "work_id": work_id,
                "context_id": context_id, "name": name}

    def ensure_working_context(self, operation_id):
        """Stand-in for the store creating a scratch context on first use."""
        self.ensured.append(operation_id)
        return {"context_id": "imgctx_" + "2" * 32, "work_id": "imgwork_" + "3" * 32,
                "draft_generation": 0}

    def load_current_owner(self, context_id, work_id, basis_kind, revision_id):
        self.claims.append((context_id, work_id, basis_kind, revision_id))
        if basis_kind == "draft":
            return {
                "context_id": context_id,
                "work_id": work_id,
                "basis_kind": "draft",
                "revision_id": None,
                "draft_generation": 0,
                "basis_content_sha256": "b" * 64,
                "owner_token": "imgtok_" + "5" * 32,
                "expected_revision": 3,
            }
        return {
            "context_id": context_id,
            "work_id": work_id,
            "basis_kind": "saved_revision",
            "revision_id": revision_id,
            "draft_generation": None,
            "basis_content_sha256": "b" * 64,
            "owner_token": "imgtok_" + "5" * 32,
            # a monotonic counter, not the revision id: the ledger checks it as an int
            "expected_revision": 3,
        }


class _FakeCoordinator:
    """Stand-in for the project-bound generation coordinator."""

    def __init__(self, ledger=None) -> None:
        self.status_calls: list[str] = []
        self.advance_to = "ready"
        self.ledger = ledger
        self.submits: list[tuple[str, dict, str | None]] = []
        self.result: dict[str, object] = {
            "image_producer_job_id": "imgjob_" + "c" * 32,
            "state": "queued",
            "provider": {"provider_id": "comfyui-local", "prompt_id": "p-9",
                         "target_id": "krea2-turbo-t2i-create", "client_request_id": "cr-1"},
            "publication_path": "materials/secret.png",
        }

    async def status(self, image_producer_job_id):
        """Reconciling a provider run is what advances a job - not a ledger read."""
        self.status_calls.append(image_producer_job_id)
        self.ledger.job_state = self.advance_to
        return {"image_producer_job_id": image_producer_job_id, "state": self.advance_to,
                "provider": {"provider_id": "comfyui-local", "target_id": "krea2-turbo-t2i-create"}}

    async def submit(self, idempotency_key, request_snapshot, *, client_request_id=None):
        self.submits.append((idempotency_key, copy.deepcopy(dict(request_snapshot)), client_request_id))
        return copy.deepcopy(self.result)


class _PassThroughCollector:
    """A collector that leaves the job as the ledger has it."""

    def __init__(self, producer: object) -> None:
        self.producer = producer

    async def collect(self, job_id: str, descriptor: object) -> object:
        # Not a ledger read the route made: answer from the fake's own record.
        job = copy.deepcopy(self.producer.job)
        job["state"] = self.producer.job_state
        return job


class _InitializedProject:
    def __init__(self, response: dict[str, object]) -> None:
        self.response = response
        self.producer = _FakeProducerJobs()
        self.producer_calls = 0
        self.coordinator = _FakeCoordinator(self.producer)
        self.coordinator_calls = 0
        self.states = _FakeImageStates()
        self.calls: list[tuple[str, str | None, str | None]] = []
        self.preview_calls: list[tuple[dict[str, object], str]] = []
        self.cancel_calls: list[tuple[dict[str, object], str]] = []
        self.prepare_calls: list[tuple[dict[str, object], str]] = []
        self.status_calls: list[tuple[dict[str, object], str]] = []
        self.preview_response: dict[str, object] = {
            "schema": "studio.image-operation/2",
            "kind": "film_image_preview_new_reference_ready",
            "owner_scope": "film_owner:" + _PROJECT_ID,
        }
        self.cancel_response: dict[str, object] = {
            "schema": "studio.image-operation/2",
            "kind": "film_image_preview_cancelled",
            "owner_scope": "film_owner:" + _PROJECT_ID,
            "status": "cancelled",
            "writes": False,
        }
        self.prepare_response: dict[str, object] = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "response-prepared-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        self.status_response: dict[str, object] = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "response-status-new-reference-pending.json"
            ).read_text(encoding="utf-8")
        )

    def inspect(self, binding_id: str | None, film_reference_id: str | None) -> dict[str, object]:
        self.calls.append(("inspect", binding_id, film_reference_id))
        return copy.deepcopy(self.response)

    def preview(self, payload: dict[str, object], caller_scope_id: str) -> dict[str, object]:
        self.preview_calls.append((copy.deepcopy(payload), caller_scope_id))
        return copy.deepcopy(self.preview_response)

    def cancel(self, payload: dict[str, object], caller_scope_id: str) -> dict[str, object]:
        self.cancel_calls.append((copy.deepcopy(payload), caller_scope_id))
        return copy.deepcopy(self.cancel_response)

    def prepare(self, payload: dict[str, object], caller_scope_id: str) -> dict[str, object]:
        self.prepare_calls.append((copy.deepcopy(payload), caller_scope_id))
        return copy.deepcopy(self.prepare_response)

    def producer_jobs(self) -> object:
        self.producer_calls += 1
        return self.producer

    def producer_coordinator(self) -> object:
        self.coordinator_calls += 1
        return self.coordinator

    def image_states(self) -> object:
        return self.states

    def result_services(self) -> tuple[object, object]:
        # Route-level fakes do not bring pictures home; the real path is
        # covered by test_image_picture_route.py on a real root.
        return _PassThroughCollector(self.producer), None

    def status(self, payload: dict[str, object], caller_scope_id: str) -> dict[str, object]:
        self.status_calls.append((copy.deepcopy(payload), caller_scope_id))
        return copy.deepcopy(self.status_response)


class _InitializedRoot:
    def __init__(self, project: _InitializedProject) -> None:
        self.scratch_calls = 0
        self.project = project
        self.require_open_calls = 0
        self.read_calls: list[str] = []

    def _require_open(self) -> None:
        self.require_open_calls += 1

    def read_cached_project(self, expected_project_id: str):
        self.read_calls.append(expected_project_id)
        return self.project

    def scratch_operations(self) -> object:
        """Scratch hands out the same profile-owned stores, with no project."""
        self.scratch_calls += 1
        return self.project

    def read_cached_project_operations(self, expected_project_id: str):
        self.read_calls.append(expected_project_id)
        return self.project


def _inspect_response() -> dict[str, object]:
    path = (
        repository_root()
        / "tests"
        / "fixtures"
        / "image-contract"
        / "u5"
        / "inspect-response"
        / "response-image-binding-inspect.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _tree_digest(root: Path) -> tuple[tuple[str, str], ...]:
    if not root.exists():
        return ()
    return tuple(
        (str(path.relative_to(root)), hashlib.sha256(path.read_bytes()).hexdigest())
        for path in sorted(root.rglob("*"))
        if path.is_file()
    )


class ImageRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project_directory = str(Path(self.tmp.name) / "project")
        self.response = _inspect_response()
        self.project = _InitializedProject(self.response)
        self.root = _InitializedRoot(self.project)
        self.directory_calls: list[object] = []
        self.directory_patch = mock.patch.object(
            self.api,
            "_project_reference_directory",
            side_effect=self._resolve_project_directory,
        )
        self.root_patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        self.lazy_root_patch = mock.patch.object(
            self.api,
            "_image_film_root",
            side_effect=AssertionError("inspect must not lazily bootstrap the Image/Film root"),
        )
        self.directory_patch.start()
        self.root_patch.start()
        self.lazy_root_patch.start()
        self.addCleanup(self.directory_patch.stop)
        self.addCleanup(self.root_patch.stop)
        self.addCleanup(self.lazy_root_patch.stop)
        self.caller_scope_patch = mock.patch.object(
            self.api,
            "resolve_trusted_image_film_caller_scope",
            return_value=SimpleNamespace(scope_id="imgcaller_" + "a" * 64),
        )
        self.caller_scope_patch.start()
        self.addCleanup(self.caller_scope_patch.stop)

    def _resolve_project_directory(self, reference) -> str:
        self.directory_calls.append(reference)
        self.assertEqual(reference.project_id, _PROJECT_ID)
        self.assertIsNone(reference.directory)
        return self.project_directory

    def run_async(self, awaitable):
        return asyncio.run(awaitable)

    def test_film_inspect_reads_one_binding_from_initialized_project_without_bootstrap(self) -> None:
        request = self.api.FilmImageInspectRequest(
            schema="studio.image-operation/1",
            kind="film_image_inspect",
            project_id=_PROJECT_ID,
            binding_id=_BINDING_ID,
            film_reference_id=_FILM_REFERENCE_ID,
        )

        result = self.run_async(self.api.film_image_inspect(request))

        self.assertEqual(result, self.response)
        self.assertEqual(self.root.require_open_calls, 1)
        self.assertEqual(self.root.read_calls, [_PROJECT_ID])
        self.assertEqual(
            self.project.calls,
            [("inspect", _BINDING_ID, _FILM_REFERENCE_ID)],
        )
        self.assertEqual(self.directory_calls, [])

    def test_http_route_uses_closed_request_and_response_boundary(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/inspect", json=payload)

        payload = {
            "schema": "studio.image-operation/1",
            "kind": "film_image_inspect",
            "project_id": _PROJECT_ID,
            "binding_id": _BINDING_ID,
            "film_reference_id": _FILM_REFERENCE_ID,
        }
        response = self.run_async(post(payload))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.response)

        invalid = dict(payload)
        invalid["directory"] = self.project_directory
        rejected = self.run_async(post(invalid))
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(
            rejected.json(),
            {"error": {"code": "invalid_project", "message": "Project request is invalid"}},
        )

    def test_http_status_route_uses_canonical_status_fixture(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                payload = json.loads(
                    (
                        repository_root()
                        / "tests"
                        / "fixtures"
                        / "image-contract"
                        / "examples"
                        / "operation-status-new-reference.json"
                    ).read_text(encoding="utf-8")
                )
                return await client.post("/projects/film-image/status", json=payload)

        response = self.run_async(post())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            json.loads(
                (
                    repository_root()
                    / "tests"
                    / "fixtures"
                    / "image-contract"
                    / "examples"
                    / "response-status-new-reference-pending.json"
                ).read_text(encoding="utf-8")
            ),
        )

    def test_http_status_passes_caller_scope_out_of_band_to_cached_handoff(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-status-new-reference.json"
            ).read_text(encoding="utf-8")
        )

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/status", json=payload)

        response = self.run_async(post())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.root.read_calls, [_PROJECT_ID])
        self.assertEqual(self.project.status_calls, [(payload, "imgcaller_" + "a" * 64)])
        self.assertNotIn("caller_scope_id", self.project.status_calls[0][0])
        self.assertNotIn("session_id", self.project.status_calls[0][0])

    def test_http_status_forwards_accepted_failed_result_without_reinterpreting_it(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-status-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        self.project.status_response = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "response-status-new-reference-failed.json"
            ).read_text(encoding="utf-8")
        )

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/status", json=payload)

        response = self.run_async(post())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.project.status_response)

    def test_http_status_rejects_malformed_extra_and_oversized_requests_before_handoff(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        valid = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-status-new-reference.json"
            ).read_text(encoding="utf-8")
        )

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/status", json=payload)

        malformed = dict(valid)
        malformed["operation_id"] = "imgop_invalid"
        extra = dict(valid)
        extra["desired_status"] = "committed"
        oversized = dict(valid)
        oversized["owner_scope"] = "film_owner:" + "p" * 100
        for payload in (malformed, extra, oversized):
            with self.subTest(payload=payload):
                response = self.run_async(post(payload))
                self.assertEqual(response.status_code, 422)
                self.assertEqual(
                    response.json(),
                    {"error": {"code": "invalid_project", "message": "Project request is invalid"}},
                )
        self.assertEqual(self.root.read_calls, [])

    def test_http_status_rejects_unopened_root_without_handoff(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-status-new-reference.json"
            ).read_text(encoding="utf-8")
        )

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/status", json=payload)

        with mock.patch.object(self.api, "_IMAGE_FILM_ROOT", None):
            response = self.run_async(post())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "error": {
                    "code": "image_film_unavailable",
                    "message": "Image and Film state is unavailable",
                }
            },
        )
        self.assertEqual(self.root.read_calls, [])

    def test_status_process_control_from_initialized_root_is_not_converted_to_json_error(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt()

        self.root._require_open = interrupt
        request = self.api.FilmImageStatusRequest(
            **json.loads(
                (
                    repository_root()
                    / "tests"
                    / "fixtures"
                    / "image-contract"
                    / "examples"
                    / "operation-status-new-reference.json"
                ).read_text(encoding="utf-8")
            )
        )

        with self.assertRaises(KeyboardInterrupt):
            self.run_async(self.api.film_image_status(request, SimpleNamespace()))

    def test_process_control_from_initialized_root_is_not_converted_to_json_error(self) -> None:
        def interrupt() -> None:
            raise KeyboardInterrupt()

        self.root._require_open = interrupt
        request = self.api.FilmImageInspectRequest(
            schema="studio.image-operation/1",
            kind="film_image_inspect",
            project_id=_PROJECT_ID,
            binding_id=_BINDING_ID,
            film_reference_id=_FILM_REFERENCE_ID,
        )

        with self.assertRaises(KeyboardInterrupt):
            self.run_async(self.api.film_image_inspect(request))

    def test_http_preview_resolves_caller_scope_and_passes_it_out_of_band(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/preview", json=payload)

        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-preview-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        payload["expected_revision"] = 0
        response = self.run_async(post(payload))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.project.preview_response)
        self.assertEqual(self.root.read_calls, [_PROJECT_ID])
        self.assertEqual(self.project.preview_calls, [(payload, "imgcaller_" + "a" * 64)])
        self.assertNotIn("scope_id", self.project.preview_calls[0][0])

    def test_http_cancel_resolves_caller_scope_and_returns_write_free_ack(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/preview/cancel", json=payload)

        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "preview-new-reference-cancel.json"
            ).read_text(encoding="utf-8")
        )
        response = self.run_async(post(payload))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.project.cancel_response)
        self.assertEqual(self.root.read_calls, [_PROJECT_ID])
        self.assertEqual(self.project.cancel_calls, [(payload, "imgcaller_" + "a" * 64)])
        self.assertFalse(response.json()["writes"])

    def test_http_prepare_resolves_caller_scope_and_returns_prepared_operation(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/prepare", json=payload)

        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-prepare-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        response = self.run_async(post(payload))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.project.prepare_response)
        self.assertEqual(self.root.read_calls, [_PROJECT_ID])
        self.assertEqual(self.project.prepare_calls, [(payload, "imgcaller_" + "a" * 64)])

    def test_http_execute_rejects_invalid_calendar_timestamp_before_project_access(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/execute", json=payload)

        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-adopt-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        payload["issued_at"] = "2026-99-99T99:99:99Z"
        rejected = self.run_async(post(payload))

        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(
            rejected.json(),
            {"error": {"code": "invalid_project", "message": "Project request is invalid"}},
        )
        self.assertEqual(self.root.read_calls, [])

    def test_http_execute_rejects_caller_identity_field_before_project_access(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/execute", json=payload)

        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-adopt-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        payload["caller_scope_id"] = "imgcaller_" + "b" * 64
        rejected = self.run_async(post(payload))

        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(self.root.read_calls, [])

    def test_http_prepare_rejects_nested_target_project_mismatch_before_project_access(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/prepare", json=payload)

        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-prepare-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        payload["operation_intent"]["target_scope"]["project_id"] = "prj_" + "8" * 32
        rejected = self.run_async(post(payload))

        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(self.root.read_calls, [])

    def test_http_prepare_requires_an_already_initialized_root_without_bootstrapping(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/prepare", json=payload)

        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-prepare-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        with mock.patch.object(self.api, "_IMAGE_FILM_ROOT", None):
            rejected = self.run_async(post(payload))

        self.assertEqual(rejected.status_code, 200)
        self.assertEqual(rejected.json()["error"]["code"], "image_film_unavailable")
        self.assertEqual(self.root.read_calls, [])

    def test_http_prepare_propagates_process_control_from_cached_handoff(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/prepare", json=payload)

        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-prepare-new-reference.json"
            ).read_text(encoding="utf-8")
        )

        def interrupt(_project_id: str):
            raise KeyboardInterrupt()

        self.root.read_cached_project_operations = interrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_async(post(payload))

    def test_http_rejects_caller_identity_in_json_and_exposes_only_prepare_and_execute_routes(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post(payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/preview", json=payload)

        payload = {
            "schema": "studio.image-operation/2",
            "kind": "film_image_preview_new_reference",
            "branch_version": "new_reference/1",
            "expected_revision": 0,
            "target_scope": {
                "scope_kind": "film_binding_new_reference",
                "project_id": _PROJECT_ID,
                "binding_id": None,
                "film_reference_id": None,
            },
            "label": "Dawn portrait reference",
            "source_context_id": "imgctx_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "source_work_id": "imgwork_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "source_revision_id": "imgrev_eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
            "scope_id": "caller-controlled",
        }
        rejected = self.run_async(post(payload))

        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(
            rejected.json(),
            {"error": {"code": "invalid_project", "message": "Project request is invalid"}},
        )
        self.assertEqual(self.project.preview_calls, [])
        project_paths = [route.path for route in self.api.project_router.routes]
        self.assertIn("/projects/film-image/preview", project_paths)
        self.assertIn("/projects/film-image/preview/cancel", project_paths)
        self.assertIn("/projects/film-image/prepare", project_paths)
        self.assertIn("/projects/film-image/execute", project_paths)

    def test_http_caller_scope_failure_is_finite_and_does_not_touch_project(self) -> None:
        composition = __import__(
            own_name("film_suite_studio_core") + ".image_core.caller_scope",
            fromlist=["ImageFilmCallerScopeError"],
        )
        self.caller_scope_patch.stop()
        self.caller_scope_patch = mock.patch.object(
            self.api,
            "resolve_trusted_image_film_caller_scope",
            side_effect=composition.ImageFilmCallerScopeError("caller_identity_unavailable"),
        )
        self.caller_scope_patch.start()

        app = FastAPI()
        app.include_router(self.api.router)
        payload = {
            "schema": "studio.image-operation/2",
            "kind": "film_image_preview_new_reference",
            "branch_version": "new_reference/1",
            "expected_revision": 0,
            "target_scope": {
                "scope_kind": "film_binding_new_reference",
                "project_id": _PROJECT_ID,
                "binding_id": None,
                "film_reference_id": None,
            },
            "label": "Dawn portrait reference",
            "source_context_id": "imgctx_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "source_work_id": "imgwork_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "source_revision_id": "imgrev_eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        }

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/preview", json=payload)

        rejected = self.run_async(post())

        self.assertEqual(rejected.status_code, 200)
        self.assertEqual(rejected.json()["error"]["code"], "caller_identity_unavailable")
        self.assertEqual(self.root.read_calls, [])

    def test_http_rejects_malformed_resolved_caller_scope_before_project_access(self) -> None:
        self.caller_scope_patch.stop()
        self.caller_scope_patch = mock.patch.object(
            self.api,
            "resolve_trusted_image_film_caller_scope",
            return_value=SimpleNamespace(scope_id="caller-controlled"),
        )
        self.caller_scope_patch.start()

        app = FastAPI()
        app.include_router(self.api.router)
        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-preview-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        payload["expected_revision"] = 0

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/preview", json=payload)

        rejected = self.run_async(post())

        self.assertEqual(rejected.status_code, 200)
        self.assertEqual(rejected.json()["error"]["code"], "caller_identity_invalid")
        self.assertEqual(self.root.read_calls, [])

    def test_film_inspect_maps_project_scope_failure_to_finite_project_error(self) -> None:
        composition = __import__(
            own_name("film_suite_studio_core") + ".image_core.composition_root",
            fromlist=["ImageFilmCompositionError"],
        )

        def refuse_project(expected_project_id: str):
            raise composition.ImageFilmCompositionError("project_scope_mismatch")

        self.root.read_cached_project = refuse_project
        request = self.api.FilmImageInspectRequest(
            schema="studio.image-operation/1",
            kind="film_image_inspect",
            project_id=_PROJECT_ID,
            binding_id=_BINDING_ID,
            film_reference_id=_FILM_REFERENCE_ID,
        )

        result = self.run_async(self.api.film_image_inspect(request))

        self.assertEqual(
            result,
            {
                "error": {
                    "code": "project_scope_mismatch",
                    "message": "Project belongs to a different context",
                }
            },
        )


class RealImageFilmRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.home = self.base / "hermes-home"
        self.project_directory = self.base / "project"
        self.project_directory.mkdir()
        self.composition = importlib.import_module(
            own_name("film_suite_studio_core") + ".image_core.composition_root"
        )
        self.api_home_patch = mock.patch.object(
            self.api,
            "_active_hermes_home",
            return_value=self.home,
        )
        self.composition_home_patch = mock.patch.object(
            self.composition,
            "_active_hermes_home",
            return_value=self.home,
        )
        self.api_home_patch.start()
        self.composition_home_patch.start()
        self.addCleanup(self.api_home_patch.stop)
        self.addCleanup(self.composition_home_patch.stop)
        self.caller_scope_patch = mock.patch.object(
            self.api,
            "resolve_trusted_image_film_caller_scope",
            return_value=SimpleNamespace(scope_id="imgcaller_" + "a" * 64),
        )
        self.caller_scope_patch.start()
        self.addCleanup(self.caller_scope_patch.stop)

        self.root = self.composition.ImageFilmCompositionRoot.open()
        self.addCleanup(self.root.close)
        self.root_patch = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        created = self.root._project_store.create_project(self.project_directory, "Real Route")
        self.project_id = created["project"]["project_id"]
        self.bundle = self.root.open_project(
            self.project_directory,
            expected_project_id=self.project_id,
        )

        source = _real_source_state()
        source["receipt_key_enrollment_id"] = self.root._image_owner.receipt_key_enrollment_id
        source["receipt_key_fingerprint"] = self.root._image_owner.receipt_key_fingerprint
        self.root._image_store.publish_initial(source, "imgop_" + "1" * 32)
        self.bundle.film_store.publish_initial(
            {
                "schema": "studio.image-bindings/2",
                "project_id": self.project_id,
                "revision": 1,
                "updated_at": "2026-09-12T12:00:00Z",
                "receipt_key_enrollment_id": self.root._image_owner.receipt_key_enrollment_id,
                "receipt_key_fingerprint": self.root._image_owner.receipt_key_fingerprint,
                "state": {
                    "bindings": [],
                    "receipts": [],
                    "receipt_floor_at": "2026-09-12T12:00:00Z",
                },
            },
            "imgop_" + "2" * 32,
        )

    def test_real_http_preview_prepare_execute_replay_and_inspect_commit_once(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        preview_payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-preview-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        preview_payload["expected_revision"] = 1
        preview_payload["target_scope"]["project_id"] = self.project_id
        before_preview_image = _tree_digest(self.root._image_boundary._image_root)
        before_preview_project = _tree_digest(self.project_directory)

        async def sequence() -> tuple[httpx.Response, httpx.Response, httpx.Response, httpx.Response, httpx.Response]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                preview = await client.post("/projects/film-image/preview", json=preview_payload)
                self.assertEqual(_tree_digest(self.root._image_boundary._image_root), before_preview_image)
                self.assertEqual(_tree_digest(self.project_directory), before_preview_project)
                preview_json = preview.json()
                prepare_payload = {
                    "schema": "studio.image-operation/2",
                    "kind": "image_prepare_operation",
                    "branch_version": "new_reference/1",
                    "owner_scope": preview_json["owner_scope"],
                    "context_id": preview_json["source_context_id"],
                    "target_kind": "film_image_adopt_new_reference",
                    "expected_revision": preview_json["expected_revision"],
                    "target_scope": preview_json["target_scope"],
                    "operation_intent": preview_json["operation_intent"],
                    "payload": {"preview_token": preview_json["preview_token"]},
                }
                before_prepare_image = _tree_digest(self.root._image_boundary._image_root)
                before_prepare_project = _tree_digest(self.project_directory)
                prepared = await client.post("/projects/film-image/prepare", json=prepare_payload)
                self.assertEqual(_tree_digest(self.root._image_boundary._image_root), before_prepare_image)
                self.assertEqual(_tree_digest(self.project_directory), before_prepare_project)
                self.assertEqual(self.bundle.film_store.current_revision(), 1)

                prepared_json = prepared.json()
                execute_payload = {
                    "schema": "studio.image-operation/2",
                    "kind": "film_image_adopt_new_reference",
                    "branch_version": "new_reference/1",
                    "owner_scope": prepare_payload["owner_scope"],
                    "context_id": prepare_payload["context_id"],
                    "operation_id": prepared_json["operation_id"],
                    "issued_at": prepared_json["issued_at"],
                    "expected_revision": prepare_payload["expected_revision"],
                    "target_scope": prepare_payload["target_scope"],
                    "operation_intent": prepare_payload["operation_intent"],
                    "payload": prepare_payload["payload"],
                }
                executed = await client.post("/projects/film-image/execute", json=execute_payload)
                replay = await client.post("/projects/film-image/execute", json=execute_payload)
                inspect_payload = {
                    "schema": "studio.image-operation/1",
                    "kind": "film_image_inspect",
                    "project_id": self.project_id,
                    "binding_id": executed.json()["result"]["binding_id"],
                    "film_reference_id": executed.json()["target_scope"]["film_reference_id"],
                }
                inspected = await client.post("/projects/film-image/inspect", json=inspect_payload)
                return preview, prepared, executed, replay, inspected

        before_execute_revision = self.bundle.film_store.current_revision()
        preview, prepared, executed, replay, inspected = asyncio.run(sequence())
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(prepared.status_code, 200)
        self.assertEqual(prepared.json()["kind"], "image_operation_prepared")
        self.assertEqual(executed.status_code, 200)
        self.assertEqual(executed.json()["status"], "committed")
        self.assertEqual(executed.json()["committed_revision"], before_execute_revision + 1)
        self.assertEqual(replay.json(), executed.json())
        self.assertEqual(self.bundle.film_store.current_revision(), before_execute_revision + 1)
        self.assertEqual(len(self.bundle.film_store.load()["state"]["bindings"]), 1)
        self.assertEqual(inspected.status_code, 200)
        self.assertEqual(inspected.json()["binding"]["binding_id"], executed.json()["result"]["binding_id"])
        operation_schema = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "image-operations-new-reference.schema.json"
            ).read_text(encoding="utf-8")
        )
        from jsonschema import Draft202012Validator

        validator = Draft202012Validator(operation_schema)
        for response in (preview.json(), prepared.json(), executed.json(), replay.json()):
            self.assertEqual(list(validator.iter_errors(response)), [])
        self.assertNotIn("path", json.dumps(executed.json()))
        self.assertNotIn("path", json.dumps(inspected.json()))

    def test_real_http_status_before_execute_is_pending_and_read_only(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        preview_payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-preview-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        preview_payload["expected_revision"] = 1
        preview_payload["target_scope"]["project_id"] = self.project_id

        async def sequence() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                preview = await client.post("/projects/film-image/preview", json=preview_payload)
                preview_json = preview.json()
                prepare_payload = {
                    "schema": "studio.image-operation/2",
                    "kind": "image_prepare_operation",
                    "branch_version": "new_reference/1",
                    "owner_scope": preview_json["owner_scope"],
                    "context_id": preview_json["source_context_id"],
                    "target_kind": "film_image_adopt_new_reference",
                    "expected_revision": preview_json["expected_revision"],
                    "target_scope": preview_json["target_scope"],
                    "operation_intent": preview_json["operation_intent"],
                    "payload": {"preview_token": preview_json["preview_token"]},
                }
                prepared = await client.post("/projects/film-image/prepare", json=prepare_payload)
                prepared_json = prepared.json()
                status_payload = json.loads(
                    (
                        repository_root()
                        / "tests"
                        / "fixtures"
                        / "image-contract"
                        / "examples"
                        / "operation-status-new-reference.json"
                    ).read_text(encoding="utf-8")
                )
                status_payload["owner_scope"] = prepared_json["owner_scope"]
                status_payload["operation_id"] = prepared_json["operation_id"]
                before_image = _tree_digest(self.root._image_boundary._image_root)
                before_project = _tree_digest(self.project_directory)
                before_revision = self.bundle.film_store.current_revision()
                before_operations = copy.deepcopy(self.bundle.adoption._operations)
                before_targets = copy.deepcopy(self.bundle.film_store._issued_targets)
                status = await client.post("/projects/film-image/status", json=status_payload)
                self.assertEqual(_tree_digest(self.root._image_boundary._image_root), before_image)
                self.assertEqual(_tree_digest(self.project_directory), before_project)
                self.assertEqual(self.bundle.film_store.current_revision(), before_revision)
                self.assertEqual(self.bundle.adoption._operations, before_operations)
                self.assertEqual(self.bundle.film_store._issued_targets, before_targets)
                return status

        status = asyncio.run(sequence())
        self.assertEqual(status.status_code, 200)
        expected = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "response-status-new-reference-pending.json"
            ).read_text(encoding="utf-8")
        )
        expected["owner_scope"] = "film_owner:" + self.project_id
        expected["operation_id"] = status.json()["operation_id"]
        self.assertEqual(status.json(), expected)

    def test_real_http_expired_status_is_observational_for_records_and_target_heaps(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        preview_payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-preview-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        preview_payload["expected_revision"] = 1
        preview_payload["target_scope"]["project_id"] = self.project_id

        async def sequence() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                preview = await client.post("/projects/film-image/preview", json=preview_payload)
                preview_json = preview.json()
                prepare_payload = {
                    "schema": "studio.image-operation/2",
                    "kind": "image_prepare_operation",
                    "branch_version": "new_reference/1",
                    "owner_scope": preview_json["owner_scope"],
                    "context_id": preview_json["source_context_id"],
                    "target_kind": "film_image_adopt_new_reference",
                    "expected_revision": preview_json["expected_revision"],
                    "target_scope": preview_json["target_scope"],
                    "operation_intent": preview_json["operation_intent"],
                    "payload": {"preview_token": preview_json["preview_token"]},
                }
                prepared = await client.post("/projects/film-image/prepare", json=prepare_payload)
                prepared_json = prepared.json()
                status_payload = json.loads(
                    (
                        repository_root()
                        / "tests"
                        / "fixtures"
                        / "image-contract"
                        / "examples"
                        / "operation-status-new-reference.json"
                    ).read_text(encoding="utf-8")
                )
                status_payload["owner_scope"] = prepared_json["owner_scope"]
                status_payload["operation_id"] = prepared_json["operation_id"]
                adoption = self.bundle.adoption
                operations = adoption._operations
                previews = adoption._previews
                completed_sessions = adoption._completed_sessions
                film_store = self.bundle.film_store
                issued_targets = film_store._issued_targets
                target_expiry_heap = film_store._target_expiry_heap
                operation_id = prepared_json["operation_id"]
                operation_record = operations[operation_id]
                state_identity = film_store._state_identity
                service_state_identity = adoption._film_state_identity
                before_operations = copy.deepcopy(operations)
                before_previews = copy.deepcopy(previews)
                before_completed_sessions = copy.deepcopy(completed_sessions)
                before_issued_targets = copy.deepcopy(issued_targets)
                before_target_expiry_heap = copy.deepcopy(target_expiry_heap)
                before_target_sequence = film_store._target_sequence
                before_image = _tree_digest(self.root._image_boundary._image_root)
                before_project = _tree_digest(self.project_directory)
                before_revision = film_store.current_revision()
                adoption.clock = lambda: "2099-01-01T00:00:00Z"

                status = await client.post("/projects/film-image/status", json=status_payload)

                self.assertEqual(adoption._operations, before_operations)
                self.assertEqual(adoption._previews, before_previews)
                self.assertEqual(adoption._completed_sessions, before_completed_sessions)
                self.assertEqual(film_store._issued_targets, before_issued_targets)
                self.assertEqual(film_store._target_expiry_heap, before_target_expiry_heap)
                self.assertEqual(film_store._target_sequence, before_target_sequence)
                self.assertIs(adoption._operations, operations)
                self.assertIs(adoption._operations[operation_id], operation_record)
                self.assertIs(adoption._previews, previews)
                self.assertIs(adoption._completed_sessions, completed_sessions)
                self.assertIs(film_store._issued_targets, issued_targets)
                self.assertIs(film_store._target_expiry_heap, target_expiry_heap)
                self.assertIs(film_store._state_identity, state_identity)
                self.assertIs(adoption._film_state_identity, service_state_identity)
                self.assertEqual(_tree_digest(self.root._image_boundary._image_root), before_image)
                self.assertEqual(_tree_digest(self.project_directory), before_project)
                self.assertEqual(film_store.current_revision(), before_revision)
                return status

        status = asyncio.run(sequence())
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["status"], "expired")
        self.assertEqual(status.json()["reason_code"], "image_operation_expired")

    def test_real_http_status_after_execute_returns_retained_receipt_by_operation_id(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        preview_payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-preview-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        preview_payload["expected_revision"] = 1
        preview_payload["target_scope"]["project_id"] = self.project_id

        async def sequence() -> tuple[httpx.Response, httpx.Response]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                preview = await client.post("/projects/film-image/preview", json=preview_payload)
                preview_json = preview.json()
                prepare_payload = {
                    "schema": "studio.image-operation/2",
                    "kind": "image_prepare_operation",
                    "branch_version": "new_reference/1",
                    "owner_scope": preview_json["owner_scope"],
                    "context_id": preview_json["source_context_id"],
                    "target_kind": "film_image_adopt_new_reference",
                    "expected_revision": preview_json["expected_revision"],
                    "target_scope": preview_json["target_scope"],
                    "operation_intent": preview_json["operation_intent"],
                    "payload": {"preview_token": preview_json["preview_token"]},
                }
                prepared = await client.post("/projects/film-image/prepare", json=prepare_payload)
                prepared_json = prepared.json()
                execute_payload = {
                    "schema": "studio.image-operation/2",
                    "kind": "film_image_adopt_new_reference",
                    "branch_version": "new_reference/1",
                    "owner_scope": prepare_payload["owner_scope"],
                    "context_id": prepare_payload["context_id"],
                    "operation_id": prepared_json["operation_id"],
                    "issued_at": prepared_json["issued_at"],
                    "expected_revision": prepare_payload["expected_revision"],
                    "target_scope": prepare_payload["target_scope"],
                    "operation_intent": prepare_payload["operation_intent"],
                    "payload": prepare_payload["payload"],
                }
                executed = await client.post("/projects/film-image/execute", json=execute_payload)
                executed_json = executed.json()
                status_payload = json.loads(
                    (
                        repository_root()
                        / "tests"
                        / "fixtures"
                        / "image-contract"
                        / "examples"
                        / "operation-status-new-reference.json"
                    ).read_text(encoding="utf-8")
                )
                status_payload["owner_scope"] = executed_json["owner_scope"]
                status_payload["operation_id"] = executed_json["operation_id"]
                before_image = _tree_digest(self.root._image_boundary._image_root)
                before_project = _tree_digest(self.project_directory)
                before_revision = self.bundle.film_store.current_revision()
                status = await client.post("/projects/film-image/status", json=status_payload)
                self.assertEqual(_tree_digest(self.root._image_boundary._image_root), before_image)
                self.assertEqual(_tree_digest(self.project_directory), before_project)
                self.assertEqual(self.bundle.film_store.current_revision(), before_revision)
                return executed, status

        executed, status = asyncio.run(sequence())
        self.assertEqual(executed.status_code, 200)
        self.assertEqual(executed.json()["status"], "committed")
        self.assertEqual(status.status_code, 200)
        status_json = status.json()
        self.assertEqual(status_json["status"], "committed")
        self.assertIsNone(status_json["reason_code"])
        self.assertEqual(status_json["receipt"], executed.json())
        self.assertEqual(status_json["operation_id"], executed.json()["operation_id"])
        self.assertEqual(status_json["operation_kind"], "film_image_adopt_new_reference")

    def test_real_http_status_rejects_foreign_caller_scope_without_writes(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        preview_payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-preview-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        preview_payload["expected_revision"] = 1
        preview_payload["target_scope"]["project_id"] = self.project_id

        async def establish_and_status() -> tuple[httpx.Response, tuple[tuple[str, str], ...], tuple[tuple[str, str], ...], int]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                preview = await client.post("/projects/film-image/preview", json=preview_payload)
                preview_json = preview.json()
                prepare_payload = {
                    "schema": "studio.image-operation/2",
                    "kind": "image_prepare_operation",
                    "branch_version": "new_reference/1",
                    "owner_scope": preview_json["owner_scope"],
                    "context_id": preview_json["source_context_id"],
                    "target_kind": "film_image_adopt_new_reference",
                    "expected_revision": preview_json["expected_revision"],
                    "target_scope": preview_json["target_scope"],
                    "operation_intent": preview_json["operation_intent"],
                    "payload": {"preview_token": preview_json["preview_token"]},
                }
                prepared = await client.post("/projects/film-image/prepare", json=prepare_payload)
                prepared_json = prepared.json()
                execute_payload = {
                    "schema": "studio.image-operation/2",
                    "kind": "film_image_adopt_new_reference",
                    "branch_version": "new_reference/1",
                    "owner_scope": prepare_payload["owner_scope"],
                    "context_id": prepare_payload["context_id"],
                    "operation_id": prepared_json["operation_id"],
                    "issued_at": prepared_json["issued_at"],
                    "expected_revision": prepare_payload["expected_revision"],
                    "target_scope": prepare_payload["target_scope"],
                    "operation_intent": prepare_payload["operation_intent"],
                    "payload": prepare_payload["payload"],
                }
                executed = await client.post("/projects/film-image/execute", json=execute_payload)
                status_payload = json.loads(
                    (
                        repository_root()
                        / "tests"
                        / "fixtures"
                        / "image-contract"
                        / "examples"
                        / "operation-status-new-reference.json"
                    ).read_text(encoding="utf-8")
                )
                executed_json = executed.json()
                status_payload["owner_scope"] = executed_json["owner_scope"]
                status_payload["operation_id"] = executed_json["operation_id"]
                before_image = _tree_digest(self.root._image_boundary._image_root)
                before_project = _tree_digest(self.project_directory)
                before_revision = self.bundle.film_store.current_revision()
                with mock.patch.object(
                    self.api,
                    "resolve_trusted_image_film_caller_scope",
                    return_value=SimpleNamespace(scope_id="imgcaller_" + "b" * 64),
                ):
                    status = await client.post("/projects/film-image/status", json=status_payload)
                return (
                    status,
                    before_image,
                    before_project,
                    before_revision,
                )

        status, before_image, before_project, before_revision = asyncio.run(establish_and_status())
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["reason_code"], "image_wrong_session")
        self.assertEqual(status.json()["status"], "failed")
        self.assertEqual(_tree_digest(self.root._image_boundary._image_root), before_image)
        self.assertEqual(_tree_digest(self.project_directory), before_project)
        self.assertEqual(self.bundle.film_store.current_revision(), before_revision)

    def test_real_http_status_unknown_operation_above_floor_is_read_only(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-status-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        payload["owner_scope"] = "film_owner:" + self.project_id
        payload["operation_id"] = "imgop_" + "f" * 32
        before_image = _tree_digest(self.root._image_boundary._image_root)
        before_project = _tree_digest(self.project_directory)
        before_revision = self.bundle.film_store.current_revision()

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/status", json=payload)

        response = asyncio.run(post())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "unknown")
        self.assertEqual(response.json()["reason_code"], "image_operation_unknown")
        self.assertEqual(response.json()["operation_id"], payload["operation_id"])
        self.assertEqual(_tree_digest(self.root._image_boundary._image_root), before_image)
        self.assertEqual(_tree_digest(self.project_directory), before_project)
        self.assertEqual(self.bundle.film_store.current_revision(), before_revision)

    def test_real_http_status_operation_at_or_below_floor_is_expired_and_read_only(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-status-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        payload["owner_scope"] = "film_owner:" + self.project_id
        payload["operation_id"] = "imgop_" + "0" * 32
        before_image = _tree_digest(self.root._image_boundary._image_root)
        before_project = _tree_digest(self.project_directory)
        before_revision = self.bundle.film_store.current_revision()

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/film-image/status", json=payload)

        response = asyncio.run(post())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "expired")
        self.assertEqual(response.json()["reason_code"], "image_operation_expired")
        self.assertEqual(response.json()["operation_id"], payload["operation_id"])
        self.assertEqual(_tree_digest(self.root._image_boundary._image_root), before_image)
        self.assertEqual(_tree_digest(self.project_directory), before_project)
        self.assertEqual(self.bundle.film_store.current_revision(), before_revision)

    def test_real_http_foreign_caller_cannot_prepare_or_execute_another_scope(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)
        preview_payload = json.loads(
            (
                repository_root()
                / "tests"
                / "fixtures"
                / "image-contract"
                / "examples"
                / "operation-preview-new-reference.json"
            ).read_text(encoding="utf-8")
        )
        preview_payload["expected_revision"] = 1
        preview_payload["target_scope"]["project_id"] = self.project_id

        async def post(path: str, payload: dict[str, object]) -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post(path, json=payload)

        preview = asyncio.run(post("/projects/film-image/preview", preview_payload))
        preview_json = preview.json()
        prepare_payload = {
            "schema": "studio.image-operation/2",
            "kind": "image_prepare_operation",
            "branch_version": "new_reference/1",
            "owner_scope": preview_json["owner_scope"],
            "context_id": preview_json["source_context_id"],
            "target_kind": "film_image_adopt_new_reference",
            "expected_revision": preview_json["expected_revision"],
            "target_scope": preview_json["target_scope"],
            "operation_intent": preview_json["operation_intent"],
            "payload": {"preview_token": preview_json["preview_token"]},
        }
        before = _tree_digest(self.project_directory)
        self.caller_scope_patch.stop()
        with mock.patch.object(
            self.api,
            "resolve_trusted_image_film_caller_scope",
            return_value=SimpleNamespace(scope_id="imgcaller_" + "b" * 64),
        ):
            foreign_prepare = asyncio.run(post("/projects/film-image/prepare", prepare_payload))
        self.assertEqual(foreign_prepare.json()["reason_code"], "image_wrong_session")
        self.assertEqual(self.bundle.film_store.current_revision(), 1)
        self.assertEqual(_tree_digest(self.project_directory), before)

        with mock.patch.object(
            self.api,
            "resolve_trusted_image_film_caller_scope",
            return_value=SimpleNamespace(scope_id="imgcaller_" + "a" * 64),
        ):
            prepared = asyncio.run(post("/projects/film-image/prepare", prepare_payload))
        prepared_json = prepared.json()
        execute_payload = {
            "schema": "studio.image-operation/2",
            "kind": "film_image_adopt_new_reference",
            "branch_version": "new_reference/1",
            "owner_scope": prepare_payload["owner_scope"],
            "context_id": prepare_payload["context_id"],
            "operation_id": prepared_json["operation_id"],
            "issued_at": prepared_json["issued_at"],
            "expected_revision": prepare_payload["expected_revision"],
            "target_scope": prepare_payload["target_scope"],
            "operation_intent": prepare_payload["operation_intent"],
            "payload": prepare_payload["payload"],
        }
        with mock.patch.object(
            self.api,
            "resolve_trusted_image_film_caller_scope",
            return_value=SimpleNamespace(scope_id="imgcaller_" + "b" * 64),
        ):
            foreign_execute = asyncio.run(post("/projects/film-image/execute", execute_payload))
        self.assertEqual(foreign_execute.json()["reason_code"], "image_wrong_session")
        self.assertEqual(self.bundle.film_store.current_revision(), 1)
        self.assertEqual(_tree_digest(self.project_directory), before)

    def test_image_source_catalog_route_is_mounted(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def post() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post(
                    "/image/sources/catalog",
                    json={
                        "schema": "studio.image-source-catalog-request/1",
                        "kind": "image_source_catalog",
                    },
                )

        response = asyncio.run(post())
        self.assertEqual(response.status_code, 200)


def _real_source_state() -> dict[str, object]:
    intent = "A quiet portrait at dawn."
    material_id = "imgmat_" + "d" * 32
    context_id = "imgctx_" + "a" * 32
    work_id = "imgwork_" + "b" * 32
    revision_id = "imgrev_" + "e" * 32
    content = {
        "intent": intent,
        "intent_sha256": hashlib.sha256(intent.encode("utf-8")).hexdigest(),
        "notes": "Keep the face natural.",
        "references": [],
        "alternatives": [],
    }
    return {
        "schema": "studio.image-state/2",
        "context_id": context_id,
        "revision": 1,
        "updated_at": "2026-09-12T11:59:00Z",
        "receipt_key_enrollment_id": "imgkey_" + "1" * 32,
        "receipt_key_fingerprint": "0" * 64,
        "state": {
            "works": [{
                "work_id": work_id,
                "name": "Portrait",
                "draft": {**content, "based_on_revision_id": revision_id, "draft_generation": 1},
                "saved_revisions": [{
                    "revision_id": revision_id,
                    "work_id": work_id,
                    "parent_revision_id": None,
                    "saved_at": "2026-09-12T11:59:00Z",
                    "content": content,
                    "selected_artifact": material_id,
                    "material_ids": [material_id],
                }],
            }],
            "materials": [{
                "material_id": material_id,
                "sha256": "3" * 64,
                "media_type": "image",
                "label": "dawn.png",
                "availability": "available",
            }],
            "receipts": [],
            "receipt_floor_at": "2026-09-12T11:00:00Z",
        },
    }


if __name__ == "__main__":
    unittest.main()


class ImageProducerRouteTests(ImageRouteTests):
    """The public generation-status route over the trusted cached project."""

    def _post(self, payload: dict[str, object]) -> httpx.Response:
        app = FastAPI()
        app.include_router(self.api.router)

        async def call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/image-producer/status", json=payload)

        return self.run_async(call())

    def _payload(self, **over: object) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "studio.image-producer-operation/1",
            "kind": "image_producer_status",
            "owner_scope": "film_owner:" + _PROJECT_ID,
            "image_producer_job_id": "imgjob_" + "a" * 32,
        }
        payload.update(over)
        return payload

    def test_status_reads_the_cached_project_ledger_and_hides_storage(self) -> None:
        response = self._post(self._payload())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["schema"], "studio.image-producer-operation/1")
        self.assertEqual(body["kind"], "image_producer_status_result")
        self.assertEqual(body["state"], "ready")
        self.assertEqual(body["image_producer_job_id"], "imgjob_" + "a" * 32)
        self.assertNotIn("publication_path", json.dumps(body),
                         "a route must never leak the local publication path")
        self.assertEqual(self.project.producer.get_calls, ["imgjob_" + "a" * 32])

    def test_status_rejects_unknown_job_without_inventing_a_state(self) -> None:
        response = self._post(self._payload(image_producer_job_id="imgjob_" + "b" * 32))
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "job_unknown")

    def test_status_rejects_malformed_and_extra_fields_before_the_handoff(self) -> None:
        for bad in (
            self._payload(schema="studio.image-producer-operation/2"),
            self._payload(image_producer_job_id="imgjob_short"),
            self._payload(owner_scope="film_owner:not-a-project"),
            {**self._payload(), "directory": "C:/somewhere"},
        ):
            with self.subTest(bad=sorted(bad)):
                rejected = self._post(bad)
                self.assertEqual(rejected.status_code, 422)
                self.assertEqual(self.project.producer.get_calls, [],
                                 "a malformed request must not reach the ledger")


class ImageProducerSubmitRouteTests(ImageRouteTests):
    """Submitting one generation through the trusted cached project."""

    def _post(self, payload: dict[str, object]) -> httpx.Response:
        app = FastAPI()
        app.include_router(self.api.router)

        async def call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/image-producer/submit", json=payload)

        return self.run_async(call())

    def _payload(self, **over: object) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "studio.image-producer-operation/1",
            "kind": "image_producer_submit",
            "owner_scope": "film_owner:" + _PROJECT_ID,
            "operation_id": "imgop_" + "1" * 32,
            "prompt": "a red apple",
            "seed": 42,
            "width": 1024,
            "height": 1024,
            "context_id": "imgctx_" + "2" * 32,
            "work_id": "imgwork_" + "3" * 32,
            "revision_id": "imgrev_" + "4" * 32,
        }
        payload.update(over)
        return payload

    def test_submit_goes_through_the_project_coordinator_and_hides_storage(self) -> None:
        response = self._post(self._payload())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertNotIn("error", body, f"submit returned an error envelope: {body}")
        self.assertEqual(body["kind"], "image_producer_submit_result")
        self.assertEqual(body["state"], "queued")
        self.assertEqual(body["image_producer_job_id"], "imgjob_" + "c" * 32)
        self.assertNotIn("publication_path", json.dumps(body))
        self.assertEqual(len(self.project.coordinator.submits), 1)
        key, snapshot, client_request_id = self.project.coordinator.submits[0]
        self.assertEqual(key, "imgop_" + "1" * 32,
                         "the operation id must be the idempotency key, so a retry cannot double-submit")
        self.assertEqual(snapshot["artist_input"],
                         {"prompt": "a red apple", "seed": 42, "width": 1024, "height": 1024},
                         "the route must build the artist input from the request")
        self.assertEqual(snapshot["target_id"], "krea2-turbo-t2i-create")
        self.assertIn("capability_manifest_sha256", snapshot,
                      "the contract hashes belong to the backend, never to the caller")
        self.assertIn("context_basis", snapshot)

    def test_submit_persists_legacy_defaults_and_validates_raw_spec(self) -> None:
        legacy = self._post(self._payload())
        self.assertEqual(legacy.status_code, 200)
        recorded = self.project.coordinator.submits[0][1]["effective_input"]["render_spec"]
        self.assertEqual((recorded["profile"], recorded["steps"], recorded["cfg"], recorded["batch_size"], recorded["loras"]), ("turbo", 8, 1.0, 1, []))
        self.project.coordinator.submits.clear()
        spec = {"schema": "studio.krea2-render-spec/1", "profile": "raw", "steps": 40,
                "cfg": 3.5, "sampler": "euler", "scheduler": "simple", "seed": 42,
                "width": 1024, "height": 1024, "batch_size": 1, "negative": "",
                "loras": [{"file": "krea2/krea2-style-a.safetensors", "strength": 0.48}]}
        # The LoRA is a neutral name no machine has: it alone counts as installed and engine-listed here.
        from importlib import import_module
        rs = import_module(self.api._image_contract_module().__package__ + ".krea2_render_spec")
        real = rs._available
        lora = spec["loras"][0]["file"]

        async def listed(_spec):
            return None
        with mock.patch.object(rs, "_available", lambda kind, name, root: name == lora or real(kind, name, root)), \
                mock.patch.object(self.api, "_image_model_missing", listed), \
                mock.patch.object(self.api, "_image_lora_admit", listed):
            response = self._post(self._payload(render_spec=spec))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.project.coordinator.submits[0][1]["effective_input"]["render_spec"], spec)
        rejected = self._post(self._payload(render_spec={**spec, "loras": [{"file": "krea2/evil.safetensors", "strength": 1}]}))
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(len(self.project.coordinator.submits), 1)

    def test_repeated_operation_id_is_forwarded_once_not_reinterpreted(self) -> None:
        first = self._post(self._payload())
        second = self._post(self._payload())
        self.assertEqual(first.json(), second.json())
        self.assertEqual({k for k, _s, _c in self.project.coordinator.submits}, {"imgop_" + "1" * 32},
                         "replay must reuse the same idempotency key")

    def test_submit_rejects_malformed_requests_before_reaching_the_coordinator(self) -> None:
        for bad in (
            self._payload(operation_id="imgop_short"),
            self._payload(owner_scope="film_owner:nope"),
            self._payload(prompt=""),
            self._payload(seed=-1),
            self._payload(width=1023),
            {**self._payload(), "directory": "C:/somewhere"},
        ):
            with self.subTest(bad=sorted(bad)):
                rejected = self._post(bad)
                self.assertEqual(rejected.status_code, 422)
                self.assertEqual(self.project.coordinator.submits, [],
                                 "a malformed request must not reach the coordinator")

class ImageCatalogRouteTests(ImageRouteTests):
    """Reading the project's image contexts so a pane can offer a basis."""

    def _get(self) -> httpx.Response:
        app = FastAPI()
        app.include_router(self.api.router)

        async def call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/image-producer/contexts", json={
                    "schema": "studio.image-producer-operation/1",
                    "kind": "image_producer_contexts",
                    "owner_scope": "film_owner:" + _PROJECT_ID,
                })

        return self.run_async(call())

    def test_catalog_offers_a_basis_without_leaking_storage_or_authority(self) -> None:
        response = self._get()
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertNotIn("error", body, f"catalog returned an error envelope: {body}")
        self.assertEqual(body["kind"], "image_producer_contexts_result")

        contexts = body["contexts"]
        self.assertEqual(len(contexts), 1)
        work = contexts[0]["works"][0]
        revision = work["saved_revisions"][0]
        self.assertEqual(contexts[0]["context_id"], "imgctx_" + "2" * 32)
        self.assertEqual(work["work_id"], "imgwork_" + "3" * 32)
        self.assertEqual(revision["revision_id"], "imgrev_" + "4" * 32)
        self.assertEqual(work["title"], "Lead character",
                         "the pane needs a human label, not just ids")

        serialized = json.dumps(body)
        self.assertNotIn("owner_token", serialized,
                         "the owner token is authority, never catalog data")
        self.assertNotIn("publication_path", serialized,
                         "storage layout stays inside the backend")
        self.assertNotIn("materials/secret.png", serialized)

    def test_catalog_rejects_a_foreign_scope_before_reading_anything(self) -> None:
        app = FastAPI()
        app.include_router(self.api.router)

        async def call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/image-producer/contexts", json={
                    "schema": "studio.image-producer-operation/1",
                    "kind": "image_producer_contexts",
                    "owner_scope": "film_owner:nope",
                })

        self.assertEqual(self.run_async(call()).status_code, 422)


class ImageProducerScratchSubmitTests(ImageRouteTests):
    """Generating before anything has been named or saved.

    The point of the image area is to start working, not to fill in a form
    first.  A submit that names no revision must therefore succeed: the store
    opens a working context on first use, the run builds on its draft, and the
    user names something later - only if it turned out worth keeping.
    """

    def _post(self, payload: dict[str, object]) -> httpx.Response:
        app = FastAPI()
        app.include_router(self.api.router)

        async def call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/image-producer/submit", json=payload)

        return self.run_async(call())

    def _payload(self, **over: object) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema": "studio.image-producer-operation/1",
            "kind": "image_producer_submit",
            "owner_scope": "film_owner:" + _PROJECT_ID,
            "operation_id": "imgop_" + "1" * 32,
            "prompt": "a red apple",
            "seed": 42,
            "width": 1024,
            "height": 1024,
        }
        payload.update(over)
        return payload

    def test_submit_without_a_revision_builds_on_a_working_draft(self) -> None:
        response = self._post(self._payload())
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertNotIn("error", body, f"a first generation must not need a saved revision: {body}")
        self.assertEqual(body["kind"], "image_producer_submit_result")

        self.assertEqual(self.project.states.ensured, ["imgop_" + "1" * 32],
                         "the working context is opened once, keyed by the operation")
        self.assertEqual(len(self.project.coordinator.submits), 1)
        _key, snapshot, _client = self.project.coordinator.submits[0]
        self.assertEqual(snapshot["context_basis"]["basis_kind"], "draft",
                         "a run with nothing saved yet builds on the draft")
        self.assertIsNone(snapshot["context_basis"]["revision_id"])
        self.assertEqual(snapshot["artist_input"]["prompt"], "a red apple")

    def test_a_named_revision_still_wins_when_the_caller_supplies_one(self) -> None:
        response = self._post(self._payload(
            context_id="imgctx_" + "2" * 32,
            work_id="imgwork_" + "3" * 32,
            revision_id="imgrev_" + "4" * 32,
        ))
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("error", response.json())
        self.assertEqual(self.project.states.ensured, [],
                         "an explicit revision must not open a second working context")
        _key, snapshot, _client = self.project.coordinator.submits[0]
        self.assertEqual(snapshot["context_basis"]["basis_kind"], "saved_revision")

    def test_a_partial_basis_is_refused_rather_than_half_applied(self) -> None:
        for partial in (
            self._payload(context_id="imgctx_" + "2" * 32),
            self._payload(work_id="imgwork_" + "3" * 32),
            self._payload(context_id="imgctx_" + "2" * 32, revision_id="imgrev_" + "4" * 32),
        ):
            with self.subTest(keys=sorted(partial)):
                rejected = self._post(partial)
                self.assertEqual(rejected.status_code, 422,
                                 "half a basis is a caller error, not something to guess at")
                self.assertEqual(self.project.coordinator.submits, [])


class ImageProducerKeepRouteTests(ImageRouteTests):
    """Naming a result after the fact - the step that makes something durable."""

    def _post(self, **over: object) -> httpx.Response:
        payload: dict[str, object] = {
            "schema": "studio.image-producer-operation/1",
            "kind": "image_producer_keep",
            "owner_scope": "film_owner:" + _PROJECT_ID,
            "image_producer_job_id": "imgjob_" + "a" * 32,
            "name": "Lead character",
        }
        payload.update(over)
        app = FastAPI()
        app.include_router(self.api.router)

        async def call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/image-producer/keep", json=payload)

        return self.run_async(call())

    def test_keeping_waits_for_the_picture(self) -> None:
        """A run that finished in ComfyUI but whose picture is not home yet
        cannot be kept: keeping means keeping the picture, not a label.  The
        full keep path (picture bound, names, replay, fences) runs on a real
        root in test_image_picture_route.py."""
        response = self._post()
        self.assertEqual(response.json()["error"]["code"], "picture_not_ready")
        self.assertEqual(self.project.states.kept, [])

    def test_keeping_a_job_of_another_scope_is_unknown(self) -> None:
        self.project.producer.job["request_snapshot"]["context_basis"]["context_id"] = "imgctx_" + "8" * 32
        response = self._post()
        self.assertEqual(response.status_code, 404)
        self.assertEqual(self.project.states.kept, [])

    def test_keeping_refuses_a_job_that_is_not_finished(self) -> None:
        self.project.producer.job_state = "running"
        response = self._post()
        body = response.json()
        self.assertIn("error", body, "an unfinished run has nothing to keep yet")
        self.assertEqual(self.project.states.kept, [])

    def test_keeping_rejects_an_empty_or_oversized_name(self) -> None:
        for bad in ("", "   ", "x" * 300):
            with self.subTest(name=bad[:12]):
                self.assertEqual(self._post(name=bad).status_code, 422)
                self.assertEqual(self.project.states.kept, [])


class ImageProducerStatusAdvancesTests(ImageRouteTests):
    """A status poll must reconcile the provider run, not just read the ledger.

    The ledger never learns on its own that a provider finished; the
    coordinator is what turns a finished run into a terminal state. A status
    route that only reads would leave the pane saying "Generating..." forever
    for a job that finished minutes ago.
    """

    def _status(self) -> httpx.Response:
        app = FastAPI()
        app.include_router(self.api.router)

        async def call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post("/projects/image-producer/status", json={
                    "schema": "studio.image-producer-operation/1",
                    "kind": "image_producer_status",
                    "owner_scope": "film_owner:" + _PROJECT_ID,
                    "image_producer_job_id": "imgjob_" + "a" * 32,
                })

        return self.run_async(call())

    def test_polling_a_running_job_reconciles_it_through_the_coordinator(self) -> None:
        self.project.producer.job_state = "queued"
        self.project.coordinator.advance_to = "ready"

        response = self._status()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.project.coordinator.status_calls, ["imgjob_" + "a" * 32],
                         "a non-terminal job must be reconciled, not merely read")
        self.assertEqual(response.json()["state"], "ready",
                         "the caller must see the state the provider actually reached")

    def test_a_finished_job_is_answered_from_the_ledger_without_repolling(self) -> None:
        # "published" is the end: the picture is home. "ready" no longer is -
        # it only means ComfyUI finished, and the picture still has to be
        # brought in (see test_image_picture_route.py for the real path).
        self.project.producer.job_state = "published"

        response = self._status()

        self.assertEqual(response.json()["state"], "published")
        self.assertEqual(response.json()["picture"], "available")
        self.assertEqual(self.project.coordinator.status_calls, [],
                         "a job whose picture is home must not cost another provider round trip")

    def test_a_ready_job_without_its_picture_is_asked_about_once(self) -> None:
        """After a restart the ledger says ready but nobody knows where the file is."""
        self.project.producer.job_state = "ready"

        self._status()

        self.assertEqual(self.project.coordinator.status_calls, ["imgjob_" + "a" * 32],
                         "exactly one round trip to find where ComfyUI put the picture")


    def test_a_job_from_another_scope_answers_like_an_unknown_one(self) -> None:
        """The job ledger is profile-wide; the context decides who may read a job."""
        self.project.producer.job["request_snapshot"]["context_basis"]["context_id"] = "imgctx_" + "8" * 32

        response = self._status()

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "job_unknown")
        self.assertEqual(self.project.coordinator.status_calls, [],
                         "a foreign job must not even be reconciled")


class ImageProducerScratchScopeTests(ImageRouteTests):
    """Working with no project open.

    Images and jobs are already stored per PROFILE, not per project - only the
    routes demanded a project id. Someone who just wants to try something must
    not have to create a project first.

    Scratch is its own place: work done with no project open stays out of every
    project's catalog, and a project's work stays out of scratch. The boundary
    is the owner scope, exactly as it is between two projects.
    """

    SCRATCH = "film_owner:scratch"

    def setUp(self) -> None:
        super().setUp()
        # Scratch resolves the profile root through the guarded lazy path (no
        # project open would ever do it). With a root already in place that
        # path simply returns it; the parent's "must not bootstrap" trap is a
        # project-scope rule and stays in force for project scopes below.
        self.lazy_root_patch.stop()
        lazy = mock.patch.object(self.api, "_image_film_root", return_value=self.root)
        lazy.start()
        self.addCleanup(lazy.stop)

    def _post(self, path: str, **body: object) -> httpx.Response:
        app = FastAPI()
        app.include_router(self.api.router)
        payload = {"schema": "studio.image-producer-operation/1", **body}

        async def call() -> httpx.Response:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.post(f"/projects/image-producer/{path}", json=payload)

        return self.run_async(call())

    def test_submitting_without_a_project_works(self) -> None:
        response = self._post(
            "submit",
            kind="image_producer_submit",
            owner_scope=self.SCRATCH,
            operation_id="imgop_" + "1" * 32,
            prompt="a red apple",
            seed=42,
            width=1024,
            height=1024,
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertNotIn("error", body, f"scratch work must not need a project: {body}")
        self.assertEqual(body["owner_scope"], self.SCRATCH)
        self.assertEqual(len(self.project.coordinator.submits), 1)

    def test_the_scratch_catalog_is_readable_without_a_project(self) -> None:
        response = self._post("contexts", kind="image_producer_contexts", owner_scope=self.SCRATCH)
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertNotIn("error", body, f"scratch catalog must be readable: {body}")
        self.assertIn("contexts", body)

    def test_scratch_is_not_a_backdoor_into_a_project(self) -> None:
        # The literal must be exactly "scratch": no project id may hide behind it.
        for forged in ("film_owner:scratch/../" + _PROJECT_ID, "film_owner:scratch ", "film_owner:Scratch"):
            with self.subTest(scope=forged):
                rejected = self._post("contexts", kind="image_producer_contexts", owner_scope=forged)
                self.assertEqual(rejected.status_code, 422,
                                 "only the exact scratch literal is a valid scratch scope")

    def test_a_project_scope_still_reaches_its_own_project(self) -> None:
        response = self._post("contexts", kind="image_producer_contexts",
                              owner_scope="film_owner:" + _PROJECT_ID)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("error", response.json())


class ImageProducerScratchWithoutAnyOpenedProjectTests(ImageProducerScratchScopeTests):
    """'Continue without a project': no project was EVER opened this session.

    The profile root is only bootstrapped by the project open/create routes,
    so a user who never opened one had no root at all and every scratch call
    failed with image_film_unavailable. The other scratch tests could not see
    that - they start with a root already in place.
    """

    def setUp(self) -> None:
        super().setUp()
        self.root_patch.stop()
        self.bootstraps = 0

        def bootstrap():
            self.bootstraps += 1
            return self.root

        empty = mock.patch.object(self.api, "_IMAGE_FILM_ROOT", None)
        lazy = mock.patch.object(self.api, "_image_film_root", side_effect=bootstrap)
        empty.start(); lazy.start()
        self.addCleanup(empty.stop); self.addCleanup(lazy.stop)

    def test_scratch_opens_the_profile_root_itself(self) -> None:
        response = self._post("contexts", kind="image_producer_contexts", owner_scope=self.SCRATCH)
        body = response.json()
        self.assertNotIn("error", body, f"scratch must work with no project ever opened: {body}")
        self.assertEqual(self.bootstraps, 1)

    def test_a_project_scope_still_requires_the_app_to_have_opened_it(self) -> None:
        response = self._post("contexts", kind="image_producer_contexts",
                              owner_scope="film_owner:" + _PROJECT_ID)
        self.assertIn("error", response.json(),
                      "a project is only reachable after the app opened it")
        self.assertEqual(self.bootstraps, 0, "project scope must never bootstrap the root")



# Only this scenario's own tests run here; every inherited test assumes a
# project the app already opened and is covered by its own class.
for _name in dir(ImageProducerScratchScopeTests):
    if _name.startswith("test_") and _name not in {
        "test_submitting_without_a_project_works",
        "test_the_scratch_catalog_is_readable_without_a_project",
        "test_scratch_is_not_a_backdoor_into_a_project",
    } and _name not in ImageProducerScratchWithoutAnyOpenedProjectTests.__dict__:
        setattr(ImageProducerScratchWithoutAnyOpenedProjectTests, _name, None)
del _name
