from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

from tests.backend.helpers import repository_root, own_name


_GENERATION_PACKAGE = own_name("film_suite_generation")
_IMAGE_CORE_PACKAGE = "u4b_attach_test_core"


def _load_package(name: str, directory: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        name, directory / "__init__.py", submodule_search_locations=[str(directory)]
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {name}")
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return package


class _Lock:
    def __init__(self, lock: threading.RLock) -> None:
        self.lock = lock
        self.owned = False

    def acquire(self) -> bool:
        self.lock.acquire()
        self.owned = True
        return True

    def close(self) -> None:
        if self.owned:
            self.lock.release()
            self.owned = False


class Boundary:
    locks: dict[str, threading.RLock] = {}

    def project_lock(self, path: Path) -> _Lock:
        return _Lock(self.locks.setdefault(str(path), threading.RLock()))

    def ensure_private_node(self, path: Path, *, directory: bool) -> None:
        path = Path(path)
        if directory:
            path.mkdir(parents=True, exist_ok=True)
        elif not path.exists():
            path.touch()

    def open_existing(self, path: Path, *, directory: bool, **_kwargs):
        path = Path(path)
        if not path.exists() or path.is_symlink() or path.is_dir() != directory:
            raise OSError("invalid boundary object")
        payload = b"" if directory else path.read_bytes()
        return SimpleNamespace(path=path, closed=False), SimpleNamespace(
            is_directory=directory,
            is_reparse=False,
            size=len(payload),
            file_id=("dir" if directory else "file", "volume", path.stat().st_ino),
        )

    def read_handle_bytes(self, handle, *, max_bytes: int) -> bytes:
        data = Path(handle.path).read_bytes()
        if len(data) > max_bytes:
            raise ValueError("too large")
        return data

    def enumerate_child_entries(self, parent_handle, _parent_path: Path, *, max_entries: int):
        entries = []
        with os.scandir(parent_handle.path) as iterator:
            for entry in iterator:
                name = entry.name
                info = entry.stat(follow_symlinks=False)
                if not info.st_ino:
                    info = (Path(parent_handle.path) / name).stat()
                is_directory = bool(info.st_mode & 0o170000 == 0o040000)
                entries.append((
                    name,
                    SimpleNamespace(
                        is_directory=is_directory,
                        is_reparse=False,
                        size=0 if is_directory else info.st_size,
                        file_id=("dir" if is_directory else "file", "volume", info.st_ino),
                    ),
                ))
                if len(entries) > max_entries:
                    raise OSError("directory entry count exceeded")
        return entries

    def open_child_existing(self, parent_handle, _parent_path: Path, name: str, *, directory: bool):
        return self.open_existing(Path(parent_handle.path) / name, directory=directory)

    def link_no_replace(self, source, parent, name: str) -> None:
        os.link(Path(source.path), Path(parent.path) / name)

    def unlink_handle_bound(self, path: Path, expected, *, expected_sha256=None, max_bytes=0, **_kwargs) -> bool:
        path = Path(path)
        if not path.is_file() or path.stat().st_ino != expected.file_id[2]:
            return False
        data = path.read_bytes()
        if len(data) > max_bytes or (
            expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256
        ):
            return False
        path.unlink()
        return True

    def fsync_parent(self, _path: Path) -> None:
        return None


class ImageAttachTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = repository_root() / "backend" / "film-suite" / "dashboard"
        cls.generation = _load_package(_GENERATION_PACKAGE, root / "generation")
        cls.contract = importlib.import_module(f"{_GENERATION_PACKAGE}.image_contract")
        cls.jobs_module = importlib.import_module(f"{_GENERATION_PACKAGE}.image_job_store")
        cls.attach_module = importlib.import_module(f"{_GENERATION_PACKAGE}.image_attach")
        cls.core = _load_package(_IMAGE_CORE_PACKAGE, root / "studio_core" / "image_core")

    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        key = b"k" * 32
        authority = self.core.HmacImageOwnerAuthority(
            key, "imgkey_" + "a" * 32, hashlib.sha256(key).hexdigest()
        )
        self.authority = authority
        contexts_root = root / "image-contexts"
        contexts_root.mkdir()
        self.contexts_root = contexts_root
        self.states = self.core.ImageStateStore(
            contexts_root, boundary=Boundary(), authority=authority,
            clock=lambda: "2026-09-11T12:00:00Z",
        )
        self.jobs = self.jobs_module.ImageProducerJobStore(root / "jobs.sqlite3")
        self.context_id = "imgctx_" + "1" * 32
        self.work_id = "imgwork_" + "2" * 32
        self.parent_revision_id = "imgrev_" + "3" * 32
        imported_id = "imgmat_" + "4" * 32
        content = {
            "intent": "quiet portrait",
            "intent_sha256": hashlib.sha256(b"quiet portrait").hexdigest(),
            "notes": "preserve the exact subject",
            "references": [],
            "alternatives": [{"material_id": imported_id, "origin": "imported", "job_id": None}],
        }
        self.initial = {
            "schema": "studio.image-state/2",
            "context_id": self.context_id,
            "revision": 1,
            "updated_at": "2026-09-11T11:00:00Z",
            "receipt_key_fingerprint": authority.receipt_key_fingerprint,
            "receipt_key_enrollment_id": authority.receipt_key_enrollment_id,
            "state": {
                "works": [{
                    "work_id": self.work_id,
                    "name": "Portrait",
                    "draft": {**copy.deepcopy(content), "based_on_revision_id": self.parent_revision_id, "draft_generation": 2},
                    "saved_revisions": [{
                        "revision_id": self.parent_revision_id,
                        "work_id": self.work_id,
                        "parent_revision_id": None,
                        "saved_at": "2026-09-11T10:00:00Z",
                        "content": copy.deepcopy(content),
                        "selected_artifact": None,
                        "material_ids": [imported_id],
                    }],
                }],
                "materials": [{
                    "material_id": imported_id, "sha256": "5" * 64,
                    "media_type": "image", "label": "reference.png", "availability": "available",
                }],
                "receipts": [],
                "receipt_floor_at": "2026-09-11T09:00:00Z",
            },
        }
        self.states.publish_initial(self.initial, "imgop_" + "a" * 32)

    def tearDown(self) -> None:
        self.jobs.close()
        self.tempdir.cleanup()

    def _published_job(
        self, *, key: str = "attach-one", mode: str = "specified", basis_kind: str = "saved_revision"
    ) -> tuple[dict[str, object], dict[str, object]]:
        basis_revision = self.parent_revision_id if basis_kind == "saved_revision" else None
        claim = self.states.load_current_owner(
            self.context_id, self.work_id, basis_kind, basis_revision
        )
        basis = {key: claim[key] for key in (
            "context_id", "work_id", "basis_kind", "revision_id", "draft_generation", "basis_content_sha256"
        )}
        policy = {
            "mode": mode, "owner_token": claim["owner_token"],
            "expected_revision": claim["expected_revision"],
        }
        if mode == "specified":
            policy.update({
                "context_id": self.context_id, "work_id": self.work_id,
                "revision_id": self.parent_revision_id,
            })
        snapshot = self.contract.build_snapshot(
            "new portrait", 7, 16, 16, basis, policy,
        )
        job, _ = self.jobs.accept(key, snapshot, client_request_id=key)
        job_id = job["image_producer_job_id"]
        self.jobs.mark_submitting(job_id)
        self.jobs.record_submission_attempt(job_id)
        self.jobs.bind_provider_prompt(job_id, "provider-" + key)
        self.jobs.transition(job_id, "running")
        self.jobs.transition(job_id, "ready")
        output = {
            "format": "png", "mime_type": "image/png", "byte_size": 79,
            "width": 16, "height": 16, "pixel_count": 256,
            "sha256": "e" * 64, "chunks": 3,
        }
        ready = self.jobs.get_job(job_id)
        evidence = {
            "provider_id": self.contract.PROVIDER_ID,
            "provider_prompt_id": ready["provider"]["prompt_id"],
            "target_id": self.contract.TARGET_ID,
            "capability_manifest_sha256": ready["capability_manifest_sha256"],
            "api_graph_sha256": ready["api_graph_sha256"],
            "request_snapshot_sha256": ready["request_snapshot_sha256"],
            "context_basis": copy.deepcopy(ready["context_basis"]),
            "result_sha256": output["sha256"],
        }
        self.jobs.record_ingested(job_id, pending_output=output, result_evidence=evidence)
        material_id = "imgmat_" + hashlib.sha256(output["sha256"].encode("ascii")).hexdigest()[:32]
        published = self.jobs.record_published(
            job_id,
            artifact={
                "material_id": material_id, "artifact_sha256": output["sha256"],
                "byte_size": 79, "width": 16, "height": 16,
                "format": "png", "mime_type": "image/png", "artifact_version": 1,
            },
            publication_path=f"materials/{output['sha256']}.png",
        )
        operation = {
            "kind": "attach", "image_producer_job_id": job_id,
            "mode": mode, "expected_revision": claim["expected_revision"],
            "owner_token": claim["owner_token"],
        }
        if mode == "specified":
            operation.update({
                "context_id": self.context_id, "work_id": self.work_id,
                "revision_id": self.parent_revision_id,
            })
        return published, operation

    def test_generated_artifact_version_is_fixed_in_ref_and_state(self) -> None:
        published, operation = self._published_job(key="attach-version-authority")
        ref = self.contract.build_generated_artifact_ref(published)
        bad_ref = copy.deepcopy(ref)
        bad_ref["artifact_version"] = 2
        with self.assertRaises(self.contract.ContractError):
            self.contract.validate_artifact_ref(bad_ref)

        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        state = service.attach(operation)["state"]
        bad_state = copy.deepcopy(state)
        bad_state["state"]["works"][0]["saved_revisions"][-1]["content"]["alternatives"][-1]["artifact_version"] = 2
        with self.assertRaises(self.contract.ContractError):
            self.contract.validate_image_state(bad_state)

    def test_preexisting_projection_cannot_authorize_state_commit(self) -> None:
        published, operation = self._published_job(key="attach-preprojected")
        target = [self.context_id, self.work_id, self.parent_revision_id]
        revision_id = "imgrev_" + hashlib.sha256(self.contract.canonical_bytes({
            "job_id": published["image_producer_job_id"], "target": target,
        })).hexdigest()[:32]
        self.jobs.record_attached(
            published["image_producer_job_id"], target=target, revision_id=revision_id
        )
        before = self.contract.canonical_bytes(self.states.load(self.context_id))
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        with self.assertRaises(self.attach_module.ImageAttachError) as raised:
            service.attach(operation)
        self.assertEqual(raised.exception.code, "attach-projection-without-marker")
        self.assertEqual(self.contract.canonical_bytes(self.states.load(self.context_id)), before)
        self.assertEqual(self.states.load(self.context_id)["revision"], 1)

    def test_two_store_instances_commit_one_revision_for_same_job(self) -> None:
        _published, operation = self._published_job()
        second_jobs = self.jobs_module.ImageProducerJobStore(self.jobs.path)
        second_states = self.core.ImageStateStore(
            self.contexts_root, boundary=Boundary(), authority=self.authority,
            clock=lambda: "2026-09-11T12:00:01Z",
        )
        barrier = threading.Barrier(2)
        real_first = self.states.publish_next
        real_second = second_states.publish_next

        def synchronized(real):
            def call(*args, **kwargs):
                barrier.wait(timeout=5)
                return real(*args, **kwargs)
            return call

        self.states.publish_next = synchronized(real_first)
        second_states.publish_next = synchronized(real_second)
        services = [
            self.attach_module.ImageAttachService(
                self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
            ),
            self.attach_module.ImageAttachService(
                second_jobs, second_states, clock=lambda: "2026-09-11T12:00:01Z"
            ),
        ]
        results: list[dict[str, object]] = []
        errors: list[BaseException] = []

        def run(service):
            try:
                results.append(service.attach(copy.deepcopy(operation)))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=run, args=(service,)) for service in services]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)
        second_jobs.close()

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(sorted(result["replayed"] for result in results), [False, True])
        self.assertEqual(self.states.load(self.context_id)["revision"], 2)
        self.assertEqual(
            len(list((self.contexts_root / self.context_id / "state").iterdir())), 2
        )
        projected = self.jobs.get_job(operation["image_producer_job_id"])
        self.assertEqual(
            {result["attached_revision_id"] for result in results},
            {projected["attached_revision_id"]},
        )

    def test_current_draft_saves_exact_draft_without_caller_target(self) -> None:
        _published, operation = self._published_job(
            key="attach-current-draft", mode="current", basis_kind="draft"
        )
        self.assertNotIn("context_id", operation)
        self.assertNotIn("work_id", operation)
        self.assertNotIn("revision_id", operation)
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        result = service.attach(operation)
        saved = result["state"]["state"]["works"][0]["saved_revisions"][-1]
        self.assertEqual(result["attached_target"], [self.context_id, self.work_id, None])
        self.assertIsNone(saved["parent_revision_id"])
        self.assertNotIn("draft_generation", saved["content"])
        self.assertNotIn("based_on_revision_id", saved["content"])
        self.assertEqual(saved["content"]["intent"], "quiet portrait")
        replay = service.attach(copy.deepcopy(operation))
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["attached_revision_id"], result["attached_revision_id"])
        self.assertEqual(self.states.load(self.context_id)["revision"], 2)

    def test_lost_publication_acknowledgement_recovers_exact_marker(self) -> None:
        _published, operation = self._published_job()
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        real_publish = self.states.publish_next

        def publish_then_lose(*args, **kwargs):
            real_publish(*args, **kwargs)
            raise RuntimeError("injected lost publication acknowledgement")

        self.states.publish_next = publish_then_lose
        result = service.attach(operation)
        self.assertTrue(result["replayed"])
        self.assertEqual(self.states.load(self.context_id)["revision"], 2)
        self.assertEqual(
            self.jobs.get_job(operation["image_producer_job_id"])["attached_revision_id"],
            result["attached_revision_id"],
        )

    def test_authority_and_policy_refusals_are_no_write(self) -> None:
        _published, operation = self._published_job()
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        before_state = self.contract.canonical_bytes(self.states.load(self.context_id))
        mutations = {
            "owner_token": {**operation, "owner_token": "imgown_" + "0" * 64},
            "expected_revision": {**operation, "expected_revision": 2},
            "work_id": {**operation, "work_id": "imgwork_" + "6" * 32},
            "revision_id": {**operation, "revision_id": "imgrev_" + "7" * 32},
            "context_id": {**operation, "context_id": "imgctx_" + "8" * 32},
        }
        for name, mutated in mutations.items():
            with self.subTest(name=name):
                with self.assertRaises(self.attach_module.ImageAttachError):
                    service.attach(mutated)
                self.assertEqual(self.contract.canonical_bytes(self.states.load(self.context_id)), before_state)
                self.assertEqual(
                    self.jobs.get_job(operation["image_producer_job_id"])["state"], "published"
                )

    def test_missing_context_and_state_record_owner_refusal(self) -> None:
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        context_dir = self.states.image_contexts_root / self.context_id

        _published, context_operation = self._published_job(key="attach-missing-context")
        hidden_context = self.states.image_contexts_root / (self.context_id + ".hidden")
        context_dir.rename(hidden_context)
        try:
            with self.assertRaises(self.core.ImageStateError) as context_error:
                service.attach(context_operation)
            self.assertEqual(context_error.exception.code, "state-object-unavailable")
        finally:
            hidden_context.rename(context_dir)
        context_job = self.jobs.get_job(context_operation["image_producer_job_id"])
        self.assertEqual(context_job["state"], "published")
        self.assertEqual(context_job["quarantine_reason"], "attach-authority-failure")
        self.assertEqual(len(context_job["quarantine_record_ids"]), 1)

        _published, state_operation = self._published_job(key="attach-missing-state")
        state_dir = context_dir / "state"
        hidden_state = context_dir / "state.hidden"
        state_dir.rename(hidden_state)
        try:
            with self.assertRaises(self.core.ImageStateError) as state_error:
                service.attach(state_operation)
            self.assertEqual(state_error.exception.code, "state-object-unavailable")
        finally:
            hidden_state.rename(state_dir)
        state_job = self.jobs.get_job(state_operation["image_producer_job_id"])
        self.assertEqual(state_job["state"], "published")
        self.assertEqual(state_job["quarantine_reason"], "attach-authority-failure")
        self.assertEqual(len(state_job["quarantine_record_ids"]), 1)
        self.assertEqual(self.states.load(self.context_id)["revision"], 1)

    def test_foreign_owner_failure_with_refusal_like_code_still_propagates(self) -> None:
        _published, operation = self._published_job(key="attach-owner-coded-runtime")
        failure = RuntimeError("foreign runtime failure")
        failure.code = "owner-token-invalid"

        def fail_owner(*_args, **_kwargs):
            raise failure

        self.states.verify_current_owner = fail_owner
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        with self.assertRaises(RuntimeError) as raised:
            service.attach(operation)
        self.assertIs(raised.exception, failure)
        job = self.jobs.get_job(operation["image_producer_job_id"])
        self.assertEqual(job["quarantine_record_ids"], [])
        self.assertNotIn("quarantine_reason", job)
        self.assertEqual(self.states.load(self.context_id)["revision"], 1)

    def test_foreign_owner_failure_propagates_without_quarantine(self) -> None:
        _published, operation = self._published_job(key="attach-owner-io")
        before_state = self.contract.canonical_bytes(self.states.load(self.context_id))
        failure = OSError("foreign state-owner I/O failure")

        def fail_owner(*_args, **_kwargs):
            raise failure

        self.states.verify_current_owner = fail_owner
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        with self.assertRaises(OSError) as raised:
            service.attach(operation)
        self.assertIs(raised.exception, failure)
        job = self.jobs.get_job(operation["image_producer_job_id"])
        self.assertEqual(job["quarantine_record_ids"], [])
        self.assertNotIn("quarantine_reason", job)
        self.assertEqual(self.contract.canonical_bytes(self.states.load(self.context_id)), before_state)

    def test_stale_owner_claim_records_refusal_without_image_write(self) -> None:
        _published, operation = self._published_job(key="attach-stale-owner")
        unrelated = copy.deepcopy(self.states.load(self.context_id))
        unrelated["revision"] = 2
        unrelated["updated_at"] = "2026-09-11T11:30:00Z"
        self.states.publish_next(self.context_id, 1, unrelated, "imgop_" + "b" * 32)
        before_state = self.contract.canonical_bytes(self.states.load(self.context_id))
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        with self.assertRaises(self.attach_module.ImageAttachError):
            service.attach(operation)
        job = self.jobs.get_job(operation["image_producer_job_id"])
        self.assertEqual(job["state"], "published")
        self.assertEqual(job["quarantine_reason"], "attach-authority-failure")
        record = self.jobs.get_quarantine(job["quarantine_record_ids"][-1])
        self.assertEqual(record["evidence"]["reason_code"], "attach-owner-refused")
        self.assertEqual(self.contract.canonical_bytes(self.states.load(self.context_id)), before_state)

    def test_owner_refusal_records_bounded_quarantine_evidence(self) -> None:
        _published, operation = self._published_job(key="attach-owner-refusal")
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        before_state = self.contract.canonical_bytes(self.states.load(self.context_id))
        refused = {**operation, "owner_token": "imgown_" + "0" * 64}
        with self.assertRaises(self.attach_module.ImageAttachError):
            service.attach(refused)
        job = self.jobs.get_job(operation["image_producer_job_id"])
        self.assertEqual(job["state"], "published")
        self.assertEqual(job["quarantine_reason"], "attach-authority-failure")
        self.assertEqual(len(job["quarantine_record_ids"]), 1)
        record = self.jobs.get_quarantine(job["quarantine_record_ids"][0])
        self.assertEqual(record["reason"], "attach-authority-failure")
        self.assertEqual(record["evidence"]["reason_code"], "attach-policy-mismatch")
        self.assertNotIn("owner_token", record["evidence"])
        self.assertEqual(self.contract.canonical_bytes(self.states.load(self.context_id)), before_state)

    def test_retry_replays_exact_state_marker_without_second_revision(self) -> None:
        published, operation = self._published_job()
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        first = service.attach(operation)
        replay = service.attach(copy.deepcopy(operation))
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["attached_revision_id"], first["attached_revision_id"])
        self.assertEqual(self.states.load(self.context_id)["revision"], 2)
        state_files = list((Path(self.tempdir.name) / "image-contexts" / self.context_id / "state").iterdir())
        self.assertEqual(len(state_files), 2)

    def test_retry_repairs_projection_after_state_commit(self) -> None:
        _published, operation = self._published_job()
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        real_record = self.jobs.record_attached
        calls = {"count": 0}

        def fail_once(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("injected projection loss")
            return real_record(*args, **kwargs)

        self.jobs.record_attached = fail_once
        with self.assertRaises(RuntimeError):
            service.attach(operation)
        self.assertEqual(self.states.load(self.context_id)["revision"], 2)
        self.assertNotIn("attached_target", self.jobs.get_job(operation["image_producer_job_id"]))

        replay = service.attach(copy.deepcopy(operation))
        self.assertTrue(replay["replayed"])
        self.assertEqual(self.states.load(self.context_id)["revision"], 2)
        self.assertEqual(
            self.jobs.get_job(operation["image_producer_job_id"])["attached_revision_id"],
            replay["attached_revision_id"],
        )

    def test_published_job_creates_one_v2_saved_revision(self) -> None:
        published, operation = self._published_job()
        service = self.attach_module.ImageAttachService(
            self.jobs, self.states, clock=lambda: "2026-09-11T12:00:00Z"
        )
        result = service.attach(operation)

        self.assertFalse(result["replayed"])
        self.assertEqual(result["state"]["revision"], 2)
        self.assertEqual(result["artifact"], self.contract.build_generated_artifact_ref(published))
        self.assertEqual(result["material_id"], result["artifact"]["material_id"])
        target = [self.context_id, self.work_id, self.parent_revision_id]
        expected_revision_id = "imgrev_" + hashlib.sha256(self.contract.canonical_bytes({
            "job_id": published["image_producer_job_id"], "target": target,
        })).hexdigest()[:32]
        self.assertEqual(result["attached_target"], target)
        self.assertEqual(result["attached_revision_id"], expected_revision_id)
        work = result["state"]["state"]["works"][0]
        saved = work["saved_revisions"][-1]
        self.assertEqual(saved["revision_id"], expected_revision_id)
        self.assertEqual(saved["parent_revision_id"], self.parent_revision_id)
        self.assertEqual(saved["content"]["alternatives"][-1], result["artifact"])
        self.assertEqual(saved["selected_artifact"], result["material_id"])
        self.assertEqual(saved["material_ids"], sorted(["imgmat_" + "4" * 32, result["material_id"]]))
        projected = self.jobs.get_job(published["image_producer_job_id"])
        self.assertEqual(projected["attached_target"], target)
        self.assertEqual(projected["attached_revision_id"], expected_revision_id)


if __name__ == "__main__":
    unittest.main()
