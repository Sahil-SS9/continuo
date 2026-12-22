"""A new producer envelope must not change the durable generated-picture reference."""
from __future__ import annotations

import copy
import hashlib
import importlib
import io
import json
import os
import sqlite3
import struct
import subprocess
import sys
import tarfile
import zlib
from contextlib import closing
from pathlib import Path

import pytest

from tests.backend.helpers import repository_root
from tests.backend.test_film_binding_store import _Boundary
from tests.backend.test_image_material_read import _HandleBoundary, _load_package

_RELEASE = "28cd5649dd7555e71ea91a8f79bcf95df25d32e2"
_DASHBOARD = "backend/film-suite/dashboard"
_PROJECT = "prj_" + "9" * 32
_PASSES = [{"steps": 3, "sampler": "er_sde", "noise": True}, {"steps": 3, "sampler": "lcm", "noise": False}]


def _previous_tree(tmp_path):
    root = repository_root()
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}
    git = ["git", "--no-optional-locks", "-C", root.as_posix()]
    if subprocess.run([*git, "cat-file", "-e", f"{_RELEASE}^{{commit}}"], env=env, capture_output=True).returncode:
        shallow = subprocess.check_output([*git, "rev-parse", "--is-shallow-repository"], env=env).strip()
        assert shallow == b"true", "the compatibility proof needs the local release Git object"
        pytest.skip("release Git object unavailable in a shallow checkout")
    raw = subprocess.check_output([*git, "archive", _RELEASE, _DASHBOARD], env=env)
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        archive.extractall(tmp_path, filter="data")
    return tmp_path / _DASHBOARD


def _modules(dashboard, suffix):
    generation = _load_package(f"sampling_compat_generation_{suffix}", dashboard / "generation")
    studio = _load_package(f"sampling_compat_studio_{suffix}", dashboard / "studio_core")
    def load(package, leaf):
        module = importlib.import_module(f"{package.__name__}.{leaf}")
        assert module.__file__ and dashboard in Path(module.__file__).parents
        return module
    return (load(generation, "image_contract"), load(generation, "image_job_store"),
            load(generation, "image_edit_contract"), load(generation, "image_material_read"),
            load(studio, "image_core.image_store"), load(studio, "image_core.film_binding_store"))


def _png(value):
    def chunk(name, body):
        return struct.pack(">I", len(body)) + name + body + struct.pack(">I", zlib.crc32(name + body))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", 16, 16, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\0" + bytes([value] * 48)) * 16)) + chunk(b"IEND", b""))


def _publish(contract, store, key, snapshot, png, material_root):
    job, _ = store.accept(key, snapshot, key)
    job_id = job["image_producer_job_id"]
    store.mark_submitting(job_id)
    store.record_submission_attempt(job_id)
    current = store.bind_provider_prompt(job_id, "prompt-" + key)
    store.transition(job_id, "running")
    store.transition(job_id, "ready")
    digest = hashlib.sha256(png).hexdigest()
    descriptor = dict(filename="result.png", subfolder="", type="temp", mime_type="image/png", extension=".png")
    facts = contract.validate_output(png, 1, descriptor, 16, 16, digest)
    evidence = {k: current[k] for k in ("capability_manifest_sha256", "api_graph_sha256", "request_snapshot_sha256", "context_basis")}
    evidence.update(provider_id=contract.PROVIDER_ID, provider_prompt_id=current["provider"]["prompt_id"],
                    target_id=current["provider"]["target_id"], result_sha256=digest)
    store.record_ingested(job_id, pending_output=facts, result_evidence=evidence)
    relative = f"materials/{digest}.png"
    (material_root / relative).write_bytes(png)
    artifact = dict(material_id="imgmat_" + hashlib.sha256(digest.encode("ascii")).hexdigest()[:32], artifact_sha256=digest, byte_size=len(png),
                    width=16, height=16, format="png", mime_type="image/png", artifact_version=1)
    return store.record_published(job_id, artifact=artifact, publication_path=relative)


def _rows(path):
    with closing(sqlite3.connect(path)) as db:
        return {r[0]: r for r in db.execute("SELECT * FROM image_producer_jobs")}


def _keep(contract, states, basis, job, name):
    artifact = contract.build_generated_artifact_ref(job)
    assert artifact["producer_job_schema"] == "studio.image-producer-job/1"
    kept = states.keep_generated(basis["context_id"], basis, name, artifact, name)
    return kept["context_id"], kept["work_id"], kept["revision_id"], artifact["material_id"]


def _bind(bindings, owner, states, source, index):
    context_id, work_id, revision_id, material_id = source
    source_state = states.load(context_id)
    work = next(w for w in source_state["state"]["works"] if w["work_id"] == work_id)
    revision = next(r for r in work["saved_revisions"] if r["revision_id"] == revision_id)
    material = next(m for m in source_state["state"]["materials"] if m["material_id"] == material_id)
    adoption_id, op = "imgadopt_" + str(index) * 32, "imgop_" + str(index) * 32
    target = bindings.mint_binding_target()
    adoption = dict(adoption_id=adoption_id, source_context_id=context_id, source_work_id=work_id,
                    source_revision_id=revision_id, adopted_at=revision["saved_at"], operation_id=op,
                    snapshot=dict(revision=copy.deepcopy(revision), materials=[copy.deepcopy(material)]))
    binding = dict(binding_id=target.binding_id, film_reference_id=target.film_reference_id,
                   label=f"Picture {index}", active_adoption_id=adoption_id, adoptions=[adoption])
    previous = bindings.load()
    if previous is None:
        document = dict(schema="studio.image-bindings/2", project_id=_PROJECT, revision=1,
                        updated_at=revision["saved_at"], receipt_key_fingerprint=owner.receipt_key_fingerprint,
                        receipt_key_enrollment_id=owner.receipt_key_enrollment_id,
                        state=dict(bindings=[binding], receipts=[], receipt_floor_at=revision["saved_at"]))
        bindings.publish_initial(document, op, target=target)
    else:
        document = copy.deepcopy(previous)
        document.update(revision=previous["revision"] + 1, updated_at=revision["saved_at"])
        document["state"]["bindings"].append(binding)
        bindings.publish_next(previous["revision"], document, op, target=target)
    return binding["binding_id"]


@pytest.fixture
def isolated_modules():
    yield
    for name in list(sys.modules):
        if name.startswith(("sampling_compat_generation_", "sampling_compat_studio_")):
            sys.modules.pop(name)


@pytest.mark.parametrize("downgrade", [False, True], ids=["current", "release-round-trip"])
def test_sampling_envelope_does_not_version_generated_picture_references(tmp_path, tmp_path_factory, isolated_modules, downgrade):
    current = _modules(repository_root() / _DASHBOARD, "new")
    previous = _modules(_previous_tree(tmp_path_factory.mktemp("previous")), "previous") if downgrade else current
    c, jobs, edit, reader, states, binding = current
    project = tmp_path / "project"
    project.mkdir()
    (project / "project.json").write_text(json.dumps(dict(schema="studio.project/1", project_id=_PROJECT, revision=1,
                                                               name="Synthetic project", approved_roots=[])), encoding="utf-8")
    material_root = tmp_path / "image-materials"
    (material_root / "materials").mkdir(parents=True)
    contexts = tmp_path / "image-contexts"
    contexts.mkdir()
    path = tmp_path / "jobs.sqlite3"
    key = b"k" * 32

    def stores(state_module, binding_module):
        owner = state_module.HmacImageOwnerAuthority(key, "imgkey_" + "a" * 32, hashlib.sha256(key).hexdigest())
        images = state_module.ImageStateStore(contexts, boundary=_HandleBoundary(), authority=owner)
        film = binding_module.FilmBindingStore(project, boundary=_Boundary(), authority=owner)
        return owner, images, film

    owner, images, film = stores(states, binding)
    context = images.create_working_context("imgop_" + "a" * 32)
    claim = images.load_current_owner(context["context_id"], context["work_id"], "draft", None)
    basis = {k: claim[k] for k in ("context_id", "work_id", "basis_kind", "revision_id", "draft_generation", "basis_content_sha256")}
    policy = dict(mode="current", owner_token=claim["owner_token"], expected_revision=claim["expected_revision"])
    plain = c.build_snapshot("Plain picture", 1, 16, 16, basis, policy)
    with closing(jobs.ImageProducerJobStore(path)) as store:
        old = [_publish(c, store, f"old-{i}", plain, _png(i), material_root) for i in (1, 2)]
        pending, _ = store.accept("pending", plain, "pending")
        from tests.backend.test_p10_img_strength import _edit
        edited, _ = store.accept("edit", edit.build_edit_snapshot(_edit(edit), edit.QWEN_TARGET_ID, basis, policy, 1), "edit")
        spec = c.default_render_spec(1, 16, 16)
        spec["steps"] = 6
        sampled = c.build_snapshot("Sampled picture", 1, 16, 16, basis, policy, render_spec=spec, sampling={"passes": _PASSES})
        new = _publish(c, store, "new", sampled, _png(3), material_root)
        assert new["schema"] == "studio.image-producer-job/2"
        assert all(j["schema"] == "studio.image-producer-job/1" for j in (*old, pending, edited))
        sources = [_keep(c, images, basis, job, f"Picture {i}") for i, job in enumerate([*old, new], 1)]
        binding_ids = [_bind(film, owner, images, source, i) for i, source in enumerate(sources, 1)]
    frozen_rows, frozen_image, frozen_film = _rows(path), images.load(context["context_id"]), film.load()
    new_id = new["image_producer_job_id"]
    old_c, old_jobs, _, old_reader, old_states, old_binding = previous
    _, old_images, old_film = stores(old_states, old_binding)
    with closing(old_jobs.ImageProducerJobStore(path)) as store:
        assert old_images.load(context["context_id"]) == frozen_image
        assert old_film.load() == frozen_film
        assert [b["binding_id"] for b in old_film.load()["state"]["bindings"]] == binding_ids
        for job in (*old, pending, edited):
            assert store.get_job(job["image_producer_job_id"]) == job
        material = old_reader.ImagePublishedMaterialReadAuthority(image_store=old_images, job_store=store,
                                                                 material_root=material_root, boundary=_HandleBoundary())
        assert [material.read(s) for s in sources[:2]] == [_png(1), _png(2)]
        if downgrade:
            assert [(r["image_producer_job_id"], r["reason_code"]) for r in store.unreadable_jobs()] == [(new_id, "job-schema")]
            with pytest.raises(old_jobs.ImageJobUnreadableError, match=new_id):
                store.get_job(new_id)
            with pytest.raises(old_reader.ImageMaterialReadError) as caught:
                material.read(sources[2])
            assert isinstance(caught.value.__cause__, old_jobs.ImageJobUnreadableError)
            assert caught.value.__cause__.image_producer_job_id == new_id
            wrote, _ = store.accept("another", old_c.build_snapshot("Another picture", 1, 16, 16, basis, policy), "another")
        else:
            assert material.read(sources[2]) == _png(3)
            wrote = None
    with closing(jobs.ImageProducerJobStore(path)) as store:
        assert store.unreadable_jobs() == []
        assert store.get_job(new_id) == new
        assert all(_rows(path)[job_id] == row for job_id, row in frozen_rows.items())
        assert images.load(context["context_id"]) == frozen_image and film.load() == frozen_film
        material = reader.ImagePublishedMaterialReadAuthority(image_store=images, job_store=store,
                                                             material_root=material_root, boundary=_HandleBoundary())
        assert material.read(sources[2]) == _png(3)
        if wrote:
            assert store.get_job(wrote["image_producer_job_id"]) == wrote
