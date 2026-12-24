"""Issue #44 through the real Image root and routes: one stored job this version no longer reads is
set aside and named; the rest of Image keeps working; every use of that job is refused with the reason.

A project with two published pictures (real producer jobs of the project's scope) and one P-H3-Image job persisted
under an earlier pin of its workflow (fixtures/p_h3_image_history), owned by the same project. The app restarts with a pin
history that no longer names that pin (a job made under a manifest this version does not know). Offline: no ComfyUI.
"""
from __future__ import annotations

import asyncio
import copy
import importlib
import json
import secrets
from unittest import mock

import pytest

from tests.backend.helpers import repository_root, own_name
from tests.backend.test_r4_place_jobs_real import pictures, real  # noqa: F401
from tests.backend.test_r4_place_route import api, env, media  # noqa: F401

FIXTURE = repository_root() / "tests/backend/fixtures/p_h3_image_history/p_h3_image_snapshots_pre_img219.json"
OLD_PIN = "868b0ae07bacd3486e29e9318e9b3f65f80a98c5b740c1041f76ae191d4b843d"
REASON = "made with a workflow this version does not know"


@pytest.fixture
def unreadable(real, pictures):
    env = real.env
    api = env.api
    scope = pictures.scope
    good = []
    for seed in (31, 32):
        job_id, publish = pictures.accepted(seed)
        assert publish()["state"] == "published"
        good.append(job_id)
    handoff = api._image_operations_handoff(api._image_producer_root(scope), scope)
    jobs, states = handoff.producer_jobs(), handoff.image_states()
    working = states.ensure_working_context("imgop_" + secrets.token_hex(16))
    claim = states.load_current_owner(working["context_id"], working["work_id"], "draft", None)
    snapshot = copy.deepcopy(json.loads(FIXTURE.read_text(encoding="utf-8"))["snapshots"]["seeded"])
    snapshot["context_basis"] = {k: claim[k] for k in ("context_id", "work_id", "basis_kind", "revision_id", "draft_generation", "basis_content_sha256")}
    old, _ = jobs.accept("smallfix-old-pin", snapshot, "smallfix-old-pin")
    workflow = importlib.import_module(type(jobs).__module__.rsplit(".", 1)[0] + ".image_workflow_contract")
    history = workflow.pin_history()
    forgotten = {target: {pin for pin in pins if pin[0] != OLD_PIN} for target, pins in history.items()}
    root = api._IMAGE_FILM_ROOT
    root.close()  # the app stops; it starts again with a pin history that no longer names the job's pin
    composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
    with mock.patch.object(workflow, "pin_history", lambda: forgotten):
        reopened = composition.ImageFilmCompositionRoot.open()  # issue #44: this raised image_film_unavailable
        with mock.patch.object(api, "_IMAGE_FILM_ROOT", reopened):
            reopened.open_project(env.directory, expected_project_id=env.ref["project_id"])
            yield type("U", (), dict(env=env, api=api, scope=scope, good=good, old=old["image_producer_job_id"], root=reopened,
                                     workflow=workflow, history=history))
        reopened.close()


def _status(u, job_id):
    return asyncio.run(u.api.image_producer_status(u.api.ImageProducerStatusRequest(
        schema="studio.image-producer-operation/1", kind="image_producer_status", owner_scope=u.scope, image_producer_job_id=job_id)))


def _body(answer):
    return json.loads(answer.body) if hasattr(answer, "body") else answer


def _refused_with_the_reason(u, answer):
    answer = _body(answer)
    error = answer.get("error") if isinstance(answer, dict) else None
    error = error if isinstance(error, dict) else (answer.get("data") or {}).get("error")
    assert isinstance(error, dict) and error.get("code") == "image_job_unreadable", answer
    assert error["image_producer_job_id"] == u.old and error["reason"] == REASON
    assert error["message"] == f"{u.old} is set aside: {REASON}; it cannot be used"


def test_image_opens_lists_and_polls_the_other_jobs_and_names_the_unreadable_one(unreadable):
    u = unreadable
    for job_id in u.good:
        assert _status(u, job_id)["state"] == "published"
    listed = u.env.call("continuo_jobs_list", schema="studio.jobs-list/1", owner_scope=u.scope, limit=20)
    assert listed["ok"], listed
    data = listed["data"]
    assert set(u.good) <= {j["job_id"] for j in data["jobs"]} and u.old not in {j["job_id"] for j in data["jobs"]}
    assert data["sources"]["image"] == "ok"
    named = data["image_unreadable"]
    assert named["total"] == 1 and [(j["image_producer_job_id"], j["reason_code"], j["reason"]) for j in named["jobs"]] == [
        (u.old, "workflow-pin-unknown", REASON)]
    assert type(named["jobs"][0]["created_at"]) is float
    opened = u.api._module_open(u.root, str(u.env.directory), u.env.ref["project_id"])
    assert opened == {"image": {"state": "available", "unreadable_jobs": named}}, opened
    feed = u.env.call("continuo_media_feed", schema="studio.media-feed/1", owner_scope=u.scope)
    assert set(u.good) <= {i.get("item_id") for i in feed["data"].get("items", [])}


def test_every_use_of_the_unreadable_job_is_refused_with_its_reason(unreadable, real):
    u = unreadable
    revision = u.env.call("continuo_timeline_read", project_ref=u.env.ref)["data"]["revision"]
    added = u.env.call("continuo_timeline_apply", project_ref=u.env.ref, expected_revision=revision,
                       ops=[{"op": "add_alternative", "clip": real.p.clips["C"]["id"], "ref": u.old}])
    assert added["data"]["error"]["code"] == "source_offline" and f"{u.old} is offline (unreadable_job)" in added["data"]["error"]["message"], added
    _refused_with_the_reason(u, _status(u, u.old))
    api = u.api
    _refused_with_the_reason(u, asyncio.run(api.image_producer_cancel(api.ImageProducerCancelRequest(
        schema="studio.image-producer-operation/1", kind="image_producer_cancel", owner_scope=u.scope, image_producer_job_id=u.old))))
    _refused_with_the_reason(u, asyncio.run(api.image_producer_picture(api.ImageProducerPictureRequest(
        schema="studio.image-producer-operation/1", kind="image_producer_picture", owner_scope=u.scope, image_producer_job_id=u.old))))
    _refused_with_the_reason(u, asyncio.run(api.image_producer_keep(api.ImageProducerKeepRequest(
        schema="studio.image-producer-operation/1", kind="image_producer_keep", owner_scope=u.scope, image_producer_job_id=u.old,
        name="kept"))))
    op = lambda: "imgop_" + secrets.token_hex(16)  # noqa: E731
    _refused_with_the_reason(u, u.env.call("continuo_image_upscale", schema="studio.image-upscale-request/1", owner_scope=u.scope,
                                           operation_id=op(), source={"image_producer_job_id": u.old}, factor=2))
    _refused_with_the_reason(u, u.env.call("continuo_image_edit", schema="studio.image-edit-request/1", owner_scope=u.scope,
                                           operation_id=op(), source={"image_producer_job_id": u.old}, operation="restyle",
                                           prompt="night"))
    _refused_with_the_reason(u, u.env.call("continuo_image_workflow_submit", schema="studio.image-workflow-request/1",
                                           owner_scope=u.scope, operation_id=op(), target_id="qwen-image-2.1-edit-pe-v3-v2",
                                           prompt="night", controls={}, references=[{"image_producer_job_id": u.old, "role": "image"}]))


def test_another_scope_neither_sees_nor_can_name_the_set_aside_job(unreadable):
    u = unreadable
    scratch = "film_owner:scratch"
    listed = u.env.call("continuo_jobs_list", schema="studio.jobs-list/1", owner_scope=scratch, limit=20)
    assert listed["ok"] and "image_unreadable" not in listed["data"], listed
    op = "imgop_" + secrets.token_hex(16)
    edit = u.env.call("continuo_image_edit", schema="studio.image-edit-request/1", owner_scope=scratch, operation_id=op,
                      source={"image_producer_job_id": u.old}, operation="restyle", prompt="night")
    unknown = u.env.call("continuo_image_edit", schema="studio.image-edit-request/1", owner_scope=scratch, operation_id=op,
                         source={"image_producer_job_id": "imgjob_" + "0" * 32}, operation="restyle", prompt="night")
    assert edit["data"] == unknown["data"] and edit["http_status"] == unknown["http_status"], (edit, unknown)
    assert "image_job_unreadable" not in json.dumps(edit)


def test_a_set_aside_job_returns_by_itself_when_its_pin_is_known_again(unreadable):
    u = unreadable
    with mock.patch.object(u.workflow, "pin_history", lambda: u.history):
        assert _status(u, u.old)["state"] == "accepted"
        listed = u.env.call("continuo_jobs_list", schema="studio.jobs-list/1", owner_scope=u.scope, limit=20)["data"]
        assert "image_unreadable" not in listed and u.old in {j["job_id"] for j in listed["jobs"]}


def test_generate_no_longer_says_no_project_is_open_when_the_image_root_failed(real):
    """The page's wrong sentence: an Image root that failed to open is not 'no project open'."""
    api = real.env.api
    composition = api._image_film_composition_module
    with mock.patch.object(composition.ImageFilmCompositionRoot, "open",
                           side_effect=composition.ImageFilmCompositionError("image_film_unavailable")), \
            mock.patch.object(api, "_IMAGE_FILM_ROOT", None):
        root, state = api._module_root_or_state()  # the project open's attempt
        assert root is None and state["image"]["code"] == "image_film_unavailable"
        refusal = _body(api._image_root_refusal(composition.ImageFilmCompositionError("image_film_unavailable")))
        assert refusal["error"]["code"] == "image_film_unavailable", refusal
        assert refusal["error"]["message"] == "Image and Film state is unavailable"
