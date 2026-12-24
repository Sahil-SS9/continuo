"""Hermes replaces a still through continuo_image_submit with for_place, offline.

The project's Image state is opened as the app does; the Krea 2 adapter's submit and poll and the ComfyUI client are
the offline stand-ins of test_image_edit.RouteTests (nothing reaches an engine). The real submit route accepts the
picture under the id worked out before (registered for the place first), the real status route publishes it and its
_announce_image_jobs report reaches the place hook: the picture is an alternative, not selected; swap, swap back and
Undo are exact. A stale revision and a run of several pictures are refused with nothing accepted.
"""
from __future__ import annotations

import copy
import importlib
import secrets
from unittest import mock

import pytest

from tests.backend import test_image_edit as support
from tests.backend.test_r4_place_jobs_real import _jobs, _slot, real  # noqa: F401
from tests.backend.test_r4_place_route import _apply, _canonical, _read, _v1, api, env, media  # noqa: F401
from tests.backend.helpers import own_name


@pytest.fixture
def studio(real, tmp_path):
    env = real.env
    api = env.api
    composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
    krea = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
    client_module = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
    engine = support.FakeEngine()
    pictures = {"n": 0}

    async def fake_submit(adapter_self, **kwargs):
        return krea.SubmitOutcome("accepted", provider_prompt_id="krea-" + secrets.token_hex(6))

    async def fake_poll(adapter_self, pid, **kwargs):
        return krea.PollOutcome("ready", "ready", output_identity={"filename": "ComfyUI_temp_src_.png", "subfolder": "", "type": "temp",
                                                                   "mime_type": "image/png", "extension": ".png"})

    class Client:
        origin = support.FakeEngine.origin

        def __init__(self, *a, **k):
            pass

        def __getattr__(self, name):
            return getattr(engine, name)

        async def view(self, ref):
            pictures["n"] += 1
            return support._png_rgb(support._picture(256, 144, seed=pictures["n"]))

    home = tmp_path / "image-home"
    home.mkdir()
    patches = [mock.patch.object(api, "_active_hermes_home", return_value=home),
               mock.patch.object(composition, "_active_hermes_home", return_value=home),
               mock.patch.object(krea.Krea2CreateAdapter, "submit", fake_submit), mock.patch.object(krea.Krea2CreateAdapter, "poll", fake_poll),
               mock.patch.object(client_module, "ComfyUIClient", Client), mock.patch.object(api._comfy_client_module, "ComfyUIClient", Client),
               mock.patch.object(api._comfy_client_module, "urlopen", engine.opener)]
    for patch in patches:
        patch.start()
    root = composition.ImageFilmCompositionRoot.open()
    root_patch = mock.patch.object(api, "_IMAGE_FILM_ROOT", root)
    root_patch.start()
    root.open_project(env.directory, expected_project_id=env.ref["project_id"])
    scope = f"film_owner:{env.ref['project_id']}"

    def submit(for_place=None, seed=1, operation_id=None, spec=None):
        spec = spec or api._image_contract_module().default_render_spec(seed, 256, 144)
        body = {"schema": support.OP_SCHEMA, "kind": "image_producer_submit", "owner_scope": scope,
                "operation_id": operation_id or "imgop_" + secrets.token_hex(16), "prompt": "the still, again", "seed": spec["seed"],
                "width": 256, "height": 144, "render_spec": spec, **({"for_place": for_place} if for_place else {})}
        return env.call("continuo_image_submit", **body), body

    def publish(job_id):
        out = env.call("continuo_image_poll", schema=support.OP_SCHEMA, kind="image_producer_status", owner_scope=scope, image_producer_job_id=job_id)
        assert out["ok"] and out["data"]["state"] == "published", out
        return out["data"]

    yield type("Studio", (), {"submit": staticmethod(submit), "publish": staticmethod(publish), "scope": scope, "engine": engine})
    root_patch.stop()
    root.close()
    for patch in reversed(patches):
        patch.stop()


def _still_cut(env, studio):
    first, _ = studio.submit(seed=3)
    still = first["data"]["image_producer_job_id"]
    studio.publish(still)
    out = _apply(env, _read(env)[0], [{"op": "append", "clip": {"source": {"kind": "picture", "ref": still}, "label": "S", "duration_frames": 48}}])
    assert out["ok"], out
    return still, _v1(_read(env)[1])["S"]["id"]


def test_hermes_replaces_a_still_through_image_submit_for_place(real, studio):
    env = real.env
    still, clip = _still_cut(env, studio)
    revision, before = _read(env)
    sent, body = studio.submit(for_place={"clip": clip, "expected_revision": revision}, seed=9)
    assert sent["ok"], sent
    job = sent["data"]["image_producer_job_id"]
    place = sent["data"]["place"]
    assert place["job"]["job_id"] == job and place["job"]["request"] == {"id": body["operation_id"], "kind": "image"}, place
    assert place["bound"]["created"] is True and place["defaults"]["still"]["width"] == 256, place
    bound_revision, bound = _read(env)
    assert bound_revision == revision + 1 and _v1(bound)["S"]["source"]["ref"] == still

    studio.publish(job)
    attached_revision, attached = _read(env)
    slot = _slot(attached, place["place"])
    assert attached_revision == bound_revision + 1 and slot["takes"] == [still, job] and slot["selected"] == still, slot
    assert _jobs(env)[job]["status"] == "attached"

    swapped = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=attached_revision, ops=[{"op": "swap_take", "clip": clip, "ref": job}])
    assert swapped["ok"] and _v1(_read(env)[1])["S"]["source"]["ref"] == job, swapped
    others = lambda s: {k: v for k, v in _v1(s).items() if k != "S"}  # noqa: E731
    assert others(_read(env)[1]) == others(attached)
    swap_revision, after = _read(env)
    back = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=swap_revision, ops=[{"op": "swap_take", "clip": clip, "ref": still}])
    assert back["ok"] and _canonical(_read(env)[1]) == _canonical(attached), back
    held = env.call("continuo_timeline_revisions", project_ref=env.ref, revision=swap_revision)["data"]["state"]
    undo = env.call("continuo_timeline_write", project_ref=env.ref, expected_revision=_read(env)[0], state=copy.deepcopy(held), label="Undo")
    assert undo["ok"] and _canonical(_read(env)[1]) == _canonical(after), undo


def test_a_stale_revision_or_a_run_of_several_accepts_nothing(real, studio):
    env = real.env
    _still, clip = _still_cut(env, studio)
    revision = _read(env)[0]
    stale, body = studio.submit(for_place={"clip": clip, "expected_revision": revision - 1}, seed=11)
    assert stale["ok"] is False and stale["data"]["error"]["code"] == "timeline_conflict", stale
    jobs = env.api._image_operations_handoff(env.api._image_producer_root(studio.scope), studio.scope).producer_jobs()
    with pytest.raises(Exception):
        jobs.get_by_idempotency_key(body["operation_id"])
    spec = env.api._image_contract_module().default_render_spec(12, 256, 144)
    run = {**spec, "schema": "studio.krea2-render-spec/2", "batch_size": 2}
    several, _ = studio.submit(for_place={"clip": clip, "expected_revision": revision}, spec=run)
    assert several["ok"] is False and several["data"]["error"]["code"] in ("for_place_one_take", "invalid_render_spec"), several
    assert _read(env)[0] == revision and _jobs(env) == {}
