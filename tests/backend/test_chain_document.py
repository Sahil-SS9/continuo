"""The shot chain studio.shot-chain/1 (lane w9-chain item 2): document, ops, status through the agent tools.

A real tiny guide is made with ffmpeg in the test: frame i is a solid grey of level 5*i, so a decoded still names
the guide frame it was pulled from. Everything runs through continuo_chain_* / continuo_image_* on a real Image
composition root and project store (no fake for the still pull: /media/frame-free exact frame -> Image import ->
Use in Shoot, as the page's "Frame -> Keyframe").
"""
from __future__ import annotations

import asyncio
import importlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_agent_route_tools import load_tools

REF = "minimax-h3-references-v1"
STEP_ARGS = {"prompt": "A quiet stone courtyard at dusk", "duration_seconds": 5, "seed": 7, "aspect_ratio": "16:9 (Widescreen)",
             "megapixels": 0.5, "steps": 12, "sampler_name": "er_sde", "scheduler": "beta"}


def grey_clip(path: Path, frames: int, *, offset: int = 0, fps: int = 24) -> Path:
    """frame i is solid grey 5*(i+offset) (mod 250): decode a still and divide by 5 to know its frame."""
    ffmpeg = load_repository_plugin_api().FFMPEG_PATH
    raw = b"".join(np.full((96, 160, 3), (5 * (i + offset)) % 250, np.uint8).tobytes() for i in range(frames))
    subprocess.run([str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", "160x96", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(path)],
                   input=raw, check=True, capture_output=True)
    return path


def grey_of(path: str) -> float:
    return float(np.asarray(Image.open(path).convert("L"), dtype=np.float64).mean())


@pytest.fixture
def env(tmp_path):
    api = load_repository_plugin_api()
    home = tmp_path / "home"
    composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
    approved = tmp_path / "approved"
    approved.mkdir()
    directory = tmp_path / "project"
    directory.mkdir()
    patches = [mock.patch.object(api, "_active_hermes_home", return_value=home),
               mock.patch.object(composition, "_active_hermes_home", return_value=home)]
    for p in patches:
        p.start()
    root = composition.ImageFilmCompositionRoot.open()
    holder = SimpleNamespace(store=api.studio_core.RecentProjectStore(hermes_home=home))
    created = holder.store.create_project(directory, name="Chain", approved_roots=[str(approved)])
    pid = created["project"]["project_id"]
    root.open_project(directory, expected_project_id=pid)
    more = [mock.patch.object(api, "_IMAGE_FILM_ROOT", root),
            mock.patch.object(api, "_recent_project_store_factory", side_effect=lambda: holder.store),
            mock.patch.object(api, "_project_store_factory", side_effect=lambda: holder.store.project_store)]
    for p in more:
        p.start()
    handlers = load_tools().handlers_for(api)

    def raw(tool, /, **args):
        return json.loads(asyncio.run(handlers[tool](args)))

    def call(tool, /, **args):
        if tool.startswith("continuo_chain"):
            args.setdefault("project_ref", {"project_id": pid})
        out = raw(tool, **args)
        assert out["ok"], out
        return out["data"]

    def refused(tool, /, **args):
        args.setdefault("project_ref", {"project_id": pid})
        out = raw(tool, **args)
        assert out["ok"] is False, out
        return out["data"]["error"]

    def restart():
        holder.store = api.studio_core.RecentProjectStore(hermes_home=home)

    guide = grey_clip(approved / "guide.mp4", 48)
    yield SimpleNamespace(api=api, pid=pid, call=call, refused=refused, restart=restart, approved=approved, guide=guide,
                          directory=directory, scope=f"film_owner:{pid}")
    for p in reversed(more):
        p.stop()
    root.close()
    for p in reversed(patches):
        p.stop()


def new_chain(env, request_id="chain-create-0001"):
    out = env.call("continuo_chain_apply", chain_id=None, expected_revision=0, by="hermes", request_id=request_id,
                   ops=[{"op": "create", "label": "Courtyard"},
                        {"op": "set_guide", "path": str(env.guide), "approved_roots": [str(env.approved)]}])
    assert out["revision"] == 1 and out["chain"]["guide"]["frames"] == 48 and out["chain"]["guide"]["fps"] == 24
    return out


def mark(chain, label):
    return next(m for m in chain["marks"] if m["label"] == label)


def kept_picture(env, grey: int) -> str:
    path = env.approved / f"refined-{grey}.png"
    Image.fromarray(np.full((96, 160, 3), grey, np.uint8)).save(path)
    job = env.call("continuo_image_import", schema="studio.image-import-request/1", owner_scope=env.scope,
                   operation_id="imgop_" + f"{grey:032x}", path=str(path), approved_roots=[str(env.approved)], project_ref={"project_id": env.pid})["image_producer_job_id"]
    env.call("continuo_image_keep", schema="studio.image-producer-operation/1", kind="image_producer_keep",
             owner_scope=env.scope, image_producer_job_id=job, name=f"Refined {grey}")
    return job


def feed_ids(env) -> set[str]:
    items = env.call("continuo_media_feed", schema="studio.media-feed/1", owner_scope=env.scope, kind="image")["items"]
    return {item.get("id") or item.get("item_id") or item.get("image_producer_job_id") for item in items}


def test_two_marks_pull_two_stills_of_exactly_their_guide_frames(env):
    first = new_chain(env)
    cid = first["chain"]["chain_id"]
    out = env.call("continuo_chain_apply", chain_id=cid, expected_revision=1, by="hermes", request_id="chain-marks-0001",
                   ops=[{"op": "add_mark", "frame": 30, "label": "City"}, {"op": "add_mark", "frame": 5, "label": "Start"}])
    chain = out["chain"]
    assert [m["label"] for m in chain["marks"]] == ["Start", "City"], "marks in frame order"
    guide_sha = chain["guide"]["sha256"]
    for label, frame in (("Start", 5), ("City", 30)):
        m = mark(chain, label)
        assert m["frame"] == frame
        assert m["still"]["frame"] == frame and m["still"]["guide_sha256"] == guide_sha
        assert m["picture"] == {"image_job_id": m["still"]["image_job_id"], "path": m["still"]["path"], "sha256": m["still"]["sha256"], "kind": "still"}
        assert round(grey_of(m["still"]["path"]) / 5) == frame, (label, grey_of(m["still"]["path"]))
        assert Image.open(m["still"]["path"]).size == (160, 96), "full size, not the 640 px preview path"
        # Owner (spec change, w9 merge): the still is Image's staged picture (prepared/opening-frames, the folder the
        # H3 submit accepts as backend-staged), the same path the keyframe track uses; nothing lands in the artist's folders.
        assert Path(m["still"]["path"]).parent.name == "opening-frames" and Path(m["still"]["path"]).name.startswith(m["still"]["sha256"])
        assert not (env.approved / "Shot chain pictures").exists()
    assert {mark(chain, "Start")["still"]["image_job_id"], mark(chain, "City")["still"]["image_job_id"]} <= feed_ids(env), "the stills are in Media"
    assert out["status"]["marks"] == [{"mark_id": m["mark_id"], "picture_stale": False, "why": None} for m in chain["marks"]]
    assert out["status"]["ready"] is False and out["status"]["reasons"] == ["No video step is set."]
    listed = env.call("continuo_chain_list")["chains"]
    assert listed == [{"chain_id": cid, "shot_id": None, "label": "Courtyard", "revision": 2, "marks": 2, "takes": 0, "stale": False}]


def test_moving_a_mark_pulls_a_new_still_keeps_the_old_one_and_marks_a_refined_picture_stale(env):
    cid = new_chain(env)["chain"]["chain_id"]
    chain = env.call("continuo_chain_apply", chain_id=cid, expected_revision=1, by="artist",
                     ops=[{"op": "add_mark", "frame": 10, "label": "Start"}, {"op": "add_mark", "frame": 20, "label": "City"}])["chain"]
    start, city = mark(chain, "Start"), mark(chain, "City")
    refined = kept_picture(env, 200)
    out = env.call("continuo_chain_apply", chain_id=cid, expected_revision=2, by="artist",
                   ops=[{"op": "bind_picture", "mark_id": city["mark_id"], "image_job_id": refined}])
    assert mark(out["chain"], "City")["picture"]["kind"] == "refined" and mark(out["chain"], "City")["picture"]["image_job_id"] == refined
    out = env.call("continuo_chain_apply", chain_id=cid, expected_revision=3, by="artist",
                   ops=[{"op": "move_mark", "mark_id": city["mark_id"], "frame": 40}, {"op": "move_mark", "mark_id": start["mark_id"], "frame": 2}])
    moved_city, moved_start = mark(out["chain"], "City"), mark(out["chain"], "Start")
    assert moved_city["still"]["image_job_id"] != city["still"]["image_job_id"] and round(grey_of(moved_city["still"]["path"]) / 5) == 40
    assert moved_city["picture"]["image_job_id"] == refined and moved_city["picture"]["kind"] == "refined", "a bound picture stays bound"
    assert moved_start["picture"]["kind"] == "still" and moved_start["picture"]["image_job_id"] == moved_start["still"]["image_job_id"]
    assert round(grey_of(moved_start["still"]["path"]) / 5) == 2
    marks = {m["mark_id"]: m for m in out["status"]["marks"]}
    assert marks[city["mark_id"]] == {"mark_id": city["mark_id"], "picture_stale": True, "why": "the still was pulled at frame 20; the mark is at 40"}
    assert marks[start["mark_id"]]["picture_stale"] is False
    assert {city["still"]["image_job_id"], start["still"]["image_job_id"]} <= feed_ids(env), "the old stills stay in Media"
    back = env.call("continuo_chain_apply", chain_id=cid, expected_revision=4, by="artist", ops=[{"op": "unbind_picture", "mark_id": city["mark_id"]}])
    assert mark(back["chain"], "City")["picture"]["kind"] == "still" and back["status"]["marks"][1]["picture_stale"] is False


def test_refusals_carry_their_codes_and_save_nothing(env):
    cid = new_chain(env)["chain"]["chain_id"]
    chain = env.call("continuo_chain_apply", chain_id=cid, expected_revision=1, ops=[{"op": "add_mark", "frame": 3, "label": "Start"}])["chain"]
    m = chain["marks"][0]
    # an Image job that is not kept
    path = env.approved / "loose.png"
    Image.fromarray(np.full((96, 160, 3), 90, np.uint8)).save(path)
    loose = env.call("continuo_image_import", schema="studio.image-import-request/1", owner_scope=env.scope,
                     operation_id="imgop_" + "e" * 32, path=str(path), approved_roots=[str(env.approved)], project_ref={"project_id": env.pid})["image_producer_job_id"]
    error = env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, ops=[{"op": "bind_picture", "mark_id": m["mark_id"], "image_job_id": loose}])
    assert error["code"] == "picture_not_kept" and error["op_index"] == 0
    # a stale expected_revision
    assert env.refused("continuo_chain_apply", chain_id=cid, expected_revision=1, ops=[{"op": "rename_mark", "mark_id": m["mark_id"], "label": "X"}])["code"] == "chain_conflict"
    assert env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, ops=[{"op": "remove_mark", "mark_id": "mk-00000000"}])["code"] == "mark_unknown"
    assert env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, ops=[{"op": "add_mark", "frame": 3, "label": "Twice"}])["code"] == "mark_frame_taken"
    assert env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, ops=[{"op": "add_mark", "frame": 48, "label": "Past"}])["code"] == "frame_outside_guide"
    assert env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, ops=[{"op": "set_step", "target_id": REF, "args": {**STEP_ARGS, "seed": -1}}])["code"] == "invalid_step_args"
    assert env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, ops=[{"op": "set_step", "target_id": "minimax-h3-extend-mctx-v1", "args": STEP_ARGS}])["code"] == "step_unknown"
    assert env.refused("continuo_chain_read", chain_id="ch-00000000")["code"] == "chain_unknown"
    # a failing op later in the apply keeps nothing of the earlier ones
    error = env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2,
                        ops=[{"op": "rename_mark", "mark_id": m["mark_id"], "label": "Renamed"}, {"op": "move_mark", "mark_id": "mk-00000000", "frame": 1}])
    assert error["code"] == "mark_unknown" and error["op_index"] == 1
    after = env.call("continuo_chain_read", chain_id=cid)
    assert after["revision"] == 2 and after["marks"][0]["label"] == "Start"
    assert set(after) == {"schema", "chain_id", "project_id", "shot_id", "label", "revision", "updated_at", "by", "guide", "marks", "step", "takes", "status"}


@pytest.mark.parametrize("restart", [False, True], ids=["same-process", "after-restart"])
def test_a_retried_apply_replays_and_writes_nothing(env, restart):
    created = new_chain(env)
    cid = created["chain"]["chain_id"]
    again = env.call("continuo_chain_apply", chain_id=None, expected_revision=0, by="hermes", request_id="chain-create-0001",
                     ops=[{"op": "create", "label": "Courtyard"}, {"op": "set_guide", "path": str(env.guide), "approved_roots": [str(env.approved)]}])
    assert again["replayed"] is True and again["chain"]["chain_id"] == cid and again["revision"] == 1
    ops = [{"op": "add_mark", "frame": 12, "label": "Start"}]
    first = env.call("continuo_chain_apply", chain_id=cid, expected_revision=1, by="hermes", request_id="chain-mark-00001", ops=ops)
    assert first["replayed"] is False and first["revision"] == 2
    files = sorted(p.name for p in (env.directory / "state" / "chains").iterdir())
    if restart:
        env.restart()
    replay = env.call("continuo_chain_apply", chain_id=cid, expected_revision=1, by="hermes", request_id="chain-mark-00001", ops=ops)
    assert replay["replayed"] is True
    assert {k: v for k, v in replay.items() if k != "replayed"} == {k: v for k, v in first.items() if k != "replayed"}
    assert sorted(p.name for p in (env.directory / "state" / "chains").iterdir()) == files, "nothing written"
    assert len(env.call("continuo_chain_read", chain_id=cid)["marks"]) == 1, "one mark, not two"
    other = env.refused("continuo_chain_apply", chain_id=cid, expected_revision=2, by="hermes", request_id="chain-mark-00001",
                        ops=[{"op": "add_mark", "frame": 13, "label": "Other"}])
    assert other["code"] == "request_id_reused" and other["retryable"] is False


def test_status_names_every_change_since_a_take(env):
    cid = new_chain(env)["chain"]["chain_id"]
    chain = env.call("continuo_chain_apply", chain_id=cid, expected_revision=1,
                     ops=[{"op": "add_mark", "frame": 0, "label": "Start"}, {"op": "add_mark", "frame": 20, "label": "Mountains"},
                          {"op": "add_mark", "frame": 30, "label": "City"}, {"op": "set_step", "target_id": REF, "args": STEP_ARGS}])["chain"]
    store = env.api._project_store_factory()
    taken = env.api._chain_record_take(store, str(env.directory), env.pid, cid, "studio:take-before-0001", expected_revision=2, by="artist")
    read = env.call("continuo_chain_read", chain_id=cid)
    assert read["takes"][0]["studio_job_id"] == "studio:take-before-0001" and read["status"]["stale"] == []
    assert read["takes"][0]["inputs_sha256"] == taken["chain"]["takes"][0]["inputs_sha256"]
    refined = kept_picture(env, 180)
    other_guide = grey_clip(env.approved / "guide2.mp4", 48, offset=1)
    m = {x["label"]: x["mark_id"] for x in chain["marks"]}
    out = env.call("continuo_chain_apply", chain_id=cid, expected_revision=3, ops=[
        {"op": "set_guide", "path": str(other_guide), "approved_roots": [str(env.approved)]},
        {"op": "move_mark", "mark_id": m["Mountains"], "frame": 24},
        {"op": "bind_picture", "mark_id": m["City"], "image_job_id": refined},
        {"op": "set_step", "target_id": REF, "args": {**STEP_ARGS, "seed": 8}},
        {"op": "remove_mark", "mark_id": m["Start"]},
        {"op": "add_mark", "frame": 40, "label": "Lake"},
    ])
    stale = out["status"]["stale"]
    assert stale == [{"studio_job_id": "studio:take-before-0001", "why": [
        "guide changed", "mark Mountains moved 20 → 24", "picture of City refined", "mark Lake added", "mark Start removed", "step changed"]}]
    assert env.call("continuo_chain_list")["chains"][0]["stale"] is True
    # the City still was pulled from the first guide: its refined picture belongs to that guide
    city = next(x for x in out["status"]["marks"] if x["mark_id"] == m["City"])
    assert city == {"mark_id": m["City"], "picture_stale": True, "why": "the picture was refined from a still of another guide"}
