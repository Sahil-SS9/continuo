"""Timeline routes through the agent tools (the same in-process HTTP routes the UI uses).

* An agent builds a 10-cut, downbeat-aligned rough cut through continuo_timeline_apply
  only, from a fixture music map; one undo (restore of the previous revision) returns the
  previous document byte-identical.
* apply answers with ids, changed items and placed_refs, never the whole document;
  dry_run writes nothing; errors are {code, message, retryable, next}.
* /projects/timeline/refs lists every ref any timeline uses.
* The resolver finds a take by id even when it is older than the 500-row window of
  job_store.list_recent (it reads one row with get_job), and marks unknown refs offline.
"""
from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import tempfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.backend.helpers import load_repository_plugin_api, repository_root
from tests.backend.test_agent_route_tools import load_tools
from tests.backend.test_jobs_list_route import _PACKAGE_NAME, _load_package

MAP_ID = "a" * 64
TRACK = "b" * 64


@pytest.fixture(scope="module")
def api():
    return load_repository_plugin_api()


@pytest.fixture
def env(api, tmp_path):
    store = api.studio_core.RecentProjectStore(hermes_home=tmp_path / "home")
    directory = tmp_path / "project"
    directory.mkdir()
    created = store.create_project(directory, name="Rough cut")
    ref = {"project_id": created["project"]["project_id"]}
    handlers = load_tools().handlers_for(api)
    patches = [mock.patch.object(api, "_recent_project_store_factory", return_value=store),
               mock.patch.object(api, "_project_store_factory", return_value=store.project_store)]
    for patch in patches:
        patch.start()

    def call(name, **args):
        return json.loads(asyncio.run(handlers[name](args)))

    yield SimpleNamespace(api=api, ref=ref, call=call, directory=directory, store=store.project_store)
    for patch in patches:
        patch.stop()


def music_map():
    beat = Fraction(60, 112)
    downbeats = [{"event_id": f"downbeat.{i + 1:06d}", "time_seconds": float(beat * 4 * i)} for i in range(24)]
    beats = [{"event_id": f"beat.{i + 1:06d}", "time_seconds": float(beat * i)} for i in range(96)]
    return {"schema": "studio.music-map/1", "map_id": MAP_ID, "track_sha256": TRACK, "beats": beats, "downbeats": downbeats, "sections": []}


def take(n):
    return {"source": {"kind": "take", "ref": f"t{n}"}, "source_in_frame": 1, "duration_frames": 40,
            "media_info": {"frames": 361, "width": 1280, "height": 704, "has_audio": True}}


def test_agent_builds_a_beat_aligned_rough_cut_and_one_undo_restores_it(env):
    first = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=0,
                     ops=[{"op": "place_music", "track_sha256": TRACK, "map_id": MAP_ID, "duration_frames": 960}])
    assert first["ok"] and first["data"]["revision"] == 1 and first["data"]["dry_run"] is False
    batch = [{"op": "append", "clip": take(n)} for n in range(1, 11)]
    added = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=1, ops=batch)["data"]
    assert added["revision"] == 2
    assert added["created"] == [f"c{n}" for n in range(1, 11)]
    assert added["placed_refs"] == sorted(f"t{n}" for n in range(1, 11))
    assert "state" not in added, "apply answers with a summary, not the whole document"
    clips = added["created"]
    plan = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=2, dry_run=True,
                    ops=[{"op": "fit_to_beats", "clips": clips, "grid": "downbeat", "map": music_map()}])["data"]
    assert plan["dry_run"] is True and plan["revision"] == 2
    assert env.call("continuo_timeline_read", project_ref=env.ref)["data"]["revision"] == 2, "dry_run wrote nothing"
    before_fit = (env.directory / "state" / "timeline.json.r2").read_bytes()
    fit = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=2,
                   ops=[{"op": "fit_to_beats", "clips": clips, "grid": "downbeat", "map": music_map()}])["data"]
    assert fit["revision"] == 3 and fit["label"] == "Hermes: Fit to beats"  # w39-words: the editor's phrase
    assert fit["results"] == plan["results"]
    state = env.call("continuo_timeline_read", project_ref=env.ref)["data"]["state"]
    items = state["timelines"][0]["tracks"][0]["items"]
    assert len(items) == 10
    cuts, at = [], 0
    for item in items:
        at += item["duration_frames"]
        cuts.append(at)
    downbeat_frames = [round(Fraction(60, 112) * 4 * i * 24) for i in range(24)]
    assert all(cut in downbeat_frames for cut in cuts), cuts
    assert len(set(cuts)) == 10, "ten distinct cuts"
    assert all(item["anchors"]["out"]["kind"] == "downbeat" for item in items)
    assert [r["revision"] for r in env.call("continuo_timeline_revisions", project_ref=env.ref)["data"]["revisions"]] == [3, 2, 1]
    # One undo: restore revision 2 through the same write path.
    previous = env.call("continuo_timeline_revisions", project_ref=env.ref, revision=2)["data"]
    undone = env.call("continuo_timeline_write", project_ref=env.ref, expected_revision=3, state=previous["state"],
                      label="Undo Hermes: Fit to beats", by="artist")["data"]
    assert undone["revision"] == 4
    after_undo = json.loads((env.directory / "state" / "timeline.json").read_text(encoding="utf-8"))
    assert json.dumps(after_undo["state"], sort_keys=True) == json.dumps(json.loads(before_fit)["state"], sort_keys=True)
    canonical = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode("utf-8")  # noqa: E731
    assert canonical(after_undo["state"]) == canonical(json.loads(before_fit)["state"]), "byte-identical document"


def test_errors_carry_code_message_retryable_next(env):
    stale = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=5, ops=[{"op": "append", "clip": take(1)}])
    assert stale["ok"] is False
    error = stale["data"]["error"]
    assert set(error) >= {"code", "message", "retryable", "next"}
    assert (error["code"], error["retryable"]) == ("timeline_conflict", True)
    bad = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=0,
                   ops=[{"op": "append", "clip": take(1)}, {"op": "split", "at_frame": 40}])["data"]["error"]
    assert (bad["code"], bad["op_index"], bad["retryable"]) == ("nothing_to_split", 1, True)
    unknown = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=0, ops=[{"op": "explode"}])["data"]["error"]
    assert unknown["code"] == "unknown_op" and unknown["retryable"] is False and unknown["next"]
    assert env.call("continuo_timeline_read", project_ref=env.ref)["data"]["exists"] is False, "a refused batch writes nothing"


@pytest.mark.parametrize("op, said", [
    *[({"op": name}, "an op is an object with an op name") for name in (["move"], {"a": 1}, None, 3)],
    *[({"op": verb, "clip": {**take(1), "source": source}}, "clip.source must be an object")
      for verb in ("append", "insert", "overwrite") for source in (3, "t1", ["t1"])],
    ({"op": "place_with_parent", "take": {**take(1), "source": "t1"}}, "take.source must be an object"),
])
def test_a_malformed_op_is_refused_with_its_place(env, op, said):
    """These ended as a bare 500: the shape was read before the verbs checked it."""
    answer = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=0,
                      ops=[{"op": "append", "clip": take(1)}, op])
    assert answer["http_status"] == 200 and answer["ok"] is False
    error = answer["data"]["error"]
    assert (error["code"], error["message"], error["op_index"]) == ("invalid_op", said, 1)
    assert env.call("continuo_timeline_read", project_ref=env.ref)["data"]["exists"] is False


@pytest.mark.parametrize("fault, status, code", [
    (OSError(errno.ENOSPC, "x"), 507, "disk_full"), (OSError(errno.EMFILE, "x"), 503, "too_many_open_files"),
    (PermissionError(errno.EACCES, "x"), 503, "file_unavailable"), (ImportError("x"), 503, "module_unavailable"),
])
@pytest.mark.parametrize("tool", ["continuo_timeline_read", "continuo_script_read"])
def test_a_fault_of_the_machine_has_a_named_reason_and_no_path(env, tool, fault, status, code, caplog):
    if isinstance(fault, OSError):
        fault.filename = str(env.directory / "state" / "secret.json")
    with mock.patch.object(env.api, "_project_reference_directory", side_effect=fault):
        answer = env.call(tool, project_ref=env.ref)
    assert (answer["ok"], answer["http_status"], answer["data"]["error"]["code"]) == (False, status, code)
    error = answer["data"]["error"]
    assert re.fullmatch(r"dashboard/routes/projects/\w+\.py:\d+", error["where"]), error
    text = json.dumps(answer) + caplog.text
    assert "secret" not in text and env.directory.parent.name not in text
    assert error["where"] in caplog.text and type(fault).__name__ in caplog.text


@pytest.mark.parametrize("fault", [TimeoutError("x"), ConnectionError("x"), KeyError("x")])
def test_other_faults_are_not_renamed(env, fault):
    with mock.patch.object(env.api, "_project_reference_directory", side_effect=fault):
        answer = env.call("continuo_timeline_read", project_ref=env.ref)
    assert (answer["http_status"], answer["error"]["code"]) == (500, "agent_backend_unavailable")


def test_refs_lists_every_ref_of_every_timeline(env):
    env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=0, ops=[
        {"op": "append", "clip": take(1)}, {"op": "append", "clip": take(2)},
        {"op": "add_timeline", "name": "Cut 2"}, {"op": "append", "clip": take(2)}, {"op": "append", "clip": take(3)},
    ])
    refs = env.call("continuo_timeline_refs", project_ref=env.ref)["data"]
    assert refs["revision"] == 1
    by_ref = {r["ref"]: r for r in refs["refs"]}
    assert sorted(by_ref) == ["t1", "t2", "t3"]
    assert by_ref["t2"]["timelines"] == ["tl_1", "tl_2"] and by_ref["t2"]["clips"] == 2
    again = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=1, ops=[{"op": "append", "clip": take(3)}])["data"]
    assert again["placed_refs"] == [], "t3 was already in a cut"


def test_route_answers_carry_no_paths(env):
    env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=0, ops=[{"op": "append", "clip": take(1)}])
    text = json.dumps([env.call(name, project_ref=env.ref) for name in ("continuo_timeline_read", "continuo_timeline_revisions", "continuo_timeline_refs")])
    assert str(env.directory) not in text and str(env.directory).replace("\\", "\\\\") not in text


def test_resolver_finds_a_take_older_than_the_listing_window(env, tmp_path):
    """501 newer rows push the take out of list_recent's 500 window; get_job still finds it."""
    package = _load_package()
    import importlib
    job_store = importlib.import_module(f"{_PACKAGE_NAME}.job_store")
    clock = [1000.0]
    videos = job_store.JobStore(tmp_path / "gen.sqlite3", clock=lambda: clock[0])
    pid = env.ref["project_id"]
    renders = tmp_path / "renders"
    renders.mkdir()
    take_file = renders / "old.mp4"
    take_file.write_bytes(b"fixture")

    def job(key):
        request = package.GenerationRequest(client_request_id=key, provider_id="comfyui-local", target_id="minimax-h3-t2v",
                                            args={"duration_seconds": 5, "prompt": key, "seed": 1}, save_to=str(take_file),
                                            approved_roots=[str(renders)], project_id=pid)
        return videos.create_or_get_job(request, connection_id="local-loopback", frozen_destination=str(renders),
                                        requested_basename="old.mp4", state="queued")

    old = job("oldest-take")
    videos.set_output_identity(old.studio_job_id, {"filename": "old.mp4"})
    videos.transition(old.studio_job_id, "running")
    videos.transition(old.studio_job_id, "ready")
    lease = videos.acquire_publication_lease(old.studio_job_id, "fixture", now=clock[0], lease_seconds=100.0)
    videos.release_publication_lease(old.studio_job_id, lease.owner_id, lease.token, now=clock[0], published_path=str(take_file),
                                     source_media_sha256="s" * 64, published_file_sha256="p" * 64)
    for n in range(501):
        clock[0] += 1
        videos.transition(job(f"newer-{n}").studio_job_id, "cancelled")  # finished rows keep the provider free
    window = videos.list_recent(project_id=pid, limit=500)
    assert old.studio_job_id not in {r.studio_job_id for r in window}, "the take is outside the listing window"
    listing = mock.Mock(side_effect=AssertionError("the resolver must not use the listing"))
    probe = mock.Mock(return_value={"frames": 121, "rate": {"num": 24, "den": 1}, "width": 1280, "height": 704, "has_audio": True})
    fake = SimpleNamespace(get_job=videos.get_job, list_recent=listing)
    with mock.patch.object(env.api, "_comfy_store", return_value=fake), \
            mock.patch.object(env.api, "_timeline_module", wraps=env.api._timeline_module) as modules:
        resolver = env.api._timeline_module("resolver")
        with mock.patch.object(resolver, "ffprobe_facts", probe):
            added = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=0, ops=[
                {"op": "append", "clip": {"source": {"kind": "take", "ref": old.studio_job_id}, "duration_frames": 48}},
                {"op": "append", "clip": {"source": {"kind": "take", "ref": "studio:" + "9" * 8 + "-9999-9999-9999-" + "9" * 12},
                                          "duration_frames": 24, "media_info": {"frames": 100, "width": 64, "height": 64, "has_audio": False}}},
            ])
            assert added["ok"], added["data"]["error"]["message"]
            read = env.call("continuo_timeline_read", project_ref=env.ref, resolve=True)["data"]
        assert modules.called
    videos.close()
    listing.assert_not_called()
    sources = {s["ref"]: s for s in read["sources"]}
    found = sources[old.studio_job_id]
    assert found["status"] == "online" and found["media_info"]["frames"] == 121 and found["source_rate"] == {"num": 24, "den": 1}
    assert "path" not in found
    missing = sources["studio:" + "9" * 8 + "-9999-9999-9999-" + "9" * 12]
    assert (missing["status"], missing["reason"]) == ("offline", "not_found")
    clips = read["state"]["timelines"][0]["tracks"][0]["items"]
    assert len(clips) == 2, "an offline clip is kept, never dropped"
    assert clips[0]["media_info"]["frames"] == 121, "apply filled media_info from the resolver"
    offline = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=1, ops=[
        {"op": "append", "clip": {"source": {"kind": "take", "ref": "nope"}, "duration_frames": 4}}])["data"]["error"]
    assert offline["code"] == "source_offline" and offline["op_index"] == 0


def test_resolver_marks_pictures_and_unknowns(api, tmp_path):
    resolver = api._timeline_module("resolver")
    picture = tmp_path / "p.png"
    picture.write_bytes(b"png")
    job = {"state": "published", "artifact": {"width": 16, "height": 9}}
    image = lambda ref: (job, picture)  # noqa: E731
    fact = resolver.resolve_ref("imgjob_" + "1" * 32, project_id=None, video_job=None, image_job=image, probe=None)
    assert fact["status"] == "online" and fact["media_info"] == {"frames": None, "width": 16, "height": 9, "has_audio": False}
    gone = resolver.resolve_ref("imgjob_" + "1" * 32, project_id=None, video_job=None, image_job=lambda ref: (job, tmp_path / "x.png"), probe=None)
    assert (gone["status"], gone["reason"]) == ("offline", "file_missing")
    other = SimpleNamespace(project_id="prj_" + "7" * 32, state="ready", published_path=str(picture), request={})
    foreign = resolver.resolve_ref("studio:" + "1" * 8 + "-1111-1111-1111-" + "1" * 12, project_id="prj_" + "8" * 32,
                                   video_job=lambda ref: other, image_job=None, probe=None)
    assert (foreign["status"], foreign["reason"]) == ("offline", "not_found"), "another project's take reads like an unknown one"
    assert resolver.resolve_ref("C:/videos/a.mp4", project_id=None, video_job=None, image_job=None, probe=None)["reason"] == "unknown_ref"


def test_ffprobe_facts_counts_frames_exactly(api, tmp_path):
    from tests.backend.helpers import ffmpeg_path
    ffmpeg = ffmpeg_path()
    ffprobe = ffmpeg.with_name("ffprobe" + ffmpeg.suffix)
    if not ffprobe.is_file():
        pytest.skip("ffprobe not installed")
    out = tmp_path / "probe.mp4"
    import subprocess
    subprocess.run([str(ffmpeg), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=24:duration=3",
                    "-frames:v", "49", "-pix_fmt", "yuv420p", str(out)], check=True, timeout=60)
    facts = api._timeline_module("resolver").ffprobe_facts(out, ffprobe=str(ffprobe))
    assert facts == {"frames": 49, "rate": {"num": 24, "den": 1}, "width": 64, "height": 36, "has_audio": False}
