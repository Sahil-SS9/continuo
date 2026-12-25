"""Lane w23-subs (CUT-173 / CUT-011): the subtitle routes and Hermes' tools on a real project.

Reference: Resolve's Create Subtitles from Audio + subtitle track, Premiere's caption track edits, FCP captions
(a design study). The hand (page) and Hermes call the same routes; an agent call is marked "hermes".
The recognizer is the product's Words engine (voice/asr.py); here its answer for the fixture sound is given (the real
engine runs on the bench), everything after it (source -> record mapping, split, store, event, export) is real.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from tests.backend.fixtures.timeline_export import support
from tests.backend.test_late_sound_start import LATE, make_clip
from tests.backend.test_timeline_audio_sources import FFMPEG, TAKE, _ff, api, env, sounds  # noqa: F401

S = support.submodule("subtitles")
RASTER = support.submodule("subtitle_raster")
R24 = {"num": 24, "den": 1}
LINE_AT = 50  # the dialogue line sits at record frame 50, inside the second picture clip (frames 48-95): no cut in the speech
# What the recognizer hears in the 2 s line file (seconds into the file).
WORDS = [{"w": w, "start": round(0.1 + 0.3 * i, 3), "end": round(0.35 + 0.3 * i, 3)} for i, w in enumerate("Where is the ferry log.".split())]


def _call(env, tool, **args):
    return json.loads(asyncio.run(_handlers(env)[tool](args)))


def _handlers(env):
    from tests.backend.test_agent_route_tools import load_tools
    if not hasattr(env, "handlers"):
        env.handlers = load_tools().handlers_for(env.api)
    return env.handlers


def _page(env, route, model, **body):
    """A page call: the route itself, no agent marker (the hand)."""
    return asyncio.run(getattr(env.api, route)(getattr(env.api, model).model_validate(body)))


@pytest.fixture
def cut(env):
    """Picture 2 s (two take clips) + the line on A1 dialogue at LINE_AT; the recognizer's answer is given."""
    env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=0,
             ops=[{"op": "append", "clip": {"source": {"kind": "take", "ref": TAKE}, "label": f"Take {n}"}} for n in range(2)])
    placed = env.call("continuo_timeline_audio_add", project_ref=env.ref, paths=[str(env.files["wav"])],
                      place={"expected_revision": 1, "role": "dialogue", "at_frame": LINE_AT})
    assert placed["ok"] and "error" not in placed["data"], placed
    calls = []

    def fake(path, language):
        # The line file speaks; the takes' own sound (a test tone) has no words.
        calls.append(path)
        spoken = path.endswith(".wav")
        return {"language": "en", "text": "Where is the ferry log." if spoken else "", "words": WORDS if spoken else []}

    with mock.patch.object(env.api, "_subtitles_transcribe_file", fake):
        env.asr_calls = calls
        yield env


def _transcribe(env, **extra):
    out = _call(env, "continuo_subtitles_transcribe", project_ref=env.ref, wait_ms=20000, **extra)
    assert out["ok"], out
    data = out["data"]
    if data["state"] == "running":
        data = _call(env, "continuo_subtitles_transcribe_status", job_id=data["job_id"], wait_ms=20000)["data"]
    assert data["state"] == "done", data
    return data


def test_one_call_creates_a_track_from_the_cut_sound_at_record_frames(cut):
    done = _transcribe(cut)
    assert done["result"]["words"] == 5 and done["result"]["revision"] == 1 and done["result"]["by"] == "hermes"
    read = _call(cut, "continuo_subtitles_read", project_ref=cut.ref)["data"]
    assert read["revision"] == 1 and read["rate"] == R24 and read["track"]["style"]["preset"] == "classic"
    [cue] = read["cues"]
    assert cue["text"] == "Where is the ferry log."
    # Source seconds -> record frames: the line sits at frame 50, the first word at 0.1 s into the file.
    assert cue["start"] == LINE_AT + round(0.1 * 24) and [w["w"] for w in cue["words"]] == "Where is the ferry log.".split()
    assert cue["words"][-1]["start"] == LINE_AT + round((0.1 + 1.2) * 24)
    assert cue["edited"] is False and cue["by"] == "transcription"
    # The file is recognised once; the second run reads the cache by content.
    _transcribe(cut)
    assert len(cut.asr_calls) == 1  # the line file once (the take clips' own sound is off in Cut by default)


def test_words_of_a_sound_that_starts_later_than_its_picture_sit_where_they_are_heard(cut, tmp_path):
    """The recognizer counts from the first sound of the file, the cut from the start of the file."""
    shutil.copyfile(make_clip(tmp_path / "late.mov", LATE), tmp_path / "take.mp4")
    revision = cut.call("continuo_timeline_read", project_ref=cut.ref)["data"]["revision"]
    placed = cut.call("continuo_timeline_apply", project_ref=cut.ref, expected_revision=revision, ops=[
        {"op": "place_audio", "role": "dialogue", "at_frame": 0, "clip": {"source": {"kind": "take", "ref": TAKE}, "duration_frames": 48}}])
    assert "error" not in placed["data"], placed
    with mock.patch.object(cut.api, "_subtitles_transcribe_file", lambda path, language: {"language": "en", "words": WORDS}):
        for _again in ("recognised", "from the cache"):
            _transcribe(cut, range={"in_frame": 0, "out_frame": LINE_AT})
            cue = _call(cut, "continuo_subtitles_read", project_ref=cut.ref)["data"]["cues"][0]
            assert cue["start"] == round((WORDS[0]["start"] + LATE / 24) * 24)
    [cached] = cut.api._subtitles_asr_cache().glob("*.json")
    assert json.loads(cached.read_text(encoding="utf-8"))["words"] == WORDS  # as recognised: caches made before stay right


def test_hermes_and_the_hand_edit_the_same_track_and_edits_survive_a_new_transcription(cut):
    _transcribe(cut)
    read = _call(cut, "continuo_subtitles_read", project_ref=cut.ref)["data"]
    cid = read["cues"][0]["id"]
    events = []
    with mock.patch.object(cut.api.film_events, "subtitles_changed", lambda p, r, by: events.append((r, by)) or True):
        hermes = _call(cut, "continuo_subtitles_apply", project_ref=cut.ref, expected_revision=read["revision"],
                       ops=[{"op": "set_text", "id": cid, "text": "Where is the ferry logbook?"}])["data"]
        assert hermes["ok"] and hermes["revision"] == read["revision"] + 1, hermes
        page = _page(cut, "projects_subtitles_apply", "SubtitlesApplyRequest", project_ref=cut.ref, expected_revision=hermes["revision"],
                     ops=[{"op": "move", "id": cid, "delta": 6}])
    assert page["ok"], page
    assert events == [(hermes["revision"], "hermes"), (page["revision"], "artist")]
    cue = page["cues"][0]
    assert cue["text"] == "Where is the ferry logbook?" and cue["edited"] is True and cue["by"] == "artist"
    assert cue["start"] == read["cues"][0]["start"] + 6
    # A stale write is refused and changes nothing.
    stale = _call(cut, "continuo_subtitles_apply", project_ref=cut.ref, expected_revision=read["revision"],
                  ops=[{"op": "delete", "id": cid}])["data"]
    assert stale["ok"] is False and stale["reason_code"] == "subtitles_conflict"
    # A new transcription keeps the edited cue.
    again = _transcribe(cut)
    assert again["result"]["kept_edited"] == 1
    after = _call(cut, "continuo_subtitles_read", project_ref=cut.ref)["data"]["cues"]
    assert [c["text"] for c in after] == ["Where is the ferry logbook?"]
    # Split by Hermes at a word, merge back by the hand.
    words = after[0]["words"]
    at = words[2]["start"]
    split = _call(cut, "continuo_subtitles_apply", project_ref=cut.ref, expected_revision=again["result"]["revision"],
                  ops=[{"op": "split", "id": cid, "at_frame": at}])["data"]
    assert [c["text"] for c in split["cues"]] == ["Where is", "the ferry logbook?"], split["cues"]
    merged = _page(cut, "projects_subtitles_apply", "SubtitlesApplyRequest", project_ref=cut.ref, expected_revision=split["revision"],
                   ops=[{"op": "merge", "ids": [c["id"] for c in split["cues"]]}])
    assert [c["text"] for c in merged["cues"]] == ["Where is the ferry logbook?"]


def test_refusals_name_their_reason_and_change_nothing(cut):
    with mock.patch.object(cut.api, "_subtitles_transcribe_file", lambda p, lang: None):
        out = _call(cut, "continuo_subtitles_transcribe", project_ref=cut.ref, wait_ms=20000)["data"]
    assert out["state"] == "failed" and out["error"]["code"] == "asr_unavailable"
    assert _call(cut, "continuo_subtitles_read", project_ref=cut.ref)["data"]["revision"] == 0
    empty = _call(cut, "continuo_subtitles_transcribe", project_ref=cut.ref, wait_ms=20000, range={"in_frame": 0, "out_frame": 20})["data"]
    assert empty["state"] == "failed" and empty["error"]["code"] == "no_dialogue"
    bad = _call(cut, "continuo_subtitles_apply", project_ref=cut.ref, expected_revision=0, ops=[{"op": "delete", "id": "st-00000000"}])["data"]
    assert bad["ok"] is False and bad["reason_code"] == "cue_unknown"
    nothing = _call(cut, "continuo_subtitles_export", project_ref=cut.ref, format="srt")["data"]
    assert nothing["ok"] is False and nothing["reason_code"] == "no_subtitles"


def test_export_srt_and_vtt_are_frame_exact_and_the_frame_is_the_burn_picture(cut):
    _transcribe(cut)
    read = _call(cut, "continuo_subtitles_read", project_ref=cut.ref)["data"]
    srt = _call(cut, "continuo_subtitles_export", project_ref=cut.ref, format="srt")["data"]
    vtt = _call(cut, "continuo_subtitles_export", project_ref=cut.ref, format="vtt", name="Line")["data"]
    assert srt["ok"] and srt["file"].startswith("output/") and srt["file"].endswith(".srt")
    assert vtt["file"] == "output/Line.vtt" and vtt["text"].startswith("WEBVTT")
    assert (cut.directory / srt["file"]).read_text(encoding="utf-8") == srt["text"]
    for (a, b, text), cue in zip(S.parse_srt(srt["text"]), read["cues"]):
        assert (S.frame_of_ms(a, R24), S.frame_of_ms(b, R24)) == (cue["start"], cue["end"]) and text == "\n".join(cue["lines"])
    assert str(cut.directory) not in json.dumps(srt)
    cue = read["cues"][0]
    frame = _page(cut, "projects_subtitles_frame", "SubtitlesFrameRequest", project_ref=cut.ref, cue=cue["id"])
    picture = np.asarray(Image.open(io.BytesIO(base64.b64decode(frame["png_base64"]))).convert("RGBA"))
    expected = np.asarray(RASTER.render_state(read["track"], cue, None, read["format"]["width"], read["format"]["height"]))
    assert picture.shape == expected.shape and np.array_equal(picture, expected)


def test_the_cut_export_carries_the_subtitles_by_default_and_leaves_them_out_on_request(cut):
    _transcribe(cut)
    state = cut.call("continuo_timeline_read", project_ref=cut.ref)["data"]
    body = {"schema": "studio.timeline-export-request/1", "project_ref": cut.ref, "kind": "edl", "document": state, "wait_ms": 20000}
    started = cut.call("continuo_timeline_export", **body)["data"]
    for _ in range(30):
        if started["state"] not in {"waiting", "running"}:
            break
        started = cut.call("continuo_timeline_export_status", job_id=started["job_id"], wait_ms=20000)["data"]
    assert started["state"] == "done", started
    result = started["result"]
    assert {"subtitles_srt", "subtitles_vtt"} <= set(result["files"]) and result["subtitles"] == {"cues": 1, "burned_in": False, "fcpxml_captions": False, "preset": "classic"}
    off = cut.call("continuo_timeline_export", **{**body, "subtitles": "off", "folder": str(cut.folder)})["data"]
    for _ in range(30):
        if off["state"] not in {"waiting", "running"}:
            break
        off = cut.call("continuo_timeline_export_status", job_id=off["job_id"], wait_ms=20000)["data"]
    assert off["state"] == "done" and "subtitles_srt" not in off["result"]["files"] and "subtitles" not in off["result"]
