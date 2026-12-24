"""Lane p12-cutb item 1 (CUT-043, GEM-045): ducking lives in the cut, on by default, written as keys.

Reference: Premiere Essential Sound auto-ducking writes volume keyframes on the music clip under dialogue [PR-DUCK];
filmcraft ``docs/architecture.md:504-507`` turns speech regions into fades written as Volume keyframes [FC-A:504-507].
Keys in the document make the Cut preview and the export the same mix by construction (the preview plays
``volume_keys`` in ``timeline-sound-mix.js``; the export renders them in ``render_mix.envelope``).

* (a) a cut with a music track and no ``duck`` record: adding a dialogue sound on A1 writes auto keys on the music,
  >= 6 dB down inside every speech region, in the SAME revision as the add (one Undo removes both);
* (b) the same with an extra effects track;
* (c) Off (``clear_volume_keys`` auto_only on the music track) keeps ``duck.on = false``: a later dialogue edit adds no keys;
* (d) a hand key on the music stays through the automatic re-duck;
* (e) the rendered film's music stem is >= 6 dB lower under the dialogue than before it (measured);
* (f) the preview envelope (the bundle's own ``keysOf`` / ``keyDbAt``) equals the export envelope
  (``render_mix.envelope``) at >= 20 sample frames;
* the speech detector missing: the edit lands, no keys, and ONE named notice;
* opening (reading) an old cut changes nothing.

Speech regions are injected through the detector's own per-file cache (``<state>/speech/<sha256>.json``, the record the
installed Silero VAD writes), so the test is deterministic and needs no speech synthesis.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from tests.backend.helpers import node_executable

import numpy as np

from tests.backend.test_timeline_audio_sources import FFMPEG, TAKE, _ff, api, env, sounds  # noqa: F401

SR = 48000
ROOT = Path(__file__).resolve().parents[2]
NODE = node_executable()  # w41-host item 2: NODE_EXE, PATH, else the newest Hermes-managed Node (tests/backend/helpers.py)
VOICE_AT = 48  # frames (2 s at 24 fps): the dialogue line starts here
REGION = [200, 1200]  # ms of the voice file holding speech -> record 2.2 s .. 3.2 s
NOTICE = "Speech detector not installed · ducking is off"


def _pcm(path: Path) -> np.ndarray:
    raw = subprocess.run([str(FFMPEG), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").copy()


def _material(env) -> dict[str, Path]:
    folder = env.folder
    out = {"voice": folder / "cutb voice.wav", "voice2": folder / "cutb voice 2.wav", "song": folder / "cutb song.wav",
           "fx": folder / "cutb fx.wav"}
    if not out["voice"].is_file():
        _ff("-f", "lavfi", "-i", f"sine=f=700:sample_rate={SR}:d=1.5", "-af", "volume=-18dB", "-ac", "2", "-c:a", "pcm_s24le", str(out["voice"]))
        _ff("-f", "lavfi", "-i", f"sine=f=600:sample_rate={SR}:d=1.5", "-af", "volume=-18dB", "-ac", "2", "-c:a", "pcm_s24le", str(out["voice2"]))
        _ff("-f", "lavfi", "-i", f"sine=f=220:sample_rate={SR}:d=10", "-af", "volume=-12dB", "-ac", "2", "-c:a", "pcm_s24le", str(out["song"]))
        _ff("-f", "lavfi", "-i", f"sine=f=1500:sample_rate={SR}:d=3", "-af", "volume=-24dB", "-ac", "2", "-c:a", "pcm_s24le", str(out["fx"]))
    return out


def _inject_speech(env, path: Path, regions: list[list[int]]) -> None:
    """The detector's own cache record for this file (what Silero VAD 6.2 would have written)."""
    speech = env.api._timeline_module("speech")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    cache = env.api.state_root(Path(env.tmp) / "la" / "hermes") / "speech"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / f"{sha}.json").write_text(json.dumps({"sha256": sha, "detector": speech.DETECTOR, "regions": regions}), encoding="utf-8")


def _add(env, path: Path, revision: int, role: str, at: int) -> dict:
    out = env.call("continuo_timeline_audio_add", project_ref=env.ref, paths=[str(path)],
                   place={"expected_revision": revision, "role": role, "at_frame": at})
    assert out["ok"] and "error" not in out["data"], out
    return out["data"]["placed"]


def _apply(env, revision: int, ops: list[dict]) -> dict:
    out = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=revision, ops=ops)["data"]
    assert "error" not in out and out["revision"] == revision + 1, out
    return out


def _read(env) -> dict:
    return env.call("continuo_timeline_read", project_ref=env.ref)["data"]


def _tracks(env) -> dict:
    return {t["id"]: t for t in _read(env)["state"]["timelines"][0]["tracks"] if t["kind"] == "audio"}


def _music(env) -> dict:
    return next(t for t in _tracks(env).values() if t["role"] == "music")


def _picture(env) -> int:
    ops = [{"op": "append", "clip": {"source": {"kind": "take", "ref": TAKE}, "label": f"Take {n}"}} for n in range(5)]
    _apply(env, 0, ops)
    return 1


def _song_cut(env, material) -> int:
    """Picture 10 s + the song on a music track (no duck record, no keys): revision 2."""
    rev = _picture(env)
    _add(env, material["song"], rev, "music", 0)
    music = _music(env)
    assert "duck" not in music and not any(i.get("volume_keys") for i in music["items"]), music
    return rev + 1


def _db_at(keys: list[dict], frame: float, item: dict) -> float:
    """Key line (dB) at record frame ``frame`` of a 24/1 clip on a 24 fps cut (linear between keys, held outside)."""
    pts = [(item["record_start_frame"] + k["source_frame"] - item["source_in_frame"], k["gain_db"]) for k in keys]
    return float(np.interp(frame, [p[0] for p in pts], [p[1] for p in pts]))


def _speech_frames() -> tuple[float, float]:
    return VOICE_AT + REGION[0] * 24 / 1000, VOICE_AT + REGION[1] * 24 / 1000


def test_a_adding_dialogue_ducks_the_music_in_the_same_revision(env):
    material = _material(env)
    rev = _song_cut(env, material)
    _inject_speech(env, material["voice"], [REGION])
    placed = _add(env, material["voice"], rev, "dialogue", VOICE_AT)
    assert placed["revision"] == rev + 1, placed  # one write: the add and its duck keys are one history step
    music = _music(env)
    (item,) = music["items"]
    keys = item.get("volume_keys") or []
    assert keys and all(k["auto"] for k in keys), keys
    a, b = _speech_frames()
    for f in np.linspace(a, b, 12):
        assert _db_at(keys, f, item) <= -6.0, (f, keys)
    assert _db_at(keys, 10, item) == 0, keys  # outside the duck the music is untouched
    assert music.get("duck", {}).get("on", True) is True
    assert _read(env)["ducking"]["tracks"][music["id"]] == {"on": True}, _read(env).get("ducking")
    # One Undo = back to the revision before the add: no dialogue, no keys.
    revisions = env.call("continuo_timeline_revisions", project_ref=env.ref)["data"]["revisions"]
    assert [r["revision"] for r in revisions][:2] == [rev + 1, rev], revisions
    before = env.call("continuo_timeline_revisions", project_ref=env.ref, revision=rev)["data"]["state"]
    old = next(t for t in before["timelines"][0]["tracks"] if t.get("role") == "music")
    assert not any(i.get("volume_keys") for i in old["items"])


def test_b_an_extra_effects_track_ducks_the_same(env):
    material = _material(env)
    rev = _song_cut(env, material)
    _inject_speech(env, material["fx"], [])
    _add(env, material["fx"], rev, "effects", 0)
    _inject_speech(env, material["voice"], [REGION])
    _add(env, material["voice"], rev + 1, "dialogue", VOICE_AT)
    tracks = _tracks(env)
    assert sorted(t["role"] for t in tracks.values()) == ["dialogue", "effects", "music"], tracks
    music = _music(env)
    (item,) = music["items"]
    keys = item.get("volume_keys") or []
    a, b = _speech_frames()
    assert keys and all(_db_at(keys, f, item) <= -6.0 for f in np.linspace(a, b, 12)), keys
    fx = next(t for t in tracks.values() if t["role"] == "effects")
    assert not any(i.get("volume_keys") for i in fx["items"])  # only the music ducks


def test_c_off_stays_off_through_later_dialogue_edits_and_duck_turns_it_on(env):
    material = _material(env)
    rev = _song_cut(env, material)
    _inject_speech(env, material["voice"], [REGION])
    _inject_speech(env, material["voice2"], [[100, 900]])
    _add(env, material["voice"], rev, "dialogue", VOICE_AT)
    music = _music(env)
    assert music["items"][0].get("volume_keys"), music
    _apply(env, rev + 1, [{"op": "clear_volume_keys", "track": music["id"], "auto_only": True}])
    music = _music(env)
    assert music["duck"]["on"] is False and not music["items"][0].get("volume_keys"), music
    assert _read(env)["ducking"]["tracks"][music["id"]] == {"on": False}
    _add(env, material["voice2"], rev + 2, "dialogue", VOICE_AT + 72)
    music = _music(env)
    assert not music["items"][0].get("volume_keys") and music["duck"]["on"] is False, music
    # Duck turns it on again (auto_duck), and the next dialogue edit re-ducks by itself.
    _apply(env, rev + 3, [{"op": "auto_duck"}])
    assert _music(env)["duck"].get("on", True) is True
    dialogue = next(t for t in _tracks(env).values() if t["role"] == "dialogue")
    last = dialogue["items"][-1]["id"]
    _apply(env, rev + 4, [{"op": "delete", "clips": [last]}])
    keys = _music(env)["items"][0]["volume_keys"]
    item = _music(env)["items"][0]
    a, b = _speech_frames()
    assert all(_db_at(keys, f, item) <= -6.0 for f in np.linspace(a, b, 8)), keys
    assert _db_at(keys, VOICE_AT + 72 + 12, item) == 0, keys  # the deleted line's duck is gone with it


def test_d_a_hand_key_stays_through_the_automatic_duck(env):
    material = _material(env)
    rev = _song_cut(env, material)
    clip = _music(env)["items"][0]["id"]
    _apply(env, rev, [{"op": "set_volume_key", "clip": clip, "source_frame": 200, "gain_db": -4}])
    _inject_speech(env, material["voice"], [REGION])
    _add(env, material["voice"], rev + 1, "dialogue", VOICE_AT)
    keys = _music(env)["items"][0]["volume_keys"]
    assert {"source_frame": 200, "gain_db": -4, "auto": False} in keys, keys
    assert any(k["auto"] and k["gain_db"] <= -6 for k in keys), keys


def _render(env) -> dict:
    read = _read(env)
    document = {"schema": "studio.timeline/1", "project_id": env.ref["project_id"], "revision": read["revision"], "state": read["state"]}
    job = env.call("continuo_timeline_export", project_ref=env.ref, schema="studio.timeline-export-request/1", kind="film",
                   document=document, wait_ms=20000)["data"]
    assert "error" not in job, job
    while job["state"] in ("waiting", "running"):
        job = env.call("continuo_timeline_export_status", job_id=job["job_id"], wait_ms=20000)["data"]
    assert job["state"] == "done", job
    return job["result"]


def _db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12))


def test_e_the_rendered_music_is_6_db_lower_under_dialogue(env):
    material = _material(env)
    rev = _song_cut(env, material)
    _inject_speech(env, material["voice"], [REGION])
    _add(env, material["voice"], rev, "dialogue", VOICE_AT)
    result = _render(env)
    folder = Path(result["folder"])
    folder = folder if folder.is_absolute() else env.directory / folder
    music = _pcm(folder / result["files"]["audio:music"])
    a, b = (VOICE_AT / 24 + REGION[0] / 1000), (VOICE_AT / 24 + REGION[1] / 1000)
    before = _db(music[int(0.2 * SR):int((a - 0.6) * SR)])
    under = _db(music[int((a + 0.05) * SR):int((b - 0.05) * SR)])
    print(f"p12-cutb rendered music: before {before:.2f} dB, under dialogue {under:.2f} dB, dip {before - under:.2f} dB")
    assert before - under >= 6.0, (before, under)


def test_f_the_preview_envelope_equals_the_export_envelope(env, tmp_path):
    material = _material(env)
    rev = _song_cut(env, material)
    _inject_speech(env, material["voice"], [REGION])
    _add(env, material["voice"], rev, "dialogue", VOICE_AT)
    item = _music(env)["items"][0]
    keys = item.get("volume_keys") or []
    assert len(keys) >= 4, keys
    frames = [x / 4 for x in range(0, 4 * 140, 7)]  # 80 record frames (quarter-frame steps) over the duck and around it
    clip = {"volumeKeys": keys, "sourceRate": item["source_rate"], "start": item["record_start_frame"], "sourceIn": item["source_in_frame"]}
    script = tmp_path / "preview.mjs"
    url = (ROOT / "desktop/film-suite/src/timeline/view/timeline-volume-keys.js").as_uri()
    script.write_text(f"import {{ keyDbAt, keysOf }} from {json.dumps(url)};\n"
                      f"const clip = {json.dumps(clip)}; const k = keysOf(clip, 24);\n"
                      f"process.stdout.write(JSON.stringify({json.dumps(frames)}.map(f => keyDbAt(k, f))))\n", encoding="utf-8")
    preview = json.loads(subprocess.run([NODE, str(script)], capture_output=True, check=True, text=True).stdout)
    import importlib
    env.api._timeline_export_package()
    render_mix = importlib.import_module(env.api._TIMELINE_EXPORT_PACKAGE_NAME + ".render_mix")
    rate = Fraction(item["source_rate"]["num"], item["source_rate"]["den"])
    start = round(Fraction(item["source_in_frame"]) / rate * SR)
    length = int(150 / 24 * SR)
    gain = render_mix.envelope(tuple((k["source_frame"], float(k["gain_db"])) for k in keys), rate, start, length)
    export = [float(20 * np.log10(gain[int(round((f - item["record_start_frame"]) / 24 * SR))])) for f in frames]
    assert len(frames) >= 20 and min(preview) <= -6.0
    assert all(abs(p - e) < 1e-3 for p, e in zip(preview, export)), list(zip(frames, preview, export))


def test_a_missing_speech_detector_adds_no_keys_and_names_it_once(env, monkeypatch, tmp_path):
    material = _material(env)
    rev = _song_cut(env, material)
    empty = tmp_path / "no-engine"
    empty.mkdir()
    monkeypatch.setenv("FILM_SUITE_SPEECH_ENGINE_DIR", str(empty))
    placed = _add(env, material["voice2"], rev, "dialogue", VOICE_AT)  # no cache record: the detector would have to run
    assert placed["revision"] == rev + 1 and placed["ducking"] == {"notice": NOTICE}, placed
    music = _music(env)
    assert not music["items"][0].get("volume_keys"), music
    read = _read(env)
    assert read["ducking"]["notice"] == NOTICE, read.get("ducking")
    out = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=rev + 1,
                   ops=[{"op": "move", "clips": [placed["created"][0]], "delta": 4}])["data"]
    assert out["revision"] == rev + 2 and out["ducking"] == {"notice": NOTICE}, out


def test_opening_an_old_cut_changes_nothing(env):
    material = _material(env)
    rev = _song_cut(env, material)
    _inject_speech(env, material["voice"], [REGION])
    # An old cut: the dialogue was placed before this lane (written straight into the store, no re-duck).
    store, directory, pid = env.store, str(env.directory), env.ref["project_id"]
    current = store.read_timeline(directory, project_id=pid)
    ops_module = env.api._timeline_module("ops")
    sound = env.call("continuo_timeline_audio_add", project_ref=env.ref, paths=[str(material["voice"])])["data"]["audio"][0]
    op = {"op": "place_audio", "at_frame": VOICE_AT, "role": "dialogue", "clip": {"source": {"kind": "media", "ref": sound["ref"]},
          "source_rate": {"num": 24, "den": 1}, "media_info": {"frames": 36, "sample_rate": SR, "channels": 2}}}
    after, _ = ops_module.apply_ops(current["state"], [op])
    store.write_timeline(directory, project_id=pid, expected_revision=rev, state=after, label="old", by="artist")
    first = _read(env)
    second = _read(env)
    assert first["revision"] == second["revision"] == rev + 1
    assert not any(i.get("volume_keys") for i in _music(env)["items"])
    assert first["ducking"]["tracks"] == {_music(env)["id"]: {"on": True}}, first.get("ducking")  # on by default, untouched


def test_a_read_as_the_first_timeline_call_of_a_fresh_process_answers(tmp_path):
    """The read's ducking state loads the volume algebra; in a fresh backend process (an app start) the read is the
    first timeline call and must not trip over the ops <-> ops_volume import cycle (found on the bench)."""
    script = tmp_path / "fresh.py"
    script.write_text(
        "import sys, json\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from tests.backend.helpers import load_repository_plugin_api\n"
        "api = load_repository_plugin_api()\n"
        "state = api._timeline_module('schema').default_state()\n"
        "print(json.dumps(api._timeline_ducking_state(state, 'prj_x')))\n", encoding="utf-8")
    done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=str(ROOT))
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] in ("null", json.dumps({"tracks": {}})), done.stdout
