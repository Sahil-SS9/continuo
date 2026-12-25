"""Song map contract (lane w6-song item 3): studio.song-map/1, routes, agent tools, cache, naming.

A fake runner speaks the real song-engine protocol (JSON on stdin/stdout, one process per job,
no torch), so the launcher, the cache key (audio sha256, engine.json sha256), the named
"Not installed" / "Failed" / "No lyrics" tracks and the agent tools run in CI.  The real-engine
proof (B2 drums, B4 words) skips when the engine is absent and FAILS with REQUIRE_ENGINE=1.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import statistics
import sys
import textwrap
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import soundfile as sf

from tests.backend.p5_prj_roots_fixture import approve_folders
from tests.backend.helpers import load_repository_plugin_api, repository_root, own_name

ROOT = repository_root()
SONG_MAP = ROOT / "backend" / "film-suite" / "dashboard" / "music_core" / "song_map.py"
L = Path(os.environ.get("FILM_SUITE_REAL_LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "hermes"
GT = Path(os.environ.get("FILM_SUITE_SONG_GT") or "song-ground-truth-not-set")  # the bench ground truth (not in the repository)

FAKE_RUNNER = textwrap.dedent('''
    import json, os, sys
    req = json.loads(sys.stdin.read())
    # The runner starts with the product's minimal engine environment (engine_process), so the test talks to it through
    # files next to it, not through inherited variables: runs.jsonl records every run, a file FAIL makes it fail.
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "runs.jsonl"), "a", encoding="utf-8") as h:
        h.write(json.dumps({"tasks": req["tasks"], "lyrics": req["lyrics"], "stems": req["stems"], "device": req["device"]}) + "\\n")
    if os.path.exists(os.path.join(here, "FAIL")):
        sys.stderr.write("boom"); sys.exit(3)
    tasks = {
      "drums": {"ok": True, "classes": {"kick": [{"t": 0.5, "confidence": 0.9}, {"t": 2.5, "confidence": 0.7}],
                "snare": [{"t": 1.0, "confidence": 0.8}], "hat": [], "crash": [{"t": 4.0, "confidence": 0.6}]}, "confidence": 0.75},
      "melody": ({"ok": False, "reason": "no_vocal_stem"} if not req["stems"].get("vocals") else
                 {"ok": True, "hop_s": 0.01, "f0_hz": [0.0] * 100 + [220.0] * 100, "voiced": [False] * 100 + [True] * 100,
                  "notes": [{"start": 1.0, "end": 2.0, "midi": 57, "hz": 220.0, "confidence": 0.9}],
                  "peaks": [{"start": 1.0, "end": 2.0, "midi": 57, "hz": 220.0, "confidence": 0.9}], "confidence": 0.9}),
      "words": ({"ok": False, "reason": "no_lyrics"} if not req["lyrics"] else
                {"ok": True, "words": [{"word": w, "start": 0.5 + i, "end": 0.9 + i, "confidence": 0.8}
                                        for i, w in enumerate(req["lyrics"].split())], "confidence": 0.8}),
      "sections": {"ok": True, "sections": [{"start": 0.0, "end": 2.0, "label": "intro", "confidence": None},
                                            {"start": 2.0, "end": 6.0, "label": "verse", "confidence": 0.7}], "confidence": 0.7},
      "novelty": {"ok": True, "curve": [{"t": b, "value": 0.1 * i} for i, b in enumerate(req["beats"][:8])],
                  "peaks": [{"t": 2.0, "value": 0.4}], "threshold": 0.3, "confidence": 0.5},
      "loudness": {"ok": True, "hop_s": 0.1, "mix": [-20.0] * 60,
                   "instrumental": ([-23.0] * 60 if req["stems"].get("instrumental") else None), "confidence": 1.0},
      "events": {"ok": True, "silence": [{"start": 5.0, "end": 6.0, "confidence": 1.0}],
                 "risers": [{"start": 2.0, "end": 4.0, "confidence": 0.9}], "confidence": 0.9},
    }
    if os.path.exists(os.path.join(here, "FAIL_WORDS")):
        tasks["words"] = {"ok": False, "reason": "task_failed"}
    print("noise line")
    print(json.dumps({"schema": "studio.song-runner-result/1", "ok": True, "device": req["device"],
                      "tasks": {t: dict(tasks[t], wall_s=0.01) for t in req["tasks"]},
                      "versions": {"python": "3.10.20", "torch": "fake", "transformers": "5.20.2", "librosa": "0.11.0"}}))
''')


def _module():
    if not SONG_MAP.is_file():
        return None
    spec = importlib.util.spec_from_file_location("song_map_under_test", SONG_MAP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _install_fake(edir: Path, tag: str = "a") -> None:
    edir.mkdir(parents=True, exist_ok=True)
    (edir / "runner.py").write_text(FAKE_RUNNER, encoding="utf-8")
    record = {"schema": "studio.song-engine/1", "python": sys.executable, "runner": str(edir / "runner.py"), "tag": tag,
              "engines": {"drums": "adtof-frame-rnn", "melody": "rmvpe-onnx", "words": "qwen3-forcedaligner-0.6b",
                          "sections": "songformer-hx8", "novelty": "foote-beats-librosa", "loudness": "rms-librosa",
                          "events": "rms-librosa"},
              "versions": {"adtof_pytorch": "85c192e", "onnxruntime": "1.23.2", "transformers": "5.20.2", "librosa": "0.11.0"},
              "weights": {}}
    (edir / "engine.json").write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture(scope="module")
def api():
    return load_repository_plugin_api()


def _tools():
    spec = importlib.util.spec_from_file_location("film_suite_agent_tools_song_map", ROOT / "backend" / "film-suite" / "agent_tools.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def env(api, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
    edir = tmp_path / "engine"
    monkeypatch.setenv("FILM_SUITE_SONG_ENGINE_DIR", str(edir))
    monkeypatch.setenv("FILM_SUITE_SONG_DEVICE", "cpu")
    log = edir / "runs.jsonl"                                       # written by the fake runner itself (FAKE_RUNNER)
    folder = tmp_path / "Music"
    folder.mkdir()
    approve_folders(api, folder)
    song = folder / "song.wav"
    sr = 22050
    t = np.arange(int(6.0 * sr)) / sr
    sf.write(str(song), (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)
    beats = [0.5 * i for i in range(12)]
    downs = [2.0 * i for i in range(3)]
    state = {"lyrics": None, "stems": {"split": "vocals_rest", "source": "stored", "error": None,
                                       "vocals": str(song), "instrumental": str(song)}}
    patches = [mock.patch.object(api, "_song_map_grid", return_value=(beats, downs, 6.0)),
               mock.patch.object(api, "_song_map_lyrics", side_effect=lambda d, p: state["lyrics"]),
               mock.patch.object(api, "_song_map_stems", side_effect=lambda s, d, *_: dict(state["stems"])),
               # w18-amap (AUD-135): no lyrics -> the recognizer reads the vocal stem; here it hears nothing (a sine).
               mock.patch.object(sys.modules[own_name("film_suite_song_map")], "transcriber_id", return_value="faster-whisper-test/large-v3/cpu-int8"),
               mock.patch.object(sys.modules[own_name("film_suite_song_map")], "transcribe_vocals", return_value={"speech_s": 0.0, "segments": []})]
    for p in patches:
        p.start()
    handlers = _tools().handlers_for(api)

    def call(name, **args):
        return json.loads(asyncio.run(handlers[name](args)))

    def run_map():
        start = call("continuo_song_map_start", song=str(song), approved_roots=[str(folder)])
        assert start["ok"], start
        job = start["data"]
        for _ in range(300):
            if job["status"] != "running":
                break
            time.sleep(0.05)
            job = call("continuo_song_map_status", job_id=job["job_id"])["data"]
        assert job["status"] == "done", job
        return job["map"]

    def runs():
        return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.is_file() else []
    yield type("Env", (), {"call": staticmethod(call), "run_map": staticmethod(run_map), "runs": staticmethod(runs), "song": song,
                           "folder": folder, "edir": edir, "state": state})
    for p in patches:
        p.stop()


def _by_id(m):
    return {t["id"]: t for t in m["tracks"]}


def test_clock_bars_on_the_beat_grid():
    sm = _module()
    assert sm is not None, "no music_core/song_map.py"
    clock = sm.Clock([0.5 * i for i in range(12)], [0.0, 2.0, 4.0])
    assert clock.bar(0.0) == 1.0
    assert clock.bar(2.5) == 2.25          # bar 2, beat 2 of 4
    assert clock.bar(4.75) == 3.375
    assert clock.public()["bars"] == [{"n": 1, "t": 0.0}, {"n": 2, "t": 2.0}, {"n": 3, "t": 4.0}]


@pytest.mark.parametrize("site", ["engine", "map"])
@pytest.mark.parametrize("fault", [PermissionError(13, "denied"), OSError(0, "sharing violation")], ids=["permission", "sharing"])
def test_song_map_read_recovers_in_the_first_reply_off_the_event_loop(api, env, monkeypatch, site, fault):
    if not isinstance(fault, PermissionError):
        fault.winerror = 32
    _install_fake(env.edir)
    sm = api._song_map_module
    _, engine_sha = sm.locate()
    digest = sm.sha256_file(env.song)
    cache = sm.cache_path(api._song_map_cache_dir(), digest, engine_sha)
    cache.parent.mkdir(parents=True, exist_ok=True)
    stored = {"schema": sm.SCHEMA, "track_sha256": digest, "engine_sha256": engine_sha,
              "lyrics_sha256": "a" * 64, "duration": 6.0, "tracks": []}
    cache.write_text(json.dumps(stored), encoding="utf-8")
    args = {"song": str(env.song), "approved_roots": [str(env.folder)]}
    expected = env.call("continuo_song_map_read", **args)
    assert expected["ok"] and expected["data"]["map"]["track_sha256"] == digest

    target, method = (env.edir / "engine.json", "read_bytes") if site == "engine" else (cache, "read_text")
    original = getattr(Path, method)
    reads, delays = [], []

    def read(path, *args, **kwargs):
        if path == target:
            reads.append(path)
            if len(reads) == 1:
                raise fault
        return original(path, *args, **kwargs)

    def sleep(delay):
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        delays.append(delay)

    monkeypatch.setattr(Path, method, read)
    monkeypatch.setattr(sm._win_io, "_WINDOWS", True)
    monkeypatch.setattr(sm._win_io, "_sleep", sleep)
    assert env.call("continuo_song_map_read", **args) == expected
    assert len(reads) == (3 if site == "engine" else 2) and delays == [sm._win_io.DELAYS[0]]
    assert env.runs() == []


@pytest.mark.parametrize("site", ["engine", "map"])
@pytest.mark.parametrize("state", ["missing", "malformed", "still_locked"])
def test_song_map_file_read_preserves_misses_and_bounds_contention(tmp_path, monkeypatch, site, state):
    sm = _module()
    _install_fake(tmp_path)
    monkeypatch.setenv("FILM_SUITE_SONG_ENGINE_DIR", str(tmp_path))
    _, engine_sha = sm.locate()
    digest = "a" * 64
    path, method, action, expected = (tmp_path / "engine.json", "read_bytes", sm.locate, (None, None)) if site == "engine" else (
        sm.cache_path(tmp_path, digest, engine_sha), "read_text", lambda: sm.read_cached(tmp_path, digest), None)
    path.write_text("{", encoding="utf-8")
    if state == "missing":
        path.unlink()
    original = getattr(Path, method)
    attempts, delays = [], []

    def read(file, *args, **kwargs):
        if file == path:
            attempts.append(file)
            if state == "still_locked":
                raise PermissionError(13, "denied")
        return original(file, *args, **kwargs)

    monkeypatch.setattr(Path, method, read)
    monkeypatch.setattr(sm._win_io, "_WINDOWS", True)
    monkeypatch.setattr(sm._win_io, "_sleep", delays.append)
    assert action() == expected
    assert delays == (list(sm._win_io.DELAYS) if state == "still_locked" else [])
    assert len(attempts) == len(delays) + 1 and sum(delays) <= sm._win_io.BUDGET_SECONDS


def test_not_installed_names_every_track(api, env):
    out = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    assert out["schema"] == "studio.song-map/1" and out["engine"]["installed"] is False
    tracks = out["map"]["tracks"]
    assert [t["name"] for t in tracks] == ["Sections", "Level", "Level (instr.)", "Novelty", "Kick", "Snare", "Hat", "Crash",
                                           "Silence", "Risers", "Melody", "Words"]
    assert {t["status"] for t in tracks} == {"not_installed"}
    assert {t["status_label"] for t in tracks} == {"Not installed"}
    assert all(t["data"] is None and t["reason"] == "not_installed" for t in tracks)
    m = env.run_map()   # a job without an engine never falls back to another method
    assert {t["status"] for t in m["tracks"]} == {"not_installed"} and env.runs() == []


def test_contract_engine_ids_confidence_and_one_clock(api, env):
    _install_fake(env.edir)
    m = env.run_map()
    assert m["schema"] == "studio.song-map/1" and m["cached"] is False
    assert m["clock"]["downbeats"] == [0.0, 2.0, 4.0] and m["duration"] == 6.0
    t = _by_id(m)
    assert t["kick"]["status"] == "ready" and t["kick"]["engine"] == {"id": "adtof-frame-rnn", "version": "85c192e"}
    assert t["kick"]["data"] == [{"t": 0.5, "bar": 1.25, "value": 0.9}, {"t": 2.5, "bar": 2.25, "value": 0.7}]
    assert t["kick"]["confidence"] == 0.8      # measured: mean activation of its own hits
    assert t["hat"]["data"] == [] and t["hat"]["confidence"] == 0.0
    assert t["sections"]["engine"]["id"] == "songformer-hx8"
    assert [s["label"] for s in t["sections"]["data"]] == ["intro", "verse"] and t["sections"]["data"][1]["bar"] == 2.0
    assert t["melody"]["engine"]["id"] == "rmvpe-onnx" and t["melody"]["data"]["peaks"][0]["midi"] == 57
    assert t["loudness_mix"]["data"]["values"][0] == -20.0 and t["loudness_instrumental"]["data"]["values"][0] == -23.0
    assert t["risers"]["data"] == [{"start": 2.0, "end": 4.0, "bar": 2.0, "value": 0.9}]
    assert t["novelty"]["data"]["peaks"] == [{"t": 2.0, "bar": 2.0, "value": 0.4}]
    for track in m["tracks"]:
        assert track["engine"]["id"] and "confidence" in track
    assert t["words"]["status"] == "no_vocals" and t["words"]["status_label"] == "No vocals"  # w18-amap: was no_lyrics
    job = m["job"]
    assert job["requested_device"] == "cpu" and job["exit_code"] == 0 and "nvidia_smi_before_mb" in job and "wall_s" in job
    assert len(env.runs()) == 1 and env.runs()[0]["stems"]["vocals"] == str(env.song)


def test_cache_by_audio_and_engine_and_lyrics(api, env):
    _install_fake(env.edir, "a")
    first = env.run_map()
    again = env.run_map()
    assert again["cached"] is True and len(env.runs()) == 1          # same audio + engine: no second run
    read = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    assert read["map"]["tracks"] == first["tracks"]                  # agent read == what the job made
    env.state["lyrics"] = "never let go"
    words = _by_id(env.run_map())["words"]
    assert len(env.runs()) == 2 and words["status"] == "ready"
    assert [w["word"] for w in words["data"]] == ["never", "let", "go"] and words["data"][1]["bar"] == 1.75
    _install_fake(env.edir, "b")                                     # another engine.json: the old map is not reused
    assert env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]["map"] is None
    env.run_map()
    assert len(env.runs()) == 3


def test_failing_engine_is_named_failed_and_not_cached(api, env, monkeypatch):
    _install_fake(env.edir)
    (env.edir / "FAIL").write_text("1", encoding="utf-8")         # the runner sees no test variable: a file next to it
    m = env.run_map()
    assert {t["status"] for t in m["tracks"]} == {"failed"}
    assert {t["reason"] for t in m["tracks"]} == {"runner_failed"} and {t["status_label"] for t in m["tracks"]} == {"Failed"}
    assert m["job"]["exit_code"] == 3 and "boom" in m["job"]["stderr_tail"]
    assert env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]["map"] is None


def test_missing_stems_name_their_tracks(api, env):
    _install_fake(env.edir)
    env.state["stems"] = {"split": "vocals_rest", "error": "stems_engine_error", "vocals": None, "instrumental": None}
    t = _by_id(env.run_map())
    assert t["melody"]["status"] == "failed" and t["melody"]["reason"] == "no_vocal_stem"
    assert t["loudness_instrumental"]["status"] == "failed" and t["loudness_instrumental"]["reason"] == "no_instrumental_stem"
    assert t["kick"]["status"] == "ready"


NO_STEMS = {"split": "vocals_rest", "error": "stems_failed", "vocals": None, "instrumental": None}


def test_stems_that_arrive_later_fill_the_tracks_that_need_them(api, env):
    """A map made while ComfyUI was off is completed by the next start; what was measured without stems is kept."""
    _install_fake(env.edir)
    have = dict(env.state["stems"])
    env.state["stems"] = NO_STEMS
    first = _by_id(env.run_map())
    env.state["stems"] = have
    filled = env.run_map()
    tracks = _by_id(filled)
    assert tracks["melody"]["status"] == "ready" and tracks["loudness_instrumental"]["data"]["values"] == [-23.0] * 60
    assert tracks["words"]["status"] == "no_vocals"                     # the recognizer read the stem (it hears a sine)
    assert filled["stems"]["error"] is None
    stemless = [tid for tid in tracks if tid not in {"melody", "loudness_instrumental", "words"}]
    assert len(stemless) == 9 and all(tracks[tid] == first[tid] for tid in stemless)
    assert [sorted(run["tasks"]) for run in env.runs()[1:]] == [["loudness", "melody", "words"]]
    assert [t["id"] for t in filled["tracks"]] == list(first)          # same rows in the same order
    assert env.run_map()["cached"] is True and len(env.runs()) == 2    # complete now: no third run
    read = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    assert read["map"]["tracks"] == filled["tracks"]


def test_stems_that_still_fail_keep_the_stored_map_without_an_engine_run(api, env):
    _install_fake(env.edir)
    env.state["stems"] = NO_STEMS
    first = env.run_map()
    again = env.run_map()
    assert again["cached"] is True and again["tracks"] == first["tracks"] and len(env.runs()) == 1


def test_an_engine_that_stops_while_filling_leaves_the_stored_map(api, env):
    _install_fake(env.edir)
    have = dict(env.state["stems"])
    env.state["stems"] = NO_STEMS
    first = env.run_map()
    env.state["stems"] = have
    (env.edir / "FAIL").write_text("1", encoding="utf-8")
    stopped = env.run_map()
    tracks = _by_id(stopped)
    assert tracks["melody"]["reason"] == "runner_failed" and tracks["kick"]["status"] == "ready"
    assert stopped["job"]["exit_code"] == 3 and "boom" in stopped["job"]["stderr_tail"]
    read = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    assert read["map"]["tracks"] == first["tracks"]
    (env.edir / "FAIL").unlink()
    assert _by_id(env.run_map())["melody"]["status"] == "ready"        # the next start fills it


def test_lyrics_written_before_the_stems_arrive_are_aligned_on_the_vocals(api, env):
    _install_fake(env.edir)
    have = dict(env.state["stems"])
    env.state["stems"] = NO_STEMS
    env.run_map()
    env.state["lyrics"] = "never let go"
    env.run_map()                                                        # aligned on the mix; the stems still fail
    env.state["stems"] = have
    tracks = _by_id(env.run_map())
    assert tracks["melody"]["status"] == "ready"
    assert [w["word"] for w in tracks["words"]["data"]] == ["never", "let", "go"] and tracks["words"]["lines"][0]["text"] == "never let go"
    assert env.runs()[-1]["stems"]["vocals"] == str(env.song) and env.run_map()["cached"] is True


def test_words_aligned_on_the_mix_survive_a_words_task_that_fails_while_filling(api, env):
    _install_fake(env.edir)
    have = dict(env.state["stems"])
    env.state["stems"], env.state["lyrics"] = NO_STEMS, "never let go"
    words = _by_id(env.run_map())["words"]
    assert words["status"] == "ready"
    env.state["stems"] = have
    (env.edir / "FAIL_WORDS").write_text("1", encoding="utf-8")
    tracks = _by_id(env.run_map())
    assert tracks["melody"]["status"] == "ready" and tracks["words"] == words


def test_words_of_older_lyrics_are_not_kept_for_new_ones(api, env):
    _install_fake(env.edir)
    have = dict(env.state["stems"])
    env.state["stems"], env.state["lyrics"] = NO_STEMS, "never let go"
    env.run_map()
    env.state["stems"], env.state["lyrics"] = have, "hold on tight"
    (env.edir / "FAIL_WORDS").write_text("1", encoding="utf-8")
    assert _by_id(env.run_map())["words"]["status"] == "failed"


def test_filled_tracks_count_bars_on_the_grid_of_the_stored_map(api, env):
    """A new beat analysis between the two starts must not leave two bar counts in one map."""
    _install_fake(env.edir)
    have = dict(env.state["stems"])
    env.state["stems"] = NO_STEMS
    env.run_map()
    env.state["stems"] = have
    with mock.patch.object(api, "_song_map_grid", return_value=([0.25 * i for i in range(24)], [1.0 * i for i in range(6)], 6.0)):
        filled = env.run_map()
    tracks = _by_id(filled)
    assert filled["clock"]["downbeats"] == [0.0, 2.0, 4.0]
    assert tracks["snare"]["data"][0]["bar"] == tracks["melody"]["data"]["notes"][0]["bar"] == 1.5     # both at 1.0 s


def test_routes_and_agent_tools_are_declared(api):
    tools = _tools()
    names = {row[0]: row for row in tools.ROUTE_TOOLS}
    assert names["continuo_song_map_start"][1:3] == ("POST", "/music/song-map/start")
    assert names["continuo_song_map_read"][1:3] == ("GET", "/music/song-map")
    assert names["continuo_song_map_status"][1:3] == ("GET", "/music/song-map/status")
    schemas = tools.schemas_for(api)
    assert schemas["continuo_song_map_read"]["parameters"]["required"] == ["song"]
    assert "song" in schemas["continuo_song_map_start"]["parameters"]["properties"]
    paths = {(m, r.path) for r in api.router.routes for m in r.methods}
    assert {("POST", "/music/song-map/start"), ("GET", "/music/song-map/status"), ("GET", "/music/song-map")} <= paths


# ---------------------------------------------------------------- real engine proof
_SET_ENGINE_DIR: list[str] = []


@pytest.fixture(autouse=True)
def _engine_dir_back():
    yield
    while _SET_ENGINE_DIR:
        os.environ.pop(_SET_ENGINE_DIR.pop(), None)


def _real_or_skip():
    sm = _module()
    assert sm is not None, "no music_core/song_map.py"
    # w45-s8: the session's records base is its own temp (conftest), so the installed engine is named explicitly: the
    # override if set, else the machine's engines folder the conftest read from the starting environment.
    if not os.environ.get("FILM_SUITE_SONG_ENGINE_DIR"):
        os.environ["FILM_SUITE_SONG_ENGINE_DIR"] = str(Path(os.environ["FILM_SUITE_TEST_MACHINE_ENGINES"]) / "song-analysis")
        _SET_ENGINE_DIR.append("FILM_SUITE_SONG_ENGINE_DIR")
    record, _sha = sm.locate()
    if record is None:
        if os.environ.get("REQUIRE_ENGINE") == "1":
            pytest.fail("REQUIRE_ENGINE=1 but the song engine is not installed")
        pytest.skip("song engine not installed")
    if not GT.is_dir():
        if os.environ.get("REQUIRE_ENGINE") == "1":
            pytest.fail(f"REQUIRE_ENGINE=1 but the ground truth {GT} is missing")
        pytest.skip("ground truth not on disk")
    return sm, record


def _onset_f(ref, est, window=0.03):
    """mir_eval.onset.f_measure semantics (one-to-one matching within +-window) without mir_eval, which is
    not in the backend venv: maximum bipartite matching by augmenting paths."""
    ref, est = sorted(ref), sorted(est)
    if not ref or not est:
        return 0.0
    cand = [[j for j, e in enumerate(est) if abs(e - r) <= window] for r in ref]
    owner = {}

    def augment(i, seen):
        for j in cand[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False
    hits = sum(augment(i, set()) for i in range(len(ref)))
    p, r = hits / len(est), hits / len(ref)
    return 0.0 if hits == 0 else 2 * p * r / (p + r)


def test_onset_f_matches_one_to_one():
    assert _onset_f([1.0, 2.0], [1.01, 1.02, 2.5]) == pytest.approx(2 * (1 / 3) * 0.5 / (1 / 3 + 0.5))
    assert _onset_f([1.0, 1.04], [1.02]) == pytest.approx(2 / 3)


def test_real_engine_drums_g3_under_music():
    sm, record = _real_or_skip()
    truth = json.loads((GT / "g3" / "truth.json").read_text(encoding="utf-8"))
    out = sm.run_engine(record, audio_path=str(GT / "g3" / "drums_music.wav"), beats=[], stems={}, lyrics=None, tasks=("drums",))
    assert out["ok"], out
    classes = out["tasks"]["drums"]["classes"]
    scores = {}
    for name in ("kick", "snare", "hat", "crash"):
        scores[name] = _onset_f(truth["onsets_s"][name], [h["t"] for h in classes[name]])
    print("REAL_DRUMS", json.dumps({k: round(v, 4) for k, v in scores.items()}), json.dumps(out["job"]))
    assert scores["kick"] >= 0.95 and scores["snare"] >= 0.95, scores


def test_real_engine_words_g2_start_median():
    sm, record = _real_or_skip()
    truth = json.loads((GT / "g2" / "words_truth.json").read_text(encoding="utf-8"))
    out = sm.run_engine(record, audio_path=str(GT / "g2" / "words.wav"), beats=[], stems={}, lyrics=truth["text"], tasks=("words",))
    assert out["ok"], out
    words = out["tasks"]["words"]["words"]
    assert [w["word"] for w in words] == truth["text"].split()
    errs = [abs(w["start"] - t["start"]) * 1000 for w, t in zip(words, truth["words"])]
    med = statistics.median(errs)
    print("REAL_WORDS", json.dumps({"start_median_ms": round(med, 1), "p90_ms": round(float(np.percentile(errs, 90)), 1),
                                    "n": len(errs)}), json.dumps(out["job"]))
    assert med <= 30.0, med
