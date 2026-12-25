"""Dialogue ducking through the route (lane fs-duck): the speech detector and auto_duck without ``speech``.

* ``timeline/speech.py`` (Silero VAD 6.2, pinned sha256) finds a spoken line placed at a known time
  over a noise bed, ignores loud noise bursts (a door-slam-like event) and caches per content sha256.
* ``continuo_timeline_apply`` with ``auto_duck`` and no ``speech``: the route runs the detector on
  every audible dialogue source of the cut (A tracks + a picture clip's own sound) and writes the
  music track's auto keys in one revision; the keys start before the first word (look-ahead).
* A re-run with other parameters replaces only auto keys; a hand key stays.
The speech is synthesised at test time by Windows' own voice (System.Speech); without it, skip.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.backend.test_timeline_audio_sources import FFMPEG, FFPROBE, TAKE, _ff, api, env, sounds  # noqa: F401

_DEFAULT = Path.home() / "AppData" / "Local" / "hermes" / "film-suite" / "engines" / "silero-vad"
_ENGINE_DIR = Path(os.environ.get("FILM_SUITE_REAL_SPEECH_ENGINE_DIR") or _DEFAULT)
ENGINE = _ENGINE_DIR if (_ENGINE_DIR / "silero_vad.onnx").is_file() else None

pytestmark = [
    pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason="ffmpeg is required"),
    pytest.mark.skipif(ENGINE is None, reason="the speech detector engine is not installed"),
    pytest.mark.skipif(sys.platform != "win32" or shutil.which("powershell") is None, reason="needs Windows speech synthesis"),
]

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("film_suite_speech_under_test", ROOT / "backend/film-suite/dashboard/timeline/speech.py")
speech = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(speech)  # by path: sys.path stays untouched (test_route_loader checks it)

SR = 48000
LINE_AT = 2.0  # seconds: where the spoken line starts in voice.wav


def _say(text: str, out: Path) -> None:
    script = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              f"$s.SetOutputToWaveFile('{out}'); $s.Speak('{text}'); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True, timeout=120, capture_output=True)


def _pcm(path: Path, rate: int = SR) -> np.ndarray:
    raw = subprocess.run([str(FFMPEG), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").copy()


def _wav(path: Path, mono: np.ndarray) -> None:
    raw = path.with_suffix(".f32")
    np.asarray(mono, np.float32).tofile(raw)
    _ff("-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", str(raw), "-ac", "2", "-c:a", "pcm_s24le", str(path))
    raw.unlink()


@pytest.fixture(scope="module")
def material(sounds, tmp_path_factory):
    """voice.wav: 2 s pink-ish noise at -40 dBFS, the line at 2.0 s, 1.5 s more noise; slam.wav: noise bursts
    at -6 dBFS peak (a door-slam-like event every second); song.wav: a 12 s tone bed (the music)."""
    folder = sounds["wav"].parent
    work = tmp_path_factory.mktemp("duck")
    tts = work / "tts.wav"
    _say("Bring the lamp closer. These letters are older than the village, and I want to read them.", tts)
    line = _pcm(tts)
    line = line / (np.sqrt(np.mean(line[np.abs(line) > 1e-3] ** 2)) + 1e-9) * 0.05
    rng = np.random.default_rng(7)
    total = int((LINE_AT + len(line) / SR + 1.5) * SR)
    bed = np.cumsum(rng.standard_normal(total)).astype(np.float32)
    bed -= np.convolve(bed, np.ones(400) / 400, mode="same")
    bed *= 0.01 / (np.sqrt(np.mean(bed ** 2)) + 1e-9)
    voice = bed.copy()
    voice[int(LINE_AT * SR):int(LINE_AT * SR) + len(line)] += line
    out = {"voice": folder / "duck voice.wav", "slam": folder / "duck slam.wav", "song": folder / "duck song.wav"}
    _wav(out["voice"], voice)
    slam = np.zeros(6 * SR, np.float32)
    for at in range(1, 6):
        burst = rng.standard_normal(int(0.25 * SR)).astype(np.float32) * np.exp(-np.linspace(0, 8, int(0.25 * SR)))
        slam[at * SR:at * SR + len(burst)] = burst / np.abs(burst).max() * 0.5
    _wav(out["slam"], slam)
    _ff("-f", "lavfi", "-i", f"sine=f=220:sample_rate={SR}:d=12", "-af", "volume=-12dB", "-ac", "2", "-c:a", "pcm_s24le", str(out["song"]))
    # The synthesised line's own first and last audible sample (TTS pads silence around it).
    loud = np.flatnonzero(np.abs(line) > 0.05 * np.abs(line).max())
    return {**out, "speech_start": LINE_AT + loud[0] / SR, "speech_end": LINE_AT + loud[-1] / SR}


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FILM_SUITE_SPEECH_ENGINE_DIR", str(ENGINE))


@pytest.fixture
def duck_env(env, material):
    return env


def test_the_detector_finds_the_line_where_it_was_placed_and_not_the_noise(material, tmp_path):
    found = speech.regions_ms(material["voice"], ffmpeg=FFMPEG, ffprobe=FFPROBE, cache_dir=tmp_path / "speech")
    regions = found["regions"]
    assert found["detector"] == speech.DETECTOR and found["cached"] is False and regions
    first, last = regions[0], regions[-1]
    onset = material["speech_start"] * 1000
    assert abs(first[0] - onset) <= 100, (regions, onset)  # onset within 100 ms of the first word
    assert abs(last[1] - material["speech_end"] * 1000) <= 600, (regions, material["speech_end"])
    assert all(r[0] >= onset - 100 for r in regions)  # nothing in the 2 s of noise before it
    again = speech.regions_ms(material["voice"], ffmpeg=FFMPEG, ffprobe=FFPROBE, cache_dir=tmp_path / "speech")
    assert again["cached"] is True and again["regions"] == regions
    assert (tmp_path / "speech" / f"{found['sha256']}.json").is_file()


def test_loud_noise_bursts_are_not_speech(material, tmp_path):
    assert speech.regions_ms(material["slam"], ffmpeg=FFMPEG, ffprobe=FFPROBE, cache_dir=tmp_path / "speech")["regions"] == []


def test_a_model_that_is_not_the_pinned_one_is_refused(tmp_path, monkeypatch, material):
    fake = tmp_path / "engine"
    fake.mkdir()
    (fake / "silero_vad.onnx").write_bytes(b"not the model")
    monkeypatch.setenv("FILM_SUITE_SPEECH_ENGINE_DIR", str(fake))
    speech._SESSION.clear()
    with pytest.raises(speech.SpeechError) as caught:
        speech.regions_ms(material["voice"], ffmpeg=FFMPEG, ffprobe=FFPROBE)
    assert caught.value.code == "speech_engine_mismatch"
    speech._SESSION.clear()


def _add(env, *paths, **place):
    out = env.call("continuo_timeline_audio_add", project_ref=env.ref, paths=[str(p) for p in paths], **place)
    assert out["ok"] and "error" not in out["data"], out
    return out["data"]


def _tracks(env):
    state = env.call("continuo_timeline_read", project_ref=env.ref)["data"]["state"]
    return {t["id"]: t for t in state["timelines"][0]["tracks"] if t["kind"] == "audio"}


def test_auto_duck_through_the_agent_tool_runs_the_detector_and_keys_the_music(duck_env, material):
    env = duck_env
    _add(env, material["voice"], place={"expected_revision": 0, "role": "dialogue", "at_frame": 0})
    _add(env, material["song"], place={"expected_revision": 1, "role": "music", "at_frame": 0})
    _add(env, material["slam"], place={"expected_revision": 2, "role": "effects", "at_frame": 0})
    dry = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=3, dry_run=True, ops=[{"op": "auto_duck"}])["data"]
    assert dry["dry_run"] is True and dry["results"][0]["regions"] >= 1, dry
    out = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=3, ops=[{"op": "auto_duck"}])["data"]
    assert "error" not in out and out["revision"] == 4, out
    result = out["results"][0]
    assert result["params"] == {"depth_db": 12, "attack_ms": 250, "release_ms": 600, "lookahead_ms": 250, "hold_ms": 500}
    music = _tracks(env)["A2"]
    keys = music["items"][0]["volume_keys"]
    assert all(k["auto"] for k in keys) and music["duck"]["key_role"] == "dialogue"
    first_down = next(k for k in keys if k["gain_db"] == -12)
    start = next(k for k in keys if k["gain_db"] == 0)
    # Fully down at the first word (24 fps: look-ahead 6 f before it, attack 6 f): the duck starts
    # 250 ms before the word and reaches -12 dB on it (one 24 fps frame of detector rounding).
    assert abs(first_down["source_frame"] - material["speech_start"] * 24) <= 2, keys
    assert start["source_frame"] == first_down["source_frame"] - 6, keys
    assert keys[-1]["gain_db"] == 0 and keys[-1]["source_frame"] >= material["speech_end"] * 24 + 12, keys
    assert "speech" not in json.dumps(out) and str(env.folder) not in json.dumps(out)  # no regions echoed, no path
    cache = Path(env.tmp) / "la"
    assert list(cache.rglob("speech/*.json")), "the regions are cached per file content"


def test_a_rerun_with_new_parameters_keeps_the_hand_key(duck_env, material):
    env = duck_env
    _add(env, material["voice"], place={"expected_revision": 0, "role": "dialogue", "at_frame": 0})
    _add(env, material["song"], place={"expected_revision": 1, "role": "music", "at_frame": 0})
    clip = _tracks(env)["A2"]["items"][0]["id"]
    out = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=2, ops=[
        {"op": "auto_duck"}, {"op": "set_volume_key", "clip": clip, "source_frame": 250, "gain_db": -4}])["data"]
    assert out["revision"] == 3, out
    again = env.call("continuo_timeline_apply", project_ref=env.ref, expected_revision=3, ops=[{"op": "auto_duck", "depth_db": 6}])["data"]
    assert again["revision"] == 4, again
    keys = _tracks(env)["A2"]["items"][0]["volume_keys"]
    assert {"source_frame": 250, "gain_db": -4, "auto": False} in keys
    assert {k["gain_db"] for k in keys if k["auto"]} == {0, -6}
