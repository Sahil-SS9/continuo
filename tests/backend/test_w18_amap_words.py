"""Lane w18-amap item 1 (AUD-135): words without pasted lyrics come from the local recognizer.

The song map's words track keeps data [{t, end, bar, word, value}] and gains source ("lyrics" | "transcribed") and
lines [{t, end, bar, text}] (contract with lane aedit).  No lyrics: the vocal stem is transcribed (faster-whisper
large-v3, voice/asr.transcribe_song); nothing sung -> status no_vocals ("No vocals").  Pasted lyrics still win (the
aligner).  The recognizer is mocked here (no copyrighted audio, no speech fixture); the cache key carries its id.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

import pytest

from tests.backend.test_song_map import _by_id, _install_fake, api, env  # noqa: F401 - fixtures
from tests.backend.helpers import own_name

SUNG = {"version": "1.2.1", "model": "large-v3", "vad": "silero-vad-engine", "speech_s": 3.1, "duration_s": 6.0, "language": "en",
        "segments": [{"text": "I walk home when I hear them fall down", "start": 0.4, "end": 2.2, "avg_logprob": -0.2,
                      "words": [{"w": w, "start": 0.5 + 0.2 * i, "end": 0.65 + 0.2 * i, "p": 0.9} for i, w in enumerate("I walk home when I hear them fall down".split())]},
                     {"text": "La da la", "start": 4.0, "end": 5.0, "avg_logprob": -0.3,
                      "words": [{"w": "La", "start": 4.0, "end": 4.2, "p": 0.8}, {"w": "da", "start": 4.3, "end": 4.5, "p": 0.7},
                                {"w": "la", "start": 4.6, "end": 5.0, "p": 0.6}]}]}
SILENT = {"version": "1.2.1", "model": "large-v3", "vad": "silero-vad-engine", "speech_s": 0.0, "duration_s": 6.0, "language": None, "segments": []}


@pytest.fixture
def asr(env):  # noqa: F811
    sm = sys.modules[own_name("film_suite_song_map")]
    state = {"answer": SUNG, "calls": [], "id": "faster-whisper-1.2.1/large-v3/cpu-int8"}
    with mock.patch.object(sm, "transcriber_id", side_effect=lambda: state["id"]), \
         mock.patch.object(sm, "transcribe_vocals", side_effect=lambda path: (state["calls"].append(path), state["answer"])[1]), \
         mock.patch.object(sm, "sung_spans", side_effect=lambda path: []):  # w18-amapb: the fixture stem is a sine, not a voice
        yield state


def test_no_lyrics_transcribes_the_vocal_stem_into_words_and_lines(env, asr):  # noqa: F811
    _install_fake(env.edir)
    words = _by_id(env.run_map())["words"]
    assert asr["calls"] == [str(env.song)]                       # the vocal stem, once
    assert words["status"] == "ready" and words["source"] == "transcribed"
    assert "line_timing_note" not in words
    assert words["engine"] == {"id": "faster-whisper-large-v3", "version": "1.2.1"}
    assert [w["word"] for w in words["data"]][:4] == ["I", "walk", "home", "when"]
    assert set(words["data"][0]) == {"t", "end", "bar", "word", "value"} and words["data"][0]["bar"] == 1.25
    assert [ln["text"] for ln in words["lines"]] == ["I walk home when I hear them fall down", "La da la"]  # pause 1.75 s
    assert words["lines"][0] == {"t": 0.5, "end": 2.25, "bar": 1.25, "text": "I walk home when I hear them fall down"}
    assert words["confidence"] == round(sum([0.9] * 9 + [0.8, 0.7, 0.6]) / 12, 3)
    read = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    assert _by_id(read["map"])["words"]["lines"] == words["lines"]   # Hermes reads the same lines and words


def test_missing_soundfile_keeps_words_and_reports_timing_fact_in_map(env, asr):  # noqa: F811
    _install_fake(env.edir)
    with mock.patch.dict(sys.modules, {"soundfile": None}):
        words = _by_id(env.run_map())["words"]
        read = env.call("continuo_song_map_read", song=str(env.song), approved_roots=[str(env.folder)])["data"]
    fact = "soundfile is unavailable. Vocal onsets and unrecognized sung spans were not measured; line starts use recognized timing."
    assert words["status"] == "ready" and words["lines"]
    assert words["line_timing_note"] == fact
    assert _by_id(read["map"])["words"]["line_timing_note"] == fact


def test_nothing_sung_is_no_vocals_never_no_lyrics(env, asr):  # noqa: F811
    _install_fake(env.edir)
    asr["answer"] = SILENT
    words = _by_id(env.run_map())["words"]
    assert words["status"] == "no_vocals" and words["status_label"] == "No vocals" and words["reason"] == "no_vocals"
    assert words["source"] == "transcribed" and words["lines"] == [] and words["data"] is None


def test_pasted_lyrics_win_over_the_recognizer(env, asr):  # noqa: F811
    _install_fake(env.edir)
    env.state["lyrics"] = "never let\ngo"
    words = _by_id(env.run_map())["words"]
    assert asr["calls"] == [] and words["source"] == "lyrics"
    assert [w["word"] for w in words["data"]] == ["never", "let", "go"]
    assert [ln["text"] for ln in words["lines"]] == ["never let", "go"] and words["lines"][1]["t"] == 2.5


def test_cache_key_carries_the_recognizer_and_redoes_only_the_words(env, asr):  # noqa: F811
    _install_fake(env.edir)
    env.run_map()
    again = env.run_map()
    assert again["cached"] is True and len(env.runs()) == 1 and len(asr["calls"]) == 1
    assert again["words_transcriber"] == "faster-whisper-1.2.1/large-v3/cpu-int8/lines-5"  # recognizer + line rule (w18-amapb)  # Changed by w18-amapd D4: lines-5  # Changed by w18-amapc item 4: lines-4 (line starts on the vocal onsets)
    asr["id"] = "faster-whisper-1.3.0/large-v3/cpu-int8"           # another recognizer: words redone, no engine run
    redo = env.run_map()
    assert len(env.runs()) == 1 and len(asr["calls"]) == 2 and redo["words_transcriber"].startswith("faster-whisper-1.3.0")
    assert _by_id(redo)["kick"] == _by_id(again)["kick"]


def test_no_recognizer_keeps_no_lyrics_with_its_reason(env, asr):  # noqa: F811
    _install_fake(env.edir)
    asr["answer"] = None
    words = _by_id(env.run_map())["words"]
    assert words["status"] == "no_lyrics" and words["reason"] == "transcriber_unavailable"


def test_asr_song_script_is_local_and_cpu_only():
    from tests.backend.helpers import repository_root
    text = (repository_root() / "backend" / "film-suite" / "dashboard" / "voice" / "asr.py").read_text(encoding="utf-8")
    assert 'local_files_only=True' in text.split("_SONG_SCRIPT")[1] and 'device="cpu"' in text.split("_SONG_SCRIPT")[1]
    assert 'SONG_MODEL = "large-v3"' in text and "word_timestamps=True" in text


def test_long_recognizer_segments_become_lyric_lines():
    import importlib.util
    from tests.backend.test_song_map import SONG_MAP
    spec = importlib.util.spec_from_file_location("song_map_lines", SONG_MAP)
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    # The shape of the real first segment of song B (8.3-30 s as one whisper segment).
    raw = [("I", 8.34, 8.7), ("walk", 8.76, 9.2), ("home", 9.3, 9.8), ("when", 9.88, 10.3), ("I", 10.34, 10.9), ("hear", 10.94, 11.4),
           ("them", 11.5, 11.9), ("fall", 11.96, 12.4), ("down,", 12.44, 13.04), ("la", 13.44, 14.52), ("da", 15.6, 15.9), ("la,", 15.92, 16.24),
           ("when", 16.6, 17.2), ("them", 17.24, 17.7), ("wave,", 17.74, 18.24), ("outside", 19.44, 20.3), ("still", 20.32, 21.0),
           ("turns,", 21.04, 21.64), ("lanterns,", 23.23, 24.3), ("how", 24.55, 25.7), ("was", 25.71, 26.5), ("I", 26.51, 26.7),
           ("so", 26.71, 27.2), ("slow", 27.25, 27.7), ("when", 27.71, 28.9), ("I'm", 28.93, 29.5), ("behind", 29.53, 29.9), ("them?", 29.93, 30.6)]
    lines = sm.sung_lines([{"w": w, "start": a, "end": b} for w, a, b in raw])
    assert lines[0] == {"text": "I walk home when I hear them fall down,", "start": 8.34, "end": 13.04}
    assert all(ln["end"] - ln["start"] <= 8.0 for ln in lines) and len(lines) >= 4
    assert " ".join(ln["text"] for ln in lines) == " ".join(w for w, _a, _b in raw)    # nothing lost or doubled


def test_recognizer_python_is_found_from_the_agent_root_without_env(monkeypatch, tmp_path):
    # A separate home (LOCALAPPDATA elsewhere, no HERMES_AGENT_ROOT): the agent root the backend runs from is a candidate.
    import importlib.util
    from tests.backend.helpers import repository_root
    monkeypatch.delenv("HERMES_AGENT_ROOT", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    spec = importlib.util.spec_from_file_location("asr_w18", repository_root() / "backend" / "film-suite" / "dashboard" / "voice" / "asr.py")
    asr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(asr)
    seen = []
    monkeypatch.setattr(asr.subprocess, "run", lambda cmd, **k: (seen.append(cmd[0]), type("D", (), {"returncode": 1})())[1])
    fake = tmp_path / "agent" / "hermes_cli" / "__init__.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("", encoding="utf-8")
    py = tmp_path / "agent" / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: type("S", (), {"origin": str(fake)})() if name == "hermes_cli" else None)
    asr.python_with_whisper()
    assert str(py.resolve()) in [str(Path(c).resolve()) for c in seen if c]


def test_recognizer_python_is_the_environment_the_backend_imports_it_from(monkeypatch, tmp_path):
    """Hermes runs a bare Python and puts its package environment on the import path: sys.executable alone has no
    faster_whisper, the Python of the environment that holds the package does."""
    import importlib.util
    from tests.backend.helpers import repository_root
    monkeypatch.setenv("HERMES_AGENT_ROOT", str(tmp_path / "agent"))
    spec = importlib.util.spec_from_file_location("asr_env", repository_root() / "backend" / "film-suite" / "dashboard" / "voice" / "asr.py")
    asr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(asr)
    venv = tmp_path / "environments" / "one" / "venv"
    package = venv / ("Lib/site-packages" if os.name == "nt" else "lib/python3.14/site-packages") / "faster_whisper"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('imported into the backend')", encoding="utf-8")
    (venv / "pyvenv.cfg").write_text("", encoding="utf-8")
    python, older = (folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python") for folder in (venv, tmp_path / "agent" / "venv"))
    for path in (python, older):
        path.parent.mkdir(parents=True)
        path.write_text("", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "faster_whisper", raising=False)
    monkeypatch.syspath_prepend(str(package.parent))
    tried = []
    monkeypatch.setattr(asr.subprocess, "run", lambda cmd, **_: (tried.append(cmd[0]), type("Done", (), {"returncode": 0 if Path(cmd[0]) == python else 1})())[1])
    assert asr.python_with_whisper() == str(python)
    assert tried == [sys.executable, str(python)]            # before the older guess, which has a Python here too
