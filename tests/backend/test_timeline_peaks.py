"""Sound-clip peaks and preview sound (lane fs-a3): /projects/timeline/peaks, agent tool continuo_timeline_peaks.

* A sound file (file:<sha256>), a take's own sound (studio:...) and the pinned song (sha256) answer
  min/max peaks per bucket at the requested rate, the decoded sample count, rate and channels,
  never a path. The peaks equal an independent raw-PCM decode.
* ``sound: true`` adds the sound itself as lossless FLAC (base64): the desktop's hermes-media://
  door is not CORS-enabled, so Web Audio cannot read a stream URL; the Timeline's preview mix
  decodes these bytes. The FLAC decodes to the source's samples (16-bit).
* A file outside the project, a take without sound or an unknown ref answers a finite error.
"""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.backend.test_late_sound_start import FLASH, FRAME, LATE, make_clip, onset
from tests.backend.test_timeline_audio_sources import FFMPEG, FFPROBE, TAKE, _ff, add, api, env, sounds  # noqa: F401

pytestmark = pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason="ffmpeg is required")


def pcm(path: Path | bytes, channels: int) -> np.ndarray:
    source = ["-i", str(path)] if isinstance(path, Path) else ["-i", "pipe:0"]
    raw = subprocess.run([str(FFMPEG), "-v", "error", *source, "-map", "0:a:0", "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                         input=None if isinstance(path, Path) else path, capture_output=True, check=True).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, channels)


def expected_peaks(samples: np.ndarray, rate: int, per_second: int) -> list[list[float]]:
    n = len(samples)
    edges = [(i * rate) // per_second for i in range(-(-n * per_second // rate) + 1)]
    out = []
    for a, b in zip(edges, edges[1:]):
        block = samples[a:min(b, n)]
        out.append([float(block.min()), float(block.max())])
    return out


def peaks(env, **body):
    out = env.call("continuo_timeline_peaks", project_ref=env.ref, **body)
    assert out["http_status"] == 200 and out["ok"] == ("error" not in out["data"]), out
    return out["data"]


def test_a_sound_file_answers_its_peaks_and_facts_never_a_path(env):
    registered = add(env, "wav")["audio"][0]
    ref = registered["ref"]
    data = peaks(env, ref=ref, buckets_per_second=50)
    assert "error" not in data, data
    assert (data["ref"], data["kind"], data["sample_rate"], data["channels"], data["samples"]) == (ref, "media", 48000, 2, 96000)
    assert data["buckets_per_second"] == 50 and data["duration_seconds"] == 2.0
    want = expected_peaks(pcm(env.files["wav"], 2), 48000, 50)
    assert len(data["peaks"]) == len(want) == 100
    assert max(abs(a - b) for got, exp in zip(data["peaks"], want) for a, b in zip(got, exp)) <= 1e-4
    assert data["loudness"] == registered["loudness"]  # the registered loudness rides along
    assert str(env.folder) not in json.dumps(data) and "sound" not in data


def test_sound_true_adds_lossless_flac_of_the_source_samples(env):
    ref = add(env, "mp3")["audio"][0]["ref"]
    data = peaks(env, ref=ref, sound=True)
    sound = data["sound"]
    assert sound["mime"] == "audio/flac" and sound["sample_rate"] == 44100 and sound["channels"] == 1
    flac = base64.b64decode(sound["data_base64"])
    assert flac[:4] == b"fLaC" and sound["bytes"] == len(flac)
    decoded, source = pcm(flac, 1)[:, 0], pcm(env.files["mp3"], 1)[:, 0]
    assert len(decoded) == len(source) == data["samples"]
    assert float(np.max(np.abs(decoded - source))) <= 1 / 32767 + 1e-6  # 16-bit quantisation only


def test_sound_that_starts_later_than_the_picture_keeps_its_place(env):
    """The page draws and plays source frame N from sample N / rate on, so the delay has to be in the peaks and in the FLAC."""
    late = make_clip(env.folder / "late.mov", LATE)
    ref = env.call("continuo_timeline_footage_add", project_ref=env.ref, paths=[str(late)])["data"]["footage"][0]["ref"]
    data = peaks(env, ref=ref, buckets_per_second=24, sound=True)
    assert data["samples"] == (96 + LATE) * FRAME
    assert next(i for i, (_low, high) in enumerate(data["peaks"]) if high > 0.05) == FLASH + LATE
    heard = pcm(base64.b64decode(data["sound"]["data_base64"]), 1)[:, 0]
    assert len(heard) == data["samples"] and abs(onset(heard) - (FLASH + LATE) * FRAME) <= FRAME // 20


def test_a_joined_sound_keeps_exactly_its_samples(env):
    """Parts joined as bytes: time stamps overlap and mono turns stereo. Nothing may be cut or added at the joints."""
    parts = [env.folder / f"part{n}.mp3" for n in range(8)]
    for n, part in enumerate(parts):
        _ff("-f", "lavfi", "-i", f"anoisesrc=r=48000:a=0.3:d=1:s={n}", "-ac", "2" if n > 3 else "1", str(part))
    joined = env.folder / "joined.mp3"
    joined.write_bytes(b"".join(part.read_bytes() for part in parts))
    ref = env.call("continuo_timeline_audio_add", project_ref=env.ref, paths=[str(joined)])["data"]["audio"][0]["ref"]
    data = peaks(env, ref=ref, sound=True)
    plain = pcm(joined, data["channels"])
    assert data["samples"] == len(plain) == len(pcm(base64.b64decode(data["sound"]["data_base64"]), data["channels"]))


def test_a_takes_own_sound_and_the_song_answer_too(env, monkeypatch):
    take = peaks(env, ref=TAKE, buckets_per_second=100)
    assert "error" not in take, take
    assert take["kind"] == "take" and take["sample_rate"] == 48000 and take["peaks"] and abs(max(p[1] for p in take["peaks"]) - 0.125) < 0.01  # ffmpeg sine: amplitude 1/8
    sha = "ab" * 32
    song = env.files["wav"]
    monkeypatch.setattr(env.api, "_timeline_music_file", lambda value: song if value == sha else None)
    data = peaks(env, ref=sha, buckets_per_second=20, sound=True)
    assert data["kind"] == "music" and data["samples"] == 96000 and len(data["peaks"]) == 40 and data["sound"]["channels"] == 2


@pytest.mark.parametrize("ref,code", [("file:" + "0" * 64, "source_offline"), ("studio:" + "99" * 16, "source_offline"),
                                      ("no-such-ref", "source_offline"), ("cd" * 32, "source_offline")])
def test_unknown_or_foreign_refs_answer_a_finite_error(env, ref, code):
    data = peaks(env, ref=ref)
    assert data["error"]["code"] == code and data["error"]["next"], data


def test_a_picture_without_sound_says_no_sound(env, tmp_path):
    silent = env.folder / "silent.mp4"
    _ff("-f", "lavfi", "-i", "testsrc=s=160x96:r=24", "-frames:v", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(silent))
    out = env.call("continuo_timeline_footage_add", project_ref=env.ref, paths=[str(silent)])
    ref = out["data"]["footage"][0]["ref"]
    data = peaks(env, ref=ref)
    assert data["error"]["code"] == "no_sound", data
