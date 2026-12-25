"""A clip whose sound track starts later than its picture keeps that delay in the cut.

The file holds one event, a white flash with a 1 kHz beep, and its sound track starts 5 frames after the picture, so the
beep belongs 5 frames after the flash. A decode that counts samples from the first one there is loses the 5 frames.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from tests.backend.fixtures.timeline_export import support
from tests.backend.helpers import ffmpeg_path, repository_root

FFMPEG = ffmpeg_path()
FFPROBE = FFMPEG.with_name("ffprobe.exe" if FFMPEG.suffix.lower() == ".exe" else "ffprobe")
pytestmark = pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason="ffmpeg is required")
RATE = 48000
FRAME = RATE // 24
FLASH, LATE = 36, 5  # frames


def make_clip(path, late_frames):
    """96 frames at 24 fps: the flash on frame FLASH, its beep ``late_frames`` later because the sound track starts later."""
    step = path.with_name("in-step.mov")
    support.run(FFMPEG, "-f", "lavfi", "-i", f"color=black:s=320x180:r=24:d=4,drawbox=color=white:t=fill:enable='eq(n,{FLASH})'",
                "-f", "lavfi", "-i", f"aevalsrc='if(gte(t,{FLASH / 24})*lt(t,{FLASH / 24 + 0.1}),0.5*sin(2*PI*1000*t),0)':s={RATE}:d=4",
                "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", str(step))
    # ffmpeg 6 writes the delay in the movie's time scale, 1000 by default: 5 frames would become 9,984 samples, not 10,000.
    support.run(FFMPEG, "-i", str(step), "-itsoffset", f"{late_frames / 24:.6f}", "-i", str(step), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
                "-movie_timescale", str(RATE), str(path))
    return path


def onset(samples) -> int:
    return int(np.argmax(np.abs(samples) > 0.05))


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_clip(tmp_path_factory.mktemp("late-sound") / "late.mov", LATE)


def _document(info, source_in, *, sound_track):
    """One clip from ``source_in`` on V1: heard as the clip's own sound, or (split off) on the dialogue track A1."""
    length = info.frames - source_in
    source = {"source": {"kind": "media", "ref": "late"}, "source_in_frame": source_in, "source_rate": {"num": 24, "den": 1},
              "duration_frames": length, "type": "clip", "enabled": True, "label": "late", "note": ""}

    def only_this_clip(timeline):
        for track in timeline["tracks"]:
            if "items" in track:
                track["items"] = [{**source, "id": "c1", "audio": "off" if sound_track else "on"}] if track["id"] == "V1" else []
            if "music" in track:
                track["music"] = None
        if sound_track:
            timeline["tracks"].append({"id": "A1", "kind": "audio", "role": "dialogue", "gain_db": 0, "mute": False, "solo": False, "locked": False,
                                       "items": [{**source, "id": "s1", "record_start_frame": 0, "gain_db": 0}]})
    return support.mutate(support.fixture_document(), only_this_clip)


@pytest.mark.parametrize("source_in", [0, 24])
@pytest.mark.parametrize("sound_track", [False, True], ids=["clip sound", "sound track"])
def test_the_exported_film_keeps_the_delay(clip, tmp_path, source_in, sound_track):
    pkg, resolver = support.load_package(), support.submodule("resolver")
    info = resolver.probe_source(FFPROBE, clip)
    plan = pkg.build_plan(_document(info, source_in, sound_track=sound_track),
                          pkg.MappingResolver({"late": info}, sounds={"late": resolver.probe_sound(FFPROBE, clip)}))
    film = tmp_path / "film.mp4"
    support.submodule("render_film").render_film(plan, film, ffmpeg=FFMPEG, ffprobe=FFPROBE, quality="lossless")
    white = [int(np.frombuffer(raw, np.uint8).max()) > 200 for raw in support.frames_raw(FFMPEG, film, [FLASH - source_in - 1, FLASH - source_in], pix_fmt="gray")]
    assert white == [False, True]
    assert abs(onset(support.audio_mono(FFMPEG, film)) - (FLASH - source_in + LATE) * FRAME) <= 1024  # one AAC frame


def test_a_sound_without_a_delay_is_read_with_the_same_filters_as_before():
    """Letting ffmpeg follow the time stamps instead cuts sound out of joined files, so nothing is added here."""
    film, mix = support.submodule("render_film"), support.submodule("render_mix")
    chain = film._audio_chain(1, 0, 48000, 0, 0.0, "a")
    assert chain.startswith("[1:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=start_sample=0:")
    chain = mix._source_chain(1, start=0, length=48000, delay=0, gain_db=0, fade_in=0, fade_out=0, mono=False, label="a")
    assert chain.startswith("[1:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=start_sample=0:")


def test_the_length_of_a_sound_counts_from_the_start_of_the_file(clip):
    """Else a sound clip that uses the file to its end is refused as reading past it."""
    resolver = support.submodule("resolver")
    sound = resolver.probe_sound(FFPROBE, clip)
    assert sound.samples == 4 * RATE + LATE * FRAME and round(sound.sound_start * RATE) == LATE * FRAME
    take = resolver.MappingResolver({"late": resolver.probe_source(FFPROBE, clip)}).resolve_sound({"ref": "late"})
    assert take.sound_start == sound.sound_start  # a take whose own sound lies on a sound track


def test_an_analysed_song_counts_from_its_first_sound(clip):
    """Its beats and its playback copy, which the page plays, were made without the delay; the film has to match them."""
    resolver = support.submodule("resolver")
    song = resolver.ResolvedResolver({"file:song": clip}, {}, ffprobe=FFPROBE, links={"file:song": clip}).resolve_sound({"ref": "file:song"})
    assert song.sound_start == 0 and song.samples == 4 * RATE


@pytest.mark.parametrize("ffprobe", ["missing", "fails"])
def test_a_failed_probe_gives_no_speech_regions_instead_of_early_ones(clip, tmp_path, ffprobe):
    speech = _speech()
    speech.probabilities = lambda samples: np.zeros(1)
    # ffmpeg does not know ffprobe's options: a program that starts and ends with an error.
    with pytest.raises(speech.SpeechError):
        speech.regions_ms(clip, ffmpeg=FFMPEG, ffprobe=FFMPEG if ffprobe == "fails" else tmp_path / "no-ffprobe", cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def _speech():
    path = repository_root() / "backend" / "film-suite" / "dashboard" / "timeline" / "speech.py"
    spec = importlib.util.spec_from_file_location("speech_late_sound", path)
    speech = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(speech)
    return speech


def _heard_by_the_detector(path):
    speech, heard = _speech(), []
    speech.probabilities = lambda samples: heard.append(samples) or np.zeros(1)
    speech.regions_ms(path, ffmpeg=FFMPEG, ffprobe=FFPROBE)
    return heard[0]


@pytest.mark.parametrize("second", ["1", "2"], ids=["overlapping time stamps", "mono then stereo"])
def test_a_joined_file_keeps_exactly_its_samples(tmp_path, second):
    """Its sound runs from the start, but time stamps jump and the format can change at a joint: nothing is cut or added there."""
    names = []
    for part in range(12):
        names.append(f"part{part}.mp3")
        support.run(FFMPEG, "-f", "lavfi", "-i", f"anoisesrc=r={RATE}:a=0.3:d=1:s={part}", "-ac", second if part >= 6 else "1", str(tmp_path / names[-1]))
    joined = tmp_path / "joined.mp3"
    joined.write_bytes(b"".join((tmp_path / name).read_bytes() for name in names))
    assert support.submodule("resolver").probe_sound(FFPROBE, joined).sound_start == 0
    assert _heard_by_the_detector(joined).size == support.audio_mono(FFMPEG, joined, 16000).size > 11 * 16000


def test_the_speech_detector_hears_the_sound_at_its_place_in_the_file(clip):
    assert abs(onset(_heard_by_the_detector(clip)) - (FLASH + LATE) / 24 * 16000) <= 32  # 2 ms
