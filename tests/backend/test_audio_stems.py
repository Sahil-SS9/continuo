"""Audio page stems (lane w3-audio item 3): /audio/stems/* through their agent tools.

Offline: a real project store, real ffmpeg, and a fake local engine that records every call (GET /queue before
the submit, the compiled graph) and answers stems that really sum to the mix (sines made by ffmpeg), so the
measured residual is real arithmetic. The pinned graphs are checked against their sha256 and use only installed
node classes (no partner/cloud node).
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path
from unittest import mock

import pytest

from tests.backend.helpers import ffmpeg_path, load_repository_plugin_api
from tests.backend.test_agent_route_tools import load_tools

FFMPEG = ffmpeg_path()
FFPROBE = FFMPEG.with_name("ffprobe.exe" if FFMPEG.suffix.lower() == ".exe" else "ffprobe")
pytestmark = pytest.mark.skipif(not FFMPEG.is_file() or not FFPROBE.is_file(), reason="ffmpeg is required")
ROOT = Path(__file__).resolve().parents[2]


def _ff(*args):
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", *args], check=True, timeout=300)


class FakeEngine:
    """Answers each separation with stems = parts of the mix (sines), exactly summing to it."""

    def __init__(self, scratch: Path, freqs: dict[str, int]):
        self.calls: list[tuple[str, object]] = []
        self.scratch = scratch
        self.freqs = freqs
        self.graphs: list[dict] = []

    def queue(self):
        self.calls.append(("queue", None))
        return {"queue_running": [], "queue_pending": []}

    def upload(self, data, filename):
        self.calls.append(("upload", filename))
        return f"{filename} [temp]"

    def submit(self, graph):
        self.calls.append(("submit", None))
        self.graphs.append(graph)
        return f"prompt-{len(self.graphs)}"

    def history(self, prompt_id):
        graph = self.graphs[int(prompt_id.split("-")[1]) - 1]
        outs = {k: {"audio": [{"filename": n["inputs"]["filename_prefix"].split("/")[-1] + ".flac", "subfolder": "fs-stems", "type": "output"}]}
                for k, n in graph.items() if n["class_type"] == "SaveAudio"}
        return {"status": {"status_str": "success", "completed": True}, "outputs": outs}

    def progress(self, prompt_id):
        return 0.5

    def view(self, ref):
        sid = ref["filename"].split(".")[0]
        out = self.scratch / f"engine-{sid}.flac"
        f = self.freqs.get(sid, 0)
        src = f"sine=f={f}:sample_rate=48000:d=4" if f else "anullsrc=r=48000:cl=stereo:d=4"
        _ff("-f", "lavfi", "-i", src, "-af", "volume=0.25", "-ac", "2", "-c:a", "flac", "-sample_fmt", "s32", str(out))
        return out.read_bytes()


@pytest.fixture(scope="module")
def api():
    return load_repository_plugin_api()


@pytest.fixture
def env(api, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
    store = api.studio_core.RecentProjectStore(hermes_home=tmp_path / "home")
    directory = tmp_path / "project"; directory.mkdir()
    folder = tmp_path / "Film"; folder.mkdir()
    created = store.create_project(directory, name="Harbour", approved_roots=[str(folder)])
    freqs = {"vocals": 440, "drums": 110, "bass": 55, "other": 880, "rest": 0}
    # The mix is the exact sum of the four stems (each sine at volume 0.25).
    song = folder / "song.wav"
    _ff(*sum((["-f", "lavfi", "-i", f"sine=f={f}:sample_rate=48000:d=4"] for f in (440, 110, 55, 880)), []),
        "-filter_complex", "[0][1][2][3]amix=inputs=4:normalize=0,volume=0.25", "-ac", "2", "-c:a", "pcm_f32le", str(song))
    engine = FakeEngine(tmp_path, freqs)
    healthy = {"vocals_rest": {"ready": True, "reasons": []}, "four": {"ready": True, "reasons": []}}

    async def health():
        return healthy
    handlers = load_tools().handlers_for(api)
    patches = [mock.patch.object(api, "_recent_project_store_factory", return_value=store),
               mock.patch.object(api, "_project_store_factory", return_value=store.project_store),
               mock.patch.object(api, "_audio_stems_comfy", return_value=engine),
               mock.patch.object(api, "_audio_stems_health", side_effect=health),
               mock.patch.object(api, "FFMPEG_PATH", FFMPEG), mock.patch.object(api, "FFPROBE_PATH", FFPROBE)]
    for patch in patches:
        patch.start()

    def call(name, **args):
        return json.loads(asyncio.run(handlers[name](args)))

    def wait(job_id):
        for _ in range(300):
            out = call("continuo_audio_stems_status", job_id=job_id)["data"]
            if out["status"] != "running":
                return out
            time.sleep(0.1)
        raise AssertionError("stems job did not end")
    yield type("Env", (), {"call": staticmethod(call), "wait": staticmethod(wait), "engine": engine, "song": song, "folder": folder,
                           "ref": {"project_id": created["project"]["project_id"]}, "healthy": healthy})
    for patch in patches:
        patch.stop()


def test_pinned_graphs_hold_their_sha256_and_use_only_local_installed_classes(api):
    stems = api._audio_stems_module
    allowed = {"LoadAudio", "SaveAudio", "AudioSeparation", "MelBandRoFormerModelLoader", "MelBandRoFormerSampler"}
    for split in stems.SPLITS:
        entry, graph = stems.load_split(split)
        assert {n["class_type"] for n in graph.values()} <= allowed
        assert set(entry["required_classes"]) == {n["class_type"] for n in graph.values()}
        compiled = stems.compile_graph(split, "abc.wav [temp]")
        assert compiled["1"]["inputs"]["audio"] == "abc.wav [temp]" and all("_meta" not in n for n in compiled.values())
    assert stems.manifest()["policy"]["model_download"] == "never_automatic"
    with pytest.raises(stems.StemsError):
        stems.load_split("five")


def test_health_names_what_is_missing(api):
    stems = api._audio_stems_module
    assert stems.health("four", None, {})["ready"] is False
    assert stems.health("four", {"LoadAudio": {}, "SaveAudio": {}}, {})["reasons"] == ["AudioSeparation is not installed in ComfyUI"]
    info = {c: {} for c in ("LoadAudio", "SaveAudio", "MelBandRoFormerModelLoader", "MelBandRoFormerSampler")}
    assert stems.health("vocals_rest", info, {"diffusion_models": []})["reasons"] == ["MelBandRoformer_fp16.safetensors is not in diffusion_models"]
    assert stems.health("vocals_rest", info, {"diffusion_models": ["MelBandRoformer_fp16.safetensors"]})["ready"] is True


def test_four_stems_through_the_agent_tools_measure_and_are_reused(env):
    roots = [str(env.folder)]
    started = env.call("continuo_audio_stems_start", path=str(env.song), approved_roots=roots, project_ref=env.ref, split="four")["data"]
    assert started["status"] == "running" and started["job_id"].startswith("stm_")
    done = env.wait(started["job_id"])
    assert done["status"] == "done", done
    result = done["result"]
    assert [s["id"] for s in result["stems"]] == ["vocals", "drums", "bass", "other"]
    assert result["measured"]["lengths_equal"] is True and result["seconds"] == 4.0
    assert result["measured"]["residual_db"] < -60  # the fake stems sum to the mix
    assert all(len(s["peaks"]) == 400 for s in result["stems"])
    kinds = [c[0] for c in env.engine.calls]
    assert kinds == ["upload", "queue", "submit"]  # GET /queue before the one submit, nothing else
    assert {n["class_type"] for n in env.engine.graphs[0].values()} == {"LoadAudio", "AudioSeparation", "SaveAudio"}
    # Stored: a second start answers at once, no engine call.
    again = env.call("continuo_audio_stems_start", path=str(env.song), approved_roots=roots, project_ref=env.ref, split="four")["data"]
    assert again["status"] == "done" and again["job_id"] is None and len(env.engine.calls) == 3
    read = env.call("continuo_audio_stems_read", path=str(env.song), approved_roots=roots, project_ref=env.ref, split="four")["data"]
    assert read["result"]["measured"] == result["measured"] and read["labels"] == {"vocals_rest": "Vocals + rest", "four": "4 stems"}
    # Solo / Mute: the audible stems summed.
    sound = env.call("continuo_audio_stems_sound", path=str(env.song), approved_roots=roots, project_ref=env.ref, split="four", audible=["vocals", "bass"])["data"]
    assert sound["mime"] == "audio/flac" and sound["audible"] == ["vocals", "bass"] and len(sound["data_b64"]) > 1000
    # Add stems to Media: copied into <project output folder>/Stems/song/ (p5d-frm: stems are a generated result,
    # Project decision 2 and its write-sites line; before: the first approved folder).
    added = env.call("continuo_audio_stems_to_media", path=str(env.song), approved_roots=roots, split="four", project_ref=env.ref)["data"]
    names = sorted(p.name for p in (env.folder.parent / "project" / "output" / "Stems" / "song").iterdir())
    # lane p6-name (Project decision 10): "<project rule> · <stem>.flac" (before: "<song> · <stem>.flac").
    assert [n.split(" · ")[1] for n in names] == ["Bass.flac", "Drums.flac", "Other.flac", "Vocals.flac"]
    assert len({n.split(" · ")[0] for n in names}) == 1
    assert __import__("re").fullmatch(r"[^_]+_audio_free_1_\d{8}-\d{6}", names[0].split(" · ")[0]), names
    assert [a["id"] for a in added["added"]] == ["vocals", "drums", "bass", "other"] and all(a["item_id"].startswith("file:") for a in added["added"])


def test_vocals_rest_and_refusals(env):
    roots = [str(env.folder)]
    started = env.call("continuo_audio_stems_start", path=str(env.song), approved_roots=roots, project_ref=env.ref, split="vocals_rest")["data"]
    done = env.wait(started["job_id"])
    assert [s["id"] for s in done["result"]["stems"]] == ["vocals", "rest"]
    assert {n["class_type"] for n in env.engine.graphs[-1].values()} == {"LoadAudio", "MelBandRoFormerModelLoader", "MelBandRoFormerSampler", "SaveAudio"}
    outside = env.call("continuo_audio_stems_start", path=str(env.song), approved_roots=[str(env.folder / "nope")], project_ref=env.ref, split="four")
    assert outside["ok"] is False
    env.healthy["four"] = {"ready": False, "reasons": ["AudioSeparation is not installed in ComfyUI"]}
    refused = env.call("continuo_audio_stems_start", path=str(env.song), approved_roots=roots, project_ref=env.ref, split="four")
    assert refused["ok"] is False and refused["data"]["error"]["code"] == "stems_not_ready"
    assert env.call("continuo_audio_stems_status", job_id="stm_" + "0" * 32)["data"]["reason_code"] == "stems_job_unknown"


def test_queued_behind_other_work_says_it_waits_and_records_gpu_memory(api, tmp_path):
    """While ComfyUI runs or holds other work before the separation, the stage names that wait, not "separating"."""
    stems = api._audio_stems_module

    class Queued(FakeEngine):
        polls = 0

        def history(self, prompt_id):
            self.polls += 1
            return super().history(prompt_id) if self.polls > 4 else None

        def queue(self):
            self.calls.append(("queue", None))
            if self.polls in (1, 2):
                return {"queue_running": [[0, "artist"]], "queue_pending": [[1, "prompt-1"]]}
            return {"queue_running": [[1, "prompt-1"]] if self.polls else [[0, "artist"]], "queue_pending": []}

        def progress(self, prompt_id):
            return 0.5 if self.polls > 2 else None

    song = tmp_path / "song.wav"
    _ff("-f", "lavfi", "-i", "sine=f=440:sample_rate=48000:d=4", "-ac", "2", str(song))
    engine = Queued(tmp_path, {"vocals": 440})
    stages: list[str] = []
    readings = iter([1000, 9000, 1200])
    result = stems.run(source=song, split="vocals_rest", comfy=engine, out_dir=tmp_path / "out", ffmpeg=FFMPEG,
                       on_progress=lambda _f, stage: stages.append(stage), sleep=lambda _s: None, gpu_memory=lambda: next(readings))
    assert stages == ["uploading", "waiting", "waiting for ComfyUI's queue", "waiting for ComfyUI's queue",
                      "separating", "separating", "measuring", "done"]
    # before = when the separation left the queue (not while the other work held the memory), after = when it ended
    assert result["job"] == {"nvidia_smi_before_mb": 9000, "nvidia_smi_after_mb": 1200}
    assert [c[0] for c in engine.calls].count("submit") == 1


def test_song_map_names_the_wait_of_its_separation(api, tmp_path, monkeypatch):
    seen: list[str] = []
    job = {"track_sha256": "a" * 64, "progress": 0.0, "stage": "starting"}

    def separate(**kwargs):
        for stage in ("waiting for ComfyUI's queue", "separating"):
            kwargs["on_progress"](0.05, stage)
            seen.append(job["stage"])

    monkeypatch.setattr(api._audio_stems_module, "stored", lambda _folder: None)
    monkeypatch.setattr(api._audio_stems_module, "run", separate)
    monkeypatch.setattr(api, "_audio_stems_comfy", lambda: None)
    monkeypatch.setattr(api, "_song_map_grid", lambda *_a: ([], [], 4.0))
    monkeypatch.setattr(api, "_song_map_lyrics", lambda *_a: "la")
    monkeypatch.setattr(api._song_map_module, "build", lambda **kwargs: kwargs["stems"]())
    api._song_map_run(job, tmp_path / "song.wav", None)
    assert seen == ["waiting for ComfyUI's queue", "stems"], job
