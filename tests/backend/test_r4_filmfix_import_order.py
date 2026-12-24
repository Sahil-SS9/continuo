"""Every module of the timeline core loads first in a fresh process (no import cycle).

The film test found that after a backend restart the first timeline call of a project with places answered HTTP 500
until something imported ``timeline.ops``: ``schema.validate_state`` loads ``ops_place``, which imported ``ops``, which
at its end imported ``ops_place.PLACE_OPS`` from the half-loaded module. Tests never saw it because they load ``ops``
first (the core tests import it by name, the route tests build the cut through apply in the same process).

Each case runs in its own fresh interpreter, so no earlier import in this pytest process can hide an order:
* every module of the package (listed from its folder, not by hand) loads first, then every other one;
* a stored project with a cut and places is read first through the real read route (the agent tool, as Hermes calls
  it), then a dry-run apply runs; nothing of the timeline core but what the plugin itself loads is loaded before.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.backend.helpers import ffmpeg_path, load_repository_plugin_api, repository_root

ROOT = repository_root()
TIMELINE = ROOT / "backend" / "film-suite" / "dashboard" / "timeline"
PACKAGE = "film_suite_timeline_core"  # the backend's loader adds the copy's own part (ProjectStore._TIMELINE_PACKAGE)


def _module_names() -> list[str]:
    names = sorted(p.stem for p in TIMELINE.glob("*.py") if p.name != "__init__.py")
    assert len(names) >= 20, names
    return names


def _fresh(code: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code), *args], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=300)


_FIRST = """
    import importlib, importlib.util, sys
    from pathlib import Path
    directory, package, first = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    spec = importlib.util.spec_from_file_location(package, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[package] = module
    spec.loader.exec_module(module)
    importlib.import_module(f"{package}.{first}")
    for path in sorted(directory.glob("*.py")):
        if path.name != "__init__.py":
            importlib.import_module(f"{package}.{path.stem}")
    print("loaded", first)
"""


@pytest.mark.parametrize("first", _module_names())
def test_every_timeline_module_loads_first_in_a_fresh_process(first):
    done = _fresh(_FIRST, str(TIMELINE), PACKAGE, first)
    assert done.returncode == 0 and done.stdout.strip() == f"loaded {first}", (
        f"{first} first: {done.stderr[-1200:]}")


# --- the real path: a restart, then the first call is the read route on a stored project with places ------------

FFMPEG = ffmpeg_path()
FFPROBE = FFMPEG.with_name("ffprobe.exe" if FFMPEG.suffix.lower() == ".exe" else "ffprobe")


def _video(path: Path, frames: int, pattern: str) -> Path:
    subprocess.run([str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"{pattern}=s=320x176:r=24",
                    "-frames:v", str(frames), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
                   check=True, timeout=300)
    return path


_RESTART = """
    import asyncio, json, sys
    from pathlib import Path
    from unittest import mock
    sys.path.insert(0, sys.argv[1])
    home, ref, ffmpeg, ffprobe, clip = sys.argv[2], json.loads(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6]
    from tests.backend.helpers import load_repository_plugin_api
    from tests.backend.test_agent_route_tools import load_tools
    api = load_repository_plugin_api()
    store = api.studio_core.RecentProjectStore(hermes_home=Path(home))
    handlers = load_tools().handlers_for(api)
    before = sorted(m for m in sys.modules if m.startswith(api.studio_core.ProjectStore._TIMELINE_PACKAGE + "."))
    with mock.patch.object(api, "_recent_project_store_factory", return_value=store), \\
         mock.patch.object(api, "_project_store_factory", return_value=store.project_store), \\
         mock.patch.object(api, "FFMPEG_PATH", ffmpeg), mock.patch.object(api, "FFPROBE_PATH", ffprobe):
        call = lambda name, **args: json.loads(asyncio.run(handlers[name](args)))
        read = call("continuo_timeline_read", project_ref=ref)
        again = call("continuo_timeline_read", project_ref=ref)
        revision = (read.get("data") or {}).get("revision")
        dry = call("continuo_timeline_apply", project_ref=ref, expected_revision=revision if revision is not None else 0,
                   ops=[{"op": "set_label", "clip": clip, "label": "B after restart"}], dry_run=True)
    print(json.dumps({"loaded_before": before, "read": read, "again": again, "dry": dry}))
"""


@pytest.fixture
def stored(tmp_path, monkeypatch):
    """A project on disk with a cut A-B-C of registered footage and two places, written by this (other) process."""
    if not FFMPEG.is_file() or not FFPROBE.is_file():
        pytest.skip("ffmpeg is required")
    from tests.backend.test_agent_route_tools import load_tools
    api = load_repository_plugin_api()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
    folder = tmp_path / "Footage"
    folder.mkdir()
    files = [_video(folder / f"{name}.mp4", 96, pattern) for name, pattern in
             (("a", "testsrc2"), ("b", "testsrc"), ("c", "smptebars"), ("b2", "rgbtestsrc"))]
    home = tmp_path / "home"
    store = api.studio_core.RecentProjectStore(hermes_home=home)
    directory = tmp_path / "project"
    directory.mkdir()
    created = store.create_project(directory, name="Restart", approved_roots=[str(folder)])
    ref = {"project_id": created["project"]["project_id"]}
    handlers = load_tools().handlers_for(api)
    with mock.patch.object(api, "_recent_project_store_factory", return_value=store), \
         mock.patch.object(api, "_project_store_factory", return_value=store.project_store), \
         mock.patch.object(api, "FFMPEG_PATH", FFMPEG), mock.patch.object(api, "FFPROBE_PATH", FFPROBE):
        def call(name, **args):
            return json.loads(asyncio.run(handlers[name](args)))
        added = call("continuo_timeline_footage_add", project_ref=ref, paths=[str(f) for f in files])
        assert added["ok"] and added["data"]["errors"] == [], added
        a, b, c, b2 = (f["ref"] for f in added["data"]["footage"])
        out = call("continuo_timeline_apply", project_ref=ref, expected_revision=0, by="artist", ops=[
            {"op": "append", "clip": {"source": {"kind": "media", "ref": r}, "label": label, "duration_frames": 48}}
            for r, label in ((a, "A"), (b, "B"), (c, "C"))])
        assert out["ok"], out
        read = call("continuo_timeline_read", project_ref=ref)["data"]
        clips = {i["label"]: i["id"] for i in read["state"]["timelines"][0]["tracks"][0]["items"]}
        out = call("continuo_timeline_apply", project_ref=ref, expected_revision=read["revision"], ops=[
            {"op": "add_alternative", "clip": clips["B"], "ref": b2}, {"op": "bind_place", "clip": clips["C"]}])
        assert out["ok"], out
        written = call("continuo_timeline_read", project_ref=ref)["data"]
    assert [s["id"] for s in written["state"]["slots"] if s["id"].startswith("place_")] == ["place_1", "place_2"]
    return SimpleNamespace(home=home, ref=ref, clip=clips["B"], written=written)


def test_after_a_restart_the_first_call_reads_a_cut_with_places_then_applies(stored):
    done = _fresh(_RESTART, str(ROOT), str(stored.home), json.dumps(stored.ref), str(FFMPEG), str(FFPROBE), stored.clip)
    assert done.returncode == 0, done.stderr[-2000:]
    answer = json.loads(done.stdout.strip().splitlines()[-1])
    assert f"{PACKAGE}.ops" not in answer["loaded_before"], "the read must be the first call that needs the edit verbs"
    assert f"{PACKAGE}.ops_place" not in answer["loaded_before"]
    for key in ("read", "again"):
        assert answer[key]["ok"] is True, (answer[key], done.stderr[-1500:])
        assert answer[key]["data"]["revision"] == stored.written["revision"]
        assert answer[key]["data"]["state"] == stored.written["state"]
    assert answer["dry"]["ok"] is True, answer["dry"]
    assert answer["dry"]["data"]["dry_run"] is True
