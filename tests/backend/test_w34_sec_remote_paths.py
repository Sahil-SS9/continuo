"""w34-sec item 1 (scan findings 1-7, 11, 12, 13): a remote or device path from project data is refused on its TEXT.

On Windows ``realpath``/``stat``/``exists``/``open`` of ``\\\\host\\share``, ``//host/share`` or the mixed ``\\/host``
spelling opens an SMB session and sends the user's NTLM authentication to that host, before any containment check can
answer. Every entry point below gets the three spellings and must refuse without ONE filesystem call on them: the
tripwire wraps os.stat/lstat/open/mkdir/scandir, ntpath.realpath, io.open and the boundary's CreateFileW and records
any call whose argument names the host. Local drive paths (``C:\\...`` and ``C:/...``) inside approved folders keep
working (the controls at the end).
"""
from __future__ import annotations

import asyncio
import builtins
import io
import json
import ntpath
import os
import sys
from pathlib import Path
from unittest import mock

import pytest

from tests.backend.helpers import load_repository_plugin_api, own_name
from tests.backend.test_chain_document import env  # noqa: F401 - the chain fixture (real project + Image root)

HOST = "evilw34"
REMOTE = [f"//{HOST}/share/x", f"\\\\{HOST}\\share\\x", f"\\/{HOST}/share"]
PID = "prj_" + "7" * 32


@pytest.fixture(scope="module")
def api():
    return load_repository_plugin_api()


class Tripwire:
    """Records every filesystem call whose argument names HOST, and fails it."""

    def __init__(self, monkeypatch, api) -> None:
        self.hits: list[str] = []
        self.monkeypatch = monkeypatch
        self.api = api

    def _wrap(self, owner, name):
        real = getattr(owner, name)
        hits = self.hits

        def guarded(*args, **kwargs):
            for value in [*args, *kwargs.values()]:
                if isinstance(value, (str, os.PathLike)) and HOST in str(os.fspath(value)):
                    hits.append(f"{name}({value!r})")
                    raise AssertionError(f"filesystem call on a remote path: {name}({value!r})")
            return real(*args, **kwargs)

        self.monkeypatch.setattr(owner, name, guarded)

    def __enter__(self) -> "Tripwire":
        for name in ("stat", "lstat", "open", "mkdir", "makedirs", "scandir", "listdir", "readlink", "replace", "rename"):
            self._wrap(os, name)
        self._wrap(ntpath, "realpath")
        self._wrap(builtins, "open")
        self._wrap(io, "open")
        nt = sys.modules.get("nt")
        if nt is not None and hasattr(nt, "_getfinalpathname"):
            self._wrap(nt, "_getfinalpathname")
        boundary = sys.modules.get(own_name("film_suite_studio_core") + ".path_boundary")
        for name in ("_CreateFileW", "_GetFileAttributesW"):
            if boundary is not None and hasattr(boundary, name):
                self._wrap(boundary, name)
        return self

    def __exit__(self, *exc) -> None:
        self.monkeypatch.undo()


@pytest.fixture()
def trip(api):
    return lambda: _ScopedTrip(api)


class _ScopedTrip:
    def __init__(self, api) -> None:
        self.api = api
        self.patch = pytest.MonkeyPatch()
        self.wire = Tripwire(self.patch, api)

    def __enter__(self) -> Tripwire:
        return self.wire.__enter__()

    def __exit__(self, *exc) -> None:
        self.patch.undo()


# --- the shared guard -------------------------------------------------------------------------------------------


def test_the_guard_names_every_remote_spelling_and_passes_local_drives(api):
    guard = api._local_path_module
    for value in [*REMOTE, f"//?/UNC/{HOST}/s", f"\\\\?\\UNC\\{HOST}\\s", "\\\\.\\pipe\\x", f"\\??\\UNC\\{HOST}\\s",
                  f"/\\{HOST}\\share\\a.mp4"]:
        assert guard.remote_path_reason(value) is not None, value
    for value in ["C:\\Users\\artist\\Film", "C:/Users/artist/Film", "D:\\", "/tmp/x"]:
        assert guard.remote_path_reason(value) is None, value


# --- finding 5: the path boundary ---------------------------------------------------------------------------


@pytest.mark.parametrize("remote", REMOTE)
def test_the_path_boundary_refuses_a_remote_folder_on_its_text(api, tmp_path, remote, trip):
    boundary = api.studio_core.PathBoundary(hermes_home=tmp_path / "home")
    boundary._identity_key()  # the profile key is made before any path (legitimate local write)
    with trip() as wire:
        with pytest.raises(api.studio_core.ProjectError) as caught:
            boundary.validate_project_directory(remote, operation="open")
    assert caught.value.code == "invalid_project"
    assert wire.hits == []


# --- finding 6: resolve_approved_path (QC, footage add, scene, export folder, every _confined_* helper) -------


@pytest.mark.parametrize("remote", REMOTE)
def test_resolve_approved_path_refuses_a_remote_path_and_ignores_a_remote_root(api, tmp_path, remote, trip):
    root = tmp_path / "approved"
    root.mkdir()
    clip = root / "a.mp4"
    clip.write_bytes(b"x")
    with trip() as wire:
        with pytest.raises(ValueError):
            api.resolve_approved_path(remote + "/a.mp4", [str(root)])
        assert api.resolve_approved_path(str(clip), [remote, str(root)]) == Path(os.path.realpath(clip))
        with pytest.raises(ValueError):
            api.resolve_approved_path(str(clip), [remote])
    assert wire.hits == []


# --- findings 3 + 13: a project manifest's roots and output folder ------------------------------------------------


def _project(api, tmp_path):
    home = tmp_path / "home"
    approved = tmp_path / "approved"
    approved.mkdir()
    directory = tmp_path / "project"
    directory.mkdir()
    recent = api.studio_core.RecentProjectStore(hermes_home=home)
    created = recent.create_project(directory, name="Harbour", approved_roots=[str(approved)])
    return recent, directory, approved, created["project"]["project_id"]


def _edit_manifest(directory: Path, **changes) -> None:
    path = directory / "project.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        manifest[key] = value(manifest[key]) if callable(value) else value
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


@pytest.mark.parametrize("remote", REMOTE)
def test_opening_a_project_whose_manifest_names_a_remote_root_touches_no_host(api, tmp_path, remote, trip):
    recent, directory, approved, _pid = _project(api, tmp_path)
    _edit_manifest(directory, approved_roots=lambda roots: [*roots, remote])
    with trip() as wire:
        with pytest.raises(api.studio_core.ProjectError):
            recent.open_project(directory)
    assert wire.hits == []


@pytest.mark.parametrize("remote", REMOTE)
def test_a_manifest_output_folder_that_is_remote_is_refused_like_a_remote_root(api, tmp_path, remote, trip):
    recent, directory, _approved, pid = _project(api, tmp_path)
    _edit_manifest(directory, output_folder=remote)
    with trip() as wire:
        with pytest.raises(api.studio_core.ProjectError):
            recent.project_store.read_project(directory, expected_project_id=pid)
    assert wire.hits == []


@pytest.mark.parametrize("remote", REMOTE)
def test_a_legacy_state_output_folder_that_is_remote_falls_back_to_the_project_output(api, tmp_path, remote, trip):
    recent, directory, _approved, pid = _project(api, tmp_path)
    state = directory / "state"
    state.mkdir(exist_ok=True)
    (state / "shoot.json").write_text(json.dumps({"state": {"outputFolder": remote}}), encoding="utf-8")
    with mock.patch.object(api, "_project_store_factory", return_value=recent.project_store), \
            mock.patch.object(api, "_recent_project_store_factory", return_value=recent), \
            mock.patch.dict(os.environ, {"LOCALAPPDATA": str(tmp_path / "la")}):
        with trip() as wire:
            folder = api._project_output_dir(str(directory), pid, create=True)
            existing = api._project_output_existing(pid, str(directory))
    # the report's fix: a legacy folder that is no local folder falls back to <project>/output
    assert folder == directory / "output" and existing == str(directory / "output")
    assert wire.hits == []


# --- finding 2: the render queue's stored done folder ----------------------------------------------------------


@pytest.mark.parametrize("remote", REMOTE)
def test_a_render_queue_row_naming_a_remote_folder_reads_files_missing_without_a_probe(api, tmp_path, remote, trip):
    with trip() as wire:
        assert api._timeline_export_files_missing(str(tmp_path), {"folder": remote, "files": {"edl": "a.edl"}}) is True
    assert wire.hits == []


# --- finding 4: the control-layer index ----------------------------------------------------------------------


@pytest.mark.parametrize("remote", REMOTE)
def test_a_control_index_item_naming_a_remote_path_is_never_listed_or_hashed(api, tmp_path, remote, trip):
    extract = api._control_extract()
    layer = tmp_path / "ab-depth-all.png"
    layer.write_bytes(b"png")
    good = "ctrl_" + "11" * 32
    legacy = "ctrl_" + "22" * 32
    posed = "ctrl_" + "33" * 32
    items = {
        good: {"key": good, "item_id": "file:" + "ab" * 32, "layer": "depth", "kind": "image", "path": str(layer),
               "sha256": "ab" * 32, "derived_from": "file:" + "ef" * 32},
        legacy: {"item_id": legacy, "layer": "depth", "kind": "image", "path": remote + "\\a.png",
                 "derived_from": "file:" + "ef" * 32},
        posed: {"key": posed, "item_id": "file:" + "cd" * 32, "layer": "pose", "kind": "image", "path": str(layer),
                "keypoints": remote + "\\k.json", "sha256": "cd" * 32, "derived_from": "file:" + "ee" * 32},
    }
    (tmp_path / "index.json").write_text(json.dumps({"schema": extract.SCHEMA, "items": items}), encoding="utf-8")
    store = extract.Store(tmp_path)
    with trip() as wire:
        listed = [item["key"] for item in store.items()]
        assert store.get(legacy) is None and store.get(posed) is None
        assert store.get(good)["key"] == good
    assert listed == [good]
    assert wire.hits == []


# --- finding 12: the legacy music tools ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def music_tools():
    import importlib.util
    from tests.backend.helpers import repository_root
    spec = importlib.util.spec_from_file_location("film_suite_w34_sec_music_tools", repository_root() / "backend" / "film-suite" / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("remote", REMOTE)
def test_a_music_tool_path_that_is_remote_is_refused_without_a_stat(api, music_tools, tmp_path, remote, trip):
    with mock.patch.object(music_tools.music_analysis, "analyze_cached", side_effect=AssertionError("engine ran")), \
            mock.patch.dict(os.environ, {"LOCALAPPDATA": str(tmp_path / "la")}):
        with trip() as wire:
            out = json.loads(music_tools._handle_music_analyze({"path": remote + "\\song.wav"}))
    assert out.get("ok") is False and out.get("reason_code") == "folder_not_approved", out
    assert wire.hits == []


# --- finding 7: the video-step support check -----------------------------------------------------------------


@pytest.mark.parametrize("remote", REMOTE)
def test_the_video_step_check_never_probes_a_refused_source(api, tmp_path, remote, trip):
    from tests.backend.test_agent_route_tools import load_tools
    handlers = load_tools().handlers_for(api)
    approved = tmp_path / "approved"
    approved.mkdir()
    body = {"target_id": "minimax-h3-references-v1", "duration_seconds": 5, "approved_roots": [str(approved)],
            "keyframes": [{"frame": 0, "source": remote + "/a.png"}],
            "motion_guide": {"source": remote + "/g.mp4", "offset_frame": 0}}
    with trip() as wire:
        out = json.loads(asyncio.run(handlers["continuo_video_step_support"](body)))
        roots = json.loads(asyncio.run(handlers["continuo_video_step_support"]({**body, "approved_roots": [remote]})))
    assert out["data"]["supported"] is False and roots["data"]["supported"] is False, (out, roots)
    assert any("outside the approved folders" in reason for reason in out["data"]["reasons"]), out
    assert wire.hits == []


def test_a_source_outside_the_folders_is_outside_whether_it_exists_or_not(api, tmp_path):
    """Finding 7: no existence oracle: an existing and a missing file outside the folders answer the same words."""
    from tests.backend.test_agent_route_tools import load_tools
    handlers = load_tools().handlers_for(api)
    approved, elsewhere = tmp_path / "approved", tmp_path / "elsewhere"
    approved.mkdir()
    elsewhere.mkdir()
    (elsewhere / "there.png").write_bytes(b"x")
    answers = []
    for name in ("there.png", "absent.png"):
        body = {"target_id": "minimax-h3-references-v1", "duration_seconds": 5, "approved_roots": [str(approved)],
                "keyframes": [{"frame": 0, "source": str(elsewhere / name)}], "motion_guide": None}
        reasons = json.loads(asyncio.run(handlers["continuo_video_step_support"](body)))["data"]["reasons"]
        answers.append([r.replace(name, "<name>") for r in reasons])
    assert answers[0] == answers[1], answers


# --- finding 11: the upscale settings route ------------------------------------------------------------------


@pytest.mark.parametrize("remote", REMOTE)
def test_upscale_settings_never_open_a_remote_project_folder(api, remote, trip):
    request = api.VideoUpscaleSettingsRequest(project_ref=api.ProjectReference(project_id=PID, directory=remote), remember=True)
    with trip() as wire:
        out = asyncio.run(api.video_take_upscale_settings(request))
    assert out.get("reason_code") == "project_folder_missing", out
    assert wire.hits == []


def test_upscale_settings_refuse_a_folder_that_is_not_the_named_project(api, tmp_path):
    stranger = tmp_path / "Documents"
    stranger.mkdir()
    request = api.VideoUpscaleSettingsRequest(project_ref=api.ProjectReference(project_id=PID, directory=str(stranger)), remember=True)
    out = asyncio.run(api.video_take_upscale_settings(request))
    assert out.get("reason_code") == "project_folder_missing", out
    assert not (stranger / "state").exists()


def test_upscale_settings_of_a_real_project_are_still_remembered(api, tmp_path):
    recent, directory, _approved, pid = _project(api, tmp_path)
    with mock.patch.object(api, "_project_store_factory", return_value=recent.project_store), \
            mock.patch.object(api, "_recent_project_store_factory", return_value=recent):
        for spelling in (str(directory), str(directory).replace("\\", "/")):
            request = api.VideoUpscaleSettingsRequest(project_ref=api.ProjectReference(project_id=pid, directory=spelling),
                                                      settings={"detail": 0.3}, remember=True)
            out = asyncio.run(api.video_take_upscale_settings(request))
            assert "error" not in out, out
            assert out["remembered"]["detail"] == 0.3
    assert (directory / "state" / "video-upscale.json").is_file()


# --- controls: local drive paths in both separator spellings keep working ------------------------------------


def test_local_drive_paths_in_both_spellings_keep_working(api, tmp_path):
    recent, directory, approved, pid = _project(api, tmp_path)
    clip = approved / "a.mp4"
    clip.write_bytes(b"x")
    for root, path in ((str(approved), str(clip)), (str(approved).replace("\\", "/"), str(clip).replace("\\", "/"))):
        assert api.resolve_approved_path(path, [root]) == Path(os.path.realpath(clip))
    boundary = recent.project_store.boundary
    assert boundary.validate_project_directory(str(approved).replace("\\", "/"), operation="open") == Path(str(approved))
    _edit_manifest(directory, approved_roots=lambda roots: [str(approved).replace("\\", "/")])
    manifest = recent.project_store.read_project(directory, expected_project_id=pid)
    assert [os.path.normcase(r) for r in manifest["approved_roots"]] == [os.path.normcase(str(approved))]
    opened = recent.open_project(directory)
    assert opened["project"]["project_id"] == pid


# --- finding 1: a stored chain's guide path --------------------------------------------------------------------


def _plant_guide(env, path: str) -> str:
    """A chain with a guide, a mark with a picture-free still and one take, then its stored guide.path replaced."""
    from tests.backend.test_chain_document import new_chain
    chain = new_chain(env)["chain"]
    store = env.api._project_store_factory()
    env.api._chain_record_take(store, str(env.directory), env.pid, chain["chain_id"], "studio:w34-sec-take-01", by="artist")
    file = env.directory / "state" / "chains" / f"{chain['chain_id']}.json"
    envelope = json.loads(file.read_text(encoding="utf-8"))
    envelope["chain"]["guide"]["path"] = path
    file.write_text(json.dumps(envelope), encoding="utf-8")
    return chain["chain_id"], envelope["chain"]["revision"]


@pytest.mark.parametrize("remote", REMOTE)
def test_a_stored_chain_guide_on_a_remote_path_is_never_opened(env, remote, trip):  # noqa: F811
    chain_id, revision = _plant_guide(env, remote + "\\g.mp4")
    with trip() as wire:
        measured = env.refused("continuo_chain_measure", chain_id=chain_id, studio_job_id="studio:w34-sec-take-01")
        marked = env.refused("continuo_chain_apply", chain_id=chain_id, expected_revision=revision,
                             ops=[{"op": "add_mark", "frame": 3, "label": "Gate"}])
    assert measured["code"] == "guide_unreadable", measured
    assert marked["code"] == "guide_unreadable", marked
    assert wire.hits == []


def test_a_stored_chain_guide_outside_the_approved_folders_is_refused(env, tmp_path):  # noqa: F811
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    import shutil
    outside = shutil.copy(env.guide, elsewhere / "g.mp4")
    chain_id, _revision = _plant_guide(env, str(outside))
    measured = env.refused("continuo_chain_measure", chain_id=chain_id, studio_job_id="studio:w34-sec-take-01")
    assert measured["code"] == "guide_unreadable", measured
