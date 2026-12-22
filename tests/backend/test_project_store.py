from __future__ import annotations

import ctypes
import errno
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import multiprocessing
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import ModuleType
from unittest import mock


_PACKAGE_NAME = "v20_studio_core"

# On Windows, multiprocessing uses 'spawn': each worker starts a fresh
# interpreter that re-imports this test module (to locate the worker target
# function). That re-import needs the repository root on sys.path so the
# 'tests.backend' package resolves; the full-suite discover run does not
# otherwise guarantee it on the child's path, which made the multiprocess
# barrier tests fail with ModuleNotFoundError only under the full matrix.
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
# multiprocessing 'spawn' (Windows default) launches a fresh interpreter that
# re-imports this module to locate worker targets. The child must be able to
# import the 'tests.backend' package, which requires the repo root on its path.
# sys.path alone is not inherited reliably by spawn, but PYTHONPATH is: prepend
# the absolute repo root so every spawn child resolves the package regardless of
# how the suite was launched (bare `python -m unittest`, discover, or a runner
# with a relative or unset PYTHONPATH).
_existing_pythonpath = os.environ.get("PYTHONPATH", "")
if _REPO_ROOT not in _existing_pythonpath.split(os.pathsep):
    os.environ["PYTHONPATH"] = (
        _REPO_ROOT + (os.pathsep + _existing_pythonpath if _existing_pythonpath else "")
    )


def _load_modules() -> tuple[ModuleType, ModuleType]:
    root = Path(__file__).resolve().parents[2]
    package_dir = root / "backend" / "film-suite" / "dashboard" / "studio_core"
    for name in list(sys.modules):
        if name == _PACKAGE_NAME or name.startswith(_PACKAGE_NAME + "."):
            sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(
        _PACKAGE_NAME,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("studio_core package could not be loaded")
    package = importlib.util.module_from_spec(spec)
    sys.modules[_PACKAGE_NAME] = package
    spec.loader.exec_module(package)
    return (
        importlib.import_module(_PACKAGE_NAME + ".path_boundary"),
        importlib.import_module(_PACKAGE_NAME + ".project_store"),
    )


path_boundary, project_store = _load_modules()


def _load_scratch_store() -> ModuleType:
    root = Path(__file__).resolve().parents[2]
    package_name = "v20_music_core_project_store_tests"
    package_dir = root / "backend" / "film-suite" / "dashboard" / "music_core"
    for name in list(sys.modules):
        if name == package_name or name.startswith(package_name + "."):
            sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location(
        package_name,
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir)],
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("music_core package could not be loaded")
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)
    return importlib.import_module(package_name + ".scratch_store")


class _ScratchBoundaryAdapter:
    def __init__(self, boundary: Any) -> None:
        self._boundary = boundary
        self.hermes_home = boundary.hermes_home
        self.ensure_private_node = path_boundary.ensure_private_node
        self.require_private_node = lambda node, *, directory: path_boundary._require_private_windows_acl(node)
        self.flush_private_file = path_boundary._flush_private_file
        self.fsync_parent = path_boundary._fsync_parent
        self.open_existing = path_boundary._open_existing
        self.posix_link_no_replace = path_boundary._posix_linkat_empty_path
        self.win_link_handle_no_replace = path_boundary.win_link_handle_no_replace
        self.unlink_handle_bound = path_boundary.unlink_handle_bound
        self.reject_reparse_components = path_boundary._reject_reparse_components
        self.validate_confined_path = boundary.validate_confined_path
        self.project_lock = boundary.project_lock


def _music_body() -> dict:
    return {
        "tempo": {
            "mode": "inherit",
            "selected_candidate_id": None,
            "bpm": None,
            "beat_unit": "quarter",
            "grid_source": "inherit",
            "confirmed_by_artist": False,
        },
        "meter": {
            "mode": "inherit",
            "numerator": None,
            "denominator": None,
            "regions": [],
            "confirmed_by_artist": False,
        },
        "downbeat": {
            "mode": "inherit",
            "anchor_seconds": None,
            "confirmed_by_artist": False,
        },
        "sections": [],
        "lyrics": None,
    }


def _try_symlink(link: Path, target: Path, *, target_is_directory: bool = False) -> bool:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
        return True
    except NotImplementedError:
        return False
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314 or exc.errno in (errno.EACCES, errno.EPERM):
            return False
        raise


def _hold_named_mutex(name: str, ready: Any, release: Any) -> None:
    lock = path_boundary.NamedProjectLock(name)
    try:
        lock.acquire()
        ready.set()
        release.wait(90)
    finally:
        lock.close()


def _metadata_cas_worker(
    project_dir: str,
    hermes_home: str,
    project_id: str,
    ready_marker: str,
    start_marker: str,
    result_path: str,
) -> None:
    store = project_store.ProjectStore(hermes_home=hermes_home)
    Path(ready_marker).touch()
    deadline = time.monotonic() + 90
    while not Path(start_marker).exists():
        if time.monotonic() >= deadline:
            Path(result_path).write_text("worker_timeout", encoding="ascii")
            return
        time.sleep(0.01)
    try:
        result = store.write_metadata(
            project_dir,
            project_id=project_id,
            expected_revision=1,
            name="winner",
            approved_roots=[],
        )
    except path_boundary.ProjectError as exc:
        Path(result_path).write_text(exc.code, encoding="ascii")
    else:
        Path(result_path).write_text(f"ok:{result['revision']}", encoding="ascii")


def _crash_create_worker(project_dir: str, hermes_home: str, boundary_name: str) -> None:
    real_replace = project_store._replace_temp

    def crash_after_replace(temp: Path, target: Path, *, no_replace: bool) -> None:
        real_replace(temp, target, no_replace=no_replace)
        if target.name == boundary_name:
            os._exit(0)

    project_store._replace_temp = crash_after_replace
    project_store.ProjectStore(hermes_home=hermes_home).create_project(project_dir, "Crash")


def _recent_writer_worker(
    hermes_home: str,
    project_id: str,
    name: str,
    directory: str,
    ready_marker: str,
    start_marker: str,
    result_path: str,
    opened_at: str,
) -> None:
    store = project_store.RecentProjectStore(hermes_home=hermes_home)
    Path(ready_marker).touch()
    deadline = time.monotonic() + 90
    while not Path(start_marker).exists():
        if time.monotonic() >= deadline:
            Path(result_path).write_text("timeout", encoding="ascii")
            return
        time.sleep(0.005)
    warning = store.record_recent(project_id, name, directory, opened_at=opened_at)
    Path(result_path).write_text("ok" if warning is None else warning, encoding="ascii")


class ProjectPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.hermes_home = self.root / "hermes-home"
        self.hermes_home.mkdir()
        self.projects = self.root / "projects"
        self.projects.mkdir()
        self.boundary = path_boundary.PathBoundary(hermes_home=self.hermes_home)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_backend_staged_media_is_bounded_pinned_and_one_shot(self) -> None:
        staged = self.hermes_home / "film-suite" / "prepared" / "opening-frames"
        staged.mkdir(parents=True)
        picture = staged / "picture.png"
        picture.write_bytes(b"staged image bytes")
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_input(picture, (staged,))
        identity = self.boundary.validate_staged_input(picture, staged)
        pinned = self.boundary.pin_staged_media(picture, staged_root=staged, field="reference_images")
        self.assertEqual(identity.token, pinned.canonical_identity)
        self.assertEqual(self.boundary.open_pinned_count, 1)
        self.assertEqual(self.boundary.consume_pinned_media(pinned, max_bytes=1024), b"staged image bytes")
        self.assertEqual(self.boundary.open_pinned_count, 0)
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.consume_pinned_media(pinned, max_bytes=1024)
        with mock.patch.object(path_boundary, "IMAGE_LIMIT", 1):
            with self.assertRaises(path_boundary.ProjectError):
                self.boundary.pin_staged_media(picture, staged_root=staged)
        self.assertEqual(self.boundary.open_pinned_count, 0)

    def test_staged_input_refuses_sibling_nested_directory_and_reparse(self) -> None:
        staged = self.hermes_home / "prepared" / "opening-frames"
        staged.mkdir(parents=True)
        invalid = [self.hermes_home / "secret.png", staged.parent / "sibling.png", staged / "nested" / "picture.png"]
        for path in invalid:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"private bytes")
        invalid.extend([staged, staged / "nested", staged / "missing.png"])
        for path in invalid:
            with self.subTest(path=path):
                with self.assertRaises(path_boundary.ProjectError):
                    self.boundary.validate_staged_input(path, staged)
                with self.assertRaises(path_boundary.ProjectError):
                    self.boundary.pin_staged_media(path, staged_root=staged)
                self.assertEqual(self.boundary.open_pinned_count, 0)
        picture = staged / "picture.png"
        picture.write_bytes(b"image")
        with mock.patch.object(path_boundary, "_reject_reparse_components", side_effect=path_boundary.ProjectError("invalid_project")):
            with self.assertRaises(path_boundary.ProjectError):
                self.boundary.pin_staged_media(picture, staged_root=staged)
        # Real Windows junctions / POSIX symlinks must fail in both root and file paths.
        alias = self.hermes_home / "staged-alias"
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(alias), str(staged)], check=True, capture_output=True)
        else:
            alias.symlink_to(staged, target_is_directory=True)
        try:
            with self.assertRaises(path_boundary.ProjectError):
                self.boundary.validate_staged_input(alias / "picture.png", staged)
            with self.assertRaises(path_boundary.ProjectError):
                self.boundary.validate_staged_input(alias / "picture.png", alias)
        finally:
            if os.name == "nt":
                os.rmdir(alias)
            else:
                alias.unlink()

    def test_posix_cleanup_uses_private_tombstone_exchange_not_path_unlink(self) -> None:
        # Windows is the host for this suite; keep this as source/injected
        # evidence rather than claiming Windows exercised Linux renameat2.
        exact_source = inspect.getsource(path_boundary._posix_unlink_exact)
        move_source = inspect.getsource(path_boundary._posix_move_owned_placeholder)
        tombstone_source = inspect.getsource(path_boundary._posix_create_tombstone)
        self.assertIn("_posix_move_owned_placeholder", exact_source)
        self.assertIn("_posix_rename_noreplace", move_source)
        self.assertNotIn("_posix_unlinkat", exact_source)
        self.assertRegex(tombstone_source, r"\.film-suite-tombstone-.*\.bin")
        self.assertNotRegex(tombstone_source, r"\.studio-[0-9a-f].*\.tmp")

    @unittest.skipIf(os.name == "nt", "requires real POSIX renameat2")
    def test_posix_exact_cleanup_keeps_owned_bytes_under_private_tombstone(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="hermes-posix-cleanup-", dir=os.path.realpath("/tmp")))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        source = root / "source.bin"
        foreign = root / "foreign.bin"
        owned_bytes = b"owned-source-bytes"
        foreign_bytes = b"foreign-source-bytes"
        source.write_bytes(owned_bytes)
        foreign.write_bytes(foreign_bytes)

        parent_handle, parent_identity = path_boundary._open_existing(root, directory=True)
        source_handle, expected = path_boundary._open_child_existing(
            parent_handle, root, source.name, directory=False
        )
        source_handle.close()
        try:
            result = path_boundary.unlink_handle_bound(
                source,
                expected,
                parent_expected=parent_identity,
                expected_sha256=hashlib.sha256(owned_bytes).hexdigest(),
                max_bytes=1024,
            )
        finally:
            parent_handle.close()

        self.assertTrue(result)
        self.assertFalse(source.exists())
        self.assertEqual(foreign.read_bytes(), foreign_bytes)
        tombstones = sorted(root.glob(".film-suite-tombstone-*.bin"))
        self.assertGreaterEqual(len(tombstones), 1)
        self.assertIn(owned_bytes, [path.read_bytes() for path in tombstones])

    @unittest.skipIf(os.name == "nt", "requires real POSIX renameat2")
    def test_posix_unsupported_renameat2_fails_closed(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="hermes-posix-renameat2-", dir=os.path.realpath("/tmp")))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        source = root / "source.bin"
        foreign = root / "foreign.bin"
        owned_bytes = b"owned-source-bytes"
        foreign_bytes = b"foreign-source-bytes"
        source.write_bytes(owned_bytes)
        foreign.write_bytes(foreign_bytes)
        parent_handle, parent_identity = path_boundary._open_existing(root, directory=True)
        source_handle, expected = path_boundary._open_child_existing(
            parent_handle, root, source.name, directory=False
        )
        source_handle.close()
        try:
            with mock.patch.object(
                path_boundary,
                "_posix_renameat2",
                side_effect=OSError(errno.ENOSYS, "renameat2 unavailable"),
            ):
                result = path_boundary.unlink_handle_bound(
                    source,
                    expected,
                    parent_expected=parent_identity,
                    expected_sha256=hashlib.sha256(owned_bytes).hexdigest(),
                    max_bytes=1024,
                )
        finally:
            parent_handle.close()

        self.assertFalse(result)
        self.assertEqual(source.read_bytes(), owned_bytes)
        self.assertEqual(foreign.read_bytes(), foreign_bytes)
        self.assertTrue(all(path.read_bytes() == b"" for path in root.glob(".film-suite-tombstone-*.bin")))

    @unittest.skipIf(os.name == "nt", "requires real POSIX renameat2")
    def test_posix_hash_mutation_after_exchange_rolls_back_without_unlink(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="hermes-posix-hash-mutation-", dir=os.path.realpath("/tmp")))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        source = root / "source.bin"
        owned_bytes = b"owned-source-bytes"
        mutated_bytes = b"owned-source-bytez"
        source.write_bytes(owned_bytes)
        parent_handle, parent_identity = path_boundary._open_existing(root, directory=True)
        source_handle, expected = path_boundary._open_child_existing(
            parent_handle, root, source.name, directory=False
        )
        source_handle.close()
        real_exchange = path_boundary._posix_rename_exchange
        injected = False

        def mutate_after_exchange(parent_fd: int, source_name: str, placeholder_name: str) -> None:
            nonlocal injected
            real_exchange(parent_fd, source_name, placeholder_name)
            if not injected:
                (root / placeholder_name).write_bytes(mutated_bytes)
                injected = True

        try:
            with mock.patch.object(path_boundary, "_posix_rename_exchange", side_effect=mutate_after_exchange):
                result = path_boundary.unlink_handle_bound(
                    source,
                    expected,
                    parent_expected=parent_identity,
                    expected_sha256=hashlib.sha256(owned_bytes).hexdigest(),
                    max_bytes=1024,
                )
        finally:
            parent_handle.close()

        self.assertTrue(injected)
        self.assertFalse(result)
        self.assertEqual(source.read_bytes(), mutated_bytes)
        tombstones = sorted(root.glob(".film-suite-tombstone-*.bin"))
        self.assertEqual([path.read_bytes() for path in tombstones], [b""])

    @unittest.skipIf(os.name == "nt", "requires real POSIX renameat2")
    def test_posix_source_rebind_preserves_foreign_source_and_owned_tombstone(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="hermes-posix-source-rebind-", dir=os.path.realpath("/tmp")))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        source = root / "source.bin"
        owned_bytes = b"owned-source-bytes"
        foreign_bytes = b"foreign-rebound-bytes"
        source.write_bytes(owned_bytes)
        parent_handle, parent_identity = path_boundary._open_existing(root, directory=True)
        source_handle, expected = path_boundary._open_child_existing(
            parent_handle, root, source.name, directory=False
        )
        source_handle.close()
        real_rename = path_boundary._posix_rename_noreplace
        injected = False

        def rebind_after_move(parent_fd: int, source_name: str, destination: str) -> None:
            nonlocal injected
            real_rename(parent_fd, source_name, destination)
            if not injected:
                (root / source_name).write_bytes(foreign_bytes)
                injected = True

        try:
            with mock.patch.object(path_boundary, "_posix_rename_noreplace", side_effect=rebind_after_move):
                result = path_boundary.unlink_handle_bound(
                    source,
                    expected,
                    parent_expected=parent_identity,
                    expected_sha256=hashlib.sha256(owned_bytes).hexdigest(),
                    max_bytes=1024,
                )
        finally:
            parent_handle.close()

        self.assertTrue(injected)
        self.assertFalse(result)
        self.assertEqual(source.read_bytes(), foreign_bytes)
        tombstone_bytes = [path.read_bytes() for path in root.glob(".film-suite-tombstone-*.bin")]
        self.assertIn(owned_bytes, tombstone_bytes)
        self.assertIn(b"", tombstone_bytes)

    def _manifest(self, project_id: str = "prj_" + "a" * 32) -> dict:
        return {
            "schema": "hermes-film-project/v1",
            "project_id": project_id,
            "name": "Project A",
            "revision": 1,
            "created_at": "2026-08-17T10:00:00Z",
            "updated_at": "2026-08-17T10:00:00Z",
            "approved_roots": [],
        }

    def _make_project(self, name: str = "booth", project_id: str | None = None) -> Path:
        directory = self.projects / name
        directory.mkdir()
        (directory / "project.json").write_text(
            json.dumps(self._manifest(project_id or "prj_" + "a" * 32)), encoding="utf-8"
        )
        return directory

    def test_valid_local_project_is_opened_and_manifest_is_read(self) -> None:
        directory = self._make_project()
        self.assertEqual(self.boundary.validate_project_directory(directory), directory.resolve())
        loaded = project_store.read_project(directory, hermes_home=self.hermes_home)
        self.assertEqual(loaded["project_id"], "prj_" + "a" * 32)
        self.assertEqual(loaded["name"], "Project A")

    def test_manifest_revision_digit_limit_is_invalid_project(self) -> None:
        directory = self.projects / "manifest-digit-limit"
        directory.mkdir()
        manifest_path = directory / "project.json"
        raw = json.dumps(self._manifest()).encode("utf-8").replace(
            b'"revision": 1', b'"revision":' + b"9" * 5000, 1
        )
        manifest_path.write_bytes(raw)
        before = manifest_path.read_bytes()

        with self.assertRaises(path_boundary.ProjectError) as context:
            project_store.read_project(directory, hermes_home=self.hermes_home)

        self.assertEqual(context.exception.code, "invalid_project")
        self.assertEqual(manifest_path.read_bytes(), before)

    def test_public_manifest_read_normalizes_deep_parser_failures_without_mutation(self) -> None:
        directory = self.projects / "manifest-deep-json"
        directory.mkdir()
        manifest_path = directory / "project.json"
        raw = b"[" * 2000 + b"]" * 2000
        manifest_path.write_bytes(raw)
        before = manifest_path.read_bytes()

        with self.assertRaises(path_boundary.ProjectError) as context:
            project_store.read_project(directory, hermes_home=self.hermes_home)

        self.assertEqual(context.exception.code, "invalid_project")
        self.assertEqual(manifest_path.read_bytes(), before)

    def test_public_manifest_read_normalizes_parser_failures_without_mutation(self) -> None:
        directory = self.projects / "manifest-parser-failures"
        directory.mkdir()
        manifest_path = directory / "project.json"
        raw = json.dumps(self._manifest()).encode("utf-8")
        manifest_path.write_bytes(raw)
        before = manifest_path.read_bytes()

        for failure in (ValueError, OverflowError, MemoryError, RecursionError):
            with self.subTest(failure=failure.__name__):
                with mock.patch.object(path_boundary.json, "loads", side_effect=failure("parser failure")):
                    with self.assertRaises(path_boundary.ProjectError) as context:
                        project_store.read_project(directory, hermes_home=self.hermes_home)
                self.assertEqual(context.exception.code, "invalid_project")
                self.assertEqual(manifest_path.read_bytes(), before)

    def test_create_accepts_only_an_existing_empty_local_directory(self) -> None:
        empty = self.projects / "empty"
        empty.mkdir()
        self.assertEqual(
            self.boundary.validate_project_directory(empty, operation="create"), empty.resolve()
        )
        (empty / ".hidden").write_text("x")
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.boundary.validate_project_directory(empty, operation="create")
        self.assertEqual(context.exception.code, "project_not_empty")

    def test_all_textual_and_home_boundary_rejections_are_fail_closed(self) -> None:
        self.hermes_home.joinpath("plugin-data").mkdir()
        cases = [
            ("relative", "relative/project"),
            ("drive-relative", "C:relative\\project"),
            ("unc", r"\\server\share\project"),
            ("device", r"\\.\PIPE\project"),
            ("extended", r"\\?\C:\project"),
            ("nul", str(self.projects / "bad\x00name")),
            ("control", str(self.projects / "bad\x01name")),
            ("reserved", str(self.projects / "CON")),
            ("trailing-dot", str(self.projects / "bad.")),
            ("trailing-space", str(self.projects / "bad ")),
            ("home", str(self.hermes_home)),
            ("home-child", str(self.hermes_home / "plugin-data")),
        ]
        for label, value in cases:
            with self.subTest(label=label):
                with self.assertRaises(path_boundary.ProjectError):
                    self.boundary.validate_project_directory(value)

    def test_raw_parent_component_is_rejected_before_absolute_normalization(self) -> None:
        escaped = self.root / "escaped-project"
        escaped.mkdir()
        raw_path = str(self.projects) + os.sep + ".." + os.sep + escaped.name
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.boundary.validate_project_directory(raw_path)
        self.assertEqual(context.exception.code, "invalid_project")

    def test_file_symlink_and_missing_leaf_are_rejected_as_project_directories(self) -> None:
        file_path = self.projects / "not-a-directory"
        file_path.write_text("x")
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_project_directory(file_path)
        link = self.projects / "link"
        if not _try_symlink(link, self.projects, target_is_directory=True):
            # The only permitted skip in this task is the explicit junction
            # privilege case.  On locked-down Windows, retain a real boundary
            # assertion rather than adding a second skip reason.
            with self.assertRaises(path_boundary.ProjectError):
                self.boundary.validate_project_directory(link)
            return
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_project_directory(link)
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_project_directory(self.projects / "missing")

    def test_directory_symlink_fixture_reraises_unrelated_oserror(self) -> None:
        link = self.projects / "fixture-error-link"
        unrelated = OSError(errno.EIO, "fixture I/O failure")
        with mock.patch.object(Path, "symlink_to", side_effect=unrelated):
            with self.assertRaises(OSError) as context:
                _try_symlink(link, self.projects, target_is_directory=True)
        self.assertEqual(context.exception.errno, errno.EIO)

    def test_open_requires_exact_v1_manifest_and_matching_project_id(self) -> None:
        directory = self.projects / "project"
        directory.mkdir()
        with self.assertRaises(path_boundary.ProjectError) as missing:
            project_store.read_project(directory, hermes_home=self.hermes_home)
        self.assertEqual(missing.exception.code, "invalid_project")
        (directory / "project.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(path_boundary.ProjectError):
            project_store.read_project(directory, hermes_home=self.hermes_home)
        manifest = self._manifest()
        manifest["schema"] = "hermes-film-project/v2"
        (directory / "project.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(path_boundary.ProjectError):
            project_store.read_project(directory, hermes_home=self.hermes_home)
        manifest = self._manifest()
        manifest["project_id"] = "prj_" + "b" * 32
        (directory / "project.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(path_boundary.ProjectError):
            project_store.read_project(directory, project_id="prj_" + "a" * 32, hermes_home=self.hermes_home)

    def test_windows_junction_reparse_rejected(self) -> None:
        if os.name != "nt":
            self.skipTest(path_boundary.WINDOWS_JUNCTION_PRIVILEGE_UNAVAILABLE)
        junction = self.projects / "junction"
        target = self.projects / "target"
        target.mkdir()
        try:
            path_boundary.create_junction(junction, target)
        except path_boundary.ProjectError as exc:
            if exc.code == path_boundary.WINDOWS_JUNCTION_PRIVILEGE_UNAVAILABLE:
                self.skipTest(path_boundary.WINDOWS_JUNCTION_PRIVILEGE_UNAVAILABLE)
            raise
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_project_directory(junction)

    def test_unrelated_junction_process_error_is_not_a_privilege_skip(self) -> None:
        if os.name != "nt":
            return
        with mock.patch.object(path_boundary.subprocess, "run", side_effect=OSError(5, "native failure")):
            with self.assertRaises(OSError):
                path_boundary.create_junction(self.projects / "junction", self.projects)

    def test_junction_classifies_only_exact_native_privilege_denial(self) -> None:
        if os.name != "nt":
            return
        privilege = subprocess.CompletedProcess(
            args=["mklink"],
            returncode=1,
            stdout="",
            stderr="ERROR_PRIVILEGE_NOT_HELD (1314)",
        )
        with mock.patch.object(path_boundary.subprocess, "run", return_value=privilege):
            with self.assertRaises(path_boundary.ProjectError) as denied:
                path_boundary.create_junction(self.projects / "junction", self.projects)
        self.assertEqual(denied.exception.code, path_boundary.WINDOWS_JUNCTION_PRIVILEGE_UNAVAILABLE)

        unrelated = subprocess.CompletedProcess(
            args=["mklink"],
            returncode=1,
            stdout="",
            stderr="The system cannot find the path specified.",
        )
        with mock.patch.object(path_boundary.subprocess, "run", return_value=unrelated):
            with self.assertRaises(path_boundary.ProjectError) as failed:
                path_boundary.create_junction(self.projects / "junction", self.projects)
        self.assertNotEqual(failed.exception.code, path_boundary.WINDOWS_JUNCTION_PRIVILEGE_UNAVAILABLE)

    def test_equivalent_case_drive_short_and_extended_spellings_share_identity(self) -> None:
        directory = self._make_project()
        identity = self.boundary.path_identity(directory)
        equivalent = self.boundary.path_identity(str(directory).upper())
        self.assertEqual(identity, equivalent)
        self.assertGreater(identity.volume_serial, 0)
        self.assertGreater(identity.file_id, 0)
        if os.name == "nt":
            self.assertEqual(identity, self.boundary.path_identity(str(directory)))

    def test_windows_native_no_replace_handle_link_publishes_same_file_identity(self) -> None:
        if os.name != "nt":
            return
        source = self.projects / "native-link-source.bin"
        target = self.projects / "native-link-target.bin"
        payload = b"native handle publication\x00payload"
        source.write_bytes(payload)
        source_handle = None
        parent_handle = None
        target_handle = None
        try:
            source_handle, source_identity = path_boundary._open_existing(source, directory=False)
            parent_handle, parent_identity = path_boundary._open_existing(self.projects, directory=True)
            self.assertFalse(source_handle.closed)
            self.assertFalse(parent_handle.closed)
            self.assertTrue(source_identity.same_object(source_identity))
            self.assertTrue(parent_identity.is_directory)

            path_boundary.win_link_handle_no_replace(source_handle, parent_handle, target.name)
            target_handle, target_identity = path_boundary._open_existing(target, directory=False)
            self.assertEqual(target_identity.volume_serial, source_identity.volume_serial)
            self.assertEqual(target_identity.file_id, source_identity.file_id)
            self.assertTrue(source_identity.same_object(target_identity))
            self.assertEqual(target.read_bytes(), payload)
            target_handle.close()
            with self.assertRaises(FileExistsError):
                path_boundary.win_link_handle_no_replace(source_handle, parent_handle, target.name)
        finally:
            for handle in (target_handle, source_handle, parent_handle):
                if handle is not None:
                    handle.close()
            if target.exists():
                target.unlink()
        self.assertTrue(source_handle.closed)
        self.assertTrue(parent_handle.closed)
        self.assertFalse(target.exists())

    def test_windows_handle_relative_enumeration_is_bounded_and_identity_bound(self) -> None:
        if os.name != "nt":
            return
        directory = self.projects / "native-enumeration"
        directory.mkdir()
        (directory / "one.bin").write_bytes(b"one")
        (directory / "two.bin").write_bytes(b"two")
        limited_handle = None
        parent_handle = None
        child_handle = None
        try:
            limited_handle, _limited_identity = path_boundary._open_existing(directory, directory=True)
            with self.assertRaises(path_boundary.ProjectError) as raised:
                path_boundary.enumerate_child_entries(limited_handle, directory, max_entries=1)
            self.assertEqual(raised.exception.code, "project_unavailable")
            self.assertEqual(sorted(item.name for item in directory.iterdir()), ["one.bin", "two.bin"])

            parent_handle, _parent_identity = path_boundary._open_existing(directory, directory=True)
            entries = path_boundary.enumerate_child_entries(parent_handle, directory, max_entries=2)
            self.assertEqual(sorted(name for name, _identity in entries), ["one.bin", "two.bin"])
            expected = {name: identity for name, identity in entries}["one.bin"]
            child_handle, observed = path_boundary._open_child_existing(
                parent_handle,
                directory,
                "one.bin",
                directory=False,
            )
            self.assertTrue(expected.same_object(observed))
            self.assertEqual(expected.size, observed.size)
            self.assertFalse(observed.is_directory)
        finally:
            for handle in (child_handle, parent_handle, limited_handle):
                if handle is not None:
                    handle.close()
        self.assertTrue(limited_handle.closed)
        self.assertTrue(parent_handle.closed)
        self.assertTrue(child_handle.closed)

    def test_windows_native_enumeration_rejects_malformed_records_and_names(self) -> None:
        if os.name != "nt":
            return
        directory = self.projects / "native-malformed-enumeration"
        directory.mkdir()
        parent_handle, _parent_identity = path_boundary._open_existing(directory, directory=True)
        parent_identity = path_boundary.PathIdentity(str(directory), 1, 1, True, 0)
        try:
            for malformed_name in (b"\x01", "bad/name".encode("utf-16-le")):
                def fake_query(_raw, _class, buffer, _size, encoded=malformed_name):
                    record = ctypes.cast(
                        buffer,
                        ctypes.POINTER(path_boundary._FILE_ID_BOTH_DIR_INFO),
                    ).contents
                    record.NextEntryOffset = 0
                    record.FileAttributes = 0
                    record.FileId = 1
                    record.FileNameLength = len(encoded)
                    if len(encoded) % 2 == 0:
                        ctypes.memmove(
                            int(buffer.value) + path_boundary._FILE_ID_BOTH_DIR_INFO.FileName.offset,
                            encoded,
                            len(encoded),
                        )
                    return True

                with mock.patch.object(path_boundary, "_identity_from_handle", return_value=parent_identity), mock.patch.object(
                    path_boundary,
                    "_GetFileInformationByHandleEx",
                    side_effect=fake_query,
                ):
                    with self.assertRaises(path_boundary.ProjectError):
                        path_boundary.enumerate_child_entries(parent_handle, directory, max_entries=4)
        finally:
            parent_handle.close()
        self.assertTrue(parent_handle.closed)

    def test_windows_native_handle_prototypes_preserve_full_handle_width(self) -> None:
        if os.name != "nt":
            return
        self.assertEqual(
            ctypes.sizeof(path_boundary.wintypes.HANDLE),
            ctypes.sizeof(ctypes.c_void_p),
        )
        self.assertIs(path_boundary._GetFileInformationByHandleEx.argtypes[0], path_boundary.wintypes.HANDLE)
        self.assertIs(path_boundary._NtOpenFile.argtypes[0]._type_, path_boundary.wintypes.HANDLE)
        self.assertIs(
            path_boundary._OBJECT_ATTRIBUTES._fields_[1][1],
            path_boundary.wintypes.HANDLE,
        )

    def test_windows_handle_relative_enumeration_denies_type_and_reparse_objects(self) -> None:
        if os.name != "nt":
            return
        directory = self.projects / "native-type-enumeration"
        directory.mkdir()
        (directory / "regular.bin").write_bytes(b"regular")
        (directory / "nested").mkdir()
        parent_handle, _parent_identity = path_boundary._open_existing(directory, directory=True)
        try:
            for name, is_directory in (("regular.bin", True), ("nested", False)):
                with self.assertRaises((path_boundary.ProjectError, OSError)):
                    path_boundary._open_child_existing(
                        parent_handle,
                        directory,
                        name,
                        directory=is_directory,
                    )
            link = directory / "link"
            try:
                link.symlink_to(directory / "regular.bin")
            except (OSError, NotImplementedError):
                link = None
            if link is not None:
                with self.assertRaises((path_boundary.ProjectError, OSError)):
                    path_boundary._open_child_existing(parent_handle, directory, "link", directory=False)
        finally:
            parent_handle.close()
        self.assertTrue(parent_handle.closed)

    @unittest.skipIf(os.name == "nt", "requires POSIX descriptor-relative primitives")
    def test_posix_descriptor_relative_enumeration_and_open_survive_name_rebind(self) -> None:
        directory = self.projects / "posix-enumeration"
        directory.mkdir()
        original = directory / "record.bin"
        moved = directory / "record-moved.bin"
        original.write_bytes(b"pinned bytes")
        parent_handle, _parent_identity = path_boundary._open_existing(directory, directory=True)
        child_handle = None
        try:
            entries = path_boundary.enumerate_child_entries(parent_handle, directory, max_entries=1)
            self.assertEqual([name for name, _identity in entries], ["record.bin"])
            child_handle, _child_identity = path_boundary._open_child_existing(
                parent_handle,
                directory,
                "record.bin",
                directory=False,
            )
            original.rename(moved)
            self.assertEqual(os.read(int(child_handle.raw), 64), b"pinned bytes")
        finally:
            if child_handle is not None:
                child_handle.close()
            parent_handle.close()
        self.assertTrue(parent_handle.closed)
        self.assertTrue(child_handle.closed)

    def test_posix_identity_projection_preserves_case_without_claiming_filesystem_evidence(self) -> None:
        # This is deliberately a pure identity test on Windows: it does not
        # pretend that a Windows filesystem can demonstrate POSIX semantics.
        fake_stat = mock.Mock(st_dev=7, st_ino=11, st_mode=0o40700, st_size=0)

        class _PosixFallback:
            def __init__(self, value: str) -> None:
                self.value = value

            def resolve(self, strict: bool = False) -> "_PosixFallback":
                return self

            def __str__(self) -> str:
                return self.value

        with mock.patch.object(path_boundary.os, "name", "posix"):
            with mock.patch.object(path_boundary.os, "fstat", return_value=fake_stat):
                upper = path_boundary._identity_from_handle(
                    path_boundary._NativeHandle(123, "directory"), _PosixFallback("/tmp/Root")
                )
                lower = path_boundary._identity_from_handle(
                    path_boundary._NativeHandle(123, "directory"), _PosixFallback("/tmp/root")
                )
        self.assertNotEqual(upper.canonical_path, lower.canonical_path)
        self.assertNotEqual(upper, lower)
        self.assertFalse(
            path_boundary._is_within(
                path_boundary.PathIdentity("/tmp/root/file", 7, 12, False, 1),
                path_boundary.PathIdentity("/tmp/Root", 7, 11, True, 0),
            )
        )

    def test_windows_component_walk_rejects_attribute_only_preflight(self) -> None:
        if os.name != "nt":
            return
        directory = self._make_project("component-walk")
        with mock.patch.object(
            path_boundary, "_GetFileAttributesW", side_effect=AssertionError("attribute preflight")
        ):
            self.assertEqual(self.boundary.validate_project_directory(directory), directory.resolve())

    def test_windows_ancestor_junction_reparse_is_rejected(self) -> None:
        if os.name != "nt":
            return
        target = self.projects / "junction-target"
        target.mkdir()
        (target / "nested").mkdir()
        junction = self.projects / "ancestor-junction"
        try:
            path_boundary.create_junction(junction, target)
        except path_boundary.ProjectError as exc:
            if exc.code == path_boundary.WINDOWS_JUNCTION_PRIVILEGE_UNAVAILABLE:
                self.fail("ancestor reparse test requires the same junction privilege as the existing test")
            raise
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_project_directory(junction / "nested")

    def test_read_manifest_rejects_directory_swap_after_binding(self) -> None:
        directory_path = self._make_project("swap-during-read")
        moved = self.projects / "moved-during-read"
        real_open = path_boundary._open_existing
        swapped = False
        project_open_count = 0

        def swapping_open(path: Path, *, directory: bool, media: bool = False):
            nonlocal swapped, project_open_count
            result = real_open(path, directory=directory, media=media)
            if directory and Path(path) == directory_path:
                project_open_count += 1
            if not swapped and project_open_count == 2:
                swapped = True
                directory_path.rename(moved)
                directory_path.mkdir()
                (directory_path / "project.json").write_text(
                    json.dumps(self._manifest("prj_" + "b" * 32)), encoding="utf-8"
                )
            return result

        with mock.patch.object(path_boundary, "_open_existing", side_effect=swapping_open):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.boundary.read_manifest(directory_path)
        self.assertEqual(context.exception.code, "project_unavailable")

    def test_read_manifest_rejects_manifest_replacement_after_read(self) -> None:
        directory = self._make_project("manifest-replacement")
        manifest_path = directory / "project.json"
        real_read = self.boundary.read_handle_bytes
        real_identity = path_boundary._identity_from_handle
        changed = False

        def mark_replaced(handle: object, *, max_bytes: int) -> bytes:
            nonlocal changed
            data = real_read(handle, max_bytes=max_bytes)
            changed = True
            return data

        def injected_identity(handle: object, fallback: Path):
            identity = real_identity(handle, fallback)
            if changed and getattr(handle, "kind", None) == "file":
                return path_boundary.PathIdentity(
                    identity.canonical_path,
                    identity.volume_serial,
                    identity.file_id + 1,
                    identity.is_directory,
                    identity.size,
                )
            return identity

        with mock.patch.object(
            self.boundary, "read_handle_bytes", side_effect=mark_replaced
        ):
            with mock.patch.object(
                path_boundary, "_identity_from_handle", side_effect=injected_identity
            ):
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.boundary.read_manifest(manifest_path.parent)
        self.assertEqual(context.exception.code, "project_unavailable")

    def test_confined_path_enforces_requested_file_or_directory_type(self) -> None:
        directory = self._make_project("typed-confined")
        file_path = directory / "input.bin"
        file_path.write_bytes(b"x")
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_confined_path(
                file_path, (directory,), directory=True
            )
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_confined_path(
                directory, (directory,), directory=False
            )
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.validate_confined_path(
                directory / "missing", (directory,), directory=True, allow_missing_leaf=True
            )

    def test_posix_parent_flush_rejects_injected_identity_swap(self) -> None:
        if os.name == "nt":
            return
        parent = self.root / "parent-swap"
        parent.mkdir()
        expected = path_boundary.PathIdentity(str(parent), 1, 2, True, 0)
        swapped = path_boundary.PathIdentity(str(parent), 1, 3, True, 0)
        first_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        second_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        with mock.patch.object(
            path_boundary,
            "_open_existing",
            side_effect=[
                (path_boundary._NativeHandle(first_fd, "directory"), expected),
                (path_boundary._NativeHandle(second_fd, "directory"), swapped),
            ],
        ):
            with self.assertRaises(path_boundary.ProjectError) as context:
                path_boundary._fsync_parent(parent)
        self.assertEqual(context.exception.code, "project_io_failed")

    def test_windows_genuine_83_and_long_path_spellings_share_handle_identity(self) -> None:
        if os.name != "nt":
            return
        long_directory = self.projects / ("long-directory-" + "x" * 40)
        long_directory.mkdir()
        long_file = long_directory / "Project Manifest Long Name.json"
        long_file.write_text("x", encoding="utf-8")
        get_short = ctypes.windll.kernel32.GetShortPathNameW
        get_short.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_short.restype = ctypes.c_uint32
        buffer = ctypes.create_unicode_buffer(32768)
        length = get_short(str(long_file), buffer, len(buffer))
        if not length or buffer.value == str(long_file):
            self.skipTest("WINDOWS_8DOT3_UNAVAILABLE")
        short_identity = self.boundary.path_identity(buffer.value)
        long_identity = self.boundary.path_identity(long_file)
        self.assertEqual(short_identity, long_identity)
        self.assertNotIn("~", long_identity.canonical_path)

    def test_windows_short_alias_cannot_bypass_hermes_home_exclusion(self) -> None:
        if os.name != "nt":
            return
        long_home = self.root / ("hermes-private-home-" + "h" * 40)
        inside = long_home / "inside"
        inside.mkdir(parents=True)
        get_short = ctypes.windll.kernel32.GetShortPathNameW
        get_short.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        get_short.restype = ctypes.c_uint32
        buffer = ctypes.create_unicode_buffer(32768)
        length = get_short(str(long_home), buffer, len(buffer))
        if not length or Path(buffer.value) == long_home:
            self.skipTest("WINDOWS_8DOT3_UNAVAILABLE")
        boundary = path_boundary.PathBoundary(long_home)
        with self.assertRaises(path_boundary.ProjectError) as existing_context:
            boundary.validate_project_directory(Path(buffer.value) / "inside")
        self.assertEqual(existing_context.exception.code, "invalid_project")
        with self.assertRaises(path_boundary.ProjectError) as missing_context:
            boundary.path_identity(
                Path(buffer.value) / "missing-child",
                allow_missing_leaf=True,
            )
        self.assertEqual(missing_context.exception.code, "invalid_project")

    def test_windows_long_path_equivalent_canonical_identity(self) -> None:
        if os.name != "nt":
            return
        parts = ["segment-" + ("a" * 40) for _ in range(6)]
        long_directory = self.projects.joinpath(*parts)
        try:
            long_directory.mkdir(parents=True)
        except OSError as exc:
            self.skipTest(f"WINDOWS_LONG_PATH_UNAVAILABLE:{getattr(exc, 'winerror', exc.errno)}")
        identity = self.boundary.path_identity(long_directory)
        self.assertGreater(len(str(long_directory)), 240)
        self.assertEqual(identity, self.boundary.path_identity(str(long_directory)))

    def test_file_identity_change_is_detected_before_use(self) -> None:
        directory = self._make_project()
        old = directory / "project.json"
        identity = self.boundary.pin_file(old)
        replacement = directory / "replacement.json"
        old.unlink()
        replacement.write_text("replacement", encoding="utf-8")
        replacement.replace(old)
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.boundary.revalidate_file(old, identity)
        self.assertEqual(context.exception.code, "project_unavailable")

    def test_lock_collision_is_process_safe_and_named(self) -> None:
        directory = self._make_project()
        lock = self.boundary.project_lock(directory)
        try:
            self.assertTrue(lock.acquire())
            self.assertTrue(lock.name.startswith("Local\\HermesFilmSuite-"))
        finally:
            lock.close()

    def test_named_lock_nonblocking_acquires_preexisting_unowned_mutex(self) -> None:
        if os.name != "nt":
            return
        name = "Local\\HermesFilmSuite-Test-" + uuid.uuid4().hex
        first = path_boundary.NamedProjectLock(name)
        second = None
        try:
            first.acquire()
            second = path_boundary.NamedProjectLock(name)
            first.release()
            real_wait = path_boundary._WaitForSingleObject
            with mock.patch.object(path_boundary, "_WaitForSingleObject", side_effect=real_wait) as wait:
                self.assertTrue(second.acquire(blocking=False))
            wait.assert_called_once_with(second._handle, 0)
        finally:
            first.close()
            if second is not None:
                second.close()

    def test_named_lock_nonblocking_busy_is_proven_by_a_held_child_process(self) -> None:
        if os.name != "nt":
            return
        name = "Local\\HermesFilmSuite-Test-" + uuid.uuid4().hex
        ready = multiprocessing.Event()
        release = multiprocessing.Event()
        holder = multiprocessing.Process(target=_hold_named_mutex, args=(name, ready, release))
        contender = path_boundary.NamedProjectLock(name)
        holder.start()
        try:
            self.assertTrue(ready.wait(90), "child did not acquire named mutex")
            with self.assertRaises(path_boundary.ProjectError) as context:
                contender.acquire(blocking=False)
            self.assertEqual(context.exception.code, "project_unavailable")
        finally:
            contender.close()
            release.set()
            holder.join(60)
            if holder.is_alive():
                holder.terminate()
                holder.join(60)
        self.assertEqual(holder.exitcode, 0)

    def test_root_and_approved_root_revalidation_reject_rebind(self) -> None:
        approved = self.root / "approved"
        approved.mkdir()
        source = approved / "input.png"
        source.write_bytes(b"image")
        root_identity = self.boundary.pin_directory(approved)
        input_identity = self.boundary.pin_file(source)
        moved = self.root / "moved"
        approved.rename(moved)
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.revalidate_directory(approved, root_identity)
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.revalidate_file(source, input_identity)

    def test_pinned_media_reads_the_pinned_object_after_path_rebind_and_closes(self) -> None:
        directory = self._make_project()
        media_path = directory / "still.png"
        media_path.write_bytes(b"original")
        pinned = self.boundary.pin_local_media(media_path, approved_roots=(directory,), field="input_image")
        self.assertNotIn("_handle", getattr(pinned, "__slots__", ()))
        self.assertNotIn("_identity", getattr(pinned, "__slots__", ()))
        self.assertFalse(hasattr(pinned, "_handle"))
        self.assertFalse(hasattr(pinned, "_identity"))
        moved = directory / "moved.png"
        if os.name == "nt":
            with self.assertRaises(PermissionError):
                media_path.rename(moved)
        else:
            media_path.rename(moved)
            media_path.write_bytes(b"replacement")
        self.assertEqual(self.boundary.consume_pinned_media(pinned, max_bytes=100), b"original")
        self.assertEqual(self.boundary.open_pinned_count, 0)

    def test_forgetting_pinned_media_closes_handle_before_rename_and_delete(self) -> None:
        directory = self._make_project("forgotten-media")
        media_path = directory / "still.png"
        moved = directory / "moved.png"
        media_path.write_bytes(b"original")
        real_close = path_boundary._NativeHandle.close
        close_calls: list[object] = []

        def record_close(handle: object) -> None:
            close_calls.append(handle)
            real_close(handle)  # type: ignore[arg-type]

        with mock.patch.object(
            path_boundary._NativeHandle,
            "close",
            autospec=True,
            side_effect=record_close,
        ):
            pinned = self.boundary.pin_local_media(
                media_path, approved_roots=(directory,), field="input_image"
            )
            leaked_handle = next(iter(self.boundary._leases.values())).handle
            self.addCleanup(leaked_handle.close)
            calls_after_pin = len(close_calls)
            del pinned
            gc.collect()
            self.assertGreater(len(close_calls), calls_after_pin)
            self.assertEqual(self.boundary.open_pinned_count, 0)
            media_path.rename(moved)
            moved.unlink()

    def test_local_media_pin_requires_nonempty_approved_roots_before_media_open(self) -> None:
        directory = self._make_project("requires-root")
        media_path = directory / "still.png"
        media_path.write_bytes(b"image")
        self.addCleanup(self.boundary.abort_all_pinned_media)
        real_open = path_boundary._open_existing
        media_open_calls: list[bool] = []
        opened_handles: list[object] = []

        def record_open(*args: object, **kwargs: object):
            is_media = bool(kwargs.get("media", False))
            media_open_calls.append(is_media)
            result = real_open(*args, **kwargs)  # type: ignore[arg-type]
            if is_media:
                opened_handles.append(result[0])
            return result

        self.addCleanup(lambda: [handle.close() for handle in opened_handles])

        with mock.patch.object(path_boundary, "_open_existing", side_effect=record_open):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.boundary.pin_local_media(media_path, approved_roots=())
        self.assertIn(context.exception.code, {"invalid_project", "invalid_request"})
        self.assertNotIn(True, media_open_calls)
        self.assertEqual(self.boundary.open_pinned_count, 0)

    def test_pinned_media_has_only_safe_metadata_and_no_reachable_lease_authority(self) -> None:
        directory = self._make_project("opaque-media")
        media_path = directory / "still.png"
        media_path.write_bytes(b"original")
        pinned = self.boundary.pin_local_media(media_path, approved_roots=(directory,), field="input_image")
        self.addCleanup(self.boundary.abort_all_pinned_media)

        self.assertEqual(
            set(path_boundary.PinnedMedia.__slots__),
            {"field", "index", "canonical_identity", "size", "safe_suffix", "__weakref__"},
        )
        with self.assertRaises(TypeError):
            vars(pinned)
        self.assertFalse(hasattr(pinned, "_boundary"))
        self.assertFalse(hasattr(pinned, "_lease_token"))
        self.assertFalse(hasattr(pinned, "_handle"))
        self.assertFalse(hasattr(pinned, "_identity"))
        self.assertFalse(hasattr(pinned, "consume"))
        self.assertFalse(hasattr(pinned, "abort"))

        forbidden = (path_boundary.PathBoundary, path_boundary._LeaseRecord, path_boundary._NativeHandle)
        seen: set[int] = set()

        def assert_no_authority(value: object, depth: int = 0) -> None:
            if id(value) in seen:
                return
            seen.add(id(value))
            self.assertFalse(isinstance(value, forbidden))
            if depth >= 3 or isinstance(value, (str, bytes, int, float, bool, type(None), type, ModuleType)):
                return
            for referent in gc.get_referents(value):
                assert_no_authority(referent, depth + 1)

        assert_no_authority(pinned)
        self.boundary.abort_pinned_media(pinned)
        self.boundary.abort_pinned_media(pinned)
        self.assertEqual(self.boundary.open_pinned_count, 0)

    def test_batch_pin_failure_aborts_all_prior_batch_leases(self) -> None:
        directory = self._make_project()
        valid = directory / "valid.png"
        valid.write_bytes(b"image")
        missing = directory / "missing.png"
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.pin_local_media(
                [valid, missing], approved_roots=(directory,), field="input_images"
            )
        self.assertEqual(self.boundary.open_pinned_count, 0)
        self.boundary.abort_all_pinned_media()
        self.assertEqual(self.boundary.open_pinned_count, 0)

    def test_path_boundary_first_call_publishes_profile_key_before_validation(self) -> None:
        directory = self._make_project()
        key_path = self.hermes_home / "plugin-data" / "film-suite" / "path-identity.key"
        self.assertFalse(key_path.exists())
        self.boundary.validate_project_directory(directory)
        self.assertTrue(key_path.is_file())
        self.assertEqual(len(key_path.read_bytes()), 32)

    def test_profile_key_parent_flush_failure_leaves_no_final_key(self) -> None:
        key_path = self.hermes_home / "plugin-data" / "film-suite" / "path-identity.key"
        with mock.patch.object(path_boundary, "_fsync_parent", side_effect=OSError("flush failed")):
            with self.assertRaises(path_boundary.ProjectError) as context:
                path_boundary.profile_identity_key(hermes_home=self.hermes_home)
        self.assertEqual(context.exception.code, "private_state_unavailable")
        self.assertFalse(key_path.exists())

    def test_profile_key_project_flush_error_rolls_back_and_flushes_parent(self) -> None:
        key_path = self.hermes_home / "plugin-data" / "film-suite" / "path-identity.key"
        with mock.patch.object(
            path_boundary,
            "_fsync_parent",
            side_effect=[path_boundary.ProjectError("project_io_failed"), None],
        ) as flush_parent:
            with self.assertRaises(path_boundary.ProjectError) as context:
                path_boundary.profile_identity_key(hermes_home=self.hermes_home)
        self.assertEqual(context.exception.code, "private_state_unavailable")
        self.assertFalse(key_path.exists())
        self.assertEqual(flush_parent.call_count, 2)

    def test_windows_parent_flush_success_uses_checked_writable_directory_handle(self) -> None:
        if os.name != "nt":
            return
        directory = self.root / "flush-parent"
        directory.mkdir()
        calls: list[tuple[object, ...]] = []
        real_create = path_boundary._CreateFileW

        def recording_create(*args: object) -> object:
            calls.append(args)
            return real_create(*args)

        with mock.patch.object(path_boundary, "_CreateFileW", side_effect=recording_create):
            path_boundary._fsync_parent(directory)

        durability_calls = [call for call in calls if int(call[1]) & path_boundary._GENERIC_WRITE]
        self.assertEqual(len(durability_calls), 1)
        durability_call = durability_calls[0]
        desired_access = int(durability_call[1])
        share_mode = int(durability_call[2])
        creation_disposition = int(durability_call[4])
        flags = int(durability_call[5])
        self.assertTrue(desired_access & path_boundary._GENERIC_WRITE)
        self.assertEqual(
            share_mode,
            path_boundary._FILE_SHARE_READ
            | path_boundary._FILE_SHARE_WRITE
            | path_boundary._FILE_SHARE_DELETE,
        )
        self.assertEqual(creation_disposition, path_boundary._OPEN_EXISTING)
        self.assertEqual(
            flags,
            path_boundary._FILE_FLAG_BACKUP_SEMANTICS | path_boundary._FILE_FLAG_OPEN_REPARSE_POINT,
        )

    def test_windows_parent_createfile_failure_is_checked_and_fails_closed(self) -> None:
        if os.name != "nt":
            return
        directory = self.root / "createfile-failure"
        directory.mkdir()
        calls: list[tuple[object, ...]] = []
        closed: list[object] = []
        real_create = path_boundary._CreateFileW
        real_close = path_boundary._CloseHandle

        def failing_create(*args: object) -> object:
            calls.append(args)
            if int(args[1]) & path_boundary._GENERIC_WRITE:
                ctypes.set_last_error(5)
                return path_boundary._INVALID_HANDLE_VALUE
            return real_create(*args)

        def recording_close(raw: object) -> object:
            closed.append(raw)
            return real_close(raw)

        with mock.patch.object(path_boundary, "_CreateFileW", side_effect=failing_create):
            with mock.patch.object(path_boundary, "_CloseHandle", side_effect=recording_close):
                with self.assertRaises(path_boundary.ProjectError) as context:
                    path_boundary._fsync_parent(directory)
        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertEqual(len([call for call in calls if int(call[1]) & path_boundary._GENERIC_WRITE]), 1)
        self.assertGreaterEqual(len(closed), 1)

    def test_windows_parent_flush_failure_closes_handle_and_fails_closed(self) -> None:
        if os.name != "nt":
            return
        directory = self.root / "flush-parent-failure"
        directory.mkdir()
        closed: list[object] = []
        durability_handles: list[object] = []
        real_create = path_boundary._CreateFileW
        real_close = path_boundary._CloseHandle

        def recording_create(*args: object) -> object:
            raw = real_create(*args)
            if int(args[1]) & path_boundary._GENERIC_WRITE:
                durability_handles.append(raw)
            return raw

        def recording_close(raw: object) -> object:
            closed.append(raw)
            return real_close(raw)

        with mock.patch.object(path_boundary, "_CreateFileW", side_effect=recording_create):
            with mock.patch.object(path_boundary, "_FlushFileBuffers", return_value=False):
                with mock.patch.object(path_boundary, "_CloseHandle", side_effect=recording_close):
                    with self.assertRaises(path_boundary.ProjectError) as context:
                        path_boundary._fsync_parent(directory)
        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertEqual(len(durability_handles), 1)
        self.assertIn(durability_handles[0], closed)
        self.assertNotEqual(durability_handles[0], path_boundary._INVALID_HANDLE_VALUE)

    def test_project_manifest_duplicate_keys_are_invalid(self) -> None:
        directory = self.projects / "duplicate-project"
        directory.mkdir()
        manifest = json.dumps(self._manifest())[:-1]
        (directory / "project.json").write_text(
            manifest + ',"name":"duplicate"}', encoding="utf-8"
        )
        with self.assertRaises(path_boundary.ProjectError) as context:
            project_store.read_project(directory, hermes_home=self.hermes_home)
        self.assertEqual(context.exception.code, "invalid_project")

    def test_manifest_name_rejects_all_cc_controls_but_allows_format_characters(self) -> None:
        for code_point in (0x80, 0x9F, 0xD800):
            with self.subTest(code_point=code_point):
                with self.assertRaises(path_boundary.ProjectError):
                    project_store._validate_name("name" + chr(code_point))
        escaped_surrogate = json.loads('"name' + chr(92) + 'uD800"')
        with self.assertRaises(path_boundary.ProjectError):
            project_store._validate_name(escaped_surrogate)
        self.assertEqual(project_store._validate_name("name" + chr(0x200B)), "name" + chr(0x200B))

    def test_ensure_private_node_rejects_existing_type_mismatch_before_mutation(self) -> None:
        existing_file = self.root / "private-file"
        existing_file.write_bytes(b"keep")
        if os.name != "nt":
            os.chmod(existing_file, 0o644)
        file_mode = stat.S_IMODE(existing_file.stat().st_mode)
        try:
            path_boundary.ensure_private_node(existing_file, directory=True)
        except path_boundary.ProjectError as file_error:
            self.assertEqual(file_error.code, "private_state_unavailable")
        except Exception as exc:
            self.fail(f"file type mismatch leaked {type(exc).__name__}: {exc}")
        else:
            self.fail("file type mismatch was accepted")
        self.assertEqual(stat.S_IMODE(existing_file.stat().st_mode), file_mode)

        existing_directory = self.root / "private-directory"
        existing_directory.mkdir()
        if os.name != "nt":
            os.chmod(existing_directory, 0o755)
            directory_mode = stat.S_IMODE(existing_directory.stat().st_mode)
            before_acl = None
        else:
            directory_mode = None
            before_acl = path_boundary._inspect_private_windows_acl(existing_directory)
        try:
            path_boundary.ensure_private_node(existing_directory, directory=False)
        except path_boundary.ProjectError as directory_error:
            self.assertEqual(directory_error.code, "private_state_unavailable")
        except Exception as exc:
            self.fail(f"directory type mismatch leaked {type(exc).__name__}: {exc}")
        else:
            self.fail("directory type mismatch was accepted")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(existing_directory.stat().st_mode), directory_mode)
        else:
            self.assertEqual(path_boundary._inspect_private_windows_acl(existing_directory), before_acl)

    def test_windows_private_acl_set_is_idempotent_when_already_exact(self) -> None:
        if os.name != "nt":
            return
        directory = self.hermes_home / "acl-already-exact"
        directory.mkdir()
        # The expensive SetNamedSecurityInfo path must not run when the current
        # ACL already matches the exact current-user+SYSTEM protected DACL.  The
        # verifier is the security gate; entering SID construction proves the
        # setter failed to short-circuit.
        with mock.patch.object(path_boundary, "_verify_private_windows_acl", return_value=True) as verify:
            with mock.patch.object(
                path_boundary,
                "_current_user_sid_string",
                side_effect=AssertionError("valid ACL must not be rewritten"),
            ) as sid:
                path_boundary._set_private_windows_acl(directory, directory=True)
        self.assertEqual(verify.call_count, 2, "fast path must include the final fail-closed ACL verification")
        self.assertTrue(all(call.args == (directory,) for call in verify.call_args_list))
        sid.assert_not_called()

        file_path = self.hermes_home / "acl-exact-file"
        path_boundary.ensure_private_node(file_path, directory=False)
        before = path_boundary._inspect_private_windows_acl(file_path)
        with self.assertRaises(path_boundary.ProjectError) as wrong_type:
            path_boundary._set_private_windows_acl(file_path, directory=True)
        self.assertEqual(wrong_type.exception.code, "private_state_unavailable")
        self.assertEqual(path_boundary._inspect_private_windows_acl(file_path), before)

    def test_windows_identity_key_protects_the_home_and_leaves_what_others_keep_below_it(self) -> None:
        if os.name != "nt":
            return
        users = "S-1-5-32-545"  # stands for any right the home passed on before Continuo came
        home = self.root / "fresh-home"
        home.mkdir()
        subprocess.run(["icacls", str(home), "/grant", f"*{users}:(OI)(CI)R", "/Q"], check=True, capture_output=True, timeout=30)
        data = path_boundary._unprepared_profile_paths(home)[1]
        page, other, own = home / "desktop-plugins" / "one" / "plugin.js", home / "plugin-data" / "other" / "keep.bin", data / "old.bin"
        for file in (page, other, own):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b"keep")
        before = {file: path_boundary._inspect_private_windows_acl(file) for file in (page, other, own)}
        for snapshot in before.values():
            self.assertIn(users, {ace["sid"] for ace in snapshot["aces"]})

        key = path_boundary.profile_identity_key(home)

        for folder in (home, home / "plugin-data", data):
            self.assertTrue(path_boundary._verify_private_windows_acl(folder), folder.name)
        # Rewriting every file below the home takes seconds in a real one, and Hermes takes the change of a plugin's file for
        # an update and loads the page again under the artist's first click.
        for file in (page, other):
            self.assertEqual(path_boundary._inspect_private_windows_acl(file), before[file], file.name)
        # Continuo's own folder still passes its rights on to what it already held.
        self.assertNotIn(users, {ace["sid"] for ace in path_boundary._inspect_private_windows_acl(own)["aces"]})
        with mock.patch.object(path_boundary, "_SetNamedSecurityInfoW", side_effect=AssertionError("already private")), \
             mock.patch.object(path_boundary, "_SetFileSecurityW", side_effect=AssertionError("already private")):
            self.assertEqual(path_boundary.profile_identity_key(home), key)

    def test_windows_private_acl_matrix_is_exact_and_effective(self) -> None:
        if os.name != "nt":
            return
        directory = self.hermes_home / "acl-directory"
        file_path = directory / "acl-file.bin"
        path_boundary.ensure_private_node(directory, directory=True)
        path_boundary.ensure_private_node(file_path, directory=False)

        user_sid = path_boundary._current_user_sid_string()
        expected_sids = {user_sid, path_boundary._SYSTEM_SID}
        directory_snapshot = path_boundary._inspect_private_windows_acl(directory)
        file_snapshot = path_boundary._inspect_private_windows_acl(file_path)
        self.assertEqual(directory_snapshot["owner_sid"], user_sid)
        self.assertEqual(file_snapshot["owner_sid"], user_sid)
        self.assertTrue(directory_snapshot["dacl_protected"])
        self.assertTrue(file_snapshot["dacl_protected"])
        self.assertEqual(len(directory_snapshot["aces"]), len(expected_sids))
        self.assertEqual(len(file_snapshot["aces"]), len(expected_sids))
        self.assertTrue(
            all(ace["type"] == path_boundary._ACCESS_ALLOWED_ACE_TYPE for ace in directory_snapshot["aces"])
        )
        self.assertTrue(
            all(ace["type"] == path_boundary._ACCESS_ALLOWED_ACE_TYPE for ace in file_snapshot["aces"])
        )
        self.assertEqual(
            {
                (ace["type"], ace["sid"], ace["mask"])
                for ace in directory_snapshot["aces"]
            },
            {
                (path_boundary._ACCESS_ALLOWED_ACE_TYPE, sid, path_boundary._FILE_ALL_ACCESS)
                for sid in expected_sids
            },
        )
        self.assertEqual(
            {
                (ace["type"], ace["sid"], ace["mask"])
                for ace in file_snapshot["aces"]
            },
            {
                (path_boundary._ACCESS_ALLOWED_ACE_TYPE, sid, path_boundary._FILE_ALL_ACCESS)
                for sid in expected_sids
            },
        )
        self.assertEqual(
            {ace["flags"] for ace in directory_snapshot["aces"]},
            {0x01 | 0x02},  # OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE
        )
        self.assertEqual({ace["flags"] for ace in file_snapshot["aces"]}, {0})
        self.assertTrue(all(ace["flags"] & 0x10 == 0 for ace in directory_snapshot["aces"]))
        self.assertTrue(all(ace["flags"] & 0x10 == 0 for ace in file_snapshot["aces"]))

        child_directory = directory / "child-directory"
        child_file = child_directory / "child-file.bin"
        child_directory.mkdir()
        child_file.write_bytes(b"child")
        self.assertIn(child_directory, tuple(directory.iterdir()))
        self.assertEqual(child_file.read_bytes(), b"child")
        child_file.write_bytes(b"updated")
        self.assertEqual(child_file.read_bytes(), b"updated")
        child_file.unlink()
        child_directory.rmdir()
        file_path.write_bytes(b"initial")
        self.assertEqual(file_path.read_bytes(), b"initial")
        file_path.write_bytes(b"rewritten")
        self.assertEqual(file_path.read_bytes(), b"rewritten")
        file_path.unlink()
        self.assertFalse(file_path.exists())

    def test_windows_private_acl_extra_allow_and_missing_protection_fail_closed(self) -> None:
        if os.name != "nt":
            return
        key_path = self.hermes_home / "acl-key.bin"
        path_boundary.ensure_private_node(key_path, directory=False)

        grant = subprocess.run(
            ["icacls.exe", str(key_path), "/grant", "*S-1-5-32-545:R"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(grant.returncode, 0)
        try:
            with self.assertRaises(path_boundary.ProjectError):
                path_boundary._require_private_windows_acl(key_path)
        finally:
            path_boundary._set_private_windows_acl(key_path)
        self.assertTrue(
            path_boundary._verify_private_windows_acl(key_path),
            "setter must repair an extra-allow ACL after the fast pre-check returns false",
        )

        inherit = subprocess.run(
            ["icacls.exe", str(key_path), "/inheritance:e"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(inherit.returncode, 0)
        try:
            with self.assertRaises(path_boundary.ProjectError):
                path_boundary._require_private_windows_acl(key_path)
        finally:
            path_boundary._set_private_windows_acl(key_path)
        self.assertTrue(
            path_boundary._verify_private_windows_acl(key_path),
            "setter must repair inherited ACLs after the fast pre-check returns false",
        )

    def test_pinned_media_detects_identity_and_size_changes_and_closes_on_abort(self) -> None:
        directory = self._make_project()
        media_path = directory / "clip.mp4"
        media_path.write_bytes(b"video")
        pinned = self.boundary.pin_local_media(media_path, approved_roots=(directory,), field="input_video")
        if os.name == "nt":
            with self.assertRaises(PermissionError):
                media_path.open("ab")
            self.boundary.abort_pinned_media(pinned)
            return
        with media_path.open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.consume_pinned_media(pinned, max_bytes=100)
        self.assertEqual(self.boundary.open_pinned_count, 0)
        second = self.boundary.pin_local_media(media_path, approved_roots=(directory,), field="input_video")
        self.boundary.abort_pinned_media(second)
        self.assertEqual(self.boundary.open_pinned_count, 0)

    def test_pinned_media_size_limits_and_ten_input_limit(self) -> None:
        directory = self._make_project()
        image = directory / "image.png"
        image.write_bytes(b"x")
        video = directory / "video.mp4"
        video.write_bytes(b"x")
        image_pin = self.boundary.pin_local_media(image, approved_roots=(directory,), field="input_image")
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.consume_pinned_media(image_pin, max_bytes=10 * 1024 * 1024 + 1)
        self.assertEqual(self.boundary.open_pinned_count, 0)
        video_pin = self.boundary.pin_local_media(video, approved_roots=(directory,), field="input_video")
        self.assertEqual(self.boundary.media_limit(video_pin), 50 * 1024 * 1024)
        self.boundary.abort_pinned_media(video_pin)
        pins = self.boundary.pin_local_media(
            [image] * 10, approved_roots=(directory,), field="input_images"
        )
        self.assertEqual(len(pins), 10)
        for pin in pins:
            self.boundary.abort_pinned_media(pin)
        with self.assertRaises(path_boundary.ProjectError):
            self.boundary.pin_local_media([image] * 11, approved_roots=(directory,), field="input_images")

    def test_pinned_media_exception_closes_all_remaining_handles(self) -> None:
        directory = self._make_project()
        paths = []
        for index in range(3):
            item = directory / f"image-{index}.png"
            item.write_bytes(b"x")
            paths.append(item)
        pins = self.boundary.pin_local_media(paths, approved_roots=(directory,), field="input_images")
        with mock.patch.object(self.boundary, "_read_pinned", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                self.boundary.consume_pinned_media(pins[0], max_bytes=100)
        for pin in pins:
            self.boundary.abort_pinned_media(pin)
        self.assertEqual(self.boundary.open_pinned_count, 0)

    def test_profile_identity_key_is_exactly_32_bytes_and_stable(self) -> None:
        first = path_boundary.profile_identity_key(hermes_home=self.hermes_home)
        second = path_boundary.profile_identity_key(hermes_home=self.hermes_home)
        self.assertEqual(len(first), 32)
        self.assertEqual(first, second)
        key_path = self.hermes_home / "plugin-data" / "film-suite" / "path-identity.key"
        if os.name != "nt":
            self.assertEqual(key_path.stat().st_mode & 0o777, 0o600)

    def test_profile_identity_key_rejects_arbitrary_path_override(self) -> None:
        outside = self.root / "outside.key"
        with self.assertRaises(TypeError):
            path_boundary.profile_identity_key(path=outside)
        self.assertFalse(outside.exists())

    def test_profile_identity_key_rejects_corrupt_or_reparse_file(self) -> None:
        path_boundary.profile_identity_key(hermes_home=self.hermes_home)
        key_path = self.hermes_home / "plugin-data" / "film-suite" / "path-identity.key"
        key_path.write_bytes(b"bad")
        with self.assertRaises(path_boundary.ProjectError) as corrupt:
            path_boundary.profile_identity_key(hermes_home=self.hermes_home)
        self.assertEqual(corrupt.exception.code, "private_state_unavailable")
        key_path.unlink()
        outside = self.root / "outside.key"
        outside.write_bytes(b"x" * 32)
        if not _try_symlink(key_path, outside):
            self.assertEqual(len(path_boundary.profile_identity_key(hermes_home=self.hermes_home)), 32)
        else:
            with self.assertRaises(path_boundary.ProjectError):
                path_boundary.profile_identity_key(hermes_home=self.hermes_home)

    def test_profile_identity_key_two_process_no_replace_race_returns_one_key(self) -> None:
        home = self.root / "race-home"
        home.mkdir()
        barrier = self.root / "race-barrier"
        barrier.mkdir()
        module_path = Path(path_boundary.__file__).resolve()
        script = """
import importlib.util
import os
import sys
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location("race", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules["race"] = module
spec.loader.exec_module(module)
barrier = Path(sys.argv[3])
ready = barrier / ("ready-" + sys.argv[4])
fd = os.open(str(ready), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
os.close(fd)
start = barrier / "start"
deadline = time.monotonic() + 90
while not start.exists():
    if time.monotonic() >= deadline:
        raise RuntimeError("shared race barrier timed out")
    time.sleep(0.01)
print(module.profile_identity_key(hermes_home=sys.argv[2]).hex(), flush=True)
"""
        processes: list[subprocess.Popen[bytes]] = []
        tokens = [uuid.uuid4().hex, uuid.uuid4().hex]
        results: list[str] = []
        try:
            for token in tokens:
                processes.append(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            script,
                            str(module_path),
                            str(home),
                            str(barrier),
                            token,
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=False,
                    )
                )
            deadline = time.monotonic() + 90
            ready_markers = [barrier / ("ready-" + token) for token in tokens]
            while not all(marker.is_file() for marker in ready_markers):
                if time.monotonic() >= deadline:
                    self.fail("children did not publish both ready markers")
                time.sleep(0.01)
            start = barrier / "start"
            fd = os.open(str(start), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, b"start")
            finally:
                os.close(fd)

            for process in processes:
                try:
                    stdout, stderr = process.communicate(timeout=90)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate(timeout=30)
                    self.fail("race child timed out: " + stderr.decode("utf-8", "replace"))
                self.assertEqual(process.returncode, 0, stderr.decode("utf-8", "replace"))
                results.append(stdout.decode("ascii").strip())
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                if process.poll() is None:
                    process.wait(timeout=30)
        self.assertEqual(len(results[0]), 64)
        self.assertEqual(results[0], results[1])
        data_dir = home / "plugin-data" / "film-suite"
        self.assertEqual(list(data_dir.glob("path-identity.key")), [data_dir / "path-identity.key"])
        self.assertEqual((data_dir / "path-identity.key").read_bytes().hex(), results[0])
        self.assertEqual(list(data_dir.glob(".path-identity.*.tmp")), [])


class ProjectWriteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.hermes_home = self.root / "hermes-home"
        self.hermes_home.mkdir()
        self.projects = self.root / "projects"
        self.projects.mkdir()
        self.directory = self.projects / "created"
        self.directory.mkdir()
        self.store = project_store.ProjectStore(hermes_home=self.hermes_home)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_create_project_uses_exact_renderer_state_allowlist_and_flux_mapping(self) -> None:
        result = self.store.create_project(self.directory, "Project A")
        state = result["shoot"]["state"]
        self.assertEqual(len(state), 33)
        self.assertEqual(
            set(state),
            {
                "mode", "aspectRatio", "durationText", "audio", "grounding", "outputFolder",
                "filename", "prompt", "seed", "version", "image", "video", "parent",
                "approvedRoots", "mediaAudit", "musicTrack", "musicSelection", "keyframes",
                "jobs", "pending", "outgoing", "lastSubmitAt", "sequence",
                "selectedProviderId", "selectedTargetId", "heldQueue", "queueSchemaVersion",
                "drafts", "h3Prompt", "h3Duration", "h3Seed", "h3Aspect", "h3Megapixels",
            },
        )
        # Lane w11-fixb item 4 (M-198): a new project never defaults to the paid FLUX target; it names the first
        # local catalog target (the page's M-18 rule, defaultGenerationTarget: the local provider's Frames target).
        self.assertEqual(state["selectedProviderId"], "comfyui-local")
        self.assertEqual(state["selectedTargetId"], "minimax-h3-frames-v1")
        self.assertEqual(project_store._default_generation_target(), ("comfyui-local", "minimax-h3-frames-v1"))
        project_id = result["project"]["project_id"]
        revision = result["shoot"]["revision"]
        for mode, target in (
            ("text_to_video", "text-to-video"),
            ("image_to_video", "image-to-video"),
            ("keyframes_to_video", "keyframes-to-video"),
            ("video_continuation", "video-continuation"),
        ):
            with self.subTest(mode=mode):
                candidate = dict(state)
                candidate["mode"] = mode
                # The FLUX mode mapping stays enforced for a project that chose FLUX (M-198 changed only the default).
                candidate["selectedProviderId"] = "flux3-managed"
                candidate["selectedTargetId"] = target
                result = self.store.write_shoot_state(
                    self.directory,
                    project_id=project_id,
                    expected_revision=revision,
                    state=candidate,
                )
                self.assertEqual(result["state"]["selectedTargetId"], target)
                self.assertEqual(project_store._FLUX_TARGET_BY_MODE[mode], target)
                state = candidate
                revision += 1
        opened = self.store.read_shoot_state(self.directory)
        self.assertEqual(opened["state"], state)

    def test_create_project_matches_every_renderer_write_default(self) -> None:
        state = self.store.create_project(self.directory, "Project A")["shoot"]["state"]
        expected = {
            "mode": "text_to_video",
            "aspectRatio": "auto",
            "durationText": "",
            "audio": True,
            "grounding": True,
            "outputFolder": "",
            "filename": "",
            "prompt": "",
            "seed": "",
            "version": "",
            "image": "",
            "video": "",
            "parent": None,
            "approvedRoots": [],
            "mediaAudit": [],
            "musicTrack": "",
            "musicSelection": None,
            "jobs": [],
            "pending": [],
            "outgoing": None,
            "lastSubmitAt": 0,
            "sequence": 1,
            "selectedProviderId": "comfyui-local",
            "selectedTargetId": "minimax-h3-frames-v1",
            "heldQueue": [],
            "queueSchemaVersion": 2,
            "drafts": {},
            "h3Prompt": "",
            "h3Duration": 5,
            "h3Seed": "",
            "h3Aspect": "",
            "h3Megapixels": "",
        }
        self.assertEqual({key: state[key] for key in expected}, expected)
        self.assertEqual(len(state["keyframes"]), 1)
        self.assertEqual(set(state["keyframes"][0]), {"id", "source", "frame", "fit"})
        self.assertIsInstance(state["keyframes"][0]["id"], str)
        self.assertTrue(state["keyframes"][0]["id"])
        self.assertEqual(state["keyframes"][0]["source"], "")
        self.assertEqual(state["keyframes"][0]["frame"], 0)
        self.assertEqual(state["keyframes"][0]["fit"], "original")

    def test_create_project_rejects_explicit_nonlist_roots_without_mutation(self) -> None:
        invalid_values = ("", False, 0, b"", (), {})
        for index, invalid in enumerate(invalid_values):
            with self.subTest(value_type=type(invalid).__name__):
                directory = self.projects / f"invalid-roots-{index}"
                directory.mkdir()
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.store.create_project(directory, "Project A", approved_roots=invalid)  # type: ignore[arg-type]
                self.assertEqual(context.exception.code, "invalid_project")
                self.assertEqual(tuple(directory.iterdir()), ())

        roots = [str(self.root / "approved")]
        Path(roots[0]).mkdir()
        original = list(roots)
        directory = self.projects / "valid-roots"
        directory.mkdir()
        self.store.create_project(directory, "Project A", approved_roots=roots)
        self.assertEqual(roots, original)

    def test_public_read_and_write_reject_python_digit_limit_without_mutation(self) -> None:
        created = self._create_for_write()
        state_path = self._state_path()
        raw = state_path.read_bytes()
        marker = b'"lastSubmitAt":0'
        self.assertIn(marker, raw)
        malformed = raw.replace(marker, b'"lastSubmitAt":' + b"9" * 5000, 1)
        state_path.write_bytes(malformed)
        before = state_path.read_bytes()

        with self.assertRaises(path_boundary.ProjectError) as read_context:
            self.store.read_shoot_state(self.directory, project_id=created["project"]["project_id"])
        self.assertEqual(read_context.exception.code, "invalid_project")
        self.assertEqual(state_path.read_bytes(), before)

        with self.assertRaises(path_boundary.ProjectError) as write_context:
            self.store.write_shoot_state(
                self.directory,
                project_id=created["project"]["project_id"],
                expected_revision=1,
                state=created["shoot"]["state"],
            )
        self.assertEqual(write_context.exception.code, "invalid_project")
        self.assertEqual(state_path.read_bytes(), before)

    def test_public_write_rejects_unrepresentable_finite_integer_without_mutation(self) -> None:
        created = self._create_for_write()
        state_path = self._state_path()
        before = state_path.read_bytes()
        candidate = dict(created["shoot"]["state"])
        candidate["lastSubmitAt"] = 10**1000

        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.write_shoot_state(
                self.directory,
                project_id=created["project"]["project_id"],
                expected_revision=1,
                state=candidate,
            )

        self.assertEqual(context.exception.code, "invalid_project")
        self.assertEqual(state_path.read_bytes(), before)

    def test_persisted_json_valid_large_finite_integer_is_invalid_project_without_mutation(self) -> None:
        created = self._create_for_write()
        state_path = self._state_path()
        raw = state_path.read_bytes()
        marker = b'"lastSubmitAt":0'
        self.assertIn(marker, raw)
        malformed = raw.replace(marker, b'"lastSubmitAt":' + b"9" * 4300, 1)
        state_path.write_bytes(malformed)
        before = state_path.read_bytes()

        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.read_shoot_state(
                self.directory,
                project_id=created["project"]["project_id"],
            )

        self.assertEqual(context.exception.code, "invalid_project")
        self.assertEqual(state_path.read_bytes(), before)

    def test_year_9999_timestamp_overflow_is_stable_and_byte_preserving(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        manifest_path = self.directory / "project.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["updated_at"] = "9999-12-31T23:59:59Z"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        manifest_before = manifest_path.read_bytes()

        with self.assertRaises(path_boundary.ProjectError) as metadata_context:
            self.store.write_metadata(
                self.directory,
                project_id=project_id,
                expected_revision=1,
                name="Timestamp overflow",
                approved_roots=[],
            )
        self.assertEqual(metadata_context.exception.code, "invalid_project")
        self.assertEqual(manifest_path.read_bytes(), manifest_before)

        state_path = self._state_path()
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["updated_at"] = "9999-12-31T23:59:59Z"
        state_path.write_text(json.dumps(state), encoding="utf-8")
        state_before = state_path.read_bytes()
        candidate = dict(created["shoot"]["state"])

        with self.assertRaises(path_boundary.ProjectError) as shoot_context:
            self.store.write_shoot_state(
                self.directory,
                project_id=project_id,
                expected_revision=1,
                state=candidate,
            )
        self.assertEqual(shoot_context.exception.code, "invalid_project")
        self.assertEqual(state_path.read_bytes(), state_before)

    def test_write_metadata_increments_own_revision_and_preserves_identity(self) -> None:
        created = self.store.create_project(self.directory, "Project A")
        project_id = created["project"]["project_id"]
        before = json.loads((self.directory / "project.json").read_text(encoding="utf-8"))
        result = self.store.write_metadata(
            self.directory,
            project_id=project_id,
            expected_revision=1,
            name="Renamed Project",
            approved_roots=[],
        )
        after = json.loads((self.directory / "project.json").read_text(encoding="utf-8"))
        self.assertEqual(result["revision"], 2)
        self.assertEqual(after["revision"], 2)
        self.assertEqual(after["project_id"], project_id)
        self.assertEqual(after["created_at"], before["created_at"])
        self.assertEqual(after["name"], "Renamed Project")
        self.assertNotEqual(after["updated_at"], before["updated_at"])
    def test_stale_metadata_revision_is_rejected_without_replacing_bytes(self) -> None:
        created = self.store.create_project(self.directory, "Project A")
        project_id = created["project"]["project_id"]
        before = (self.directory / "project.json").read_bytes()
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.write_metadata(
                self.directory,
                project_id=project_id,
                expected_revision=0,
                name="Stale",
                approved_roots=[],
            )
        self.assertEqual(context.exception.code, "project_conflict")
        self.assertEqual((self.directory / "project.json").read_bytes(), before)

    def test_write_shoot_state_increments_separate_revision(self) -> None:
        created = self.store.create_project(self.directory, "Project A")
        project_id = created["project"]["project_id"]
        state = dict(created["shoot"]["state"])
        state["prompt"] = "new brief"
        result = self.store.write_shoot_state(
            self.directory,
            project_id=project_id,
            expected_revision=1,
            state=state,
        )
        self.assertEqual(result["revision"], 2)
        self.assertEqual(self.store.read_shoot_state(self.directory)["revision"], 2)
        self.assertEqual(self.store.read_project(self.directory)["revision"], 1)

    _H3_LEGACY_DRAFT_KEYS = {"kind", "prompt", "duration", "seed", "aspect", "megapixels"}
    _H3_V2_IDENTITY = "comfyui-local|minimax-h3-t2v-sampling-v2"
    _H3_V1_IDENTITY = "comfyui-local|minimax-h3-t2v"

    def _h3_legacy_draft(self) -> dict:
        return {"kind": "h3", "prompt": "H3 legacy", "duration": 4, "seed": "13", "aspect": "16:9 (Widescreen)", "megapixels": "1"}

    def test_h3_slice2b_renderer_shaped_state_persists_through_fresh_store_reload(self) -> None:
        created = self.store.create_project(self.directory, "H3 Slice2B")
        project_id = created["project"]["project_id"]
        default_state = created["shoot"]["state"]
        self.assertEqual(len(default_state), 33)
        self.assertNotIn("h3Steps", default_state)
        state = json.loads(json.dumps(default_state))
        state.update(
            h3Steps="37", h3Sampler="euler", h3Scheduler="beta", h3Megapixels="1.5",
            selectedProviderId="comfyui-local", selectedTargetId="minimax-h3-t2v-sampling-v2",
        )
        state["drafts"] = {
            self._H3_V2_IDENTITY: {**self._h3_legacy_draft(), "megapixels": "1.5", "steps": "37", "sampler_name": "euler", "scheduler": "beta"},
            self._H3_V1_IDENTITY: self._h3_legacy_draft(),
        }
        result = self.store.write_shoot_state(self.directory, project_id=project_id, expected_revision=1, state=state)
        self.assertEqual(result["revision"], 2)
        on_disk = json.loads((self.directory / "state" / "shoot.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk["state"], state)
        fresh = project_store.ProjectStore(hermes_home=self.hermes_home)
        reloaded = fresh.read_shoot_state(self.directory, project_id=project_id)
        self.assertEqual(reloaded["revision"], 2)
        self.assertEqual(reloaded["state"], state)
        self.assertEqual(
            (reloaded["state"]["h3Steps"], reloaded["state"]["h3Sampler"], reloaded["state"]["h3Scheduler"], reloaded["state"]["h3Megapixels"]),
            ("37", "euler", "beta", "1.5"),
        )
        self.assertEqual(set(reloaded["state"]["drafts"][self._H3_V1_IDENTITY]), self._H3_LEGACY_DRAFT_KEYS)
        # Draft is not submit: incomplete/invalid UI text survives as strings.
        state["h3Steps"], state["h3Sampler"], state["h3Scheduler"] = "", "not-a-sampler", "abc"
        self.assertEqual(fresh.write_shoot_state(self.directory, project_id=project_id, expected_revision=2, state=state)["revision"], 3)

    def test_h3_slice2b_rejects_unknown_wrong_typed_and_misidentified_drafts_byte_stable(self) -> None:
        created = self.store.create_project(self.directory, "H3 Slice2B")
        project_id = created["project"]["project_id"]
        state_path = self.directory / "state" / "shoot.json"
        before = state_path.read_bytes()
        base = json.loads(json.dumps(created["shoot"]["state"]))
        sampling = {"steps": "37", "sampler_name": "euler", "scheduler": "beta"}
        bad_states = []
        bad_states.append({**base, "h3Steps": "37", "h3Unknown": "x"})
        bad_states.append({**base, "h3Steps": 37})
        bad_states.append({**base, "h3Sampler": None})
        bad_states.append({**base, "drafts": {self._H3_V1_IDENTITY: {**self._h3_legacy_draft(), **sampling}}})
        bad_states.append({**base, "drafts": {"comfyui-local|other-target": {**self._h3_legacy_draft(), **sampling}}})
        bad_states.append({**base, "drafts": {self._H3_V2_IDENTITY: {**self._h3_legacy_draft(), "steps": "37"}}})
        bad_states.append({**base, "drafts": {self._H3_V2_IDENTITY: {**self._h3_legacy_draft(), **sampling, "extra": ""}}})
        bad_states.append({**base, "drafts": {self._H3_V2_IDENTITY: {**self._h3_legacy_draft(), **sampling, "steps": 37}}})
        for bad in bad_states:
            with self.subTest(bad={k: bad[k] for k in set(bad) - set(base)} or bad["drafts"]):
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.store.write_shoot_state(self.directory, project_id=project_id, expected_revision=1, state=bad)
                self.assertEqual(context.exception.code, "invalid_project")
                self.assertEqual(state_path.read_bytes(), before)
        self.assertEqual(self.store.read_shoot_state(self.directory, project_id=project_id)["revision"], 1)

    def test_h3_slice2b_legacy_33_key_state_and_six_field_drafts_remain_exact(self) -> None:
        created = self.store.create_project(self.directory, "H3 Slice2B")
        project_id = created["project"]["project_id"]
        state_path = self.directory / "state" / "shoot.json"
        default_bytes = state_path.read_bytes()
        self.assertEqual(set(json.loads(default_bytes)["state"]), project_store._STATE_KEYS)
        self.assertEqual(len(project_store._STATE_KEYS), 33)
        fresh = project_store.ProjectStore(hermes_home=self.hermes_home)
        self.assertEqual(fresh.read_shoot_state(self.directory, project_id=project_id)["state"], created["shoot"]["state"])
        self.assertEqual(state_path.read_bytes(), default_bytes)
        legacy = json.loads(json.dumps(created["shoot"]["state"]))
        legacy["drafts"] = {self._H3_V1_IDENTITY: self._h3_legacy_draft(), self._H3_V2_IDENTITY: self._h3_legacy_draft()}
        self.store.write_shoot_state(self.directory, project_id=project_id, expected_revision=1, state=legacy)
        written = json.loads(state_path.read_text(encoding="utf-8"))["state"]
        self.assertEqual(written, legacy)
        self.assertEqual(len(written), 33)
        for draft in written["drafts"].values():
            self.assertEqual(set(draft), self._H3_LEGACY_DRAFT_KEYS)

    def test_h3_slice2b_renderer_v1_stash_draft_keeps_exact_legacy_keys(self) -> None:
        # Restored from origin/h3-capability-expansion, pointed at the split renderer
        # (desktop/film-suite/src/shoot/parts/*). The renderer is model-agnostic
        # (checks/model-agnostic.cjs), so the v2-only branch is keyed on the target's
        # catalog sampling controls instead of the literal target id.
        src = Path(__file__).resolve().parents[2] / "desktop" / "film-suite" / "src"
        source = (src / "shoot" / "parts" / "use-shoot-catalog.js").read_text(encoding="utf-8")
        start = source.index("const stashDraft = useCallback(")
        body = source[start:source.index("const applyDraft = useCallback(", start)]
        self.assertRegex(body, r"kind: persistedDraftKind\('sampling_v1'\),\s*prompt: ctx\.h3Prompt,\s*duration: ctx\.h3Duration,\s*seed: ctx\.h3Seed,\s*aspect: ctx\.h3Aspect,\s*megapixels: ctx\.h3Megapixels\s*\}")
        self.assertRegex(body, r"samplingControls\(selectedTarget\)\.length\s*\?\s*\{ \.\.\.legacyDraft, steps: ctx\.h3Steps, sampler_name: ctx\.h3Sampler, scheduler: ctx\.h3Scheduler \}\s*:\s*legacyDraft")
        sampling = (src / "shoot" / "parts" / "sampling-controls.js").read_text(encoding="utf-8")
        self.assertIn("const SAMPLING_FIELDS = Object.freeze({ steps: 'h3Steps', sampler_name: 'h3Sampler', scheduler: 'h3Scheduler' })", sampling)
        self.assertEqual({"steps", "sampler_name", "scheduler"}, set(project_store._H3_SAMPLING_DRAFT_KEYS))
        keys = (src / "project" / "context" / "project-state-keys.js").read_text(encoding="utf-8")
        allowlist = keys[keys.index("const PROJECT_STATE_KEYS"):keys.index("const GLOBAL_UI_STATE_KEYS")]
        for key in ("h3Steps", "h3Sampler", "h3Scheduler"):
            self.assertIn(f"'{key}'", allowlist)
        self.assertEqual(
            # w29-fix2 VID-166: the optional catalogDrafts key is in the renderer allowlist and the backend's alike.
            set(project_store._STATE_KEYS) | set(project_store._H3_SAMPLING_STATE_KEYS) | set(project_store._CATALOG_DRAFT_STATE_KEYS),
            set(__import__("re").findall(r"'([A-Za-z0-9]+)'", allowlist)),
        )

    def test_create_project_rejects_nonempty_directory_without_mutation(self) -> None:
        marker = self.directory / "foreign.txt"
        marker.write_bytes(b"foreign")
        before = {entry.name: entry.read_bytes() for entry in self.directory.iterdir()}
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.create_project(self.directory, "Project A")
        self.assertEqual(context.exception.code, "project_not_empty")
        self.assertEqual({entry.name: entry.read_bytes() for entry in self.directory.iterdir()}, before)
    def test_open_rejects_unknown_shoot_state_keys_without_replacement(self) -> None:
        self.store.create_project(self.directory, "Project A")
        state_path = self.directory / "state" / "shoot.json"
        original = state_path.read_bytes()
        value = json.loads(original)
        value["state"]["unknown"] = True
        state_path.write_text(json.dumps(value), encoding="utf-8")
        before = state_path.read_bytes()
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.read_shoot_state(self.directory)
        self.assertEqual(context.exception.code, "invalid_project")
        self.assertEqual(state_path.read_bytes(), before)

    def test_write_shoot_state_rejects_composite_target_and_preserves_bytes(self) -> None:
        created = self.store.create_project(self.directory, "Project A")
        state_path = self.directory / "state" / "shoot.json"
        before = state_path.read_bytes()
        state = dict(created["shoot"]["state"])
        state["selectedTargetId"] = "flux3-managed|text-to-video"
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.write_shoot_state(
                self.directory,
                project_id=created["project"]["project_id"],
                expected_revision=1,
                state=state,
            )
        self.assertEqual(context.exception.code, "invalid_project")
        self.assertEqual(state_path.read_bytes(), before)

    def test_write_shoot_state_rejects_wrong_type_for_every_state_field(self) -> None:
        project_id, state = self._state_copy()
        invalid_values = {
            "mode": True,
            "aspectRatio": None,
            "durationText": 1,
            "audio": 1,
            "grounding": 0,
            "outputFolder": [],
            "filename": {},
            "prompt": [],
            "seed": None,
            "version": 1,
            "image": {},
            "video": [],
            "parent": [],
            "approvedRoots": [1],
            "mediaAudit": ["bad"],
            "musicTrack": 1,
            "musicSelection": [],
            "keyframes": [{}],
            "jobs": [None],
            "pending": [None],
            "outgoing": [],
            "lastSubmitAt": True,
            "sequence": True,
            "selectedProviderId": 1,
            "selectedTargetId": None,
            "heldQueue": [None],
            "queueSchemaVersion": True,
            "drafts": [],
            "h3Prompt": 1,
            "h3Duration": True,
            "h3Seed": 1,
            "h3Aspect": None,
            "h3Megapixels": 1,
        }
        for field, invalid in invalid_values.items():
            with self.subTest(field=field):
                directory = self.projects / ("wrong-type-" + field)
                directory.mkdir()
                created = self.store.create_project(directory, "Project A")
                project_id = created["project"]["project_id"]
                before = (directory / "state" / "shoot.json").read_bytes()
                candidate = dict(created["shoot"]["state"])
                candidate[field] = invalid
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.store.write_shoot_state(
                        directory,
                        project_id=project_id,
                        expected_revision=1,
                        state=candidate,
                    )
                self.assertEqual(context.exception.code, "invalid_project")
                self.assertEqual((directory / "state" / "shoot.json").read_bytes(), before)

    def test_write_shoot_state_rejects_unknown_nested_identity_shapes(self) -> None:
        project_id, state = self._state_copy()
        invalid_values = {
            "keyframes": [{"id": "kf", "source": "", "frame": 0, "fit": "original", "providerId": "evil"}],
            "parent": {"providerId": "evil"},
            "musicSelection": {"start": 0, "end": 5, "providerId": "evil"},
            "drafts": {"flux3-managed|text-to-video": {"kind": "flux", "providerId": "evil"}},
            "jobs": [{"providerId": "flux3-managed"}],
            "pending": [{"targetId": "text-to-video"}],
            "outgoing": {"providerId": "flux3-managed"},
            "heldQueue": [{"providerId": "flux3-managed", "targetId": "text-to-video", "entry": {"targetId": "text-to-video"}}],
        }
        for field, invalid in invalid_values.items():
            with self.subTest(field=field):
                directory = self.projects / ("nested-type-" + field)
                directory.mkdir()
                created = self.store.create_project(directory, "Project A")
                project_id = created["project"]["project_id"]
                before = (directory / "state" / "shoot.json").read_bytes()
                candidate = dict(created["shoot"]["state"])
                candidate[field] = invalid
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.store.write_shoot_state(
                        directory,
                        project_id=project_id,
                        expected_revision=1,
                        state=candidate,
                    )
                self.assertEqual(context.exception.code, "invalid_project")
                self.assertEqual((directory / "state" / "shoot.json").read_bytes(), before)

    def test_write_shoot_state_accepts_renderer_nested_shapes(self) -> None:
        project_id, state = self._state_copy()
        state["keyframes"] = [{"id": "kf", "source": "C:\\image.png", "frame": 0, "fit": "fill"}]
        state["mediaAudit"] = [{"at": "2026-08-19T10:00:00.000Z", "action": "added", "root": "C:\\media"}]
        state["musicSelection"] = {"start": 0.0, "end": 5.0}
        state["parent"] = {
            "method": "continuation",
            "source_path": "C:\\source.mp4",
            "prepared_path": "C:\\prepared.mp4",
            "trim": {"start": 0.0, "end": 5.0, "in_frame": 0, "out_frame": 120, "fps": 24, "frame_accurate": True},
            "prepared_sha256": "a" * 64,
            "prepared_frame_count": 121,
            "derivations": [{"kind": "trim", "params": {"start": 0.0}}],
        }
        state["drafts"] = {
            "flux3-managed|text-to-video": {
                "kind": "flux", "mode": "text_to_video", "prompt": "", "image": "", "video": "",
                "parent": None, "continuationRange": None, "keyframes": state["keyframes"],
                "aspectRatio": "auto", "durationText": "", "audio": True, "grounding": True,
                "version": "", "seed": "",
            },
            "comfyui-local|minimax-h3-t2v": {
                "kind": "h3", "prompt": "", "duration": 5, "seed": "", "aspect": "", "megapixels": "",
            },
        }
        state["jobs"] = [{"id": "job", "providerId": "flux3-managed", "targetId": "text-to-video", "entry": {"providerId": "flux3-managed", "targetId": "text-to-video"}}]
        state["pending"] = [{"mode": "text_to_video"}]
        state["outgoing"] = {"providerId": "comfyui-local", "targetId": "minimax-h3-t2v"}
        state["heldQueue"] = [{"providerId": "comfyui-local", "targetId": "minimax-h3-t2v"}]
        result = self.store.write_shoot_state(
            self.directory, project_id=project_id, expected_revision=1, state=state
        )
        self.assertEqual(result["revision"], 2)
        self.assertEqual(result["state"], state)

    def test_write_shoot_state_accepts_every_keyframe_fit_the_renderer_offers(self) -> None:
        # The keyframe editor offers As-is / Crop / Pad (FIT_OPTIONS ids original / fill / fit);
        # a Pad keyframe used to make the whole Shoot save fail (lane fs-h3u3, found by fs-h3a).
        for fit, accepted in (("original", True), ("fill", True), ("fit", True), ("stretch", False)):
            with self.subTest(fit=fit):
                directory = self.projects / ("keyframe-fit-" + fit)
                directory.mkdir()
                created = self.store.create_project(directory, "Project A")
                project_id = created["project"]["project_id"]
                before = (directory / "state" / "shoot.json").read_bytes()
                candidate = dict(created["shoot"]["state"])
                candidate["keyframes"] = [{"id": "kf", "source": "C:\\image.png", "frame": 0, "fit": fit}]
                if accepted:
                    result = self.store.write_shoot_state(directory, project_id=project_id, expected_revision=1, state=candidate)
                    self.assertEqual(result["state"]["keyframes"][0]["fit"], fit)
                    continue
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.store.write_shoot_state(directory, project_id=project_id, expected_revision=1, state=candidate)
                self.assertEqual(context.exception.code, "invalid_project")
                self.assertEqual((directory / "state" / "shoot.json").read_bytes(), before)

    def test_write_shoot_state_enforces_path_text_boundaries_and_preserves_bytes(self) -> None:
        path_cases = {
            "outputFolder": lambda state, value: state.__setitem__("outputFolder", value),
            "image": lambda state, value: state.__setitem__("image", value),
            "video": lambda state, value: state.__setitem__("video", value),
            "musicTrack": lambda state, value: state.__setitem__("musicTrack", value),
            "root": lambda state, value: state.__setitem__(
                "mediaAudit", [{"at": "2026-08-19T10:00:00.000Z", "action": "added", "root": value}]
            ),
            "source": lambda state, value: state.__setitem__(
                "keyframes", [{"id": "kf", "source": value, "frame": 0, "fit": "original"}]
            ),
            "source_path": lambda state, value: state.__setitem__(
                "parent", {"method": "continuation", "source_path": value}
            ),
            "prepared_path": lambda state, value: state.__setitem__(
                "parent", {"method": "continuation", "prepared_path": value}
            ),
            "folder": lambda state, value: state.__setitem__("jobs", [{"folder": value}]),
            "saveTo": lambda state, value: state.__setitem__("jobs", [{"saveTo": value}]),
            "save_to": lambda state, value: state.__setitem__(
                "pending", [{"args": {"save_to": value}}]
            ),
            "input_image": lambda state, value: state.__setitem__(
                "pending", [{"args": {"input_image": value}}]
            ),
            "input_images": lambda state, value: state.__setitem__(
                "pending", [{"args": {"input_images": [value]}}]
            ),
            "input_video": lambda state, value: state.__setitem__(
                "pending", [{"args": {"input_video": value}}]
            ),
            "keyframeSources": lambda state, value: state.__setitem__(
                "heldQueue", [{"keyframeSources": [value]}]
            ),
        }
        self.assertEqual(set(path_cases), set(project_store._PATH_TEXT_KEYS))
        for label, set_path in path_cases.items():
            with self.subTest(label=label, length=32767):
                directory = self.projects / ("path-accepted-" + label.replace(" ", "-"))
                directory.mkdir()
                store = project_store.ProjectStore(hermes_home=self.hermes_home)
                created = store.create_project(directory, "Project A")
                state = dict(created["shoot"]["state"])
                value = "x" * 32767
                set_path(state, value)
                result = store.write_shoot_state(
                    directory,
                    project_id=created["project"]["project_id"],
                    expected_revision=1,
                    state=state,
                )
                self.assertEqual(result["revision"], 2)
                self.assertEqual(result["state"], state)

            with self.subTest(label=label, length=32768):
                directory = self.projects / ("path-rejected-" + label.replace(" ", "-"))
                directory.mkdir()
                store = project_store.ProjectStore(hermes_home=self.hermes_home)
                created = store.create_project(directory, "Project A")
                state_path = directory / "state" / "shoot.json"
                before = state_path.read_bytes()
                state = dict(created["shoot"]["state"])
                value = "x" * 32768
                set_path(state, value)
                with self.assertRaises(path_boundary.ProjectError) as context:
                    store.write_shoot_state(
                        directory,
                        project_id=created["project"]["project_id"],
                        expected_revision=1,
                        state=state,
                    )
                self.assertEqual(context.exception.code, "invalid_project")
                self.assertEqual(state_path.read_bytes(), before)

    def test_open_repairs_state_roots_after_metadata_cas_preserving_other_values(self) -> None:
        approved = self.root / "approved"
        approved.mkdir()
        created = self.store.create_project(self.directory, "Project A", approved_roots=[])
        project_id = created["project"]["project_id"]
        self.store.write_metadata(
            self.directory,
            project_id=project_id,
            expected_revision=1,
            name="Project A",
            approved_roots=[str(approved)],
        )
        state_path = self.directory / "state" / "shoot.json"
        stored = json.loads(state_path.read_text(encoding="utf-8"))
        stored["state"]["approvedRoots"] = []
        stored["state"]["prompt"] = "keep this"
        state_path.write_text(json.dumps(stored), encoding="utf-8")
        opened = self.store.read_shoot_state(self.directory)
        self.assertEqual(opened["revision"], 2)
        self.assertEqual(opened["state"]["approvedRoots"], [str(approved.resolve())])
        self.assertEqual(opened["state"]["prompt"], "keep this")

    def test_state_write_accepts_manifest_roots_in_another_spelling_and_stores_the_manifest_form(self) -> None:
        # The renderer mirrors the folder in the spelling the picker, a typed
        # path or an agent sent (C:/a); the manifest keeps its canonical form
        # (C:\\a). Same folders, same order = same mirror; anything else is
        # still refused and leaves the file untouched.
        approved = self.root / "approved"
        approved.mkdir()
        other = self.root / "other"
        other.mkdir()
        created = self.store.create_project(self.directory, "Project A", approved_roots=[])
        project_id = created["project"]["project_id"]
        spelled = str(approved).replace("\\", "/")
        manifest = self.store.write_metadata(
            self.directory, project_id=project_id, expected_revision=1, name="Project A", approved_roots=[spelled]
        )
        current = self.store.read_shoot_state(self.directory, project_id=project_id)
        state = dict(current["state"])
        state["approvedRoots"] = [spelled]
        state["prompt"] = "keep this"
        written = self.store.write_shoot_state(
            self.directory, project_id=project_id, expected_revision=current["revision"], state=state
        )
        self.assertEqual(written["state"]["approvedRoots"], manifest["approved_roots"])
        self.assertEqual(written["state"]["prompt"], "keep this")
        stored = json.loads(self._state_path().read_text(encoding="utf-8"))
        self.assertEqual(stored["state"]["approvedRoots"], manifest["approved_roots"])
        before = self._state_path().read_bytes()
        for wrong in ([str(other)], [], [spelled, str(other)]):
            with self.subTest(roots=wrong):
                state = dict(written["state"])
                state["approvedRoots"] = wrong
                with self.assertRaises(path_boundary.ProjectError):
                    self.store.write_shoot_state(
                        self.directory, project_id=project_id, expected_revision=written["revision"], state=state
                    )
                self.assertEqual(self._state_path().read_bytes(), before)

    def _state_path(self) -> Path:
        return self.directory / "state" / "shoot.json"

    def _create_for_write(self, *, approved_roots: list[str] | None = None) -> dict:
        return self.store.create_project(self.directory, "Project A", approved_roots=approved_roots or [])

    def _state_copy(self) -> tuple[str, dict]:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        return project_id, json.loads(self._state_path().read_text(encoding="utf-8"))["state"]

    def test_copy_state_resets_named_volatile_fields_and_preserves_creative_fields(self) -> None:
        source = self.projects / "copy-source"
        source.mkdir()
        source_store = project_store.ProjectStore(hermes_home=self.root / "copy-source-home")
        source_store.boundary.hermes_home.mkdir()
        source_result = source_store.create_project(source, "Source")
        copied = dict(source_result["shoot"]["state"])
        copied["prompt"] = "preserve this prompt"
        copied["durationText"] = "7"
        copied["lastSubmitAt"] = 1234
        copied["jobs"] = [{"id": "old-receipt"}]
        copied["pending"] = [{"id": "old-pending"}]
        copied["outgoing"] = {"id": "old-outgoing"}
        copied["heldQueue"] = [{"id": "old-held"}]

        target = self.projects / "copy-target"
        target.mkdir()
        result = self.store.create_project(target, "Target", copy_state=copied)
        state = result["shoot"]["state"]

        self.assertEqual(state["prompt"], "preserve this prompt")
        self.assertEqual(state["durationText"], "7")
        self.assertEqual(state["lastSubmitAt"], 0)
        self.assertEqual(state["jobs"], [])
        self.assertEqual(state["pending"], [])
        self.assertIsNone(state["outgoing"])
        self.assertEqual(state["heldQueue"], [])

    def test_missing_state_recovery_rejects_post_publication_rebind_even_same_bytes(self) -> None:
        created = self._create_for_write()
        state_dir = self.directory / "state"
        state_path = self._state_path()
        state_path.unlink()
        real_replace = project_store._replace_temp
        injected = False
        foreign_bytes = b""

        def inject(temp: Path, target: Path, *, no_replace: bool) -> None:
            nonlocal injected, foreign_bytes
            real_replace(temp, target, no_replace=no_replace)
            if not injected and no_replace and target == state_path:
                foreign_bytes = target.read_bytes()
                foreign = state_dir / ".foreign-shoot.json"
                foreign.write_bytes(foreign_bytes)
                target.unlink()
                foreign.rename(target)
                injected = True

        with mock.patch.object(project_store, "_replace_temp", side_effect=inject):
            with self.assertRaises(path_boundary.ProjectError):
                self.store.read_shoot_state(self.directory, project_id=created["project"]["project_id"])
        self.assertTrue(injected)
        self.assertTrue(state_path.is_file())
        self.assertEqual(state_path.read_bytes(), foreign_bytes)
        self.assertEqual(list(state_dir.glob(".studio-*.tmp")), [])

    def test_missing_state_recovery_rejects_post_publication_payload_mutation(self) -> None:
        created = self._create_for_write()
        state_dir = self.directory / "state"
        state_path = self._state_path()
        state_path.unlink()
        real_replace = project_store._replace_temp
        injected = False

        def inject(temp: Path, target: Path, *, no_replace: bool) -> None:
            nonlocal injected
            real_replace(temp, target, no_replace=no_replace)
            if not injected and no_replace and target == state_path:
                target.write_bytes(b"foreign-state-bytes")
                injected = True

        with mock.patch.object(project_store, "_replace_temp", side_effect=inject):
            with self.assertRaises(path_boundary.ProjectError):
                self.store.read_shoot_state(self.directory, project_id=created["project"]["project_id"])
        self.assertTrue(injected)
        self.assertEqual(state_path.read_bytes(), b"foreign-state-bytes")
        self.assertEqual(list(state_dir.glob(".studio-*.tmp")), [])

    def test_staged_temp_identity_blocks_path_rebind_during_persistent_pin_failure(self) -> None:
        target = self.projects / "staged-rebind"
        target.mkdir()
        home = self.root / "staged-rebind-home"
        home.mkdir()
        store = project_store.ProjectStore(hermes_home=home)
        created = store.create_project(target, "Staged")
        before = (target / "project.json").read_bytes()
        real_pin_file = store.boundary.pin_file
        replaced = False
        foreign_bytes = b""

        def fail_temp_pin(path: Path):
            nonlocal replaced, foreign_bytes
            if path.parent == target and project_store._TEMP_RE.fullmatch(path.name):
                if not replaced:
                    foreign = target / ".foreign-staged-temp"
                    foreign_bytes = path.read_bytes()
                    foreign.write_bytes(foreign_bytes)
                    path.unlink()
                    foreign.rename(path)
                    replaced = True
                raise path_boundary.ProjectError("project_io_failed", "injected persistent temp pin failure")
            return real_pin_file(path)

        with mock.patch.object(store.boundary, "pin_file", side_effect=fail_temp_pin):
            with self.assertRaises(path_boundary.ProjectError):
                store.write_metadata(
                    target,
                    project_id=created["project"]["project_id"],
                    expected_revision=1,
                    name="Changed",
                    approved_roots=[],
                )
        self.assertTrue(replaced)
        self.assertEqual((target / "project.json").read_bytes(), before)
        staged = list(target.glob(".studio-*.tmp"))
        self.assertEqual(len(staged), 1)
        self.assertEqual(staged[0].read_bytes(), foreign_bytes)

    def test_create_project_rejects_post_manifest_publication_rebind(self) -> None:
        target = self.projects / "create-hostile-manifest"
        target.mkdir()
        home = self.root / "create-hostile-manifest-home"
        home.mkdir()
        store = project_store.ProjectStore(hermes_home=home)
        real_replace = project_store._replace_temp
        injected = False
        foreign_bytes = b""

        def inject(temp: Path, destination: Path, *, no_replace: bool) -> None:
            nonlocal injected, foreign_bytes
            real_replace(temp, destination, no_replace=no_replace)
            if not injected and no_replace and destination.name == "project.json":
                foreign_bytes = destination.read_bytes()
                foreign = target / ".foreign-project.json"
                foreign.write_bytes(foreign_bytes)
                destination.unlink()
                foreign.rename(destination)
                injected = True

        with mock.patch.object(project_store, "_replace_temp", side_effect=inject):
            with self.assertRaises(path_boundary.ProjectError):
                store.create_project(target, "Hostile")
        self.assertTrue(injected)
        self.assertEqual((target / "project.json").read_bytes(), foreign_bytes)
        self.assertFalse((target / "state" / "shoot.json").exists())

    def test_create_project_rejects_post_state_publication_payload_mutation(self) -> None:
        target = self.projects / "create-hostile-state"
        target.mkdir()
        home = self.root / "create-hostile-state-home"
        home.mkdir()
        store = project_store.ProjectStore(hermes_home=home)
        real_replace = project_store._replace_temp
        injected = False

        def inject(temp: Path, destination: Path, *, no_replace: bool) -> None:
            nonlocal injected
            real_replace(temp, destination, no_replace=no_replace)
            if not injected and no_replace and destination.name == "shoot.json":
                destination.write_bytes(b"foreign-state-bytes")
                injected = True

        with mock.patch.object(project_store, "_replace_temp", side_effect=inject):
            with self.assertRaises(path_boundary.ProjectError):
                store.create_project(target, "Hostile")
        self.assertTrue(injected)
        self.assertEqual((target / "state" / "shoot.json").read_bytes(), b"foreign-state-bytes")
        self.assertTrue((target / "project.json").is_file())

    def test_posix_no_replace_keeps_temp_for_tombstone_cleanup(self) -> None:
        target = self.projects / "unlink-failure-create"
        target.mkdir()
        temp = target / (".studio-" + "a" * 32 + ".tmp")
        destination = target / "published.json"
        temp.write_bytes(b"published-by-hard-link")

        with mock.patch.object(project_store.os, "name", "posix"):
            with mock.patch.object(Path, "unlink", side_effect=AssertionError("raw temp unlink")):
                project_store._replace_temp(temp, destination, no_replace=True)
        self.assertTrue(destination.is_file())
        self.assertEqual(destination.read_bytes(), b"published-by-hard-link")
        self.assertTrue(temp.is_file())
        temp.unlink()

    def test_missing_state_recovers_only_after_valid_manifest(self) -> None:
        created = self._create_for_write()
        self._state_path().unlink()
        opened = self.store.read_shoot_state(self.directory, project_id=created["project"]["project_id"])
        self.assertEqual(opened["revision"], 1)
        self.assertEqual(opened["state"]["approvedRoots"], [])
        self.assertEqual({entry.name for entry in (self.directory / "state").iterdir()}, {"shoot.json"})

        future = json.loads(self._state_path().read_text(encoding="utf-8"))
        future["schema"] = "hermes-film-shoot-state/v2"
        self._state_path().write_text(json.dumps(future), encoding="utf-8")
        before = self._state_path().read_bytes()
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.read_shoot_state(self.directory)
        self.assertEqual(context.exception.code, "invalid_project")
        self.assertEqual(self._state_path().read_bytes(), before)

    def test_default_state_pin_failure_cleans_own_temp_and_preserves_young_foreign_temp(self) -> None:
        created = self._create_for_write()
        state_dir = self.directory / "state"
        state_path = self._state_path()
        state_path.unlink()
        foreign = state_dir / (".studio-" + "f" * 32 + ".tmp")
        foreign.write_bytes(b"foreign-default-temp")
        real_pin = self.store.boundary.pin_file
        failed = False

        def fail_temp_pin(path: Path):
            nonlocal failed
            if path.parent == state_dir and project_store._TEMP_RE.fullmatch(path.name):
                if not failed:
                    failed = True
                    raise path_boundary.ProjectError("project_io_failed", "injected default temp pin failure")
            return real_pin(path)

        with mock.patch.object(self.store.boundary, "pin_file", side_effect=fail_temp_pin):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.read_shoot_state(self.directory, project_id=created["project"]["project_id"])
        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertEqual(list(state_dir.glob(".studio-*.tmp")), [foreign])
        self.assertEqual(foreign.read_bytes(), b"foreign-default-temp")
        self.assertFalse(state_path.exists())

    def test_default_state_persistent_pin_failure_cleans_own_temp_and_preserves_foreign(self) -> None:
        created = self._create_for_write()
        state_dir = self.directory / "state"
        state_path = self._state_path()
        state_path.unlink()
        foreign = state_dir / (".studio-" + "f" * 32 + ".tmp")
        foreign.write_bytes(b"foreign-default-persistent-temp")
        real_pin = self.store.boundary.pin_file

        def fail_every_state_temp_pin(path: Path):
            if path.parent == state_dir and project_store._TEMP_RE.fullmatch(path.name):
                raise path_boundary.ProjectError("project_io_failed", "injected persistent default temp pin failure")
            return real_pin(path)

        with mock.patch.object(self.store.boundary, "pin_file", side_effect=fail_every_state_temp_pin):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.read_shoot_state(self.directory, project_id=created["project"]["project_id"])
        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertEqual(list(state_dir.glob(".studio-*.tmp")), [foreign])
        self.assertEqual(foreign.read_bytes(), b"foreign-default-persistent-temp")
        self.assertFalse(state_path.exists())

    def test_missing_state_recovery_no_replace_race_preserves_foreign_and_cleans_temp(self) -> None:
        created = self._create_for_write()
        state_dir = self.directory / "state"
        state_path = self._state_path()
        state_path.unlink()
        foreign_bytes = b"foreign-state-race"
        real_replace = project_store._replace_temp
        injected = False

        def inject_foreign_before_replace(temp: Path, target: Path, *, no_replace: bool) -> None:
            nonlocal injected
            if not injected and no_replace and target == state_path:
                target.write_bytes(foreign_bytes)
                injected = True
            real_replace(temp, target, no_replace=no_replace)

        with mock.patch.object(project_store, "_replace_temp", side_effect=inject_foreign_before_replace):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.read_shoot_state(self.directory, project_id=created["project"]["project_id"])
        self.assertEqual(context.exception.code, "project_unavailable")
        self.assertEqual(state_path.read_bytes(), foreign_bytes)
        self.assertEqual(list(state_dir.glob(".studio-*.tmp")), [])

    def test_state_json_budgets_and_json_rejections_are_bounded_and_byte_preserving(self) -> None:
        project_id, state = self._state_copy()

        accepted = dict(state)
        accepted["prompt"] = "é" * (project_store.JSON_MAX_STRING_BYTES // 2)
        accepted["mediaAudit"] = [
            {"at": "2026-08-19T10:00:00.000Z", "action": "added", "root": f"C:\\media\\{index}"}
            for index in range(project_store.JSON_MAX_LIST_ITEMS)
        ]
        flux_draft = {
            "kind": "flux", "mode": "text_to_video", "prompt": "", "image": "", "video": "",
            "parent": None, "continuationRange": None, "keyframes": state["keyframes"],
            "aspectRatio": "auto", "durationText": "", "audio": True, "grounding": True,
            "version": "", "seed": "",
        }
        accepted["drafts"] = {
            f"flux3-managed|text-to-video-{index}": dict(flux_draft)
            for index in range(project_store.JSON_MAX_OBJECT_KEYS)
        }
        accepted["jobs"] = [{}] * 40
        accepted["pending"] = [{}] * 100
        accepted["heldQueue"] = [{}] * 100
        result = self.store.write_shoot_state(
            self.directory,
            project_id=project_id,
            expected_revision=1,
            state=accepted,
        )
        self.assertEqual(result["revision"], 2)

        rejected = [
            ("string", {**accepted, "prompt": "é" * (project_store.JSON_MAX_STRING_BYTES // 2 + 1)}),
            ("list", {**accepted, "mediaAudit": list(range(project_store.JSON_MAX_LIST_ITEMS + 1))}),
            ("object", {**accepted, "drafts": {str(index): index for index in range(project_store.JSON_MAX_OBJECT_KEYS + 1)}}),
            ("jobs", {**accepted, "jobs": [{}] * 41}),
            ("pending", {**accepted, "pending": [{}] * 101}),
            ("held", {**accepted, "heldQueue": [{}] * 101}),
        ]
        for label, candidate in rejected:
            with self.subTest(label=label):
                before = self._state_path().read_bytes()
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.store.write_shoot_state(
                        self.directory,
                        project_id=project_id,
                        expected_revision=2,
                        state=candidate,
                    )
                self.assertEqual(context.exception.code, "invalid_project")
                self.assertEqual(self._state_path().read_bytes(), before)

        malformed_values = {
            "nan": b'{"schema":"nan"}',
            "infinity": b'{"value":Infinity}',
            "blob": None,
            "duplicate": None,
            "utf8": b"\xff",
            "bom": bytes((0xEF, 0xBB, 0xBF)) + b"{}",
        }
        for label, raw in malformed_values.items():
            with self.subTest(label=label):
                before = self._state_path().read_bytes()
                if label == "blob":
                    candidate = dict(accepted)
                    candidate["prompt"] = b"blob"
                    with self.assertRaises(path_boundary.ProjectError):
                        self.store.write_shoot_state(
                            self.directory,
                            project_id=project_id,
                            expected_revision=2,
                            state=candidate,
                        )
                else:
                    if label == "duplicate":
                        raw = self._state_path().read_bytes()[:-1] + b',"schema":"duplicate"}'
                    self._state_path().write_bytes(raw or b"")
                    with self.assertRaises(path_boundary.ProjectError) as context:
                        self.store.read_shoot_state(self.directory)
                    self.assertEqual(context.exception.code, "invalid_project")
                    self._state_path().write_bytes(before)
                self.assertEqual(self._state_path().read_bytes(), before)

    def test_deep_public_state_json_recursion_is_invalid_project(self) -> None:
        self._create_for_write()
        state_path = self._state_path()
        deep = b"[" * 2000 + b"]" * 2000
        state_path.write_bytes(deep)
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.read_shoot_state(self.directory)
        self.assertEqual(context.exception.code, "invalid_project")

    def test_manifest_and_state_file_size_limits_reject_without_mutation(self) -> None:
        self._create_for_write()
        manifest_path = self.directory / "project.json"
        state_path = self._state_path()
        for path, size in (
            (manifest_path, project_store.MANIFEST_MAX_BYTES + 1),
            (state_path, project_store.STATE_MAX_BYTES + 1),
        ):
            with self.subTest(path=path.name):
                before = path.read_bytes()
                path.write_bytes(b"{" + b"x" * size)
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.store.read_shoot_state(self.directory)
                self.assertEqual(context.exception.code, "invalid_project")
                path.write_bytes(before)

    def test_sixty_four_roots_are_allowed_but_sixty_five_are_rejected(self) -> None:
        roots = []
        for index in range(64):
            root = self.root / f"root-{index}"
            root.mkdir()
            roots.append(str(root))
        result = self._create_for_write(approved_roots=roots)
        self.assertEqual(len(result["shoot"]["state"]["approvedRoots"]), 64)

        destination = self.projects / "too-many-roots"
        destination.mkdir()
        before = {entry.name for entry in destination.iterdir()}
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.create_project(destination, "Too many", approved_roots=roots + [str(self.root)])
        self.assertEqual(context.exception.code, "invalid_project")
        self.assertEqual({entry.name for entry in destination.iterdir()}, before)

    def test_atomic_write_failures_preserve_original_bytes_and_clean_owned_temps(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        manifest_path = self.directory / "project.json"
        before = manifest_path.read_bytes()
        failures = {
            "write": mock.patch.object(project_store, "_write_fully", side_effect=OSError("write")),
            "replace": mock.patch.object(project_store, "_replace_temp", side_effect=OSError("replace")),
            "file_flush": mock.patch.object(project_store, "_flush_private_file", side_effect=OSError("flush")),
            "parent_flush": mock.patch.object(project_store, "_fsync_parent", side_effect=OSError("parent")),
        }
        for label, injected in failures.items():
            with self.subTest(label=label):
                with injected:
                    with self.assertRaises(path_boundary.ProjectError) as context:
                        self.store.write_metadata(
                            self.directory,
                            project_id=project_id,
                            expected_revision=1,
                            name="Faulted",
                            approved_roots=[],
                        )
                self.assertEqual(context.exception.code, "project_io_failed")
                self.assertEqual(manifest_path.read_bytes(), before)
                self.assertEqual(list(self.directory.glob(".studio-*.tmp")), [])

        collision = self.directory / (".studio-" + "a" * 32 + ".tmp")
        collision.write_bytes(b"foreign-temp")
        before = manifest_path.read_bytes()
        with mock.patch.object(project_store.secrets, "token_hex", return_value="a" * 32):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.write_metadata(
                    self.directory,
                    project_id=project_id,
                    expected_revision=1,
                    name="Collision",
                    approved_roots=[],
                )
        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertEqual(manifest_path.read_bytes(), before)
        self.assertEqual(collision.read_bytes(), b"foreign-temp")

    def test_create_second_stage_failure_cleans_first_owned_temp(self) -> None:
        target = self.projects / "second-stage-failure"
        target.mkdir()
        real_stage = project_store._stage_temp
        calls = 0

        def fail_second_stage(directory: Path, payload: bytes) -> Path:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("injected second stage failure")
            return real_stage(directory, payload)

        with mock.patch.object(project_store, "_stage_temp", side_effect=fail_second_stage):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.create_project(target, "Project A")
        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertEqual(list(target.glob(".studio-*.tmp")), [])
        self.assertEqual(list((target / "state").glob(".studio-*.tmp")), [])
        self.assertFalse((target / "project.json").exists())
        self.assertFalse((target / "state").exists())

    def test_create_temp_pin_failures_clean_every_owned_temp(self) -> None:
        for failure_number in (1, 2):
            with self.subTest(failure_number=failure_number):
                target = self.projects / f"pin-failure-{failure_number}"
                target.mkdir()
                real_pin = self.store.boundary.pin_file
                temp_pins = 0

                def fail_temp_pin(path: Path):
                    nonlocal temp_pins
                    if project_store._TEMP_RE.fullmatch(path.name):
                        temp_pins += 1
                        if temp_pins == failure_number:
                            raise path_boundary.ProjectError("project_io_failed", "injected temp pin failure")
                    return real_pin(path)

                with mock.patch.object(self.store.boundary, "pin_file", side_effect=fail_temp_pin):
                    with self.assertRaises(path_boundary.ProjectError):
                        self.store.create_project(target, "Project A")
                self.assertEqual(list(target.glob(".studio-*.tmp")), [])
                self.assertEqual(list((target / "state").glob(".studio-*.tmp")), [])
                self.assertFalse((target / "project.json").exists())
                self.assertFalse((target / "state").exists())

    def test_create_root_temp_persistent_pin_failure_cleans_before_identity(self) -> None:
        target = self.projects / "persistent-root-pin-failure"
        target.mkdir()
        real_pin_file = self.store.boundary.pin_file

        def fail_root_temp_pin(path: Path):
            if path.parent == target and project_store._TEMP_RE.fullmatch(path.name):
                raise path_boundary.ProjectError("project_io_failed", "injected persistent root temp pin failure")
            return real_pin_file(path)

        with mock.patch.object(self.store.boundary, "pin_file", side_effect=fail_root_temp_pin):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.create_project(target, "Project A")

        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertEqual(list(target.glob(".studio-*.tmp")), [])
        self.assertFalse((target / "project.json").exists())
        self.assertFalse((target / "state").exists())

    def test_atomic_replace_persistent_temp_pin_failure_cleans_own_temp_and_preserves_foreign(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        manifest_path = self.directory / "project.json"
        before = manifest_path.read_bytes()
        foreign = self.directory / (".studio-" + "f" * 32 + ".tmp")
        foreign.write_bytes(b"foreign-atomic-temp")
        real_pin_file = self.store.boundary.pin_file

        def fail_temp_pin(path: Path):
            if path.parent == self.directory and project_store._TEMP_RE.fullmatch(path.name):
                raise path_boundary.ProjectError("project_io_failed", "injected persistent temp pin failure")
            return real_pin_file(path)

        with mock.patch.object(self.store.boundary, "pin_file", side_effect=fail_temp_pin):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.write_metadata(
                    self.directory,
                    project_id=project_id,
                    expected_revision=1,
                    name="Pinned failure",
                    approved_roots=[],
                )

        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertEqual(manifest_path.read_bytes(), before)
        self.assertEqual(list(self.directory.glob(".studio-*.tmp")), [foreign])
        self.assertEqual(foreign.read_bytes(), b"foreign-atomic-temp")

    def test_restore_existing_bytes_cleans_temp_when_pin_fails(self) -> None:
        self._create_for_write()
        target = self.directory / "project.json"
        payload = b"restored-project-bytes"
        real_pin_file = self.store.boundary.pin_file
        calls = 0

        def fail_first_pin(path: Path):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise path_boundary.ProjectError("project_io_failed", "injected pin failure")
            return real_pin_file(path)

        with mock.patch.object(self.store.boundary, "pin_file", side_effect=fail_first_pin):
            with self.assertRaises(path_boundary.ProjectError):
                project_store._restore_existing_bytes(
                    self.store.boundary,
                    self.directory,
                    target,
                    payload,
                    max_bytes=project_store.MANIFEST_MAX_BYTES,
                )
        self.assertEqual(list(self.directory.glob(".studio-*.tmp")), [])

    def test_parent_flush_failure_preserves_swapped_foreign_target_with_same_bytes(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        target = self.directory / "project.json"
        foreign_bytes: bytes | None = None
        swapped = False

        def swap_then_fail(parent: Path) -> None:
            nonlocal foreign_bytes, swapped
            if not swapped and parent == self.directory:
                foreign = self.directory / "foreign-project.json"
                foreign_bytes = target.read_bytes()
                foreign.write_bytes(foreign_bytes)
                target.unlink()
                foreign.rename(target)
                swapped = True
            raise OSError("parent flush")

        with mock.patch.object(project_store, "_fsync_parent", side_effect=swap_then_fail):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.write_metadata(
                    self.directory,
                    project_id=project_id,
                    expected_revision=1,
                    name="Swapped",
                    approved_roots=[],
                )
        self.assertEqual(context.exception.code, "project_io_failed")
        self.assertTrue(swapped)
        self.assertIsNotNone(foreign_bytes)
        self.assertEqual(target.read_bytes(), foreign_bytes)
        self.assertEqual(list(self.directory.glob(".studio-*.tmp")), [])

    def test_target_pin_failure_after_replace_restores_original_and_cleans_temp(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        target = self.directory / "project.json"
        before = target.read_bytes()
        real_pin_file = self.store.boundary.pin_file
        target_pins = 0

        def fail_after_replace(path: Path):
            nonlocal target_pins
            if path == target:
                target_pins += 1
                if target_pins == 2:
                    raise path_boundary.ProjectError("project_io_failed", "injected target pin failure")
            return real_pin_file(path)

        with mock.patch.object(self.store.boundary, "pin_file", side_effect=fail_after_replace):
            with self.assertRaises(path_boundary.ProjectError):
                self.store.write_metadata(
                    self.directory,
                    project_id=project_id,
                    expected_revision=1,
                    name="Pinned failure",
                    approved_roots=[],
                )
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(list(self.directory.glob(".studio-*.tmp")), [])

    def test_create_no_replace_foreign_artifacts_are_not_clobbered_or_cleaned(self) -> None:
        for boundary_name, foreign_path, foreign_bytes in (
            ("project.json", self.directory / "foreign-root.txt", b"root-foreign"),
            ("shoot.json", self.directory / "state" / "foreign-state.txt", b"state-foreign"),
        ):
            with self.subTest(boundary=boundary_name):
                target = self.projects / ("create-" + boundary_name.replace(".", "-"))
                target.mkdir()
                home = self.root / ("home-" + boundary_name.replace(".", "-"))
                home.mkdir()
                store = project_store.ProjectStore(hermes_home=home)
                real_replace = project_store._replace_temp
                injected = False

                def inject(temp: Path, destination: Path, *, no_replace: bool) -> None:
                    nonlocal injected
                    if not injected and destination.name == boundary_name:
                        foreign_path.parent.mkdir(parents=True, exist_ok=True)
                        foreign_path.write_bytes(foreign_bytes)
                        if boundary_name == "project.json":
                            (target / "intruder.txt").write_bytes(b"intruder")
                        else:
                            (target / "state" / "shoot.json").write_bytes(b"foreign-shoot")
                        injected = True
                    real_replace(temp, destination, no_replace=no_replace)

                with mock.patch.object(project_store, "_replace_temp", side_effect=inject):
                    with self.assertRaises(path_boundary.ProjectError):
                        store.create_project(target, "No clobber")
                self.assertEqual(foreign_path.read_bytes(), foreign_bytes)
                if boundary_name == "project.json":
                    self.assertEqual((target / "intruder.txt").read_bytes(), b"intruder")
                    self.assertFalse((target / "project.json").exists())
                else:
                    self.assertEqual((target / "state" / "shoot.json").read_bytes(), b"foreign-shoot")
                    self.assertFalse((target / "project.json").exists())
                self.assertEqual(list(target.glob(".studio-*.tmp")), [])
                self.assertEqual(list((target / "state").glob(".studio-*.tmp")), [])

    def test_open_sweeps_only_old_exact_temps_and_preserves_young_malformed_and_foreign(self) -> None:
        self._create_for_write()
        old = self.directory / (".studio-" + "a" * 32 + ".tmp")
        young = self.directory / (".studio-" + "b" * 32 + ".tmp")
        malformed = self.directory / ".studio-not-a-temp.tmp"
        foreign = self.directory / "foreign.tmp"
        for path in (old, young, malformed, foreign):
            path.write_bytes(path.name.encode("ascii"))
        old_time = time.time() - (25 * 60 * 60)
        os.utime(old, (old_time, old_time))
        self.store.read_shoot_state(self.directory)
        self.assertFalse(old.exists())
        self.assertTrue(young.exists())
        self.assertTrue(malformed.exists())
        self.assertTrue(foreign.exists())

    def test_temp_sweep_exact_unlink_preserves_rebound_foreign_temp(self) -> None:
        self._create_for_write()
        old = self.directory / (".studio-" + "f" * 32 + ".tmp")
        old.write_bytes(b"owned-temp")
        old_time = time.time() - (25 * 60 * 60)
        os.utime(old, (old_time, old_time))
        real_unlink = project_store.unlink_handle_bound

        def rebound_exact(
            path: Path,
            expected: object,
            *,
            parent_expected: object,
            expected_sha256: str | None,
            max_bytes: int,
        ) -> bool:
            self.assertEqual(path, old)
            self.assertIsNone(expected_sha256)
            foreign = path.with_name(path.name + ".foreign")
            foreign.write_bytes(b"foreign-temp")
            path.unlink()
            foreign.rename(path)
            return real_unlink(
                path,
                expected,
                parent_expected=parent_expected,
                expected_sha256=expected_sha256,
                max_bytes=max_bytes,
            )

        with mock.patch.object(project_store, "unlink_handle_bound", side_effect=rebound_exact) as exact_unlink:
            self.store.read_shoot_state(self.directory)

        exact_unlink.assert_called_once()
        self.assertEqual(old.read_bytes(), b"foreign-temp")

    def test_missing_state_never_adopts_a_young_matching_temp(self) -> None:
        created = self._create_for_write()
        state_dir = self.directory / "state"
        state_path = state_dir / "shoot.json"
        foreign = state_dir / (".studio-" + "c" * 32 + ".tmp")
        foreign_state = json.loads(state_path.read_text(encoding="utf-8"))
        foreign_state["state"]["prompt"] = "foreign temp"
        foreign_bytes = json.dumps(foreign_state, separators=(",", ":")).encode("utf-8")
        foreign.write_bytes(foreign_bytes)
        state_path.unlink()
        opened = self.store.read_shoot_state(self.directory, project_id=created["project"]["project_id"])
        self.assertEqual(opened["state"]["prompt"], "")
        self.assertEqual(opened["state"]["keyframes"][0]["source"], "")
        self.assertTrue(foreign.exists())
        self.assertEqual(foreign.read_bytes(), foreign_bytes)

    def test_temp_sweep_preserves_old_matching_directory(self) -> None:
        self._create_for_write()
        directory = self.directory / (".studio-" + "d" * 32 + ".tmp")
        directory.mkdir()
        old_time = time.time() - (25 * 60 * 60)
        os.utime(directory, (old_time, old_time))
        self.store.read_shoot_state(self.directory)
        self.assertTrue(directory.is_dir())

    def test_temp_sweep_enumeration_failure_is_stable_project_error(self) -> None:
        self._create_for_write()
        with mock.patch.object(project_store.Path, "iterdir", side_effect=OSError("enumeration")):
            with self.assertRaises(path_boundary.ProjectError) as context:
                self.store.read_shoot_state(self.directory)
        self.assertEqual(context.exception.code, "project_io_failed")

    def test_temp_sweep_preserves_matching_symlink(self) -> None:
        self._create_for_write()
        target = self.root / "foreign-temp-target"
        target.write_bytes(b"foreign")
        link = self.directory / (".studio-" + "e" * 32 + ".tmp")
        symlink_available = _try_symlink(link, target)
        if symlink_available and os.utime not in os.supports_follow_symlinks:
            # Windows can grant the link and still not set a link's own time, so the link cannot be aged.
            link.unlink()
            symlink_available = False
        if not symlink_available:
            # This host does not grant file-symlink creation, so exercise the
            # same production branch with a deterministic reparse lstat view.
            link.write_bytes(b"foreign")
        old_time = time.time() - (25 * 60 * 60)
        if symlink_available:
            os.utime(link, (old_time, old_time), follow_symlinks=False)
            self.store.read_shoot_state(self.directory)
            self.assertTrue(link.is_symlink())
        else:
            os.utime(link, (old_time, old_time))
            real_lstat = project_store.Path.lstat

            def injected_lstat(path: Path):
                if path == link:
                    return mock.Mock(
                        st_mode=stat.S_IFREG,
                        st_file_attributes=0x400,
                        st_mtime=old_time,
                    )
                return real_lstat(path)

            with mock.patch.object(project_store.Path, "lstat", new=injected_lstat):
                self.store.read_shoot_state(self.directory)
            self.assertTrue(link.is_file())
        self.assertEqual(link.read_bytes(), b"foreign")

    def test_path_text_inventory_covers_jobs_queues_held_outgoing_drafts_media_keyframes_and_parent(self) -> None:
        project_id, state = self._state_copy()
        path = r"C:\\approved\\asset.mp4"
        queue_entry = {
            "providerId": "flux3-managed",
            "targetId": "text-to-video",
            "folder": path,
            "saveTo": path,
            "keyframeSources": [path],
            "args": {
                "save_to": path,
                "input_image": path,
                "input_images": [path],
                "input_video": path,
            },
        }
        state["outputFolder"] = path
        state["image"] = path
        state["video"] = path
        state["musicTrack"] = path
        state["mediaAudit"] = [{"at": "2026-08-19T10:00:00.000Z", "action": "added", "root": path}]
        state["keyframes"] = [{"id": "kf", "source": path, "frame": 0, "fit": "original"}]
        state["parent"] = {"method": "continuation", "source_path": path, "prepared_path": path}
        state["jobs"] = [queue_entry]
        state["pending"] = [dict(queue_entry)]
        state["heldQueue"] = [dict(queue_entry)]
        state["outgoing"] = dict(queue_entry)
        state["drafts"] = {
            "flux3-managed|text-to-video": {
                "kind": "flux",
                "mode": "text_to_video",
                "prompt": "",
                "image": path,
                "video": path,
                "parent": {"method": "continuation", "source_path": path, "prepared_path": path},
                "continuationRange": None,
                "keyframes": [{"id": "draft-kf", "source": path, "frame": 0, "fit": "original"}],
                "aspectRatio": "auto",
                "durationText": "",
                "audio": True,
                "grounding": True,
                "version": "",
                "seed": "",
            }
        }
        result = self.store.write_shoot_state(
            self.directory, project_id=project_id, expected_revision=1, state=state
        )
        self.assertEqual(result["revision"], 2)
        self.assertEqual(result["state"], state)

    def test_two_process_metadata_cas_has_one_winner_and_one_conflict(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        self.assertTrue(project_id.startswith("prj_"))
        barrier = self.root / "cas-barrier"
        barrier.mkdir()
        start = barrier / "start"
        workers = []
        result_paths = []
        for index in range(2):
            ready = barrier / f"ready-{index}"
            result = barrier / f"result-{index}"
            result_paths.append(result)
            worker = multiprocessing.Process(
                target=_metadata_cas_worker,
                args=(str(self.directory), str(self.hermes_home), project_id, str(ready), str(start), str(result)),
            )
            workers.append((worker, ready))
            worker.start()
        try:
            deadline = time.monotonic() + 90
            while not all(marker.exists() for _, marker in workers):
                if time.monotonic() >= deadline:
                    self.fail("CAS workers did not reach the barrier")
                time.sleep(0.01)
            start.touch()
            for worker, _ in workers:
                worker.join(90)
                self.assertEqual(worker.exitcode, 0)
        finally:
            for worker, _ in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join(30)
        outcomes = [path.read_text(encoding="ascii") for path in result_paths]
        self.assertEqual(sorted(outcomes), ["ok:2", "project_conflict"])
        manifest = json.loads((self.directory / "project.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["revision"], 2)
        self.assertIn(manifest["name"], {"winner"})
        self.assertEqual(list(self.directory.glob(".studio-*.tmp")), [])

    def test_process_crash_after_manifest_publication_recovers_missing_state(self) -> None:
        target = self.projects / "crash-manifest"
        target.mkdir()
        process = multiprocessing.Process(
            target=_crash_create_worker,
            args=(str(target), str(self.hermes_home), "project.json"),
        )
        process.start()
        process.join(90)
        self.assertEqual(process.exitcode, 0)
        self.assertTrue((target / "project.json").is_file())
        self.assertFalse((target / "state" / "shoot.json").exists())
        opened = self.store.read_shoot_state(target)
        self.assertEqual(opened["revision"], 1)

    def test_process_crash_after_state_publication_opens_stable_project(self) -> None:
        target = self.projects / "crash-state"
        target.mkdir()
        process = multiprocessing.Process(
            target=_crash_create_worker,
            args=(str(target), str(self.hermes_home), "shoot.json"),
        )
        process.start()
        process.join(90)
        self.assertEqual(process.exitcode, 0)
        self.assertTrue((target / "project.json").is_file())
        self.assertTrue((target / "state" / "shoot.json").is_file())
        before = (target / "state" / "shoot.json").read_bytes()
        opened = self.store.read_shoot_state(target)
        self.assertEqual(opened["revision"], 1)
        self.assertEqual((target / "state" / "shoot.json").read_bytes(), before)
    def test_music_project_id_mismatch_fails_closed_without_creating_music_state(self) -> None:
        created = self._create_for_write()
        wrong_id = "prj_" + "b" * 32
        before = tuple(sorted(path.relative_to(self.directory).as_posix() for path in self.directory.rglob("*")))
        for operation in ("read", "write"):
            with self.subTest(operation=operation):
                with self.assertRaises(path_boundary.ProjectError) as context:
                    if operation == "read":
                        self.store.read_music_interpretation(
                            self.directory, project_id=wrong_id, track_sha256="a" * 64
                        )
                    else:
                        self.store.write_music_interpretation(
                            self.directory, project_id=wrong_id, track_sha256="a" * 64,
                            expected_revision=0, value=_music_body()
                        )
                self.assertEqual(context.exception.code, "music_scope_mismatch")
        self.assertEqual(
            tuple(sorted(path.relative_to(self.directory).as_posix() for path in self.directory.rglob("*"))),
            before,
        )

    def test_music_stale_cas_rejects_without_overwrite_or_new_revision(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        first = self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="a" * 64,
            expected_revision=0, value=_music_body()
        )
        target = self.directory / "state" / "music" / ("a" * 64 + ".json")
        before = target.read_bytes()
        candidate = _music_body()
        candidate["downbeat"]["confirmed_by_artist"] = True
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.write_music_interpretation(
                self.directory, project_id=project_id, track_sha256="a" * 64,
                expected_revision=0, value=candidate
            )
        self.assertEqual(context.exception.code, "music_conflict")
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(self.store.read_music_interpretation(
            self.directory, project_id=project_id, track_sha256="a" * 64
        ), first)

    def test_music_create_and_update_increment_independent_revision(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        first = self.store.write_music_interpretation(
            self.directory,
            project_id=project_id,
            track_sha256="a" * 64,
            expected_revision=0,
            value=_music_body(),
        )
        self.assertEqual(first["revision"], 1)
        self.assertEqual(first["interpretation"]["revision"], 1)
        self.assertEqual(
            (self.directory / "state" / "music" / ("a" * 64 + ".json")).read_bytes(),
            project_store._music_contracts().canonical_json_bytes(first["interpretation"]),
        )
        updated_body = _music_body()
        updated_body["tempo"]["confirmed_by_artist"] = True
        second = self.store.write_music_interpretation(
            self.directory,
            project_id=project_id,
            track_sha256="a" * 64,
            expected_revision=1,
            value=updated_body,
        )
        self.assertEqual(second["revision"], 2)
        self.assertTrue(second["interpretation"]["tempo"]["confirmed_by_artist"])
        self.assertEqual(self.store.read_music_interpretation(
            self.directory, project_id=project_id, track_sha256="a" * 64
        ), second)

    def test_music_absent_read_returns_exact_empty_result_without_writing(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        before = tuple(sorted(path.relative_to(self.directory).as_posix() for path in self.directory.rglob("*")))
        result = self.store.read_music_interpretation(
            self.directory,
            project_id=project_id,
            track_sha256="a" * 64,
        )
        after = tuple(sorted(path.relative_to(self.directory).as_posix() for path in self.directory.rglob("*")))
        self.assertEqual(result, {"exists": False, "revision": 0, "interpretation": None})
        self.assertEqual(after, before)
        self.assertFalse((self.directory / "state" / "music").exists())
    def test_music_track_hash_is_strictly_confined_before_path_use(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        before = tuple(sorted(path.relative_to(self.directory).as_posix() for path in self.directory.rglob("*")))
        values = ("../escape", "a" * 63, "a" * 65, "A" * 64, "a" * 63 + "!", "", None)
        for track in values:
            with self.subTest(track=repr(track)):
                for operation in ("read", "write"):
                    with self.assertRaises(path_boundary.ProjectError) as context:
                        if operation == "read":
                            self.store.read_music_interpretation(
                                self.directory, project_id=project_id, track_sha256=track  # type: ignore[arg-type]
                            )
                        else:
                            self.store.write_music_interpretation(
                                self.directory, project_id=project_id, track_sha256=track,  # type: ignore[arg-type]
                                expected_revision=0, value=_music_body()
                            )
                    self.assertEqual(context.exception.code, "invalid_music_request")
        self.assertEqual(
            tuple(sorted(path.relative_to(self.directory).as_posix() for path in self.directory.rglob("*"))),
            before,
        )
    def test_music_scope_is_project_only_and_server_owned(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        for field in ("scope", "revision", "schema", "track_sha256", "updated_at"):
            candidate = _music_body()
            candidate[field] = {"kind": "scratch"} if field == "scope" else 99
            with self.subTest(field=field):
                with self.assertRaises(path_boundary.ProjectError) as context:
                    self.store.write_music_interpretation(
                        self.directory, project_id=project_id, track_sha256="a" * 64,
                        expected_revision=0, value=candidate
                    )
                self.assertEqual(context.exception.code, "invalid_music_interpretation")
        result = self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="a" * 64,
            expected_revision=0, value=_music_body()
        )
        tampered = dict(result["interpretation"])
        tampered["scope"] = {"kind": "scratch"}
        target = self.directory / "state" / "music" / ("a" * 64 + ".json")
        target.write_bytes(project_store._music_contracts().canonical_json_bytes(tampered))
        with self.assertRaises(path_boundary.ProjectError) as context:
            self.store.read_music_interpretation(
                self.directory, project_id=project_id, track_sha256="a" * 64
            )
        self.assertEqual(context.exception.code, "music_scope_mismatch")
    def test_music_write_creates_only_state_music_and_track_file(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        result = self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="b" * 64,
            expected_revision=0, value=_music_body()
        )
        state_dir = self.directory / "state"
        music_dir = state_dir / "music"
        target = music_dir / ("b" * 64 + ".json")
        self.assertTrue(state_dir.is_dir())
        self.assertTrue(music_dir.is_dir())
        self.assertTrue(target.is_file())
        self.assertEqual({entry.name for entry in music_dir.iterdir()}, {target.name})
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(music_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
        self.assertEqual(result["interpretation"]["track_sha256"], "b" * 64)
    def test_music_uses_the_same_project_lock_as_shoot_and_metadata(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        shoot_state = json.loads((self.directory / "state" / "shoot.json").read_text(encoding="utf-8"))["state"]
        real_lock = self.store.boundary.project_lock
        with mock.patch.object(self.store.boundary, "project_lock", wraps=real_lock) as locked:
            music = self.store.write_music_interpretation(
                self.directory, project_id=project_id, track_sha256="c" * 64,
                expected_revision=0, value=_music_body()
            )
            shoot_state["prompt"] = "shared lock"
            shoot = self.store.write_shoot_state(
                self.directory, project_id=project_id, expected_revision=1, state=shoot_state
            )
            metadata = self.store.write_metadata(
                self.directory, project_id=project_id, expected_revision=1,
                name="Shared lock", approved_roots=[]
            )
        self.assertEqual(locked.call_count, 3)
        self.assertTrue(all(call.args[0] == self.directory for call in locked.call_args_list))
        self.assertEqual(music["revision"], 1)
        self.assertEqual(shoot["revision"], 2)
        self.assertEqual(metadata["revision"], 2)
    def test_music_read_sweeps_only_owned_stale_temps_nonrecursively(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="d" * 64,
            expected_revision=0, value=_music_body()
        )
        music_dir = self.directory / "state" / "music"
        old = music_dir / (".studio-" + "a" * 32 + ".tmp")
        young = music_dir / (".studio-" + "b" * 32 + ".tmp")
        malformed = music_dir / ".studio-not-a-temp.tmp"
        nested = music_dir / "nested"
        old.write_bytes(b"old")
        young.write_bytes(b"young")
        malformed.write_bytes(b"malformed")
        nested.mkdir()
        nested_old = nested / (".studio-" + "c" * 32 + ".tmp")
        nested_old.write_bytes(b"nested")
        stale = time.time() - 25 * 60 * 60
        os.utime(old, (stale, stale))
        os.utime(nested_old, (stale, stale))
        self.store.read_music_interpretation(
            self.directory, project_id=project_id, track_sha256="d" * 64
        )
        self.assertFalse(old.exists())
        self.assertTrue(young.exists())
        self.assertTrue(malformed.exists())
        self.assertTrue(nested_old.exists())
    def test_music_write_preserves_unrelated_and_non_temp_children(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        first = self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="e" * 64,
            expected_revision=0, value=_music_body()
        )
        music_dir = self.directory / "state" / "music"
        unrelated = music_dir / "notes.txt"
        non_temp = music_dir / ".studio-not-a-temp.tmp"
        nested = music_dir / "keep"
        unrelated.write_text("keep", encoding="utf-8")
        non_temp.write_bytes(b"keep-non-temp")
        nested.mkdir()
        updated = _music_body()
        updated["tempo"]["confirmed_by_artist"] = True
        self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="e" * 64,
            expected_revision=first["revision"], value=updated
        )
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep")
        self.assertEqual(non_temp.read_bytes(), b"keep-non-temp")
        self.assertTrue(nested.is_dir())
        self.assertEqual(
            (music_dir / ("e" * 64 + ".json")).read_bytes(),
            project_store._music_contracts().canonical_json_bytes(
                self.store.read_music_interpretation(
                    self.directory, project_id=project_id, track_sha256="e" * 64
                )["interpretation"]
            ),
        )
    def test_music_reparse_or_symlink_state_directory_is_rejected(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        state_dir = self.directory / "state"
        music_dir = state_dir / "music"
        outside = self.root / "outside-music"
        outside.mkdir()
        if not _try_symlink(music_dir, outside, target_is_directory=True):
            music_dir.write_bytes(b"not-a-directory")
        with self.assertRaises(path_boundary.ProjectError):
            self.store.write_music_interpretation(
                self.directory, project_id=project_id, track_sha256="f" * 64,
                expected_revision=0, value=_music_body()
            )
        self.assertFalse((outside / ("f" * 64 + ".json")).exists())
    def test_music_parent_replacement_race_fails_closed_before_publication(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        first = self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="a" * 64,
            expected_revision=0, value=_music_body()
        )
        state_dir = self.directory / "state"
        music_dir = state_dir / "music"
        moved = state_dir / "music-replaced"
        real_revalidate = self.store.boundary.revalidate_directory
        swapped = False

        def replace_parent(value: Path, expected: object) -> None:
            nonlocal swapped
            if value == music_dir and not swapped:
                music_dir.rename(moved)
                music_dir.mkdir()
                swapped = True
            real_revalidate(value, expected)

        updated = _music_body()
        updated["tempo"]["confirmed_by_artist"] = True
        with mock.patch.object(self.store.boundary, "revalidate_directory", side_effect=replace_parent):
            with self.assertRaises(path_boundary.ProjectError):
                self.store.write_music_interpretation(
                    self.directory, project_id=project_id, track_sha256="a" * 64,
                    expected_revision=first["revision"], value=updated
                )
        self.assertTrue(swapped)
        self.assertEqual((moved / ("a" * 64 + ".json")).is_file(), True)
        self.assertFalse((music_dir / ("a" * 64 + ".json")).exists())
    def test_music_atomic_failures_preserve_prior_bytes_and_clean_owned_temps(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        first = self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="b" * 64,
            expected_revision=0, value=_music_body()
        )
        target = self.directory / "state" / "music" / ("b" * 64 + ".json")
        before = target.read_bytes()
        updated = _music_body()
        updated["tempo"]["confirmed_by_artist"] = True
        failures = (
            ("write", mock.patch.object(project_store, "_write_fully", side_effect=OSError("write"))),
            ("replace", mock.patch.object(project_store, "_replace_temp", side_effect=OSError("replace"))),
            ("file_flush", mock.patch.object(project_store, "_flush_private_file", side_effect=OSError("flush"))),
            ("parent_flush", mock.patch.object(project_store, "_fsync_parent", side_effect=OSError("parent"))),
        )
        for label, injected in failures:
            with self.subTest(label=label):
                with injected:
                    with self.assertRaises(path_boundary.ProjectError):
                        self.store.write_music_interpretation(
                            self.directory, project_id=project_id, track_sha256="b" * 64,
                            expected_revision=first["revision"], value=updated
                        )
                self.assertEqual(target.read_bytes(), before)
                self.assertEqual(list(target.parent.glob(".studio-*.tmp")), [])
        self.assertEqual(self.store.read_music_interpretation(
            self.directory, project_id=project_id, track_sha256="b" * 64
        ), first)
    def test_music_corrupt_and_future_schema_artifacts_fail_closed_without_repair(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        result = self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="c" * 64,
            expected_revision=0, value=_music_body()
        )
        target = self.directory / "state" / "music" / ("c" * 64 + ".json")
        valid = target.read_bytes()
        future = dict(result["interpretation"])
        future["schema"] = "studio.music-interpretation/2"
        for raw in (b"not-json", project_store._music_contracts().canonical_json_bytes(future)):
            with self.subTest(raw=raw[:12]):
                target.write_bytes(raw)
                before = target.read_bytes()
                with self.assertRaises(path_boundary.ProjectError):
                    self.store.read_music_interpretation(
                        self.directory, project_id=project_id, track_sha256="c" * 64
                    )
                self.assertEqual(target.read_bytes(), before)
        target.write_bytes(valid)
    def test_music_same_track_isolated_between_two_projects(self) -> None:
        first_project = self._create_for_write()
        first_id = first_project["project"]["project_id"]
        second_directory = self.projects / "other"
        second_directory.mkdir()
        second_project = self.store.create_project(second_directory, "Other")
        second_id = second_project["project"]["project_id"]
        first_body = _music_body()
        first_body["tempo"]["confirmed_by_artist"] = True
        second_body = _music_body()
        second_body["downbeat"]["confirmed_by_artist"] = True
        first = self.store.write_music_interpretation(
            self.directory, project_id=first_id, track_sha256="d" * 64,
            expected_revision=0, value=first_body
        )
        second = self.store.write_music_interpretation(
            second_directory, project_id=second_id, track_sha256="d" * 64,
            expected_revision=0, value=second_body
        )
        self.assertTrue(first["interpretation"]["tempo"]["confirmed_by_artist"])
        self.assertTrue(second["interpretation"]["downbeat"]["confirmed_by_artist"])
        self.assertFalse(second["interpretation"]["tempo"]["confirmed_by_artist"])
        self.assertFalse(first["interpretation"]["downbeat"]["confirmed_by_artist"])
        self.assertNotEqual(
            self.directory / "state" / "music" / ("d" * 64 + ".json"),
            second_directory / "state" / "music" / ("d" * 64 + ".json"),
        )
    def test_music_project_revision_isolated_from_scratch_revision_and_scope(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        scratch_store = _load_scratch_store()
        scratch = scratch_store.ScratchStore(
            self.root / "scratch-root",
            _ScratchBoundaryAdapter(self.store.boundary),
        )
        scratch_result = scratch.write("e" * 64, 0, _music_body())
        project_result = self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="e" * 64,
            expected_revision=0, value=_music_body()
        )
        self.assertEqual(scratch_result["revision"], 1)
        self.assertEqual(project_result["revision"], 1)
        self.assertEqual(scratch_result["interpretation"]["scope"], {"kind": "scratch"})
        self.assertEqual(
            project_result["interpretation"]["scope"],
            {"kind": "project", "project_id": project_id},
        )
        self.assertEqual(scratch.read("e" * 64), scratch_result)
        self.assertEqual(
            self.store.read_music_interpretation(
                self.directory, project_id=project_id, track_sha256="e" * 64
            ),
            project_result,
        )
    def test_music_write_leaves_manifest_shoot_and_approved_roots_unchanged(self) -> None:
        approved = self.root / "approved"
        approved.mkdir()
        created = self.store.create_project(self.directory, "Project A", approved_roots=[str(approved)])
        project_id = created["project"]["project_id"]
        manifest_path = self.directory / "project.json"
        shoot_path = self.directory / "state" / "shoot.json"
        before_manifest = manifest_path.read_bytes()
        before_shoot = shoot_path.read_bytes()
        before_root_members = tuple(sorted(path.name for path in approved.iterdir()))
        self.store.write_music_interpretation(
            self.directory, project_id=project_id, track_sha256="f" * 64,
            expected_revision=0, value=_music_body()
        )
        self.assertEqual(manifest_path.read_bytes(), before_manifest)
        self.assertEqual(shoot_path.read_bytes(), before_shoot)
        self.assertEqual(tuple(sorted(path.name for path in approved.iterdir())), before_root_members)
        self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8"))["revision"], 1)
        self.assertEqual(json.loads(shoot_path.read_text(encoding="utf-8"))["revision"], 1)
    def test_music_concurrent_same_revision_has_one_winner(self) -> None:
        created = self._create_for_write()
        project_id = created["project"]["project_id"]
        barrier = threading.Barrier(2)
        outcomes: list[tuple[str, object]] = []
        outcome_lock = threading.Lock()

        def writer(confirmed: bool) -> None:
            body = _music_body()
            body["tempo"]["confirmed_by_artist"] = confirmed
            try:
                barrier.wait(timeout=10)
                result = self.store.write_music_interpretation(
                    self.directory, project_id=project_id, track_sha256="a" * 64,
                    expected_revision=0, value=body
                )
            except path_boundary.ProjectError as exc:
                outcome = ("error", exc.code)
            else:
                outcome = ("ok", result["revision"])
            with outcome_lock:
                outcomes.append(outcome)

        threads = [threading.Thread(target=writer, args=(confirmed,)) for confirmed in (True, False)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(len(outcomes), 2)
        self.assertEqual(sorted(outcomes, key=repr), [("error", "music_conflict"), ("ok", 1)])
        final = self.store.read_music_interpretation(
            self.directory, project_id=project_id, track_sha256="a" * 64
        )
        self.assertEqual(final["revision"], 1)
        self.assertEqual(list((self.directory / "state" / "music").glob(".studio-*.tmp")), [])


class RecentProjectTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.hermes_home = self.root / "hermes-home"
        self.hermes_home.mkdir()
        self.projects = self.root / "projects"
        self.projects.mkdir()
        self.plugin_data = self.hermes_home / "plugin-data" / "film-suite"
        self.plugin_data.mkdir(parents=True)
        self.registry = self.plugin_data / "recent-projects.json"
        self.store = project_store.RecentProjectStore(
            hermes_home=self.hermes_home,
            plugin_data_dir=self.plugin_data,
            registry_path=self.registry,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_project(self, label: str) -> tuple[Path, dict[str, str]]:
        directory = self.projects / label.lower().replace(" ", "-")
        directory.mkdir()
        result = project_store.ProjectStore(hermes_home=self.hermes_home).create_project(directory, label)
        return directory, result["project"]

    def test_missing_registry_is_read_only_unavailable_and_public_safe(self) -> None:
        before_members = tuple(sorted(entry.name for entry in self.plugin_data.iterdir()))
        before_stat = self.plugin_data.stat()
        result = self.store.list_recent()
        self.assertEqual(result, {"projects": [], "warning": "recents_unavailable"})
        self.assertFalse(self.registry.exists())
        self.assertEqual(tuple(sorted(entry.name for entry in self.plugin_data.iterdir())), before_members)
        after_stat = self.plugin_data.stat()
        self.assertEqual((after_stat.st_mode, after_stat.st_mtime_ns), (before_stat.st_mode, before_stat.st_mtime_ns))
        self.assertNotIn("directory", json.dumps(result))

    def test_recent_entry_inside_hermes_home_is_unavailable_before_manifest_read(self) -> None:
        inside = self.hermes_home / "projects" / "inside"
        inside.mkdir(parents=True)
        entry = {
            "project_id": "prj_" + "a" * 32,
            "name": "Inside",
            "directory": str(inside),
            "opened_at": "2026-08-20T10:00:00Z",
        }
        self.registry.write_bytes(self.store._encode_entries([entry]))
        with mock.patch.object(
            project_store,
            "_read_regular",
            side_effect=AssertionError("manifest must not be read outside the full boundary"),
        ):
            result = self.store.list_recent()
        self.assertEqual(result["projects"], [{
            "project_id": entry["project_id"],
            "name": entry["name"],
            "available": False,
        }])
        self.assertNotIn("directory", json.dumps(result))

    def test_recent_entries_are_capped_deduplicated_newest_first_and_private(self) -> None:
        projects = [self._make_project(f"Project {index}") for index in range(13)]
        for index, (directory, project) in enumerate(projects):
            warning = self.store.record_recent(
                project["project_id"],
                project["name"],
                directory,
                opened_at=f"2026-08-20T10:{index:02d}:00Z",
            )
            self.assertIsNone(warning)
        first_directory, first_project = projects[0]
        self.assertIsNone(
            self.store.record_recent(
                first_project["project_id"],
                first_project["name"],
                first_directory,
                opened_at="2026-08-20T12:00:00Z",
            )
        )
        result = self.store.list_recent()
        self.assertNotIn("warning", result)
        self.assertEqual(len(result["projects"]), 12)
        self.assertEqual(result["projects"][0], {
            "project_id": first_project["project_id"],
            "name": first_project["name"],
            "available": True,
        })
        self.assertEqual(set(result["projects"][0]), {"project_id", "name", "available"})
        self.assertNotIn("directory", json.dumps(result))
        raw = self.registry.read_bytes()
        self.assertLessEqual(len(raw), 64 * 1024)
        self.assertFalse(raw.startswith(bytes((0xEF, 0xBB, 0xBF))))
        decoded = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(decoded), 12)
        self.assertTrue(all(set(item) == {"project_id", "name", "directory", "opened_at"} for item in decoded))
        self.assertEqual(len({item["project_id"] for item in decoded}), 12)

    def test_corrupt_recent_read_is_strictly_read_only(self) -> None:
        self.registry.write_bytes(b"[{\"future\":true}]")
        before_bytes = self.registry.read_bytes()
        before_members = tuple(sorted(entry.name for entry in self.plugin_data.iterdir()))
        before_registry_stat = self.registry.stat()
        before_parent_stat = self.plugin_data.stat()
        result = self.store.list_recent()
        self.assertEqual(result, {"projects": [], "warning": "recents_unavailable"})
        self.assertEqual(self.registry.read_bytes(), before_bytes)
        self.assertEqual(tuple(sorted(entry.name for entry in self.plugin_data.iterdir())), before_members)
        self.assertEqual((self.registry.stat().st_mtime_ns, self.plugin_data.stat().st_mtime_ns),
                         (before_registry_stat.st_mtime_ns, before_parent_stat.st_mtime_ns))
        self.assertFalse(list(self.plugin_data.glob(".studio-*.tmp")))
        self.assertFalse(list(self.plugin_data.glob("recent-projects.corrupt-*.json")))

    def test_explicit_record_quarantines_corrupt_registry_and_rebuilds_it(self) -> None:
        directory, project = self._make_project("Recovered")
        corrupt = b"{\"schema\":\"future\"}"
        self.registry.write_bytes(corrupt)
        warning = self.store.record_recent(project["project_id"], project["name"], directory)
        self.assertIsNone(warning)
        quarantined = list(self.plugin_data.glob("recent-projects.corrupt-*.json"))
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].read_bytes(), corrupt)
        self.assertEqual(json.loads(self.registry.read_text(encoding="utf-8"))[0]["project_id"], project["project_id"])

    def test_explicit_record_quarantines_oversized_corrupt_registry_without_loading_it(self) -> None:
        directory, project = self._make_project("Oversized Recovered")
        corrupt = b"x" * (project_store.RECENT_REGISTRY_MAX_BYTES + 4096)
        self.registry.write_bytes(corrupt)
        manifest = self.store.project_store.read_project(directory, expected_project_id=project["project_id"])
        with mock.patch.object(
            self.store.boundary,
            "read_handle_bytes",
            wraps=self.store.boundary.read_handle_bytes,
        ) as reader:
            warning = self.store._record_validated(manifest, directory)
        self.assertEqual(reader.call_count, 1)
        self.assertIsNone(warning)
        quarantined = list(self.plugin_data.glob("recent-projects.corrupt-*.json"))
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].stat().st_size, len(corrupt))
        self.assertEqual(json.loads(self.registry.read_text(encoding="utf-8"))[0]["project_id"], project["project_id"])

    def test_missing_project_is_retained_as_unavailable(self) -> None:
        directory, project = self._make_project("Gone")
        self.assertIsNone(self.store.record_recent(project["project_id"], project["name"], directory))
        shutil.rmtree(directory)
        result = self.store.list_recent()
        self.assertEqual(result["projects"], [{
            "project_id": project["project_id"],
            "name": project["name"],
            "available": False,
        }])
        self.assertEqual(json.loads(self.registry.read_text(encoding="utf-8"))[0]["project_id"], project["project_id"])

    def test_open_recent_accepts_only_id_revalidates_manifest_and_has_no_path_projection(self) -> None:
        directory, project = self._make_project("Openable")
        self.assertIsNone(self.store.record_recent(project["project_id"], project["name"], directory))
        opened = self.store.open_recent(project["project_id"])
        self.assertEqual(opened["project_id"], project["project_id"])
        self.assertEqual(opened["name"], project["name"])
        self.assertNotIn("directory", json.dumps(opened))
        with self.assertRaises(path_boundary.ProjectError) as malformed:
            self.store.open_recent("not-a-project-id")
        self.assertEqual(malformed.exception.code, "invalid_project")
        with self.assertRaises(path_boundary.ProjectError) as unknown:
            self.store.open_recent("prj_" + "f" * 32)
        self.assertEqual(unknown.exception.code, "project_not_found")
        (directory / "project.json").write_text(
            json.dumps({**json.loads((directory / "project.json").read_text()), "project_id": "prj_" + "e" * 32}),
            encoding="utf-8",
        )
        with self.assertRaises(path_boundary.ProjectError) as mismatch:
            self.store.open_recent(project["project_id"])
        self.assertEqual(mismatch.exception.code, "project_unavailable")
        self.assertNotIn(str(directory), str(mismatch.exception))

    def test_explicit_open_recent_quarantines_corrupt_registry_without_read_only_repair(self) -> None:
        directory, project = self._make_project("Corrupt Open")
        corrupt = b"[{\"project_id\":\"future\"}]"
        self.registry.write_bytes(corrupt)
        with self.assertRaises(path_boundary.ProjectError) as failure:
            self.store.open_recent(project["project_id"])
        self.assertEqual(failure.exception.code, "project_unavailable")
        quarantined = list(self.plugin_data.glob("recent-projects.corrupt-*.json"))
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].read_bytes(), corrupt)
        self.assertEqual(json.loads(self.registry.read_text(encoding="utf-8")), [])
        self.assertNotIn(str(self.registry), str(failure.exception))

    def test_recent_corrupt_future_duplicate_bom_and_oversize_reads_are_warning_only(self) -> None:
        malformed = [
            b"{}",
            b"[{\"project_id\":\"prj_" + b"a" * 32 + b"\",\"project_id\":\"prj_" + b"b" * 32 + b"\"}]",
            bytes((0xEF, 0xBB, 0xBF)) + b"[]",
            b"x" * (project_store.RECENT_REGISTRY_MAX_BYTES + 1),
        ]
        for raw in malformed:
            with self.subTest(raw_prefix=raw[:12]):
                self.registry.write_bytes(raw)
                before = self.registry.read_bytes()
                self.assertEqual(self.store.list_recent(), {"projects": [], "warning": "recents_unavailable"})
                self.assertEqual(self.registry.read_bytes(), before)
                self.assertFalse(list(self.plugin_data.glob("recent-projects.corrupt-*.json")))

    def test_recents_write_failure_warns_without_rolling_back_successful_open(self) -> None:
        directory, project = self._make_project("Write Failure")
        self.assertIsNone(self.store.record_recent(project["project_id"], project["name"], directory))
        before_manifest = (directory / "project.json").read_bytes()
        with mock.patch.object(self.store, "_write_registry", side_effect=path_boundary.ProjectError("recents_unavailable", "injected")):
            opened = self.store.open_recent(project["project_id"])
        self.assertEqual(opened["project_id"], project["project_id"])
        self.assertEqual(opened["warning"], "recents_unavailable")
        self.assertEqual((directory / "project.json").read_bytes(), before_manifest)

    def test_twenty_five_two_process_recent_writer_barriers_have_no_lost_update(self) -> None:
        first_directory, first = self._make_project("Race First")
        second_directory, second = self._make_project("Race Second")
        for iteration in range(25):
            barrier = self.root / f"race-{iteration}"
            barrier.mkdir()
            start = barrier / "start"
            workers: list[tuple[multiprocessing.Process, Path]] = []
            result_paths: list[Path] = []
            for index, (directory, project) in enumerate(((first_directory, first), (second_directory, second))):
                ready = barrier / f"ready-{index}"
                result = barrier / f"result-{index}"
                result_paths.append(result)
                worker = multiprocessing.Process(
                    target=_recent_writer_worker,
                    args=(
                        str(self.hermes_home), project["project_id"], project["name"], str(directory),
                        str(ready), str(start), str(result), f"2026-08-20T10:{iteration:02d}:{index:02d}Z",
                    ),
                )
                workers.append((worker, ready))
                worker.start()
            try:
                deadline = time.monotonic() + 90
                while not all(marker.exists() for _, marker in workers):
                    if time.monotonic() >= deadline:
                        self.fail("recent writers did not reach the barrier")
                    time.sleep(0.005)
                start.touch()
                for worker, _ready in workers:
                    worker.join(90)
                    self.assertEqual(worker.exitcode, 0)
            finally:
                for worker, _ready in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join(30)
            self.assertEqual(sorted(path.read_text(encoding="ascii") for path in result_paths), ["ok", "ok"])
            listed = self.store.list_recent()
            self.assertNotIn("warning", listed)
            self.assertEqual(
                {item["project_id"] for item in listed["projects"]},
                {first["project_id"], second["project_id"]},
            )

    def test_recents_write_faults_warn_and_leave_project_files_unchanged(self) -> None:
        directory, project = self._make_project("Faults")
        manifest_before = (directory / "project.json").read_bytes()
        for fault in ("stage", "flush", "replace", "parent"):
            with self.subTest(fault=fault):
                self.registry.unlink(missing_ok=True)
                for candidate in self.plugin_data.glob(".studio-*.tmp"):
                    candidate.unlink()
                if fault == "stage":
                    patcher = mock.patch.object(project_store, "_stage_temp", side_effect=OSError("stage"))
                elif fault == "flush":
                    patcher = mock.patch.object(project_store, "_flush_private_file", side_effect=OSError("flush"))
                elif fault == "replace":
                    patcher = mock.patch.object(project_store, "_replace_temp", side_effect=OSError("replace"))
                else:
                    patcher = mock.patch.object(project_store, "_fsync_parent", side_effect=OSError("parent"))
                with patcher:
                    warning = self.store.record_recent(project["project_id"], project["name"], directory)
                self.assertEqual(warning, "recents_unavailable")
                self.assertEqual((directory / "project.json").read_bytes(), manifest_before)
                self.assertNotIn(str(directory), warning)
                self.assertFalse(list(self.plugin_data.glob(".studio-*.tmp")))

    def test_recent_temp_cleanup_exact_unlink_preserves_rebound_foreign_temp(self) -> None:
        temp = self.plugin_data / (".studio-" + "f" * 32 + ".tmp")
        payload = b"recent-owned-temp"
        temp.write_bytes(payload)
        expected = self.store._private_file_identity(temp)
        real_unlink = project_store.unlink_handle_bound

        def rebound_exact(
            path: Path,
            observed: object,
            *,
            parent_expected: object,
            expected_sha256: str | None,
            max_bytes: int,
        ) -> bool:
            self.assertIs(path, temp)
            self.assertIs(observed, expected)
            self.assertEqual(expected_sha256, hashlib.sha256(payload).hexdigest())
            foreign = path.with_name(path.name + ".foreign")
            foreign.write_bytes(b"foreign-recent-temp")
            path.unlink()
            foreign.rename(path)
            return real_unlink(
                path,
                observed,
                parent_expected=parent_expected,
                expected_sha256=expected_sha256,
                max_bytes=max_bytes,
            )

        with mock.patch.object(project_store, "unlink_handle_bound", side_effect=rebound_exact) as exact_unlink:
            self.store._private_cleanup_temp(temp, expected, payload)

        exact_unlink.assert_called_once()
        self.assertEqual(temp.read_bytes(), b"foreign-recent-temp")

    def test_corrupt_quarantine_race_preserves_rebound_bytes_and_fails_closed(self) -> None:
        directory, project = self._make_project("Quarantine Race")
        corrupt = b"{\"future\":true}"
        foreign = b"{\"foreign\":true}"
        self.registry.write_bytes(corrupt)
        real_snapshot = self.store._registry_snapshot
        calls = 0

        def race_snapshot():
            nonlocal calls
            calls += 1
            result = real_snapshot()
            if calls == 2:
                self.registry.write_bytes(foreign)
            return result

        with mock.patch.object(self.store, "_registry_snapshot", side_effect=race_snapshot):
            warning = self.store.record_recent(project["project_id"], project["name"], directory)
        self.assertEqual(warning, "recents_unavailable")
        self.assertEqual(self.registry.read_bytes(), foreign)
        self.assertFalse(list(self.plugin_data.glob("recent-projects.corrupt-*.json")))

    def test_quarantine_final_window_swap_preserves_foreign_and_never_quarantines_it(self) -> None:
        directory, project = self._make_project("Final Window Race")
        corrupt = b"{\"future\":true}"
        foreign = b"{\"foreign-final-window\":true}"
        self.registry.write_bytes(corrupt)
        real_link = getattr(project_store, "_quarantine_link", None)
        self.assertIsNotNone(real_link)

        def swap_after_final_check(source: Path, target: Path, expected: Any, parent_identity: Any) -> None:
            self.registry.write_bytes(foreign)
            assert real_link is not None
            real_link(source, target, expected, parent_identity)

        with mock.patch.object(project_store, "_quarantine_link", side_effect=swap_after_final_check, create=True):
            warning = self.store.record_recent(project["project_id"], project["name"], directory)
        self.assertEqual(warning, "recents_unavailable")
        self.assertEqual(self.registry.read_bytes(), foreign)
        self.assertFalse(any(path.read_bytes() == foreign for path in self.plugin_data.glob("recent-projects.corrupt-*.json")))

    def test_quarantine_revalidates_parent_before_and_after_publication(self) -> None:
        directory, project = self._make_project("Quarantine Parent")
        self.registry.write_bytes(b"{\"future\":true}")
        real_revalidate = self.store._private_revalidate_directory
        calls = 0

        def count_revalidate(path: Path, expected: Any) -> None:
            nonlocal calls
            calls += 1
            real_revalidate(path, expected)

        with mock.patch.object(self.store, "_private_revalidate_directory", side_effect=count_revalidate):
            self.assertIsNone(self.store.record_recent(project["project_id"], project["name"], directory))
        self.assertGreaterEqual(calls, 3)

    def test_quarantine_name_collision_preserves_corrupt_registry(self) -> None:
        directory, project = self._make_project("Quarantine Collision")
        corrupt = b"{\"future\":true}"
        self.registry.write_bytes(corrupt)
        collision = self.plugin_data / ("recent-projects.corrupt-20260820T100000Z-" + "a" * 32 + ".json")
        collision.write_bytes(b"foreign")
        with mock.patch.object(
            project_store,
            "_now_timestamp", return_value="2026-08-20T10:00:00Z"
        ), mock.patch.object(
            project_store.secrets, "token_hex", return_value="a" * 16
        ):
            warning = self.store.record_recent(project["project_id"], project["name"], directory)
        self.assertEqual(warning, "recents_unavailable")
        self.assertEqual(self.registry.read_bytes(), corrupt)
        self.assertEqual(collision.read_bytes(), b"foreign")

    def test_quarantine_cleanup_preserves_foreign_target_replacement_after_source_unlink_failure(self) -> None:
        directory, project = self._make_project("Quarantine Cleanup Replacement")
        corrupt = b"{\"future\":true}"
        foreign = b"{\"foreign-target\":true}"
        self.registry.write_bytes(corrupt)
        def fail_source_unlink(
            path: Path,
            expected: Any,
            *,
            parent_expected: Any,
            expected_sha256: str | None = None,
            max_bytes: int,
        ) -> bool:
            self.assertEqual(path, self.registry)
            targets = list(self.plugin_data.glob("recent-projects.corrupt-*.json"))
            self.assertEqual(len(targets), 1)
            replacement = self.plugin_data / ".foreign-quarantine-target"
            replacement.write_bytes(foreign)
            targets[0].unlink()
            replacement.rename(targets[0])
            return False

        with mock.patch.object(project_store, "unlink_handle_bound", side_effect=fail_source_unlink):
            warning = self.store.record_recent(project["project_id"], project["name"], directory)
        self.assertEqual(warning, "recents_unavailable")
        self.assertEqual(self.registry.read_bytes(), corrupt)
        targets = list(self.plugin_data.glob("recent-projects.corrupt-*.json"))
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].read_bytes(), foreign)

    def test_quarantine_same_object_mutation_after_source_unlink_failure_is_preserved(self) -> None:
        directory, project = self._make_project("Quarantine Same Object Mutation")
        corrupt = b"{\"future\":true}"
        mutated = b"{\"future\":truE}"
        self.registry.write_bytes(corrupt)
        real_hash = project_store._hash_regular_file

        def fail_source_unlink(
            path: Path,
            expected: Any,
            *,
            parent_expected: Any,
            expected_sha256: str | None = None,
            max_bytes: int,
        ) -> bool:
            self.assertEqual(path, self.registry)
            targets = list(self.plugin_data.glob("recent-projects.corrupt-*.json"))
            self.assertEqual(len(targets), 1)
            targets[0].write_bytes(mutated)
            return False

        def reject_post_publication_hash(boundary: Any, path: Path, expected: Any, *, max_bytes: int) -> Any:
            if path.parent == self.plugin_data and path.name.startswith("recent-projects.corrupt-"):
                raise AssertionError("published quarantine must not be hashed for rollback cleanup")
            return real_hash(boundary, path, expected, max_bytes=max_bytes)

        with mock.patch.object(project_store, "unlink_handle_bound", side_effect=fail_source_unlink), mock.patch.object(
            project_store, "_hash_regular_file", side_effect=reject_post_publication_hash
        ):
            warning = self.store.record_recent(project["project_id"], project["name"], directory)
        self.assertEqual(warning, "recents_unavailable")
        self.assertEqual(self.registry.read_bytes(), mutated)
        targets = list(self.plugin_data.glob("recent-projects.corrupt-*.json"))
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].read_bytes(), mutated)
        self.assertNotIn(str(directory), warning)

    def test_quarantine_source_unlink_failure_preserves_original_artifact(self) -> None:
        directory, project = self._make_project("Quarantine Source Unlink Failure")
        corrupt = b"{\"future\":true}"
        self.registry.write_bytes(corrupt)
        real_unlink = self.store._private_unlink

        def fail_source_unlink(path: Path, expected: Any, payload: bytes | None = None) -> bool:
            if path == self.registry:
                return False
            return real_unlink(path, expected, payload)

        with mock.patch.object(self.store, "_private_unlink", side_effect=fail_source_unlink):
            warning = self.store.record_recent(project["project_id"], project["name"], directory)
        self.assertEqual(warning, "recents_unavailable")
        self.assertEqual(self.registry.read_bytes(), corrupt)
        targets = list(self.plugin_data.glob("recent-projects.corrupt-*.json"))
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].read_bytes(), corrupt)
        self.assertNotIn(str(directory), warning)

    def test_posix_exact_unlink_deletes_expected_source_after_exchange(self) -> None:
        expected = path_boundary.PathIdentity("/private/source", 1, 42, False, 7)
        placeholder_identity = path_boundary.PathIdentity("/private/placeholder", 1, 43, False, 0)
        parent_handle = mock.Mock(raw=51)
        source_handle = mock.Mock(raw=52)
        displaced_handle = mock.Mock(raw=53)
        placeholder_handle = mock.Mock(raw=54)
        opened = iter(
            [
                (source_handle, expected),
                (displaced_handle, expected),
            ]
        )
        exchanges: list[tuple[str, str]] = []
        moves: list[tuple[str, object]] = []

        def record_exchange(parent_fd: int, source_name: str, placeholder_name: str) -> None:
            del parent_fd
            exchanges.append((source_name, placeholder_name))

        def record_move(
            parent: object,
            parent_path: Path,
            name: str,
            identity: object,
            *,
            expected_sha256: str | None,
            max_bytes: int,
        ) -> bool:
            del parent, parent_path, expected_sha256, max_bytes
            moves.append((name, identity))
            return True

        with mock.patch.object(
            path_boundary, "_open_child_existing", side_effect=lambda *args, **kwargs: next(opened)
        ), mock.patch.object(
            path_boundary, "_hash_handle", side_effect=[("source-hash", 7), ("source-hash", 7)]
        ), mock.patch.object(
            path_boundary, "_identity_from_handle", return_value=expected
        ), mock.patch.object(
            path_boundary,
            "_posix_create_tombstone",
            return_value=(".owned.tmp", placeholder_handle, placeholder_identity),
        ), mock.patch.object(
            path_boundary, "_posix_rename_exchange", side_effect=record_exchange
        ), mock.patch.object(
            path_boundary, "_posix_move_owned_placeholder", side_effect=record_move
        ):
            self.assertTrue(
                path_boundary._posix_unlink_exact(
                    parent_handle,
                    Path("/private"),
                    "source",
                    expected,
                    expected_sha256=None,
                    max_bytes=7,
                )
            )

        self.assertEqual(exchanges, [("source", ".owned.tmp")])
        self.assertEqual([name for name, _identity in moves], ["source"])
        self.assertIs(moves[0][1], placeholder_identity)

    def test_posix_exact_unlink_hash_mutation_rolls_back_without_deleting(self) -> None:
        expected = path_boundary.PathIdentity("/private/source", 1, 52, False, 7)
        placeholder_identity = path_boundary.PathIdentity("/private/placeholder", 1, 53, False, 0)
        parent_handle = mock.Mock(raw=61)
        source_handle = mock.Mock(raw=62)
        displaced_handle = mock.Mock(raw=63)
        placeholder_handle = mock.Mock(raw=64)
        opened = iter(
            [
                (source_handle, expected),
                (displaced_handle, expected),
                (mock.Mock(raw=65), placeholder_identity),
                (mock.Mock(raw=66), expected),
                (mock.Mock(raw=67), expected),
            ]
        )
        exchanges: list[tuple[str, str]] = []

        with mock.patch.object(
            path_boundary, "_open_child_existing", side_effect=lambda *args, **kwargs: next(opened)
        ), mock.patch.object(
            path_boundary, "_hash_handle", side_effect=[("before", 7), ("after", 7)]
        ), mock.patch.object(
            path_boundary, "_identity_from_handle", return_value=expected
        ), mock.patch.object(
            path_boundary,
            "_posix_create_tombstone",
            return_value=(".owned.tmp", placeholder_handle, placeholder_identity),
        ), mock.patch.object(
            path_boundary,
            "_posix_rename_exchange",
            side_effect=lambda parent_fd, source_name, placeholder_name: exchanges.append(
                (source_name, placeholder_name)
            ),
        ):
            self.assertFalse(
                path_boundary._posix_unlink_exact(
                    parent_handle,
                    Path("/private"),
                    "source",
                    expected,
                    expected_sha256=None,
                    max_bytes=7,
                )
            )

        self.assertEqual(exchanges, [("source", ".owned.tmp"), ("source", ".owned.tmp")])

    def test_rollback_profile_key_uses_exact_unlink_primitive(self) -> None:
        key_path = self.plugin_data / "rollback-key"
        payload = b"k" * 32
        key_path.write_bytes(payload)
        expected = self.store._private_file_identity(key_path)
        parent_expected = self.store._private_directory_identity(self.plugin_data)

        def pretend_exact_unlink(*args: object, **kwargs: object) -> bool:
            del args, kwargs
            key_path.unlink()
            return True

        with mock.patch.object(
            path_boundary, "unlink_handle_bound", side_effect=pretend_exact_unlink
        ) as exact_unlink:
            self.assertTrue(
                path_boundary._rollback_profile_identity_key(
                    key_path,
                    self.plugin_data,
                    expected=expected,
                    parent_expected=parent_expected,
                    expected_sha256=hashlib.sha256(payload).hexdigest(),
                )
            )

        exact_unlink.assert_called_once()
        self.assertFalse(key_path.exists())

    def test_project_store_owned_cleanup_uses_exact_unlink_primitive(self) -> None:
        path = self.projects / ".studio-owned.tmp"
        payload = b"owned"
        path.write_bytes(payload)
        expected = self.store._private_file_identity(path)

        def pretend_exact_unlink(*args: object, **kwargs: object) -> bool:
            del args, kwargs
            path.unlink()
            return True

        with mock.patch.object(
            project_store, "unlink_handle_bound", side_effect=pretend_exact_unlink
        ) as exact_unlink:
            self.assertTrue(
                project_store._unlink_owned_file(
                    self.store.boundary,
                    path,
                    expected=expected,
                    payload=payload,
                    max_bytes=64,
                )
            )

        exact_unlink.assert_called_once()
        self.assertFalse(path.exists())

    def test_staged_temp_cleanup_uses_exact_unlink_primitive(self) -> None:
        path = self.projects / (".studio-" + "a" * 32 + ".tmp")
        payload = b"staged"
        path.write_bytes(payload)
        expected_native = project_store._capture_staged_temp_identity(path)
        self.assertIsNotNone(expected_native)
        self.assertTrue(expected_native.matches(path.lstat()))
        self.assertEqual(path.parent, self.projects)

        def pretend_exact_unlink(*args: object, **kwargs: object) -> bool:
            del args, kwargs
            path.unlink()
            return True

        with mock.patch.object(
            project_store, "unlink_handle_bound", side_effect=pretend_exact_unlink
        ) as exact_unlink:
            result = project_store._unlink_staged_temp_without_identity(
                self.store.boundary,
                self.projects,
                path,
                expected_identity=expected_native,
                payload=payload,
                max_bytes=64,
            )
            self.assertTrue(result, f"exact unlink call: {exact_unlink.call_args!r}")

        exact_unlink.assert_called_once()
        self.assertFalse(path.exists())

    def test_posix_quarantine_links_open_expected_source_with_empty_path(self) -> None:
        parent = self.plugin_data
        source = self.registry
        target = parent / "recent-projects.corrupt-test.json"

        class FakeIdentity:
            size = 7
            is_directory = False

            def same_object(self, other: object) -> bool:
                return other is self

        class FakeHandle:
            def __init__(self, raw: int) -> None:
                self.raw = raw
                self.closed = False

            def close(self) -> None:
                self.closed = True

        expected = FakeIdentity()
        parent_handle = FakeHandle(41)
        source_handle = FakeHandle(43)
        calls: list[tuple[int, int, str]] = []

        def fake_open(path: Path, *, directory: bool, **kwargs: object) -> tuple[FakeHandle, FakeIdentity]:
            del kwargs
            return (parent_handle, expected) if directory else (source_handle, expected)

        def fake_child(
            parent_handle_arg: object,
            parent_path_arg: Path,
            name_arg: str,
            *,
            directory: bool,
        ) -> tuple[FakeHandle, FakeIdentity]:
            del parent_handle_arg, parent_path_arg, name_arg, directory
            return source_handle, expected

        def fake_link(source_fd: int, parent_fd: int, name: str) -> str:
            calls.append((source_fd, parent_fd, name))
            return "hash"

        with mock.patch.object(project_store.os, "name", "posix"), mock.patch.object(
            project_store, "_open_existing", side_effect=fake_open
        ), mock.patch.object(
            project_store, "_open_child_existing", side_effect=fake_child, create=True
        ), mock.patch.object(
            project_store, "_hash_handle", return_value=("hash", 7), create=True
        ), mock.patch.object(
            project_store, "_identity_from_handle", return_value=expected
        ), mock.patch.object(
            project_store, "_posix_linkat_empty_path", side_effect=fake_link, create=True
        ), mock.patch.object(project_store.os, "link", side_effect=AssertionError("pathname link fallback")):
            linked_hash = project_store._quarantine_link(source, target, expected, expected)

        self.assertEqual(linked_hash, "hash")
        self.assertEqual(calls, [(43, 41, target.name)])
        self.assertTrue(parent_handle.closed)
        self.assertTrue(source_handle.closed)

    @unittest.skipIf(os.name == "nt", "requires real POSIX linkat")
    def test_posix_linkat_capability_denial_uses_proc_fd_fallback(self) -> None:
        calls: list[tuple[int, bytes, int, bytes, int]] = []

        class FakeLinkat:
            argtypes: object = None
            restype: object = None

            def __call__(self, old_dir_fd: int, old_path: object, new_dir_fd: int, new_path: object, flags: int) -> int:
                old_bytes = old_path.value if hasattr(old_path, "value") else bytes(old_path)
                new_bytes = new_path.value if hasattr(new_path, "value") else bytes(new_path)
                calls.append((int(old_dir_fd), old_bytes, int(new_dir_fd), new_bytes, int(flags)))
                if len(calls) == 1:
                    ctypes.set_errno(errno.ENOENT)
                    return -1
                return 0

        class FakeLibc:
            linkat = FakeLinkat()

        source_info = mock.Mock(st_mode=stat.S_IFREG | 0o600, st_dev=7, st_ino=11, st_size=7)
        with mock.patch.object(path_boundary.ctypes, "CDLL", return_value=FakeLibc()), mock.patch.object(
            path_boundary.os, "fstat", return_value=source_info
        ), mock.patch.object(path_boundary.os, "stat", return_value=source_info):
            path_boundary._posix_linkat_empty_path(43, 41, "target")

        self.assertEqual(calls, [
            (43, b"", 41, b"target", path_boundary._AT_EMPTY_PATH),
            (path_boundary._AT_FDCWD, b"/proc/self/fd/43", 41, b"target", path_boundary._AT_SYMLINK_FOLLOW),
        ])

    @unittest.skipIf(os.name == "nt", "requires real POSIX linkat")
    def test_posix_linkat_proc_fd_mismatch_fails_closed(self) -> None:
        calls: list[tuple[int, bytes, int, bytes, int]] = []

        class FakeLinkat:
            argtypes: object = None
            restype: object = None

            def __call__(self, old_dir_fd: int, old_path: object, new_dir_fd: int, new_path: object, flags: int) -> int:
                old_bytes = old_path.value if hasattr(old_path, "value") else bytes(old_path)
                new_bytes = new_path.value if hasattr(new_path, "value") else bytes(new_path)
                calls.append((int(old_dir_fd), old_bytes, int(new_dir_fd), new_bytes, int(flags)))
                ctypes.set_errno(errno.ENOENT)
                return -1

        class FakeLibc:
            linkat = FakeLinkat()

        source_info = mock.Mock(st_mode=stat.S_IFREG | 0o600, st_dev=7, st_ino=11, st_size=7)
        proc_info = mock.Mock(st_mode=stat.S_IFREG | 0o600, st_dev=7, st_ino=12, st_size=7)
        with mock.patch.object(path_boundary.ctypes, "CDLL", return_value=FakeLibc()), mock.patch.object(
            path_boundary.os, "fstat", return_value=source_info
        ), mock.patch.object(path_boundary.os, "stat", return_value=proc_info):
            with self.assertRaises(OSError):
                path_boundary._posix_linkat_empty_path(43, 41, "target")

        self.assertEqual(len(calls), 1)

    @unittest.skipIf(os.name == "nt", "requires real POSIX linkat")
    def test_posix_quarantine_proc_fd_fallback_is_bound_to_open_source(self) -> None:
        parent = self.plugin_data
        source = self.registry
        target = parent / "recent-projects.corrupt-proc-fd.json"
        owned = b"owned-before-source-swap"
        foreign = b"foreign-after-source-swap"
        source.write_bytes(owned)
        expected = self.store._private_file_identity(source)
        parent_expected = self.store._private_directory_identity(parent)
        real_hash = project_store._hash_handle
        swapped = False

        def hash_then_swap(handle: object, *, max_bytes: int) -> tuple[str, int]:
            nonlocal swapped
            result = real_hash(handle, max_bytes=max_bytes)
            if not swapped:
                detached = source.with_name(source.name + ".detached")
                source.rename(detached)
                source.write_bytes(foreign)
                swapped = True
            return result

        with mock.patch.object(project_store, "_hash_handle", side_effect=hash_then_swap):
            linked_hash = project_store._quarantine_link(source, target, expected, parent_expected)

        self.assertTrue(swapped)
        self.assertEqual(linked_hash, hashlib.sha256(owned).hexdigest())
        self.assertEqual(source.read_bytes(), foreign)
        self.assertEqual(target.read_bytes(), owned)
        self.assertEqual(target.stat().st_dev, expected.volume_serial)
        self.assertEqual(target.stat().st_ino, expected.file_id)

    def test_posix_quarantine_fails_closed_when_empty_path_link_is_unavailable(self) -> None:
        parent = self.plugin_data
        source = self.registry
        target = parent / "recent-projects.corrupt-unavailable.json"

        class FakeIdentity:
            size = 7
            is_directory = False

            def same_object(self, other: object) -> bool:
                return other is self

        class FakeHandle:
            raw = 47
            closed = False

            def close(self) -> None:
                self.closed = True

        expected = FakeIdentity()
        with mock.patch.object(project_store.os, "name", "posix"), mock.patch.object(
            project_store, "_open_existing", return_value=(FakeHandle(), expected)
        ), mock.patch.object(
            project_store, "_open_child_existing", return_value=(FakeHandle(), expected), create=True
        ), mock.patch.object(
            project_store, "_hash_handle", return_value=("hash", 7), create=True
        ), mock.patch.object(
            project_store, "_identity_from_handle", return_value=expected
        ), mock.patch.object(
            project_store,
            "_posix_linkat_empty_path",
            side_effect=OSError(errno.ENOSYS, "linkat unavailable"),
            create=True,
        ), mock.patch.object(project_store.os, "link", return_value=None) as pathname_link:
            with self.assertRaises(OSError):
                project_store._quarantine_link(source, target, expected, expected)

        pathname_link.assert_not_called()

    def test_windows_private_unlink_disposes_exact_handle_and_preserves_replacement(self) -> None:
        if os.name != "nt":
            return
        corrupt = b"{\"future\":true}"
        foreign = b"{\"foreign-source\":true}"
        self.registry.write_bytes(corrupt)
        expected = self.store._private_file_identity(self.registry)
        detached = self.root / "detached-registry.json"
        real_disposition = path_boundary._set_file_disposition
        handles: list[Any] = []

        def swap_before_disposition(handle: Any) -> None:
            handles.append(handle)
            self.registry.rename(detached)
            self.registry.write_bytes(foreign)
            real_disposition(handle)

        with mock.patch.object(
            path_boundary,
            "_set_file_disposition",
            side_effect=swap_before_disposition,
        ):
            self.assertTrue(self.store._private_unlink(self.registry, expected, payload=corrupt))
        self.assertEqual(self.registry.read_bytes(), foreign)
        self.assertFalse(detached.exists())
        self.assertEqual(len(handles), 1)
        self.assertTrue(handles[0].closed)

    def test_posix_private_unlink_uses_pinned_parent_and_removes_owned_source(self) -> None:
        if os.name == "nt":
            return
        payload = b"posix-owned-source"
        self.registry.write_bytes(payload)
        expected = self.store._private_file_identity(self.registry)
        self.assertTrue(self.store._private_unlink(self.registry, expected, payload=payload))
        self.assertFalse(self.registry.exists())

    def test_windows_quarantine_parent_rebind_after_final_check_never_links_foreign_parent(self) -> None:
        if os.name != "nt":
            return
        directory, project = self._make_project("Quarantine Windows Parent Rebind")
        corrupt = b"{\"future\":true}"
        foreign = b"{\"foreign-parent\":true}"
        self.registry.write_bytes(corrupt)
        original_parent = self.plugin_data
        detached_parent = self.root / "plugin-data-detached"
        rebound_parent = self.root / "plugin-data-rebound"
        real_native_link = project_store.win_link_handle_no_replace
        hook_reached = False
        rebind_error: OSError | None = None

        def rebind_parent() -> bool:
            nonlocal rebind_error
            if rebound_parent.exists():
                return True
            try:
                original_parent.rename(detached_parent)
            except OSError as exc:
                rebind_error = exc
                return False
            rebound_parent.mkdir()
            (rebound_parent / self.registry.name).write_bytes(foreign)
            return True

        def racing_native_link(source_handle: Any, parent_handle: Any, name: str) -> None:
            nonlocal hook_reached
            hook_reached = True
            rebind_parent()
            real_native_link(source_handle, parent_handle, name)

        with mock.patch.object(
            project_store,
            "win_link_handle_no_replace",
            side_effect=racing_native_link,
        ):
            warning = self.store.record_recent(project["project_id"], project["name"], directory)
        self.assertTrue(hook_reached)
        if rebind_error is None:
            self.assertEqual(warning, "recents_unavailable")
            self.assertEqual((rebound_parent / self.registry.name).read_bytes(), foreign)
            self.assertFalse(list(rebound_parent.glob("recent-projects.corrupt-*.json")))
            quarantine_parent = detached_parent
        else:
            self.assertEqual(getattr(rebind_error, "winerror", None), 5)
            self.assertIsNone(warning)
            self.assertFalse(rebound_parent.exists())
            quarantine_parent = original_parent
        targets = list(quarantine_parent.glob("recent-projects.corrupt-*.json"))
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].read_bytes(), corrupt)

if __name__ == "__main__":
    unittest.main()
