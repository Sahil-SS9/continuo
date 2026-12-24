from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

from tests.backend.helpers import add_hermes_agent_to_sys_path, repository_root, own_name


_GENERATION_PACKAGE = "composition_root_test_generation"
_STUDIO_PACKAGE = "composition_root_test_studio"


def _load_package(name: str, directory: Path) -> ModuleType:
    for loaded in list(sys.modules):
        if loaded == name or loaded.startswith(f"{name}."):
            sys.modules.pop(loaded, None)
    spec = importlib.util.spec_from_file_location(
        name,
        directory / "__init__.py",
        submodule_search_locations=[str(directory)],
    )
    assert spec is not None and spec.loader is not None
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    spec.loader.exec_module(package)
    return package


def _load_root() -> tuple[ModuleType, ModuleType, ModuleType]:
    dashboard = repository_root() / "backend" / "film-suite" / "dashboard"
    generation = _load_package(_GENERATION_PACKAGE, dashboard / "generation")
    studio = _load_package(_STUDIO_PACKAGE, dashboard / "studio_core")
    composition = importlib.import_module(f"{_STUDIO_PACKAGE}.image_core.composition_root")
    return generation, studio, composition


def test_open_bootstraps_real_profile_owned_image_film_components() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home

        root = composition.ImageFilmCompositionRoot.open()
        try:
            assert type(root._profile_boundary) is studio.PathBoundary
            assert type(root._image_owner).__name__ == "HmacImageOwnerAuthority"
            assert type(root._image_store).__name__ == "ImageStateStore"
            assert type(root._producer_jobs).__name__ == "ImageProducerJobStore"
            assert root._image_owner.receipt_key_fingerprint == hashlib.sha256(
                (home / "plugin-data" / "film-suite" / "path-identity.key").read_bytes()
            ).hexdigest()
        finally:
            root.close()


def test_open_project_constructs_opaque_real_bundle_without_writes() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            project_boundary = studio.PathBoundary(hermes_home=home)
            project_store = studio.ProjectStore(boundary=project_boundary)
            project_store.create_project(project_dir, "Project")
            project_id = project_store.read_project(project_dir)["project_id"]
            before = {
                path.relative_to(project_dir): path.read_bytes()
                for path in project_dir.rglob("*")
                if path.is_file()
            }
            bundle = root.open_project(project_dir, expected_project_id=project_id)
            assert bundle.project_id == project_id
            assert not hasattr(bundle, "__dict__")
            assert type(bundle.image_store).__name__ == "ImageStateStore"
            assert type(bundle.film_store).__name__ == "FilmBindingStore"
            assert type(bundle.adoption).__name__ == "FilmAdoptionService"
            assert type(bundle.attach).__name__ == "ImageAttachService"
            assert bundle.image_owner is bundle.film_owner
            assert bundle.image_store.authority is bundle.image_owner
            assert bundle.film_store.authority is bundle.image_owner
            assert bundle.producer_jobs is root._producer_jobs
            assert root.open_project(project_dir, expected_project_id=project_id) is bundle
            after = {
                path.relative_to(project_dir): path.read_bytes()
                for path in project_dir.rglob("*")
                if path.is_file()
            }
            assert after == before
        finally:
            root.close()


def test_root_signature_has_no_dependency_injection_and_close_is_finite() -> None:
    _generation, _studio, composition = _load_root()
    import inspect

    assert list(inspect.signature(composition.ImageFilmCompositionRoot.open).parameters) == []
    assert list(inspect.signature(composition.ImageFilmCompositionRoot).parameters) == []
    assert "authority" not in composition.ImageFilmCompositionRoot.__dict__
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        root.close()
        root.close()
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            root.open_project(Path(temporary) / "missing", expected_project_id="prj_" + "0" * 32)
        assert exc_info.value.code == "root_closed"


def test_project_preflight_failures_do_not_populate_cache() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            with pytest.raises(composition.ImageFilmCompositionError) as missing:
                root.open_project(base / "missing", expected_project_id="prj_" + "0" * 32)
            assert missing.value.code == "project_not_found"
            assert root._bundles == {}
            project_store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            project_store.create_project(project_dir, "Project")
            project_id = project_store.read_project(project_dir)["project_id"]
            wrong_id = "prj_" + ("0" if project_id[4] != "0" else "1") + project_id[5:]
            with pytest.raises(composition.ImageFilmCompositionError) as mismatch:
                root.open_project(project_dir, expected_project_id=wrong_id)
            assert mismatch.value.code == "project_scope_mismatch"
            assert root._bundles == {}
            file_path = base / "not-a-directory"
            file_path.write_bytes(b"x")
            with pytest.raises(composition.ImageFilmCompositionError) as invalid:
                root.open_project(file_path, expected_project_id=project_id)
            assert invalid.value.code == "invalid_project"
            assert root._bundles == {}
        finally:
            root.close()


def test_two_projects_share_profile_image_and_jobs_but_isolate_film_state() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        first_dir = base / "first-project"
        second_dir = base / "second-project"
        first_dir.mkdir()
        second_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            store.create_project(first_dir, "First")
            store.create_project(second_dir, "Second")
            first_id = store.read_project(first_dir)["project_id"]
            second_id = store.read_project(second_dir)["project_id"]
            first = root.open_project(first_dir, expected_project_id=first_id)
            second = root.open_project(second_dir, expected_project_id=second_id)
            assert first is not second
            assert first.film_store is not second.film_store
            assert first.adoption is not second.adoption
            assert first.image_store is second.image_store is root._image_store
            assert first.producer_jobs is second.producer_jobs is root._producer_jobs
            assert first.image_owner is second.image_owner is first.film_owner is second.film_owner
        finally:
            root.close()


def test_close_invalidates_bundle_without_deleting_profile_or_project_bytes() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
        store.create_project(project_dir, "Project")
        project_id = store.read_project(project_dir)["project_id"]
        bundle = root.open_project(project_dir, expected_project_id=project_id)
        snapshot = {
            path.relative_to(base): path.read_bytes()
            for path in base.rglob("*")
            if path.is_file()
        }
        root.close()
        root.close()
        with pytest.raises(composition.ImageFilmCompositionError) as root_error:
            root._require_open()
        assert root_error.value.code == "root_closed"
        with pytest.raises(composition.ImageFilmCompositionError) as bundle_error:
            _ = bundle.project_id
        assert bundle_error.value.code == "root_closed"
        assert {
            path.relative_to(base): path.read_bytes()
            for path in base.rglob("*")
            if path.is_file()
        } == snapshot


def test_same_spelling_project_replacement_refuses_rebind() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        moved_dir = base / "moved-old-project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            store.create_project(project_dir, "Old")
            old_id = store.read_project(project_dir)["project_id"]
            old_bundle = root.open_project(project_dir, expected_project_id=old_id)
            project_dir.rename(moved_dir)
            project_dir.mkdir()
            store.create_project(project_dir, "Replacement")
            new_id = store.read_project(project_dir)["project_id"]
            with pytest.raises(composition.ImageFilmCompositionError) as refused:
                root.open_project(project_dir, expected_project_id=new_id)
            assert refused.value.code == "project_unavailable"
            assert root._bundles == {}
            with pytest.raises(composition.ImageFilmCompositionError) as stale:
                _ = old_bundle.project_id
            assert stale.value.code == "root_closed"
        finally:
            root.close()


def test_same_spelling_project_replacement_during_bundle_construction_is_not_published() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        moved_dir = base / "moved-old-project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            store.create_project(project_dir, "Project")
            project_id = store.read_project(project_dir)["project_id"]
            original_adoption = composition.FilmAdoptionService

            def replace_during_adoption(image_store, film_store):
                project_dir.rename(moved_dir)
                shutil.copytree(moved_dir, project_dir)
                return original_adoption(image_store, film_store)

            with mock.patch.object(composition, "FilmAdoptionService", side_effect=replace_during_adoption):
                with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                    root.open_project(project_dir, expected_project_id=project_id)
            assert exc_info.value.code == "project_unavailable"
            assert root._bundles == {}
        finally:
            root.close()


@pytest.mark.parametrize("seam", ["film_store", "adoption", "attach", "bundle"])
def test_same_spelling_project_replacement_is_rechecked_after_each_bundle_seam(seam: str) -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        moved_dir = base / "moved-old-project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            store.create_project(project_dir, "Project")
            project_id = store.read_project(project_dir)["project_id"]
            replaced = False
            partial_bundles: list[object] = []

            def replace_same_spelling() -> None:
                nonlocal replaced
                if not replaced:
                    project_dir.rename(moved_dir)
                    shutil.copytree(moved_dir, project_dir)
                    replaced = True

            def wrap_constructor(original):
                def wrapped(*args, **kwargs):
                    replace_same_spelling()
                    value = original(*args, **kwargs)
                    if seam == "bundle":
                        partial_bundles.append(value)
                    return value

                return wrapped

            patches = []
            if seam == "film_store":
                patches.append(mock.patch.object(composition, "FilmBindingStore", side_effect=wrap_constructor(composition.FilmBindingStore)))
            elif seam == "adoption":
                patches.append(mock.patch.object(composition, "FilmAdoptionService", side_effect=wrap_constructor(composition.FilmAdoptionService)))
            elif seam == "bundle":
                patches.append(mock.patch.object(composition, "ProjectBundle", side_effect=wrap_constructor(composition.ProjectBundle)))
            else:
                original_component = composition._generation_component

                def generation_component(module_name, symbol):
                    value = original_component(module_name, symbol)
                    if (module_name, symbol) == ("image_attach", "ImageAttachService"):
                        return wrap_constructor(value)
                    return value

                patches.append(mock.patch.object(composition, "_generation_component", side_effect=generation_component))
            with patches[0]:
                with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                    root.open_project(project_dir, expected_project_id=project_id)
            assert exc_info.value.code == "project_unavailable"
            assert root._bundles == {}
            assert replaced
            if partial_bundles:
                assert partial_bundles[0]._closed
        finally:
            root.close()


def test_concurrent_root_opens_share_one_enrollment_record() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home

        def open_root():
            return composition.ImageFilmCompositionRoot.open()

        with ThreadPoolExecutor(max_workers=2) as executor:
            roots = list(executor.map(lambda _value: open_root(), range(2)))
        try:
            assert roots[0]._image_owner.receipt_key_enrollment_id == roots[1]._image_owner.receipt_key_enrollment_id
            assert roots[0]._image_owner.receipt_key_fingerprint == roots[1]._image_owner.receipt_key_fingerprint
            enrollment = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
            assert enrollment.is_file()
            assert len(list((home / "film-suite" / "receipt-key").iterdir())) == 1
        finally:
            for root in roots:
                root.close()


def _load_plugin() -> ModuleType:
    add_hermes_agent_to_sys_path()
    plugin_path = repository_root() / "backend" / "film-suite" / "dashboard" / "plugin_api.py"
    name = "composition_root_test_plugin"
    for loaded in list(sys.modules):
        if loaded == name or loaded.startswith(f"{name}."):
            sys.modules.pop(loaded, None)
    spec = importlib.util.spec_from_file_location(name, plugin_path)
    assert spec is not None and spec.loader is not None
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[name] = plugin
    spec.loader.exec_module(plugin)
    return plugin


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_factory_is_lazy_cached_and_closes_on_profile_change() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        first_home = Path(temporary) / "first"
        second_home = Path(temporary) / "second"
        active = {"home": first_home}
        with mock.patch.object(plugin, "_active_hermes_home", side_effect=lambda: active["home"]), mock.patch.object(
            composition, "_active_hermes_home", side_effect=lambda: active["home"]
        ):
            route_count = len(plugin.router.routes)
            first = plugin._image_film_root()
            assert len(plugin.router.routes) == route_count
            assert plugin._image_film_root() is first
            active["home"] = second_home
            second = plugin._image_film_root()
            assert second is not first
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                first._require_open()
            assert exc_info.value.code == "root_closed"
            assert plugin.__spec__ is not None and plugin.__spec__.loader is not None
            plugin.__spec__.loader.exec_module(plugin)
            with pytest.raises(composition.ImageFilmCompositionError) as reload_error:
                second._require_open()
            assert reload_error.value.code == "root_closed"
            second.close()


def test_private_image_boundary_rejects_lexical_parent_before_any_primitive() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            boundary = root._image_boundary
            image_root = boundary._image_root
            original_reject = boundary._boundary_module._reject_reparse_components
            with mock.patch.object(
                boundary._boundary_module,
                "_reject_reparse_components",
                wraps=original_reject,
            ) as reject_reparse:
                with pytest.raises(OSError):
                    boundary._check_private_path(image_root / ".." / "outside")
            assert reject_reparse.call_count == 0
        finally:
            root.close()


def test_private_image_boundary_rejects_dot_and_parent_child_names_before_open() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            boundary = root._image_boundary
            parent_handle, _parent_identity = boundary.open_existing(boundary._image_root, directory=True)
            try:
                original_reject = boundary._boundary_module._reject_reparse_components
                original_open = boundary._boundary_module._open_child_existing
                with mock.patch.object(
                    boundary._boundary_module,
                    "_reject_reparse_components",
                    wraps=original_reject,
                ) as reject_reparse, mock.patch.object(
                    boundary._boundary_module,
                    "_open_child_existing",
                    wraps=original_open,
                ) as open_child:
                    for name in ("..", "."):
                        with pytest.raises(OSError):
                            boundary.open_child_existing(
                                parent_handle,
                                boundary._image_root,
                                name,
                                directory=True,
                            )
                assert reject_reparse.call_count == 0
                assert open_child.call_count == 0
            finally:
                parent_handle.close()
        finally:
            root.close()


def test_private_image_boundary_rejects_hostile_spelling_before_any_primitive() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            boundary = root._image_boundary
            parent_handle, _parent_identity = boundary.open_existing(boundary._image_root, directory=True)
            try:
                names = ["CON", "CON.txt", "bad.", "bad ", "bad:name", "bad\x01"]
                if os.name == "nt":
                    names.extend(["C:foo", "bad<name"])
                original_reject = boundary._boundary_module._reject_reparse_components
                original_open = boundary._boundary_module._open_child_existing
                with mock.patch.object(
                    boundary._boundary_module,
                    "_reject_reparse_components",
                    wraps=original_reject,
                ) as reject_reparse, mock.patch.object(
                    boundary._boundary_module,
                    "_open_child_existing",
                    wraps=original_open,
                ) as open_child:
                    for name in names:
                        with pytest.raises(OSError):
                            boundary._check_private_path(str(boundary._image_root) + os.sep + name)
                        with pytest.raises(OSError):
                            boundary.open_child_existing(
                                parent_handle,
                                boundary._image_root,
                                name,
                                directory=True,
                            )
                assert reject_reparse.call_count == 0
                assert open_child.call_count == 0
            finally:
                parent_handle.close()
        finally:
            root.close()


def test_private_image_boundary_rejects_malformed_pathlike_stably() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            class MalformedPath:
                def __fspath__(self):
                    return b"not-text"

            with pytest.raises(OSError) as exc_info:
                root._image_boundary._check_private_path(MalformedPath())
            assert str(exc_info.value) == "private image path is unavailable"
        finally:
            root.close()


def test_root_pins_actual_profile_home_identity_after_enrollment() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            assert root._profile_anchor == composition._profile_anchor_for_home(home)
            assert root._profile_anchor.path == composition._normalised_profile_path(home)
            assert not root._profile_anchor.identity.missing_leaf
        finally:
            root.close()


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_factory_rejects_profile_switch_after_root_construction() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        first_home = Path(temporary) / "first"
        second_home = Path(temporary) / "second"
        active = {"home": first_home}
        constructed: list[object] = []
        original_open = composition.ImageFilmCompositionRoot.open

        def open_and_switch():
            root = original_open()
            constructed.append(root)
            active["home"] = second_home
            return root

        with mock.patch.object(plugin, "_active_hermes_home", side_effect=lambda: active["home"]), mock.patch.object(
            composition, "_active_hermes_home", side_effect=lambda: active["home"]
        ), mock.patch.object(
            composition.ImageFilmCompositionRoot,
            "open",
            side_effect=open_and_switch,
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                plugin._image_film_root()

        assert exc_info.value.code == "image_film_unavailable"
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None
        assert len(constructed) == 1
        assert constructed[0]._closed


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_factory_rejects_same_path_replacement_between_request_and_open() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "home"
        moved = base / "moved-old-home"
        home.mkdir()
        active = {"home": home}
        constructed: list[object] = []
        original_open = composition.ImageFilmCompositionRoot.open

        def open_after_rebind():
            home.rename(moved)
            home.mkdir()
            root = original_open()
            constructed.append(root)
            return root

        with mock.patch.object(plugin, "_active_hermes_home", side_effect=lambda: active["home"]), mock.patch.object(
            composition, "_active_hermes_home", side_effect=lambda: active["home"]
        ), mock.patch.object(
            composition.ImageFilmCompositionRoot,
            "open",
            side_effect=open_after_rebind,
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                plugin._image_film_root()

        assert exc_info.value.code == "image_film_unavailable"
        assert plugin._IMAGE_FILM_ROOT is None
        assert len(constructed) == 1
        assert constructed[0]._closed


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_factory_rejects_active_change_during_final_snapshot() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        first_home = base / "first"
        second_home = base / "second"
        active = {"home": first_home, "armed": False}
        original_open = composition.ImageFilmCompositionRoot.open

        def open_and_arm():
            root = original_open()
            active["armed"] = True
            return root

        def plugin_active_home():
            if active["armed"]:
                active["home"] = second_home
                active["armed"] = False
                return first_home
            return active["home"]

        with mock.patch.object(plugin, "_active_hermes_home", side_effect=plugin_active_home), mock.patch.object(
            composition, "_active_hermes_home", side_effect=lambda: first_home
        ), mock.patch.object(
            composition.ImageFilmCompositionRoot,
            "open",
            side_effect=open_and_arm,
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                plugin._image_film_root()

        assert exc_info.value.code == "image_film_unavailable"
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None


def test_missing_bootstrap_uses_a_second_authoritative_enrollment_read() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        original_open = composition.ReceiptKeyEnrollment.open
        results = []

        def enroll(path):
            result = original_open(path)
            results.append(result)
            return result

        with mock.patch.object(composition.ReceiptKeyEnrollment, "open", side_effect=enroll):
            root = composition.ImageFilmCompositionRoot.open()
        try:
            assert len(results) == 2
            authoritative = results[-1]
            assert root._image_owner.receipt_key_enrollment_id == authoritative.evidence.enrollment_id
            assert root._image_owner.receipt_key_fingerprint == authoritative.evidence.receipt_key_fingerprint
        finally:
            root.close()


def test_missing_bootstrap_replacement_after_preliminary_return_is_reenrolled_authoritatively() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        moved = base / "moved-preliminary-home"
        composition._active_hermes_home = lambda: home
        original_open = composition.ReceiptKeyEnrollment.open
        results = []

        def enroll(path):
            result = original_open(path)
            results.append(result)
            if len(results) == 1:
                home.rename(moved)
                shutil.copytree(moved, home)
                (home / "replacement-sentinel").write_text("replacement", encoding="utf-8")
                for cloned in sorted(home.rglob("*"), key=lambda value: len(value.parts)):
                    composition.path_boundary.ensure_private_node(
                        cloned,
                        directory=cloned.is_dir(),
                    )
                composition.path_boundary.ensure_private_node(home, directory=True)
            return result

        with mock.patch.object(composition.ReceiptKeyEnrollment, "open", side_effect=enroll):
            root = composition.ImageFilmCompositionRoot.open()
        try:
            assert len(results) == 2
            assert root._profile_anchor == composition._profile_anchor_for_home(home)
            assert (home / "replacement-sentinel").read_text(encoding="utf-8") == "replacement"
        finally:
            root.close()


def test_missing_bootstrap_replacement_during_authoritative_read_fails_closed() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        moved = base / "moved-authoritative-home"
        composition._active_hermes_home = lambda: home
        original_open = composition.ReceiptKeyEnrollment.open
        results = []

        def enroll(path):
            result = original_open(path)
            results.append(result)
            if len(results) == 2:
                home.rename(moved)
                shutil.copytree(moved, home)
                (home / "replacement-sentinel").write_text("replacement", encoding="utf-8")
            return result

        with mock.patch.object(composition.ReceiptKeyEnrollment, "open", side_effect=enroll):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                composition.ImageFilmCompositionRoot.open()
        assert exc_info.value.code == "image_film_unavailable"
        assert len(results) == 2
        assert (home / "replacement-sentinel").read_text(encoding="utf-8") == "replacement"
        assert not (home / "film-suite" / "image-contexts").exists()


def test_snapshot_final_native_reanchor_rejects_same_spelling_replacement() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        moved = base / "moved-snapshot-home"
        composition.ReceiptKeyEnrollment.open(home)
        original_anchor = composition._profile_anchor_for_home
        pending_replacement = False
        resolver_calls = 0
        anchor_calls = 0

        def resolver():
            nonlocal pending_replacement, resolver_calls
            resolver_calls += 1
            if resolver_calls == 4:
                pending_replacement = True
            return home

        def anchor(path):
            nonlocal anchor_calls, pending_replacement
            anchor_calls += 1
            if pending_replacement:
                home.rename(moved)
                shutil.copytree(moved, home)
                pending_replacement = False
            return original_anchor(path)

        with mock.patch.object(composition, "_profile_anchor_for_home", side_effect=anchor):
            snapshot = composition._stable_active_profile_snapshot(resolver)
        assert snapshot is None
        assert anchor_calls >= 4


@pytest.mark.parametrize("bad_character", ["\u0085", "\u009f", "\ud800", "\udfff"])
def test_private_image_boundary_rejects_unicode_cc_and_cs_before_primitives(bad_character: str) -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            boundary = root._image_boundary
            parent_handle, _parent_identity = boundary.open_existing(boundary._image_root, directory=True)
            try:
                original_reparse = boundary._boundary_module._reject_reparse_components
                original_child_open = boundary._boundary_module._open_child_existing
                with mock.patch.object(
                    boundary._boundary_module,
                    "_reject_reparse_components",
                    wraps=original_reparse,
                ) as reject_reparse, mock.patch.object(
                    boundary._boundary_module,
                    "_open_child_existing",
                    wraps=original_child_open,
                ) as open_child:
                    with pytest.raises(OSError):
                        boundary._check_private_path(str(boundary._image_root) + os.sep + bad_character)
                    with pytest.raises(OSError):
                        boundary.open_child_existing(
                            parent_handle,
                            boundary._image_root,
                            "child" + bad_character,
                            directory=True,
                        )
                assert reject_reparse.call_count == 0
                assert open_child.call_count == 0
                boundary._check_private_child_name("ordinary\u200bformat")
            finally:
                parent_handle.close()
        finally:
            root.close()


def test_real_plugin_factory_and_direct_access_complete_without_lock_inversion() -> None:
    repository = repository_root()
    script = r'''
import importlib
import sys
import tempfile
import threading
from pathlib import Path

repository = Path(sys.argv[1])
sys.path.insert(0, str(repository))
from tests.backend.test_image_film_composition_root import _load_plugin, own_name

plugin = _load_plugin()
composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
with tempfile.TemporaryDirectory() as temporary:
    home = Path(temporary) / "hermes-home"
    plugin._active_hermes_home = lambda: home
    composition._active_hermes_home = lambda: home
    cached = plugin._image_film_root()
    original_snapshot = composition._stable_active_profile_snapshot
    direct_entered = threading.Event()
    allow_direct = threading.Event()
    factory_snapshot_done = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def delayed_snapshot(active_resolver=None):
        global calls
        with calls_lock:
            calls += 1
            call = calls
        if call == 1:
            direct_entered.set()
            if not allow_direct.wait(5):
                raise RuntimeError("direct snapshot was not released")
        result = original_snapshot(active_resolver)
        if call == 2:
            factory_snapshot_done.set()
        return result

    composition._stable_active_profile_snapshot = delayed_snapshot
    direct_error = []
    factory_error = []

    def direct_worker():
        try:
            cached._require_open()
        except BaseException as exc:
            direct_error.append(exc)

    def factory_worker():
        try:
            plugin._image_film_root()
        except BaseException as exc:
            factory_error.append(exc)

    direct_thread = threading.Thread(target=direct_worker, daemon=True)
    factory_thread = threading.Thread(target=factory_worker, daemon=True)
    direct_thread.start()
    if not direct_entered.wait(5):
        raise SystemExit("direct access did not reach snapshot")
    factory_thread.start()
    if factory_snapshot_done.wait(0.5):
        # The old order lets the factory hold the shared lock while waiting for
        # the direct root lock.  Releasing the direct snapshot then deadlocks;
        # terminate this probe process rather than leaking blocked threads.
        allow_direct.set()
        raise SystemExit("lock inversion reproduced")
    allow_direct.set()
    direct_thread.join(5)
    factory_thread.join(5)
    if direct_thread.is_alive() or factory_thread.is_alive():
        raise SystemExit("bounded join failed")
    if direct_error or factory_error:
        raise SystemExit(f"unexpected worker error: {direct_error!r} {factory_error!r}")
    cached.close()
print("LOCK_ORDER_BOUNDED")
'''
    result = subprocess.run(
        [sys.executable, "-c", script, str(repository)],
        cwd=repository,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LOCK_ORDER_BOUNDED" in result.stdout
@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_factory_invalidates_cached_root_when_active_home_is_not_anchorable() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "home"
        moved = base / "moved-home"
        active = {"home": home}
        with mock.patch.object(plugin, "_active_hermes_home", side_effect=lambda: active["home"]), mock.patch.object(
            composition, "_active_hermes_home", side_effect=lambda: active["home"]
        ):
            cached = plugin._image_film_root()
            home.rename(moved)
            home.write_bytes(b"not a directory")
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                plugin._image_film_root()

        assert exc_info.value.code == "image_film_unavailable"
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None
        assert cached._closed
        cached.close()


def test_root_revalidates_active_profile_before_supported_access() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        first_home = base / "first"
        second_home = base / "second"
        active = {"home": first_home}
        composition._active_hermes_home = lambda: active["home"]
        root = composition.ImageFilmCompositionRoot.open()
        active["home"] = second_home
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            root._require_open()
        assert exc_info.value.code == "image_film_unavailable"
        assert root._closed
        assert root._bundles == {}


def test_root_maps_unknown_resolver_exception_to_generic_unavailable() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        unknown = RuntimeError("resolver detail")
        unknown.code = "root_closed"

        def broken_resolver():
            raise unknown

        composition._active_hermes_home = broken_resolver
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            root._require_open()
        assert exc_info.value.code == "image_film_unavailable"
        assert root._closed


def test_root_rejects_active_profile_change_before_final_anchor() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        first_home = base / "first"
        second_home = base / "second"
        active = {"home": first_home}
        calls = 0

        def active_home_with_final_window():
            nonlocal calls
            calls += 1
            if calls == 2:
                active["home"] = second_home
                return first_home
            return active["home"]

        composition._active_hermes_home = active_home_with_final_window
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            composition.ImageFilmCompositionRoot.open()
        assert exc_info.value.code == "image_film_unavailable"


def test_root_rejects_same_spelling_profile_rebind_during_construction() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        moved = base / "moved-old-home"
        composition._active_hermes_home = lambda: home
        producer = mock.Mock()

        def rebind_before_producer(_path):
            home.rename(moved)
            home.mkdir()
            (home / "replacement-sentinel").write_text("replacement", encoding="utf-8")
            return producer

        with mock.patch.object(
            composition,
            "_generation_component",
            return_value=rebind_before_producer,
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                composition.ImageFilmCompositionRoot.open()

        assert exc_info.value.code == "image_film_unavailable"
        assert producer.close.call_count == 1
        assert (home / "replacement-sentinel").read_text(encoding="utf-8") == "replacement"
        assert not (home / "film-suite" / "image-contexts").exists()


def test_root_rejects_active_profile_switch_during_construction() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        first_home = base / "first"
        second_home = base / "second"
        active = {"home": first_home}
        composition._active_hermes_home = lambda: active["home"]
        producer = mock.Mock()

        def switch_active_profile(_path):
            active["home"] = second_home
            return producer

        with mock.patch.object(
            composition,
            "_generation_component",
            return_value=switch_active_profile,
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                composition.ImageFilmCompositionRoot.open()
        assert exc_info.value.code == "image_film_unavailable"
        assert producer.close.call_count == 1


def test_unknown_coded_dependency_exception_maps_to_generic_unavailable() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home

        error = RuntimeError("dependency detail")
        error.code = "project_not_found"
        with mock.patch.object(composition.ReceiptKeyEnrollment, "open", side_effect=error):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                composition.ImageFilmCompositionRoot.open()
        assert exc_info.value.code == "image_film_unavailable"
        assert "dependency detail" not in str(exc_info.value)

@pytest.mark.parametrize("control", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_open_propagates_process_control_from_enrollment(control) -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        with mock.patch.object(composition.ReceiptKeyEnrollment, "open", side_effect=control()):
            with pytest.raises(control) as exc_info:
                composition.ImageFilmCompositionRoot.open()
        assert isinstance(exc_info.value, control)


def test_open_cleans_partial_producer_once_before_propagating_process_control() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        producer = mock.Mock()
        with mock.patch.object(
            composition,
            "_generation_component",
            return_value=lambda _path: producer,
        ), mock.patch.object(
            composition,
            "ProjectStore",
            side_effect=KeyboardInterrupt(),
        ):
            with pytest.raises(KeyboardInterrupt):
                composition.ImageFilmCompositionRoot.open()
        assert producer.close.call_count == 1


def test_partial_ordinary_producer_close_failure_maps_to_unavailable() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        producer = mock.Mock()
        producer.close.side_effect = RuntimeError("private producer close detail")
        with mock.patch.object(
            composition,
            "_generation_component",
            return_value=lambda _path: producer,
        ), mock.patch.object(
            composition,
            "ProjectStore",
            side_effect=composition.ImageFilmCompositionError("invalid_project"),
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                composition.ImageFilmCompositionRoot.open()
        assert exc_info.value.code == "image_film_unavailable"
        assert "private producer close detail" not in str(exc_info.value)
        assert producer.close.call_count == 1


def test_close_propagates_process_control_and_invalidates_without_double_close() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        original_producer = root._producer_jobs
        original_producer.close()
        producer = mock.Mock()
        producer.close.side_effect = KeyboardInterrupt()
        root._producer_jobs = producer
        with pytest.raises(KeyboardInterrupt):
            root.close()
        assert root._closed
        assert root._bundles == {}
        assert root._producer_jobs is None
        root.close()
        assert producer.close.call_count == 1


def test_close_maps_ordinary_producer_failure_and_invalidates_without_leaking_text() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        original_producer = root._producer_jobs
        original_producer.close()
        producer = mock.Mock()
        producer.close.side_effect = RuntimeError("secret producer detail")
        root._producer_jobs = producer
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            root.close()
        assert exc_info.value.code == "image_film_unavailable"
        assert "secret producer detail" not in str(exc_info.value)
        assert root._closed
        assert root._producer_jobs is None
        root.close()
        assert producer.close.call_count == 1


def test_open_project_propagates_process_control_from_bundle_construction() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            store.create_project(project_dir, "Project")
            project_id = store.read_project(project_dir)["project_id"]
            with mock.patch.object(composition, "FilmAdoptionService", side_effect=KeyboardInterrupt()):
                with pytest.raises(KeyboardInterrupt):
                    root.open_project(project_dir, expected_project_id=project_id)
            assert root._bundles == {}
        finally:
            root.close()


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_reload_waits_for_delayed_cached_factory_access() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        active = {"home": home}
        plugin._active_hermes_home = lambda: active["home"]
        composition._active_hermes_home = lambda: active["home"]
        cached = plugin._image_film_root()
        original_anchor = composition._profile_anchor_for_home
        entered = threading.Event()
        release = threading.Event()
        reload_started = threading.Event()
        reload_finished = threading.Event()
        anchor_calls = 0
        result: list[tuple[object, bool] | BaseException] = []

        def delayed_anchor(path):
            nonlocal anchor_calls
            anchor_calls += 1
            if anchor_calls == 4:
                entered.set()
                assert release.wait(10)
            return original_anchor(path)

        def worker():
            try:
                root = plugin._image_film_root()
                result.append((root, root._closed))
            except BaseException as exc:
                result.append(exc)

        def reload_worker():
            reload_started.set()
            try:
                plugin.__spec__.loader.exec_module(plugin)
            finally:
                reload_finished.set()

        with mock.patch.object(composition, "_profile_anchor_for_home", side_effect=delayed_anchor):
            worker_thread = threading.Thread(target=worker)
            reload_thread = threading.Thread(target=reload_worker)
            worker_thread.start()
            assert entered.wait(10)
            reload_thread.start()
            assert reload_started.wait(10)
            assert not reload_finished.wait(0.2)
            release.set()
            worker_thread.join(10)
            reload_thread.join(10)

        assert not worker_thread.is_alive()
        assert not reload_thread.is_alive()
        assert reload_finished.is_set()
        assert result
        assert not isinstance(result[0], tuple) or result[0][1] is False
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None
        assert cached._closed


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_reload_propagates_process_control_after_clearing_root_cache() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        plugin._active_hermes_home = lambda: home
        root = plugin._image_film_root()
        producer = root._producer_jobs
        producer.close()
        failing_producer = mock.Mock()
        failing_producer.close.side_effect = KeyboardInterrupt()
        root._producer_jobs = failing_producer
        with pytest.raises(KeyboardInterrupt):
            plugin.__spec__.loader.exec_module(plugin)
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None
        assert failing_producer.close.call_count == 1


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_reload_maps_ordinary_close_failure_and_clears_root_cache() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        plugin._active_hermes_home = lambda: home
        root = plugin._image_film_root()
        producer = root._producer_jobs
        producer.close()
        failing_producer = mock.Mock()
        failing_producer.close.side_effect = RuntimeError("private reload close detail")
        root._producer_jobs = failing_producer
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            plugin.__spec__.loader.exec_module(plugin)
        assert exc_info.value.code == "image_film_unavailable"
        assert "private reload close detail" not in str(exc_info.value)
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None
        assert failing_producer.close.call_count == 1


def test_root_rejects_same_spelling_profile_replacement_after_real_enrollment_load() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        moved = base / "moved-old-home"
        composition._active_hermes_home = lambda: home
        original_open = composition.ReceiptKeyEnrollment.open
        original_result = original_open(home)
        assert home.is_dir()
        original_enrollment = (
            home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        ).read_bytes()

        def enroll_then_replace(path):
            result = original_open(path)
            home.rename(moved)
            shutil.copytree(moved, home)
            (home / "replacement-sentinel").write_text("replacement", encoding="utf-8")
            return result

        with mock.patch.object(
            composition.ReceiptKeyEnrollment,
            "open",
            side_effect=enroll_then_replace,
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                composition.ImageFilmCompositionRoot.open()

        assert exc_info.value.code == "image_film_unavailable"
        assert (home / "replacement-sentinel").read_text(encoding="utf-8") == "replacement"
        assert (
            home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        ).read_bytes() == original_enrollment
        assert not (home / "film-suite" / "image-contexts").exists()
        assert original_result.evidence.enrollment_id


def test_missing_profile_bootstrap_pins_the_newly_created_native_identity() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "hermes-home"
        composition._active_hermes_home = lambda: home
        assert not home.exists()
        root = composition.ImageFilmCompositionRoot.open()
        try:
            assert root._profile_anchor is not None
            assert root._profile_anchor.identity.is_directory
            assert root._profile_anchor == composition._profile_anchor_for_home(home)
        finally:
            root.close()


def test_root_rejects_resolver_change_after_final_resolver_before_anchor_publication() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        first_home = base / "first-home"
        second_home = base / "second-home"
        composition._active_hermes_home = lambda: first_home
        composition.ReceiptKeyEnrollment.open(first_home)
        active = {"home": first_home}
        armed = False
        pending_switch = False
        resolver_calls = 0
        original_anchor = composition._profile_anchor_for_home
        original_component = composition._generation_component

        def resolver():
            nonlocal pending_switch, resolver_calls
            resolver_calls += 1
            if armed and resolver_calls == 3:
                pending_switch = True
                return first_home
            return active["home"]

        def anchor(path):
            nonlocal pending_switch
            value = original_anchor(path)
            if pending_switch:
                active["home"] = second_home
                pending_switch = False
            return value

        def component(module_name, symbol):
            value = original_component(module_name, symbol)
            if (module_name, symbol) != ("image_job_store", "ImageProducerJobStore"):
                return value

            def construct(path):
                nonlocal armed, resolver_calls
                armed = True
                resolver_calls = 0
                return value(path)

            return construct

        composition._active_hermes_home = resolver
        with mock.patch.object(
            composition,
            "_profile_anchor_for_home",
            side_effect=anchor,
        ), mock.patch.object(
            composition,
            "_generation_component",
            side_effect=component,
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                composition.ImageFilmCompositionRoot.open()

        assert exc_info.value.code == "image_film_unavailable"


def test_root_maps_initial_resolver_exception_to_generic_unavailable() -> None:
    _generation, _studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        error = OSError("resolver detail")
        error.code = "project_not_found"

        def broken_resolver():
            raise error

        composition._active_hermes_home = broken_resolver
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            composition.ImageFilmCompositionRoot.open()
        assert exc_info.value.code == "image_film_unavailable"
        assert "resolver detail" not in str(exc_info.value)


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_maps_requested_snapshot_exception_to_generic_unavailable() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    error = RuntimeError("requested resolver detail")
    error.code = "project_not_found"

    def broken_resolver():
        raise error

    with mock.patch.object(plugin, "_active_hermes_home", side_effect=broken_resolver), mock.patch.object(
        composition, "_active_hermes_home", side_effect=broken_resolver
    ):
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            plugin._image_film_root()
    assert exc_info.value.code == "image_film_unavailable"
    assert plugin._IMAGE_FILM_ROOT is None
    assert plugin._IMAGE_FILM_ROOT_PROFILE is None


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_maps_cached_final_snapshot_exception_and_clears_cache() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "home"
        plugin._active_hermes_home = lambda: home
        composition._active_hermes_home = lambda: home
        cached = plugin._image_film_root()
        valid = composition._ActiveProfileSnapshot(cached._profile_anchor.path, cached._profile_anchor)
        error = RuntimeError("cached final resolver detail")
        error.code = "project_not_found"
        calls = [valid, valid, error]

        def snapshot(*_args):
            value = calls.pop(0)
            if isinstance(value, BaseException):
                raise value
            return value

        with mock.patch.object(composition, "_stable_active_profile_snapshot", side_effect=snapshot):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                plugin._image_film_root()
        assert exc_info.value.code == "image_film_unavailable"
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None
        assert cached._closed


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_maps_new_root_final_snapshot_exception_and_closes_candidate() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    candidate = mock.Mock()
    candidate._closed = False
    candidate._profile_anchor = mock.Mock(path="C:/candidate")
    candidate.close.side_effect = lambda: setattr(candidate, "_closed", True)
    requested = composition._ActiveProfileSnapshot("C:/candidate", candidate._profile_anchor)
    error = OSError("new root final resolver detail")
    error.code = "project_not_found"

    with mock.patch.object(
        composition,
        "_stable_active_profile_snapshot",
        side_effect=[requested, error],
    ), mock.patch.object(
        composition.ImageFilmCompositionRoot,
        "open",
        return_value=candidate,
    ):
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            plugin._image_film_root()
    assert exc_info.value.code == "image_film_unavailable"
    assert plugin._IMAGE_FILM_ROOT is None
    assert plugin._IMAGE_FILM_ROOT_PROFILE is None
    assert candidate._closed
    assert candidate.close.call_count == 1


def test_root_actual_hermes_constants_resolver_rejects_post_anchor_switch() -> None:
    _generation, _studio, composition = _load_root()
    hermes_constants = pytest.importorskip("hermes_constants")

    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        first_home = base / "first-home"
        second_home = base / "second-home"
        composition.ReceiptKeyEnrollment.open(first_home)
        active = {"home": first_home}
        armed = False
        pending_switch = False
        resolver_calls = 0
        original_anchor = composition._profile_anchor_for_home
        original_component = composition._generation_component

        def get_home():
            nonlocal pending_switch, resolver_calls
            resolver_calls += 1
            if armed and resolver_calls == 3:
                pending_switch = True
                return first_home
            return active["home"]

        def anchor(path):
            nonlocal pending_switch
            value = original_anchor(path)
            if pending_switch:
                active["home"] = second_home
                pending_switch = False
            return value

        def component(module_name, symbol):
            value = original_component(module_name, symbol)
            if (module_name, symbol) != ("image_job_store", "ImageProducerJobStore"):
                return value

            def construct(path):
                nonlocal armed, resolver_calls
                armed = True
                resolver_calls = 0
                return value(path)

            return construct

        with mock.patch.object(hermes_constants, "get_hermes_home", side_effect=get_home), mock.patch.object(
            composition,
            "_profile_anchor_for_home",
            side_effect=anchor,
        ), mock.patch.object(
            composition,
            "_generation_component",
            side_effect=component,
        ):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                composition.ImageFilmCompositionRoot.open()
        assert exc_info.value.code == "image_film_unavailable"


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_actual_hermes_constants_cache_snapshot_rejects_post_anchor_switch() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    hermes_constants = pytest.importorskip("hermes_constants")

    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        first_home = base / "first-home"
        second_home = base / "second-home"
        active = {"home": first_home}
        original_snapshot = composition._stable_active_profile_snapshot
        original_anchor = composition._profile_anchor_for_home
        snapshot_calls = 0
        resolver_calls = 0
        armed = False
        pending_switch = False

        def get_home():
            nonlocal pending_switch, resolver_calls
            resolver_calls += 1
            if armed and resolver_calls == 3:
                pending_switch = True
                return first_home
            return active["home"]

        def anchor(path):
            nonlocal pending_switch
            value = original_anchor(path)
            if pending_switch:
                active["home"] = second_home
                pending_switch = False
            return value

        def snapshot(active_resolver=None):
            nonlocal armed, resolver_calls, snapshot_calls
            snapshot_calls += 1
            if snapshot_calls == 6:
                armed = True
                resolver_calls = 0
            return original_snapshot(active_resolver)

        with mock.patch.object(hermes_constants, "get_hermes_home", side_effect=get_home), mock.patch.object(
            composition,
            "_profile_anchor_for_home",
            side_effect=anchor,
        ), mock.patch.object(
            composition,
            "_stable_active_profile_snapshot",
            side_effect=snapshot,
        ):
            cached = plugin._image_film_root()
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                plugin._image_film_root()
        assert exc_info.value.code == "image_film_unavailable"
        assert cached._closed
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None


@pytest.mark.parametrize("error_type", [RuntimeError, OSError])
def test_actual_hermes_constants_resolver_failure_maps_generic_unavailable(error_type) -> None:
    _generation, _studio, composition = _load_root()
    hermes_constants = pytest.importorskip("hermes_constants")

    error = error_type("actual resolver detail")
    error.code = "project_not_found"
    with mock.patch.object(hermes_constants, "get_hermes_home", side_effect=error):
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            composition.ImageFilmCompositionRoot.open()
    assert exc_info.value.code == "image_film_unavailable"
    assert "actual resolver detail" not in str(exc_info.value)


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
@pytest.mark.parametrize("error_type", [RuntimeError, OSError])
def test_plugin_actual_hermes_constants_requested_failure_maps_generic_unavailable(error_type) -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    hermes_constants = pytest.importorskip("hermes_constants")

    error = error_type("actual requested resolver detail")
    error.code = "project_not_found"
    with mock.patch.object(hermes_constants, "get_hermes_home", side_effect=error):
        with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
            plugin._image_film_root()
    assert exc_info.value.code == "image_film_unavailable"
    assert plugin._IMAGE_FILM_ROOT is None
    assert plugin._IMAGE_FILM_ROOT_PROFILE is None


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
@pytest.mark.parametrize("error_type", [RuntimeError, OSError])
def test_plugin_actual_hermes_constants_cached_final_failure_maps_generic_and_clears(
    error_type,
) -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    hermes_constants = pytest.importorskip("hermes_constants")

    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "home"
        calls = 0
        phase = 1
        error = error_type("actual cached final resolver detail")
        error.code = "project_not_found"

        def get_home():
            nonlocal calls, phase
            calls += 1
            if phase == 2 and calls > 8:
                raise error
            return home

        with mock.patch.object(hermes_constants, "get_hermes_home", side_effect=get_home):
            cached = plugin._image_film_root()
            phase = 2
            calls = 0
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                plugin._image_film_root()
        assert exc_info.value.code == "image_film_unavailable"
        assert cached._closed
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
@pytest.mark.parametrize("error_type", [RuntimeError, OSError])
def test_plugin_actual_hermes_constants_new_root_final_failure_maps_generic_and_closes(
    error_type,
) -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    hermes_constants = pytest.importorskip("hermes_constants")

    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "home"
        calls = 0
        error = error_type("actual new root final resolver detail")
        error.code = "project_not_found"

        def get_home():
            nonlocal calls
            calls += 1
            if calls > 10:
                raise error
            return home

        with mock.patch.object(hermes_constants, "get_hermes_home", side_effect=get_home):
            with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                plugin._image_film_root()
        assert exc_info.value.code == "image_film_unavailable"
        assert plugin._IMAGE_FILM_ROOT is None
        assert plugin._IMAGE_FILM_ROOT_PROFILE is None


@pytest.mark.skipif(os.name != "nt", reason="plugin loader requires the Windows Hermes harness")
def test_plugin_factory_return_handoff_blocks_direct_close_until_return() -> None:
    plugin = _load_plugin()
    composition = importlib.import_module(
        own_name("film_suite_studio_core") + ".image_core.composition_root"
    )
    with tempfile.TemporaryDirectory() as temporary:
        home = Path(temporary) / "home"
        plugin._active_hermes_home = lambda: home
        composition._active_hermes_home = lambda: home
        cached = plugin._image_film_root()
        factory_code = plugin._image_film_root.__code__
        return_line = next(
            number
            for number, text in enumerate(Path(factory_code.co_filename).read_text(encoding="utf-8").splitlines(), 1)
            if text.strip() == "return cached"
        )
        handoff_entered = threading.Event()
        allow_return = threading.Event()
        close_finished = threading.Event()
        returned: list[object] = []
        errors: list[BaseException] = []

        def trace(frame, event, _arg):
            if frame.f_code is factory_code and event == "line" and frame.f_lineno == return_line:
                handoff_entered.set()
                if not allow_return.wait(5):
                    raise AssertionError("factory return handoff was not released")
            return trace

        def factory_worker() -> None:
            sys.settrace(trace)
            try:
                returned.append(plugin._image_film_root())
            except BaseException as exc:
                errors.append(exc)
            finally:
                sys.settrace(None)

        def close_worker() -> None:
            try:
                cached.close()
            except BaseException as exc:
                errors.append(exc)
            finally:
                close_finished.set()

        factory_thread = threading.Thread(target=factory_worker)
        factory_thread.start()
        assert handoff_entered.wait(5)
        close_thread = threading.Thread(target=close_worker)
        close_thread.start()
        assert not close_finished.wait(0.5)
        allow_return.set()
        factory_thread.join(5)
        close_thread.join(5)
        assert not factory_thread.is_alive()
        assert not close_thread.is_alive()
        assert not errors
        assert returned == [cached]
        assert close_finished.is_set()


@pytest.mark.parametrize(
    "property_name",
    [
        "project_id",
        "image_owner",
        "film_owner",
        "image_store",
        "film_store",
        "producer_jobs",
        "attach",
        "adoption",
    ],
)
def test_project_bundle_getters_capture_components_before_concurrent_close(property_name: str) -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            store.create_project(project_dir, "Project")
            project_id = store.read_project(project_dir)["project_id"]
            bundle = root.open_project(project_dir, expected_project_id=project_id)
            expected = getattr(bundle, property_name)
            original_require_open = composition.ProjectBundle._require_open
            liveness_checked = threading.Event()
            allow_capture = threading.Event()
            close_finished = threading.Event()
            returned: list[object] = []
            errors: list[BaseException] = []

            def delayed_require_open(current_bundle) -> None:
                original_require_open(current_bundle)
                liveness_checked.set()
                if not allow_capture.wait(5):
                    raise AssertionError("bundle getter handoff was not released")

            def getter_worker() -> None:
                try:
                    returned.append(getattr(bundle, property_name))
                except BaseException as exc:
                    errors.append(exc)

            def close_worker() -> None:
                try:
                    root.close()
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    close_finished.set()

            with mock.patch.object(
                composition.ProjectBundle,
                "_require_open",
                new=delayed_require_open,
            ):
                getter_thread = threading.Thread(target=getter_worker)
                getter_thread.start()
                assert liveness_checked.wait(5)
                close_thread = threading.Thread(target=close_worker)
                close_thread.start()
                try:
                    assert not close_finished.wait(0.5)
                finally:
                    allow_capture.set()
                    getter_thread.join(5)
                    close_thread.join(5)

            assert not getter_thread.is_alive()
            assert not close_thread.is_alive()
            assert not errors
            assert returned == [expected]
            assert close_finished.is_set()
        finally:
            root.close()


def test_bounded_lifecycle_stress_keeps_access_and_project_handoffs_real() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            store.create_project(project_dir, "Project")
            project_id = store.read_project(project_dir)["project_id"]
            bundle = root.open_project(project_dir, expected_project_id=project_id)
            original_producer = root._producer_jobs
            original_producer.close()
            producer = mock.Mock()
            root._producer_jobs = producer
            failures: list[BaseException | str] = []
            barrier = threading.Barrier(6)

            def access_worker() -> None:
                try:
                    barrier.wait(5)
                    for _ in range(20):
                        try:
                            value = bundle.image_store
                            if value is None:
                                failures.append("image_store returned None")
                        except composition.ImageFilmCompositionError as exc:
                            if exc.code != "root_closed":
                                failures.append(exc)
                except BaseException as exc:
                    failures.append(exc)

            def project_worker() -> None:
                try:
                    barrier.wait(5)
                    for _ in range(20):
                        try:
                            current = root.open_project(project_dir, expected_project_id=project_id)
                            for name in (
                                "image_store",
                                "film_store",
                                "producer_jobs",
                                "attach",
                                "adoption",
                            ):
                                if getattr(current, name) is None:
                                    failures.append(f"{name} returned None")
                        except composition.ImageFilmCompositionError as exc:
                            if exc.code != "root_closed":
                                failures.append(exc)
                except BaseException as exc:
                    failures.append(exc)

            def close_worker() -> None:
                try:
                    barrier.wait(5)
                    for _ in range(4):
                        root.close()
                except BaseException as exc:
                    failures.append(exc)

            threads = [
                threading.Thread(target=access_worker),
                threading.Thread(target=project_worker),
                *(threading.Thread(target=close_worker) for _ in range(4)),
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
            assert all(not thread.is_alive() for thread in threads)
            assert failures == []
            assert producer.close.call_count == 1
        finally:
            root.close()


def test_unopened_project_read_handoff_does_not_construct_stores_or_write() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            project_store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            project_store.create_project(project_dir, "Project")
            project_id = project_store.read_project(project_dir)["project_id"]
            before = {
                path.relative_to(base): path.read_bytes()
                for path in base.rglob("*")
                if path.is_file()
            }
            with mock.patch.object(
                composition,
                "FilmBindingStore",
                side_effect=AssertionError("read handoff constructed a FilmBindingStore"),
            ):
                with pytest.raises(composition.ImageFilmCompositionError) as exc_info:
                    root.read_cached_project(expected_project_id=project_id)
            assert exc_info.value.code == "project_unavailable"
            after = {
                path.relative_to(base): path.read_bytes()
                for path in base.rglob("*")
                if path.is_file()
            }
            assert after == before
            assert root._bundles == {}
        finally:
            root.close()


def test_cached_project_read_handoff_reuses_only_the_trusted_cached_bundle() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            project_store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            project_store.create_project(project_dir, "Project")
            project_id = project_store.read_project(project_dir)["project_id"]
            bundle = root.open_project(project_dir, expected_project_id=project_id)
            before = {
                path.relative_to(base): path.read_bytes()
                for path in base.rglob("*")
                if path.is_file()
            }
            with mock.patch.object(
                composition,
                "FilmBindingStore",
                side_effect=AssertionError("cached read reconstructed a FilmBindingStore"),
            ), mock.patch.object(
                composition,
                "FilmAdoptionService",
                side_effect=AssertionError("cached read reconstructed adoption"),
            ), mock.patch.object(
                root._project_store,
                "read_project",
                side_effect=AssertionError("cached read consulted ProjectStore"),
            ):
                handoff = root.read_cached_project(project_id)
            assert handoff.project_id == project_id
            assert not hasattr(handoff, "__dict__")
            assert not hasattr(handoff, "image_store")
            assert not hasattr(handoff, "film_store")
            after = {
                path.relative_to(base): path.read_bytes()
                for path in base.rglob("*")
                if path.is_file()
            }
            assert after == before
            assert root._bundles[(project_id, root._cache_identity(bundle._project_identity))] is bundle
        finally:
            root.close()


def test_operation_handoff_exposes_producer_jobs_of_the_cached_bundle() -> None:
    """Generation must be reachable on the bundle the root already opened.

    The operation handoff currently speaks only adoption (preview/prepare/
    execute/status/cancel).  A generation route therefore has no trusted way
    in and would have to construct its own job store - the seam that kept the
    producer path unreachable from any surface.
    """
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            project_store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            project_store.create_project(project_dir, "Project")
            project_id = project_store.read_project(project_dir)["project_id"]
            bundle = root.open_project(project_dir, expected_project_id=project_id)

            before = {
                path.relative_to(base): path.read_bytes()
                for path in base.rglob("*")
                if path.is_file()
            }
            handoff = root.read_cached_project_operations(project_id)
            assert hasattr(handoff, "producer_jobs"), "operation handoff exposes no producer accessor"
            assert handoff.producer_jobs() is bundle.producer_jobs, "must hand out the cached bundle's store"
            assert not hasattr(handoff, "__dict__"), "handoff must stay slotted"
            after = {
                path.relative_to(base): path.read_bytes()
                for path in base.rglob("*")
                if path.is_file()
            }
            assert after == before, "reaching the producer must not write anything"
        finally:
            root.close()


def test_operation_handoff_producer_accessor_fails_closed_after_close() -> None:
    """A closed root must not keep handing out a live job store."""
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        project_dir.mkdir()
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        project_store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
        project_store.create_project(project_dir, "Project")
        project_id = project_store.read_project(project_dir)["project_id"]
        root.open_project(project_dir, expected_project_id=project_id)
        handoff = root.read_cached_project_operations(project_id)
        assert handoff.producer_jobs() is not None
        root.close()
        with pytest.raises(Exception) as caught:
            handoff.producer_jobs()
        assert "closed" in str(caught.value).lower()


def test_operation_handoff_builds_one_coordinator_bound_to_the_project_ledger() -> None:
    """Submitting needs a coordinator, and the root must be the one that builds it.

    A route that constructed its own adapter/client would decide provider
    identity and network authority at the HTTP edge - exactly where that
    decision must not live.  The handoff therefore hands out a coordinator
    already bound to this project's job store.
    """
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        try:
            project_dir.mkdir()
            store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
            store.create_project(project_dir, "Project")
            project_id = store.read_project(project_dir)["project_id"]
            bundle = root.open_project(project_dir, expected_project_id=project_id)

            before = {p.relative_to(base): p.read_bytes() for p in base.rglob("*") if p.is_file()}
            handoff = root.read_cached_project_operations(project_id)
            assert hasattr(handoff, "producer_coordinator"), "no coordinator accessor on the handoff"
            coordinator = handoff.producer_coordinator()
            assert type(coordinator).__name__ == "ImageProducerCoordinator"
            assert coordinator.store is bundle.producer_jobs, "coordinator must own this project's ledger"
            assert coordinator.adapter is not None, "coordinator must carry a real provider adapter"
            # a second call must not build a second coordinator: two of them
            # would hold two descriptor caches for the same jobs
            assert handoff.producer_coordinator() is coordinator
            after = {p.relative_to(base): p.read_bytes() for p in base.rglob("*") if p.is_file()}
            assert after == before, "building the coordinator must not write anything"
        finally:
            root.close()


def test_producer_coordinator_fails_closed_after_close() -> None:
    _generation, studio, composition = _load_root()
    with tempfile.TemporaryDirectory() as temporary:
        base = Path(temporary)
        home = base / "hermes-home"
        project_dir = base / "project"
        composition._active_hermes_home = lambda: home
        root = composition.ImageFilmCompositionRoot.open()
        project_dir.mkdir()
        store = studio.ProjectStore(boundary=studio.PathBoundary(hermes_home=home))
        store.create_project(project_dir, "Project")
        project_id = store.read_project(project_dir)["project_id"]
        root.open_project(project_dir, expected_project_id=project_id)
        handoff = root.read_cached_project_operations(project_id)
        assert handoff.producer_coordinator() is not None
        root.close()
        with pytest.raises(Exception) as caught:
            handoff.producer_coordinator()
        assert "closed" in str(caught.value).lower()
