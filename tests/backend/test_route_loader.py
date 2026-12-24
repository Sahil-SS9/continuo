from __future__ import annotations

import importlib.machinery
import importlib.util
import re
import sys
import threading
import unittest
from types import ModuleType
from unittest import mock

from tests.backend.helpers import add_hermes_agent_to_sys_path, hermes_agent_root, repository_root, own_name


_GENERATION_PACKAGE = own_name("film_suite_generation")
_STUDIO_CORE_PACKAGE = own_name("film_suite_studio_core")
_MUSIC_CORE_PACKAGE = own_name("film_suite_music_core")
_PLUGIN_MODULE = "hermes_dashboard_plugin_film-suite"
_MUSIC_MODULE = own_name("film_suite_music_analysis")


class TopLevelRouteLoaderTests(unittest.TestCase):
    # These tests load the plugin twice under its real module names, so they clear those names first. Other test
    # files keep a loaded plugin API in a class-level cache (tests.backend.test_image_edit.Modules) whose code
    # imports "film_suite_generation.*" by name later; a test that left the names cleared made every such file
    # after it fail with ModuleNotFoundError, depending only on the run order. So the names found before a test
    # are put back after it, the very same module objects.
    def setUp(self) -> None:
        self._modules_before = {name: module for name, module in sys.modules.items() if self._is_loader_module(name)}
        self._clear_loaded_modules()

    def tearDown(self) -> None:
        self._clear_loaded_modules()
        sys.modules.update(self._modules_before)

    @staticmethod
    def _is_loader_module(name: str) -> bool:
        return (
            name in {_GENERATION_PACKAGE, _STUDIO_CORE_PACKAGE, _MUSIC_CORE_PACKAGE, _PLUGIN_MODULE, _MUSIC_MODULE}
            or name.startswith((f"{_GENERATION_PACKAGE}.", f"{_STUDIO_CORE_PACKAGE}.", f"{_MUSIC_CORE_PACKAGE}."))
        )

    @staticmethod
    def _clear_loaded_modules() -> None:
        for name in list(sys.modules):
            if name == _GENERATION_PACKAGE or name.startswith(f"{_GENERATION_PACKAGE}."):
                sys.modules.pop(name, None)
            elif name == _STUDIO_CORE_PACKAGE or name.startswith(f"{_STUDIO_CORE_PACKAGE}."):
                sys.modules.pop(name, None)
            elif name == _MUSIC_CORE_PACKAGE or name.startswith(f"{_MUSIC_CORE_PACKAGE}."):
                sys.modules.pop(name, None)
            elif name in {_PLUGIN_MODULE, _MUSIC_MODULE}:
                sys.modules.pop(name, None)

    def _installed_loader_source(self) -> str:
        """Pin how the installed Hermes imports a plugin's dashboard API and return the loader's mount source.

        Two host layouts are accepted, each pinned as strictly as the other:
        * ``inline`` (Hermes before core commit 57cc40f4, 4 Nov 2026): ``_mount_one_plugin_api`` in
          ``web_server_dashboard.py`` carries its own spec -> sys.modules -> exec steps.
        * ``shared`` (Hermes from 57cc40f4 on, on this machine since the update of 12 Nov 2026):
          ``_mount_one_plugin_api`` calls ``plugin_isolation.import_user_code(api_path, <name>)``, and the
          spec -> sys.modules -> exec -> pop-on-failure steps live there.
        Either way the guarantees Continuo's package loaders need are asserted: the module is named
        ``hermes_dashboard_plugin_<name>``, it is registered in ``sys.modules`` BEFORE its body runs (string
        annotations and frozen dataclasses resolve by module name), the mount never puts the dashboard
        directory on ``sys.path`` (Continuo registers its own synthetic packages), and the router is mounted
        under ``/api/plugins/<name>``.  A host that breaks any of these fails here, in both layouts.
        """
        cli_root = hermes_agent_root() / "hermes_cli"
        # The Hermes core split the dashboard web server into modules: the
        # FastAPI app in ``web_server.py`` imports and calls
        # ``_mount_plugin_api_routes`` from ``web_server_dashboard.py``, which
        # owns the in-process plugin API loader.  Pin that delegation so the
        # loader contract below is anchored to the code that really mounts us.
        app_source = (cli_root / "web_server.py").read_text(encoding="utf-8")
        self.assertRegex(
            app_source,
            r"from hermes_cli\.web_server_dashboard import \([^)]*\b_mount_plugin_api_routes\b",
        )
        self.assertRegex(app_source, r"(?m)^_mount_plugin_api_routes\(\)\s*$")

        source = (cli_root / "web_server_dashboard.py").read_text(encoding="utf-8")
        mount = self._function_source(source, "_mount_one_plugin_api")
        # Our router is mounted under the plugin-name prefix, by the one function that imports the API file.
        self.assertIn("prefix=f\"/api/plugins/{plugin['name']}\"", mount)
        self.assertNotIn("sys.path", mount)
        shared_call = "mod = import_user_code(api_path, f\"hermes_dashboard_plugin_{plugin['name']}\")"
        if shared_call in mount:
            self._loader_layout = "shared"
            self.assertEqual(mount.count("import_user_code("), 1)
            self.assertIn("from hermes_cli.plugin_isolation import import_user_code", mount)
            self.assertNotIn("spec_from_file_location", mount)
            self.assertLess(mount.index(shared_call), mount.index("app.include_router("))
            isolation_source = (cli_root / "plugin_isolation.py").read_text(encoding="utf-8")
            helper = self._function_source(isolation_source, "import_user_code")
            self.assertIn("spec = importlib.util.spec_from_file_location(module_name, path)", helper)
            self.assertIn("module = importlib.util.module_from_spec(spec)", helper)
            self.assertIn("sys.modules[module_name] = module", helper)
            self.assertIn("sys.modules.pop(module_name, None)", helper)
            self.assertNotIn("sys.path", helper)
            # Registration must precede execution.
            self.assertLess(helper.index("sys.modules[module_name] = module"), helper.index("spec.loader.exec_module(module)"))
            self.assertLess(helper.index("spec.loader.exec_module(module)"), helper.index("sys.modules.pop(module_name, None)"))
        else:
            self._loader_layout = "inline"
            self.assertIn("spec = importlib.util.spec_from_file_location(module_name, api_path)", mount)
            self.assertIn("sys.modules[module_name] = mod", mount)
            match = re.search(r'module_name = f"(hermes_dashboard_plugin_)\{plugin\[\'name\'\]\}"', mount)
            self.assertIsNotNone(match, "installed loader module naming shape changed")
            self.assertEqual(match.group(1), "hermes_dashboard_plugin_")
            # Registration must precede execution (string annotations resolve by module name).
            self.assertLess(mount.index("sys.modules[module_name] = mod"), mount.index("spec.loader.exec_module(mod)"))

        # Under ``plugins.isolation: host`` a user plugin's API is loaded by the
        # plugin host child instead; it must use the same synthetic module name.
        # (Unchanged in both layouts: the child keeps its own inline steps.)
        host_source = (cli_root / "plugin_host_child.py").read_text(encoding="utf-8")
        self.assertIn('module_name = f"hermes_dashboard_plugin_{params[\'plugin\']}"', host_source)
        self.assertIn("spec = importlib.util.spec_from_file_location(module_name, api_path)", host_source)
        self.assertLess(
            host_source.index("sys.modules[module_name] = module"),
            host_source.index("spec.loader.exec_module(module)"),
        )
        return mount

    @staticmethod
    def _function_source(source: str, name: str) -> str:
        """The text of one top-level ``def name(`` in ``source``, up to the next top-level statement."""
        match = re.search(rf"(?m)^def {re.escape(name)}\(.*?(?=^\S)", source + "\n#end\n", re.S)
        if match is None:
            raise AssertionError(f"installed Hermes has no top-level function {name}()")
        return match.group(0)

    def _load_using_installed_dashboard_shape(self) -> ModuleType:
        self._installed_loader_source()
        add_hermes_agent_to_sys_path()
        api_path = repository_root() / "backend" / "film-suite" / "dashboard" / "plugin_api.py"
        dashboard_dir = api_path.parent
        self.assertNotIn(str(dashboard_dir), sys.path)
        path_before = list(sys.path)
        if self._loader_layout == "shared":
            # Load through the installed host's own helper, the very code that mounts Continuo.
            from hermes_cli.plugin_isolation import import_user_code

            module = import_user_code(api_path, _PLUGIN_MODULE)
            self.assertIsNotNone(module)
            self.assertIs(sys.modules[_PLUGIN_MODULE], module)
            self.assertEqual(sys.path, path_before)
            return module
        spec = importlib.util.spec_from_file_location(_PLUGIN_MODULE, api_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[_PLUGIN_MODULE] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(_PLUGIN_MODULE, None)
            raise
        self.assertEqual(sys.path, path_before)
        return module

    @staticmethod
    def _route_signature(module: ModuleType) -> set[tuple[str, tuple[str, ...]]]:
        return {
            (route.path, tuple(sorted(route.methods or ())))
            for route in module.router.routes
        }

    def test_cold_top_level_import_registers_generation_package_and_mounts_routes(self) -> None:
        module = self._load_using_installed_dashboard_shape()

        self.assertIn(_GENERATION_PACKAGE, sys.modules)
        generation_package = sys.modules[_GENERATION_PACKAGE]
        self.assertEqual(generation_package.__name__, _GENERATION_PACKAGE)
        self.assertEqual(
            [str(path) for path in generation_package.__spec__.submodule_search_locations],
            [str(repository_root() / "backend" / "film-suite" / "dashboard" / "generation")],
        )
        self.assertIn(f"{_GENERATION_PACKAGE}.contract", sys.modules)
        self.assertIn(_STUDIO_CORE_PACKAGE, sys.modules)
        studio_package = sys.modules[_STUDIO_CORE_PACKAGE]
        self.assertEqual(studio_package.__name__, _STUDIO_CORE_PACKAGE)
        self.assertEqual(
            [str(path) for path in studio_package.__spec__.submodule_search_locations],
            [str(repository_root() / "backend" / "film-suite" / "dashboard" / "studio_core")],
        )
        self.assertIn(f"{_STUDIO_CORE_PACKAGE}.project_store", sys.modules)
        self.assertIn(f"{_STUDIO_CORE_PACKAGE}.path_boundary", sys.modules)
        routes = self._route_signature(module)
        self.assertIn(("/submit", ("POST",)), routes)
        self.assertIn(("/poll", ("POST",)), routes)
        self.assertIn(("/health", ("GET",)), routes)
        self.assertIn(("/projects/recent", ("GET",)), routes)
        self.assertIn(("/projects/create", ("POST",)), routes)
        self.assertIn(("/projects/open", ("POST",)), routes)
        self.assertIn(("/projects/open-recent", ("POST",)), routes)
        self.assertIn(("/projects/state", ("POST",)), routes)
        self.assertIn(("/projects/state", ("PUT",)), routes)
        self.assertIn(("/projects/metadata", ("PUT",)), routes)
        # Model & capability layer (masterplan package 1): read-only catalog.
        self.assertIn(("/models/catalog", ("POST",)), routes)
        # lane w5-backend item 5 adds the read-only GET /models/missing; the model-choices read (MOD-059) adds the read-only
        # POST /models/choices; the model downloads add GET /models/download and POST /models/download/start and /stop:
        # the /models/ surface is exactly these six, each with its one method.
        self.assertEqual(sorted(path for path, _methods in routes if path.startswith("/models/")),
                         ["/models/catalog", "/models/choices", "/models/download", "/models/download/start",
                          "/models/download/stop", "/models/missing"])
        self.assertIn(("/models/download/start", ("POST",)), routes)
        self.assertEqual([type(route).__name__ for route in module.router.routes if route.path.startswith("/models/download")],
                         ["ModelDownloadValidationRoute"] * 3)
        self.assertIn(("/models/choices", ("POST",)), routes)
        self.assertEqual([type(route).__name__ for route in module.router.routes if route.path == "/models/choices"],
                         ["ModelChoicesValidationRoute"])
        self.assertEqual(
            [type(route).__name__ for route in module.router.routes if route.path == "/models/catalog"],
            ["ModelCatalogValidationRoute"],
        )

    def test_music_core_loader_cold_loads_real_synthetic_package(self) -> None:
        module = self._load_using_installed_dashboard_shape()

        self.assertIn(_MUSIC_CORE_PACKAGE, sys.modules)
        package = sys.modules[_MUSIC_CORE_PACKAGE]
        self.assertIs(package, module.music_core)
        self.assertEqual(package.__name__, _MUSIC_CORE_PACKAGE)
        self.assertEqual(
            [str(path) for path in package.__spec__.submodule_search_locations],
            [str(repository_root() / "backend" / "film-suite" / "dashboard" / "music_core")],
        )
        self.assertEqual(
            sorted(name for name in sys.modules if name == _MUSIC_CORE_PACKAGE or name.startswith(f"{_MUSIC_CORE_PACKAGE}.")),
            [_MUSIC_CORE_PACKAGE],
        )

    def test_music_core_loader_second_reload_replaces_entire_tree(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        first = module.music_core
        stale_name = f"{_MUSIC_CORE_PACKAGE}.stale"
        stale = ModuleType(stale_name)
        sys.modules[stale_name] = stale

        second = module._load_music_core_package()

        self.assertIsNot(first, second)
        self.assertIs(second, sys.modules[_MUSIC_CORE_PACKAGE])
        self.assertNotIn(stale_name, sys.modules)
        self.assertEqual(
            sorted(name for name in sys.modules if name == _MUSIC_CORE_PACKAGE or name.startswith(f"{_MUSIC_CORE_PACKAGE}.")),
            [_MUSIC_CORE_PACKAGE],
        )

    def test_music_core_loader_restores_exact_tree_after_partial_import_failure(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        previous = {
            name: sys.modules[name]
            for name in sys.modules
            if name == _MUSIC_CORE_PACKAGE or name.startswith(f"{_MUSIC_CORE_PACKAGE}.")
        }
        original_sys_path = list(sys.path)
        partial_name = f"{_MUSIC_CORE_PACKAGE}.partial"

        class RaisingLoader:
            def create_module(self, spec):
                return ModuleType(spec.name)

            def exec_module(self, _package):
                sys.modules[partial_name] = ModuleType(partial_name)
                raise RuntimeError("music core exec failed")

        spec = importlib.machinery.ModuleSpec(
            _MUSIC_CORE_PACKAGE,
            RaisingLoader(),
            is_package=True,
        )
        spec.submodule_search_locations = [str(repository_root())]
        with mock.patch.object(module.importlib.util, "spec_from_file_location", return_value=spec):
            with self.assertRaisesRegex(RuntimeError, "music core exec failed"):
                module._load_music_core_package()

        self.assertEqual(sys.path, original_sys_path)
        self.assertEqual(
            sorted(name for name in sys.modules if name == _MUSIC_CORE_PACKAGE or name.startswith(f"{_MUSIC_CORE_PACKAGE}.")),
            sorted(previous),
        )
        for name, original in previous.items():
            self.assertIs(sys.modules[name], original)
        self.assertNotIn(partial_name, sys.modules)

    def test_music_core_loader_does_not_mutate_global_sys_path(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        before = list(sys.path)

        loaded = module._load_music_core_package()

        self.assertIs(loaded, sys.modules[_MUSIC_CORE_PACKAGE])
        self.assertEqual(sys.path, before)
        self.assertNotIn(
            str(repository_root() / "backend" / "film-suite" / "dashboard" / "music_core"),
            sys.path,
        )

    def test_second_top_level_reload_replaces_package_without_name_collision(self) -> None:
        # Snapshot before the first load: other test files (comfy_enriched_descriptor, p13_vid_megapixels) leave their
        # own ``<name>_generation.comfy_endpoint`` in sys.modules; this test asserts only what its own loads create.
        before = set(sys.modules)
        foreign_endpoints = {name: sys.modules[name] for name in before if name.endswith(".comfy_endpoint")}
        first = self._load_using_installed_dashboard_shape()
        first_routes = self._route_signature(first)
        first_package = sys.modules[_GENERATION_PACKAGE]

        self._clear_loaded_modules()
        second = self._load_using_installed_dashboard_shape()
        second_routes = self._route_signature(second)
        second_package = sys.modules[_GENERATION_PACKAGE]

        self.assertIsNot(first, second)
        self.assertIsNot(first_package, second_package)
        self.assertEqual(first_routes, second_routes)
        self.assertIsNot(first_package, sys.modules[_STUDIO_CORE_PACKAGE])
        # ``image_contract`` is registered under the generation package by the
        # studio image core (``image_core/image_store.py`` imports
        # ``film_suite_generation.image_contract``; plugin_api's
        # ``_image_contract_module`` deliberately shares that one copy), so it
        # is part of the deterministic post-load tree since the Image core.
        # ``comfy_endpoint`` (w39-p2-tester 123575a6): routes/generation/bootstrap_1.py loads
        # ``comfyui_client`` by path inside this package and its ``from .comfy_endpoint import ...``
        # registers the one address module here; it belongs to the second package, not the first.
        # The Krea picker reads the image-upscale manifest at load; its failure classifier is a pure dependency.
        self.assertEqual(
            sorted(name for name in sys.modules if name.startswith(f"{_GENERATION_PACKAGE}.")),
            [
                f"{_GENERATION_PACKAGE}.comfy_endpoint",
                f"{_GENERATION_PACKAGE}.comfy_failure",
                f"{_GENERATION_PACKAGE}.contract",
                f"{_GENERATION_PACKAGE}.image_contract",
                f"{_GENERATION_PACKAGE}.image_upscale",
                f"{_GENERATION_PACKAGE}.legacy_plugin_migration",
            ],
        )
        endpoint = sys.modules[f"{_GENERATION_PACKAGE}.comfy_endpoint"]
        self.assertIs(getattr(second_package, "comfy_endpoint"), endpoint)
        self.assertIsNot(getattr(first_package, "comfy_endpoint"), endpoint)
        # Exactly one address module among the names this test's two loads created, and the loads neither replaced
        # nor removed an address module another package registered before them.
        self.assertEqual(
            sorted(name for name in sys.modules if name.endswith(".comfy_endpoint") and name not in before),
            [f"{_GENERATION_PACKAGE}.comfy_endpoint"],
        )
        for name, module in foreign_endpoints.items():
            self.assertIs(sys.modules.get(name), module, name)
        self.assertEqual(
            sorted(name for name in sys.modules if name.startswith(f"{_STUDIO_CORE_PACKAGE}.")),
            [
                f"{_STUDIO_CORE_PACKAGE}.image_core",
                f"{_STUDIO_CORE_PACKAGE}.image_core.caller_scope",
                f"{_STUDIO_CORE_PACKAGE}.image_core.composition_root",
                f"{_STUDIO_CORE_PACKAGE}.image_core.film_adoption",
                f"{_STUDIO_CORE_PACKAGE}.image_core.film_binding_contract",
                f"{_STUDIO_CORE_PACKAGE}.image_core.film_binding_store",
                f"{_STUDIO_CORE_PACKAGE}.image_core.image_catalog_contract",
                f"{_STUDIO_CORE_PACKAGE}.image_core.image_context_owners",
                f"{_STUDIO_CORE_PACKAGE}.image_core.image_store",
                f"{_STUDIO_CORE_PACKAGE}.image_core.preview_authority",
                f"{_STUDIO_CORE_PACKAGE}.image_core.receipt_key_enrollment",
                f"{_STUDIO_CORE_PACKAGE}.legacy_plugin_migration",
                f"{_STUDIO_CORE_PACKAGE}.naming",  # lane p6-name: the one naming rule (routes/projects/settings_1.py)
                f"{_STUDIO_CORE_PACKAGE}.path_boundary",
                f"{_STUDIO_CORE_PACKAGE}.project_store",
            ],
        )
        self.assertNotIn("dashboard.generation", sys.modules)

    def test_constructor_failures_restore_exact_generation_and_studio_trees_without_sys_path_changes(self) -> None:
        for loader_name, package_name in (
            ("_load_generation_package", _GENERATION_PACKAGE),
            ("_load_studio_core_package", _STUDIO_CORE_PACKAGE),
        ):
            with self.subTest(loader=loader_name):
                module = self._load_using_installed_dashboard_shape()
                previous = {
                    name: sys.modules[name]
                    for name in sys.modules
                    if name == package_name or name.startswith(f"{package_name}.")
                }
                original_sys_path = list(sys.path)
                partial_name = f"{package_name}.constructor_partial"

                def fail_constructor(_spec):
                    sys.modules[partial_name] = ModuleType(partial_name)
                    raise RuntimeError("constructor failed")

                with mock.patch.object(module.importlib.util, "module_from_spec", side_effect=fail_constructor):
                    with self.assertRaisesRegex(RuntimeError, "constructor failed"):
                        getattr(module, loader_name)()

                self.assertEqual(sys.path, original_sys_path)
                self.assertEqual(
                    sorted(name for name in sys.modules if name == package_name or name.startswith(f"{package_name}.")),
                    sorted(previous),
                )
                for name, original in previous.items():
                    self.assertIs(sys.modules[name], original)

    def test_generation_loader_restores_exact_tree_on_exec_failure_with_partial_descendants(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        previous = {
            name: sys.modules[name]
            for name in sys.modules
            if name == _GENERATION_PACKAGE or name.startswith(f"{_GENERATION_PACKAGE}.")
        }
        original_sys_path = list(sys.path)
        partial_name = f"{_GENERATION_PACKAGE}.exec_partial"

        class RaisingLoader:
            def create_module(self, _spec):
                return ModuleType(_GENERATION_PACKAGE)

            def exec_module(self, _package):
                sys.modules[partial_name] = ModuleType(partial_name)
                raise RuntimeError("exec failed")

        spec = importlib.machinery.ModuleSpec(
            _GENERATION_PACKAGE,
            RaisingLoader(),
            is_package=True,
        )
        spec.submodule_search_locations = [str(repository_root())]
        with mock.patch.object(module.importlib.util, "spec_from_file_location", return_value=spec):
            with self.assertRaisesRegex(RuntimeError, "exec failed"):
                module._load_generation_package()

        self.assertEqual(sys.path, original_sys_path)
        self.assertEqual(
            sorted(name for name in sys.modules if name == _GENERATION_PACKAGE or name.startswith(f"{_GENERATION_PACKAGE}.")),
            sorted(previous),
        )
        for name, original in previous.items():
            self.assertIs(sys.modules[name], original)

    def test_studio_loader_restores_exact_tree_on_submodule_and_projection_failures(self) -> None:
        for failure in ("submodule", "projection"):
            with self.subTest(failure=failure):
                module = self._load_using_installed_dashboard_shape()
                previous = {
                    name: sys.modules[name]
                    for name in sys.modules
                    if name == _STUDIO_CORE_PACKAGE or name.startswith(f"{_STUDIO_CORE_PACKAGE}.")
                }
                original_sys_path = list(sys.path)

                class PassingLoader:
                    def create_module(self, _spec):
                        return ModuleType(_STUDIO_CORE_PACKAGE)

                    def exec_module(self, _package):
                        return None

                spec = importlib.machinery.ModuleSpec(
                    _STUDIO_CORE_PACKAGE,
                    PassingLoader(),
                    is_package=True,
                )
                spec.submodule_search_locations = [str(repository_root())]
                if failure == "submodule":
                    import_patch = mock.patch.object(
                        module.importlib,
                        "import_module",
                        side_effect=RuntimeError("submodule failed"),
                    )
                else:
                    class ProjectionFailure:
                        def __getattribute__(self, name):
                            if name == "ProjectStore":
                                raise RuntimeError("projection failed")
                            return object.__getattribute__(self, name)

                    import_patch = mock.patch.object(
                        module.importlib,
                        "import_module",
                        return_value=ProjectionFailure(),
                    )

                with mock.patch.object(module.importlib.util, "spec_from_file_location", return_value=spec):
                    with import_patch:
                        expected = f"{failure} failed"
                        with self.assertRaisesRegex(RuntimeError, expected):
                            module._load_studio_core_package()

                self.assertEqual(sys.path, original_sys_path)
                self.assertEqual(
                    sorted(name for name in sys.modules if name == _STUDIO_CORE_PACKAGE or name.startswith(f"{_STUDIO_CORE_PACKAGE}.")),
                    sorted(previous),
                )
                for name, original in previous.items():
                    self.assertIs(sys.modules[name], original)

    def test_generation_loader_serializes_same_package_reload_transactions(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        package_name = _GENERATION_PACKAGE
        real_module_from_spec = module.importlib.util.module_from_spec
        start_barrier = threading.Barrier(2)
        first_module_from_spec = threading.Event()
        second_module_from_spec = threading.Event()
        first_exec_started = threading.Event()
        release_module_from_spec = threading.Event()
        release_exec = threading.Event()
        state_lock = threading.Lock()
        module_from_spec_calls = 0
        active_exec = 0
        overlap: list[tuple[int, int]] = []
        completions: list[tuple[ModuleType, ModuleType | None]] = []
        results: list[ModuleType] = []
        errors: list[BaseException] = []
        next_token = 0

        class GatedLoader:
            def __init__(self, token: int) -> None:
                self.token = token

            def create_module(self, spec):
                return ModuleType(spec.name)

            def exec_module(self, loaded):
                nonlocal active_exec
                with state_lock:
                    active_exec += 1
                    if active_exec > 1:
                        overlap.append((self.token, active_exec))
                    first_exec_started.set()
                try:
                    if not release_exec.wait(2):
                        raise RuntimeError("generation exec did not release")
                    loaded.reload_token = self.token
                    descendant = ModuleType(f"{package_name}.contract")
                    descendant.reload_token = self.token
                    sys.modules[descendant.__name__] = descendant
                    with state_lock:
                        completions.append((loaded, sys.modules.get(package_name)))
                finally:
                    with state_lock:
                        active_exec -= 1

        def fake_spec_from_file_location(name, *_args, **_kwargs):
            nonlocal next_token
            with state_lock:
                next_token += 1
                token = next_token
            return importlib.machinery.ModuleSpec(name, GatedLoader(token), is_package=True)

        def gated_module_from_spec(spec):
            nonlocal module_from_spec_calls
            with state_lock:
                module_from_spec_calls += 1
                ordinal = module_from_spec_calls
            if ordinal == 1:
                first_module_from_spec.set()
                if not release_module_from_spec.wait(2):
                    raise RuntimeError("generation constructor did not release")
            else:
                second_module_from_spec.set()
            return real_module_from_spec(spec)

        def worker() -> None:
            try:
                start_barrier.wait(2)
                results.append(module._load_generation_package())
            except BaseException as exc:  # noqa: BLE001 - capture worker failures for assertions below
                errors.append(exc)

        with mock.patch.object(module.importlib.util, "spec_from_file_location", side_effect=fake_spec_from_file_location):
            with mock.patch.object(module.importlib.util, "module_from_spec", side_effect=gated_module_from_spec):
                workers = [threading.Thread(target=worker), threading.Thread(target=worker)]
                for worker_thread in workers:
                    worker_thread.start()
                self.assertTrue(first_module_from_spec.wait(2))
                release_module_from_spec.set()
                self.assertTrue(first_exec_started.wait(2))
                self.assertFalse(
                    second_module_from_spec.wait(0.25),
                    "a second reload entered the transaction while the first was executing",
                )
                release_exec.set()
                for worker_thread in workers:
                    worker_thread.join(2)

        self.assertFalse(any(worker_thread.is_alive() for worker_thread in workers))
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(overlap, [])
        self.assertEqual(len(completions), 2)
        for loaded, active in completions:
            self.assertIs(loaded, active)
        active_package = sys.modules[package_name]
        self.assertEqual(active_package.reload_token, sys.modules[f"{package_name}.contract"].reload_token)
        self.assertIn(active_package, results)

    def test_generation_and_studio_loaders_share_one_serialized_transaction(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        expected_descendants = {
            _GENERATION_PACKAGE: {f"{_GENERATION_PACKAGE}.contract"},
            _STUDIO_CORE_PACKAGE: {
                f"{_STUDIO_CORE_PACKAGE}.legacy_plugin_migration",
                f"{_STUDIO_CORE_PACKAGE}.path_boundary",
                f"{_STUDIO_CORE_PACKAGE}.project_store",
            },
        }
        start_barrier = threading.Barrier(2)
        first_transaction_entered = threading.Event()
        second_transaction_entered = threading.Event()
        release_first_transaction = threading.Event()
        state_lock = threading.Lock()
        active_transactions = 0
        max_active_transactions = 0
        transaction_events: list[tuple[str, str]] = []
        transaction_ordinals = 0
        results: list[tuple[str, ModuleType]] = []
        observed_trees: dict[str, dict[str, ModuleType]] = {}
        errors: list[BaseException] = []

        def snapshot_tree(package_name: str) -> dict[str, ModuleType]:
            prefix = f"{package_name}."
            return {
                name: loaded
                for name, loaded in sys.modules.items()
                if name == package_name or name.startswith(prefix)
            }

        def instrument_transaction(loader_name: str, original_loader):
            def instrumented_loader() -> ModuleType:
                nonlocal active_transactions, max_active_transactions, transaction_ordinals
                with state_lock:
                    transaction_ordinals += 1
                    ordinal = transaction_ordinals
                    active_transactions += 1
                    max_active_transactions = max(max_active_transactions, active_transactions)
                    transaction_events.append(("enter", loader_name))
                    if ordinal == 1:
                        first_transaction_entered.set()
                    elif ordinal == 2:
                        second_transaction_entered.set()
                try:
                    if ordinal == 1 and not release_first_transaction.wait(2):
                        raise RuntimeError("first package transaction did not release")
                    loaded = original_loader()
                    with state_lock:
                        observed_trees[loader_name] = snapshot_tree(loaded.__name__)
                    return loaded
                finally:
                    with state_lock:
                        transaction_events.append(("exit", loader_name))
                        active_transactions -= 1

            return instrumented_loader

        def worker(loader_name: str, loader) -> None:
            try:
                start_barrier.wait(2)
                loaded = loader()
                with state_lock:
                    results.append((loader_name, loaded))
            except BaseException as exc:  # noqa: BLE001 - capture worker failures for assertions below
                errors.append(exc)

        workers = [
            threading.Thread(target=worker, args=("generation", module._load_generation_package)),
            threading.Thread(target=worker, args=("studio", module._load_studio_core_package)),
        ]
        try:
            with mock.patch.object(
                module,
                "_load_generation_package_unlocked",
                side_effect=instrument_transaction("generation", module._load_generation_package_unlocked),
            ):
                with mock.patch.object(
                    module,
                    "_load_studio_core_package_unlocked",
                    side_effect=instrument_transaction("studio", module._load_studio_core_package_unlocked),
                ):
                    for worker_thread in workers:
                        worker_thread.start()
                    self.assertTrue(first_transaction_entered.wait(2))
                    self.assertFalse(
                        second_transaction_entered.wait(0.25),
                        "generation and studio reload transactions overlapped",
                    )
                    release_first_transaction.set()
                    for worker_thread in workers:
                        worker_thread.join(2)
        finally:
            release_first_transaction.set()
            for worker_thread in workers:
                worker_thread.join(2)

        self.assertFalse(any(worker_thread.is_alive() for worker_thread in workers))
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(max_active_transactions, 1)
        self.assertEqual(active_transactions, 0)
        self.assertEqual(
            [kind for kind, _loader_name in transaction_events],
            ["enter", "exit", "enter", "exit"],
        )
        self.assertEqual(transaction_events[0][1], transaction_events[1][1])
        self.assertEqual(transaction_events[2][1], transaction_events[3][1])
        self.assertNotEqual(transaction_events[0][1], transaction_events[2][1])
        self.assertEqual({name for name, _loaded in results}, {"generation", "studio"})

        result_by_name = dict(results)
        for loader_name, package_name in (
            ("generation", _GENERATION_PACKAGE),
            ("studio", _STUDIO_CORE_PACKAGE),
        ):
            package = result_by_name[loader_name]
            self.assertIs(package, sys.modules[package_name])
            self.assertEqual(
                set(observed_trees[loader_name]),
                {package_name} | expected_descendants[package_name],
            )
            for name, loaded in observed_trees[loader_name].items():
                self.assertIs(loaded, sys.modules[name])
            self.assertEqual(package.__name__, package_name)
            self.assertEqual(package.__spec__.name, package_name)

    def test_generation_loader_rollback_completes_before_overlapping_success(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        package_name = _GENERATION_PACKAGE
        partial_name = f"{package_name}.rollback_partial"
        previous_tree = {
            name: loaded
            for name, loaded in sys.modules.items()
            if name == package_name or name.startswith(f"{package_name}.")
        }
        real_spec_from_file_location = module.importlib.util.spec_from_file_location
        original_package_lock = module._PACKAGE_LOAD_LOCK
        failure_partial_ready = threading.Event()
        second_lock_attempted = threading.Event()
        release_failure = threading.Event()
        state_lock = threading.Lock()
        active_transactions = 0
        max_active_transactions = 0
        transaction_events: list[tuple[str, int]] = []
        transaction_ordinals = 0
        lock_attempts = 0
        rollback_tree: dict[str, ModuleType] | None = None
        second_entry_tree: dict[str, ModuleType] | None = None
        results: list[ModuleType] = []
        errors: list[BaseException] = []
        failure_spec_used = False

        def snapshot_tree() -> dict[str, ModuleType]:
            prefix = f"{package_name}."
            return {
                name: loaded
                for name, loaded in sys.modules.items()
                if name == package_name or name.startswith(prefix)
            }

        class ObservingPackageLock:
            def __enter__(self):
                nonlocal lock_attempts
                with state_lock:
                    lock_attempts += 1
                    if lock_attempts == 2:
                        second_lock_attempted.set()
                original_package_lock.acquire()
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                original_package_lock.release()
                return False

        class RaisingLoader:
            def create_module(self, spec):
                return ModuleType(spec.name)

            def exec_module(self, _loaded):
                sys.modules[partial_name] = ModuleType(partial_name)
                failure_partial_ready.set()
                if not release_failure.wait(2):
                    raise RuntimeError("first generation load did not release")
                raise RuntimeError("first generation load failed")

        def fake_spec_from_file_location(name, *args, **kwargs):
            nonlocal failure_spec_used
            with state_lock:
                use_failure_spec = not failure_spec_used
                failure_spec_used = True
            if use_failure_spec:
                return importlib.machinery.ModuleSpec(name, RaisingLoader(), is_package=True)
            return real_spec_from_file_location(name, *args, **kwargs)

        original_unlocked_transaction = module._load_generation_package_unlocked

        def instrument_unlocked_transaction() -> ModuleType:
            nonlocal active_transactions, max_active_transactions, transaction_ordinals
            nonlocal rollback_tree, second_entry_tree
            with state_lock:
                transaction_ordinals += 1
                ordinal = transaction_ordinals
                active_transactions += 1
                max_active_transactions = max(max_active_transactions, active_transactions)
                transaction_events.append(("enter", ordinal))
            try:
                if ordinal == 2:
                    with state_lock:
                        second_entry_tree = snapshot_tree()
                return original_unlocked_transaction()
            except BaseException:
                if ordinal == 1:
                    with state_lock:
                        rollback_tree = snapshot_tree()
                raise
            finally:
                with state_lock:
                    transaction_events.append(("exit", ordinal))
                    active_transactions -= 1

        def failing_worker() -> None:
            try:
                module._load_generation_package()
            except BaseException as exc:  # noqa: BLE001 - expected first transaction failure
                errors.append(exc)

        def successful_worker() -> None:
            try:
                results.append(module._load_generation_package())
            except BaseException as exc:  # noqa: BLE001 - capture worker failures for assertions below
                errors.append(exc)

        first_worker = threading.Thread(target=failing_worker)
        second_worker = threading.Thread(target=successful_worker)
        try:
            with mock.patch.object(module, "_PACKAGE_LOAD_LOCK", ObservingPackageLock()):
                with mock.patch.object(
                    module,
                    "_load_generation_package_unlocked",
                    side_effect=instrument_unlocked_transaction,
                ):
                    with mock.patch.object(
                        module.importlib.util,
                        "spec_from_file_location",
                        side_effect=fake_spec_from_file_location,
                    ):
                        first_worker.start()
                        self.assertTrue(failure_partial_ready.wait(2))
                        second_worker.start()
                        self.assertTrue(second_lock_attempted.wait(2))
                        with state_lock:
                            self.assertEqual(transaction_events, [("enter", 1)])
                            self.assertEqual(active_transactions, 1)
                        release_failure.set()
                        first_worker.join(2)
                        second_worker.join(2)
        finally:
            release_failure.set()
            first_worker.join(2)
            second_worker.join(2)

        self.assertFalse(first_worker.is_alive())
        self.assertFalse(second_worker.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertRegex(str(errors[0]), "first generation load failed")
        self.assertEqual(len(results), 1)
        self.assertEqual(max_active_transactions, 1)
        self.assertEqual(active_transactions, 0)
        self.assertEqual(lock_attempts, 2)
        self.assertEqual(
            transaction_events,
            [("enter", 1), ("exit", 1), ("enter", 2), ("exit", 2)],
        )
        self.assertIsNotNone(rollback_tree)
        self.assertIsNotNone(second_entry_tree)
        self.assertEqual(set(rollback_tree or {}), set(previous_tree))
        self.assertEqual(set(second_entry_tree or {}), set(previous_tree))
        for name, loaded in previous_tree.items():
            self.assertIs((rollback_tree or {})[name], loaded)
            self.assertIs((second_entry_tree or {})[name], loaded)
        self.assertNotIn(partial_name, rollback_tree or {})
        self.assertNotIn(partial_name, second_entry_tree or {})

        loaded = results[0]
        self.assertIs(loaded, sys.modules[package_name])
        final_tree = {
            name: current
            for name, current in sys.modules.items()
            if name == package_name or name.startswith(f"{package_name}.")
        }
        # A successful generation-only reload rebuilds exactly the generation
        # package's own tree.  ``previous_tree`` additionally holds
        # ``image_contract``, which the studio image core registers under this
        # package at plugin import (asserted restored by the rollback checks
        # above), so the post-success tree is pinned to the loader's own set.
        self.assertEqual(set(final_tree), {package_name, f"{package_name}.contract"})
        for name, current in final_tree.items():
            self.assertIs(current, sys.modules[name])
        self.assertEqual(loaded.__name__, package_name)
        self.assertEqual(loaded.__spec__.name, package_name)

    def test_music_loader_imports_once_for_simultaneous_explicit_callers(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        module.music_analysis = None
        sys.modules.pop(_MUSIC_MODULE, None)
        original_spec = module._MUSIC_SPEC
        calls = 0
        calls_lock = threading.Lock()
        start_barrier = threading.Barrier(2)
        first_entered = threading.Event()
        release = threading.Event()

        class BlockingLoader:
            def create_module(self, _spec):
                return ModuleType(_MUSIC_MODULE)

            def exec_module(self, loaded):
                nonlocal calls
                with calls_lock:
                    calls += 1
                first_entered.set()
                if not release.wait(2):
                    raise RuntimeError("music loader did not release")
                loaded.ready = True

        spec = importlib.machinery.ModuleSpec(_MUSIC_MODULE, BlockingLoader())
        results: list[ModuleType] = []
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                start_barrier.wait(2)
                results.append(module._load_music_analysis())
            except BaseException as exc:  # noqa: BLE001 - capture worker failures for the assertion below
                errors.append(exc)

        with mock.patch.object(module, "_MUSIC_SPEC", spec):
            workers = [threading.Thread(target=worker), threading.Thread(target=worker)]
            for worker_thread in workers:
                worker_thread.start()
            self.assertTrue(first_entered.wait(2))
            release.set()
            for worker_thread in workers:
                worker_thread.join(2)

        self.assertEqual(errors, [])
        self.assertEqual(calls, 1)
        self.assertEqual(len(results), 2)
        self.assertIs(results[0], results[1])
        self.assertIs(module.music_analysis, results[0])
        module._MUSIC_SPEC = original_spec

    def test_music_loader_failure_removes_partial_registration_and_retries(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        module.music_analysis = None
        sys.modules.pop(_MUSIC_MODULE, None)
        original_spec = module._MUSIC_SPEC
        calls = 0
        partial_name = f"{_MUSIC_MODULE}.partial"

        class RetryLoader:
            def create_module(self, _spec):
                return ModuleType(_MUSIC_MODULE)

            def exec_module(self, loaded):
                nonlocal calls
                calls += 1
                if calls == 1:
                    sys.modules[partial_name] = ModuleType(partial_name)
                    raise RuntimeError("first music load failed")
                loaded.ready = True

        spec = importlib.machinery.ModuleSpec(_MUSIC_MODULE, RetryLoader())
        try:
            with mock.patch.object(module, "_MUSIC_SPEC", spec):
                with self.assertRaisesRegex(RuntimeError, "first music load failed"):
                    module._load_music_analysis()
                self.assertIsNone(module.music_analysis)
                self.assertNotIn(_MUSIC_MODULE, sys.modules)
                self.assertNotIn(partial_name, sys.modules)
                loaded = module._load_music_analysis()
                self.assertIs(module.music_analysis, loaded)
                self.assertEqual(calls, 2)
        finally:
            module._MUSIC_SPEC = original_spec

    def test_project_router_is_the_only_custom_route_class_and_is_included_once(self) -> None:
        module = self._load_using_installed_dashboard_shape()

        self.assertTrue(module.project_router.routes)
        self.assertTrue(all(type(route) is module.FiniteValidationRoute for route in module.project_router.routes))
        project_paths = {route.path for route in module.project_router.routes}
        self.assertEqual(
            project_paths,
            {
                "/projects/recent",
                "/projects/create",
                "/projects/open",
                "/projects/open-recent",
                "/projects/state",
                "/projects/metadata",
                "/projects/loose/folders",  # lane p5-prj: Loose-work approved folders (page-only writer)
                "/projects/folder-grants",  # w41 safe MED-102 (53ac4d81): the page reports Hermes' folder grants (PUT, page only); pinned by w41-host item 1
                "/projects/settings/output",  # lane p5c-frm: the project output folder (Project settings, artist only)
                "/projects/settings/work-folders/read",  # the project's work folders (artist and Hermes)
                "/projects/settings/work-folders",  # mark / unmark a work folder against expected_revision (PUT)
                "/projects/settings/naming",  # lane p6-name: the project's file-name template (artist and Hermes)
                "/projects/rename",  # lane p6-name: the project's display name (artist and Hermes; folder untouched)
                "/projects/references/read",  # lane p13-med: the project's named references (Use as reference…)
                "/projects/references/use",  # lane p13-med: a name on a picture or sound = one reference (artist and Hermes)
                "/projects/shot-plan/read",  # lane w20-plan: the shot record (shot list, Board, shot details; artist and Hermes)
                "/projects/shot-plan/write",  # lane w20-plan: per-shot patches against expected_revision (artist and Hermes)
                "/projects/elements/read",  # lane w20-plan: characters, places, props with versions (artist and Hermes)
                "/projects/elements/write",  # lane w20-plan: upsert/remove elements against expected_revision (artist and Hermes)
                "/projects/previz/read", "/projects/previz/write", "/projects/previz/camera", "/projects/previz/figure",  # lane w20-plan2: Previz stage 1
                "/projects/previz/block", "/projects/previz/review", "/projects/previz/clip",  # lane w20-plan2: block proposal, review, guide clip
                # Image/Film, Jobs and Media routes added to project_router
                # since the Image core (plugin_api.py ``@project_router.*``).
                "/projects/film-image/inspect",
                "/projects/film-image/preview",
                "/projects/film-image/preview/cancel",
                "/projects/film-image/prepare",
                "/projects/film-image/execute",
                "/projects/film-image/status",
                "/projects/image-producer/catalog",
                "/projects/image-producer/keep",
                "/projects/image-producer/contexts",
                "/projects/image-producer/submit",
                "/projects/image-producer/session",  # Lane w38-sdk run 4: verified Desktop session on mount (no identifiers returned)
                "/projects/image-producer/workflow-health",
                "/projects/image-producer/workflow-submit",
                "/projects/image-producer/picture",
                "/projects/image-producer/stage-opening-frame",
                # Import: a picture from disk or the clipboard becomes an owned picture.
                "/projects/image-producer/import",
                "/projects/image-producer/status",
                "/projects/image-producer/cancel",
                # WP6 M2: the live model file list per role.
                "/projects/image-producer/model-files",
                # WP7: the LoRA library (list, preview pictures, detail + Civitai).
                "/projects/image-producer/loras",
                "/projects/image-producer/lora-thumbs",
                "/projects/image-producer/lora-info",
                # Live render preview (masterplan 2.2), JSON only.
                "/image/preview",
                "/image/preview/live",
                "/image/steps",
                "/image/mask-job",
                "/image/mask-capabilities",
                # Relight stage 1: the MoGe-2 normal map of a picture.
                "/image/geometry-job",
                "/image/edit",
                "/image/compose",
                "/image/edit/status",
                "/image/edit/result",
                "/image/edit/capabilities",
                "/jobs/list",
                "/jobs/dismiss",  # lane p5c-frm: dismiss failed jobs (Dismiss / Clear failed, continuo_jobs_dismiss)
                "/media/feed",
                "/media/feed/poster",
                "/media/feed/thumb",  # thumbnail cache: a take's kept preview (page only)
                # Media marks (lane fs-media; added by the integrator, the lane's branch missed it).
                "/media/marks/read",
                "/media/marks/write",
                # Timeline T0 (lane fs-tl): document, verbs, history, used refs.
                "/projects/timeline/read",
                "/projects/timeline/write",
                "/projects/timeline/place-job/bind",  # a generation job bound to one place of the cut
                "/projects/timeline/place-job/reconcile",  # attach results whose completion was missed
                "/projects/timeline/replace-take",  # CUT-129: the way back from Cut to generation
                "/projects/timeline/apply",
                "/projects/timeline/revisions",
                "/projects/timeline/refs",
                # Timeline export (lane fs-tlx): export job, status, cancel.
                "/projects/timeline/export",
                "/projects/timeline/export/status",
                "/projects/timeline/export/cancel",
                # Deliver sheet (lane fs-t3): Show in folder.
                "/projects/timeline/export/reveal",
                # Own footage (lane fs-t4): files of the approved folders become file:<sha256> cut sources.
                "/projects/timeline/footage/add",
                # Sound files (lane fs-a2): file:<sha256> audio, Add to cut on A1-A3.
                "/projects/timeline/audio/add",
                # Sound UI (lane fs-a3): waveform peaks + preview sound.
                "/projects/timeline/peaks",
                # Take A/B review + file QC of a written movie (lane w5-review).
                "/projects/review/start",
                "/projects/review/read",
                "/projects/review/note",
                "/projects/review/decide",
                "/projects/timeline/qc",
                "/projects/timeline/use-in-cut",  # lane w19-g7hermes (CUT-071): Use in Cut, continuo_use_in_cut
                "/projects/sample/open",  # lane w21-pkg (BCK-212): Sample film, continuo_project_sample
                # Subtitles (lane w23-subs, CUT-173/CUT-011): the cut's track ST1, continuo_subtitles_*.
                "/projects/subtitles/read",
                "/projects/subtitles/apply",
                "/projects/subtitles/transcribe",
                "/projects/subtitles/transcribe/status",
                "/projects/subtitles/export",
                "/projects/subtitles/frame",
                # Script (lane script): the screenplay document, one route per hand action.
                "/projects/script/read",
                "/projects/script/revisions",
                "/projects/script/scene/add",
                "/projects/script/scene/write",
                "/projects/script/scene/omit",
                "/projects/script/scene/delete",
                "/projects/script/move",
                "/projects/script/aside",
                "/projects/script/break/add",
                "/projects/script/break/rename",
                "/projects/script/break/remove",
                "/projects/script/card/place",
                "/projects/script/numbers",
                "/projects/script/title-page",
                "/projects/script/write",
                "/projects/script/import",
                "/projects/script/export",
                # Image edits kept with the scope (lane img-persist): develop values + History per picture.
                "/image/edits/read",
                "/image/edits/write",
                # Image output (lane w1-imgout): upscale, export, restore by drop.
                "/image/upscale",
                "/image/upscale/capabilities",
                "/image/export",
                "/image/export/options",
                "/image/recipe/read",
                # Deliver (lane w2-cutdel): check before render + render queue.
                "/projects/timeline/export/check",
                "/projects/timeline/export/queue",
                # Image Box (lane w2-imgbox): Find and the final prompt of a box edit.
                "/image/box/find",
                "/image/box/prompt",
                # Scene analysis (lane w6-scene): engine job + studio.scene-map/1.
                "/scene/analyse",
                "/scene/map",
                # Shot chain (lane w9-chain): studio.shot-chain/1 document routes.
                "/projects/chain/list",
                "/projects/chain/read",
                "/projects/chain/apply",
                "/projects/chain/plan",
                "/projects/chain/shoot",
                "/projects/chain/measure",
                "/projects/script/restore",  # lane w10-script item 3: History Undo/Restore
                "/projects/script/review",  # lane w14-scr: Hermes' changes under review (SCR-071)
                "/projects/script/page-size",  # lane p5-scr: US Letter / A4 (SCR-041/047), merged by the owner (the lane's branch missed this pin)
                "/scene/camera",
                # Delete a take: the plan, the artist's delete after the page moved the files to the OS trash, removed ids
                "/takes/delete/plan", "/takes/delete", "/takes/removed",
            },
        )
        included = [route for route in module.router.routes if route.path in project_paths]
        self.assertEqual(len(included), len(module.project_router.routes))
        self.assertTrue(all(type(route) is module.FiniteValidationRoute for route in included))
        self.assertTrue(
            all(
                type(route) is not module.FiniteValidationRoute
                for route in module.router.routes
                if route.path not in project_paths
            )
        )
        source = (repository_root() / "backend" / "film-suite" / "dashboard" / "plugin_api.py").read_text(
            encoding="utf-8"
        )
        self.assertEqual(source.count("router.include_router(project_router)"), 1)

    def test_managed_provider_frozen_dataclasses_load_without_leaking_module_name(self) -> None:
        module = self._load_using_installed_dashboard_shape()
        provider_module = module._flux3_provider_module

        # The managed provider defines frozen dataclasses under
        # ``from __future__ import annotations``.  ``dataclasses._is_type``
        # resolves ``sys.modules[cls.__module__].__dict__`` while the class is
        # being processed, so the synthetic module MUST be registered in
        # ``sys.modules`` for the duration of ``exec_module`` or the import
        # raises ``AttributeError``.  Removing the dataclasses is not a valid
        # workaround; the loader must supply the registration.
        outcome = provider_module.ManagedSubmitOutcome(kind="accepted", provider_job_id="p")
        self.assertEqual(outcome.kind, "accepted")
        self.assertTrue(provider_module.ManagedSubmitOutcome.__dataclass_params__.frozen)
        self.assertTrue(provider_module.ManagedPollOutcome.__dataclass_params__.frozen)

        # The temporary registration must not leak into ``sys.modules``.
        self.assertNotIn(module._FLUX3_PROVIDER_SPEC.name, sys.modules)

    def test_import_has_no_music_module_or_background_warmup_side_effect(self) -> None:
        module = self._load_using_installed_dashboard_shape()

        self.assertIsNone(module.music_analysis)
        self.assertNotIn(_MUSIC_MODULE, sys.modules)
        source = (repository_root() / "backend" / "film-suite" / "dashboard" / "plugin_api.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("import threading", source)
        self.assertNotIn("Thread(target=_warm_music_analysis", source)
        self.assertNotIn("_MUSIC_SPEC.loader.exec_module(music_analysis)", source)

        loaded = module._load_music_analysis()
        self.assertIs(loaded, module._load_music_analysis())
        self.assertIs(module.music_analysis, loaded)


if __name__ == "__main__":
    unittest.main(verbosity=2)
