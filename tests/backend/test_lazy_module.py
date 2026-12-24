import ast
import importlib.util
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path
from threading import Event

import pytest
from tests.backend.helpers import own_name

DASHBOARD = Path(__file__).resolve().parents[2] / "backend" / "film-suite" / "dashboard"


def _helper(alias):
    path = DASHBOARD / "lazy_module.py"
    spec = importlib.util.spec_from_file_location(alias, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _take_owner_loader():
    # Exercise the actual route loader without importing the rest of the dashboard.
    route = DASHBOARD / "routes" / "generation" / "take_owners_1.py"
    tree = ast.parse(route.read_bytes(), filename=str(route))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_take_owner_module")
    future = ast.parse("from __future__ import annotations").body[0]
    namespace = {"__file__": str(DASHBOARD / "plugin_api.py"), "Path": Path, "sys": sys, "importlib": importlib}
    if (DASHBOARD / "lazy_module.py").is_file():
        namespace["_lazy_module"] = _helper("test_lazy_module")
    exec(compile(ast.Module(body=[future, function], type_ignores=[]), str(route), "exec"), namespace)
    return namespace["_take_owner_module"]


@pytest.mark.parametrize("fail", [False, True])
def test_first_take_owner_calls_share_the_load_and_its_outcome(monkeypatch, fail):
    plain, name = "film_suite_take_owner", own_name("film_suite_take_owner")
    monkeypatch.delitem(sys.modules, name, raising=False)
    load = _take_owner_loader()
    entered, release, calling = Event(), Event(), Event()
    attempts = []
    real_spec = importlib.util.spec_from_file_location

    class Loader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            attempts.append(module)
            if len(attempts) == 1:
                entered.set()
                assert release.wait(5)
                if fail:
                    sys.modules[name + ".partial"] = object()
                    raise RuntimeError("import did not finish")
            module.process_token = object()

    def spec_for(module_name, path):
        if module_name == plain:
            return real_spec(module_name, path, loader=Loader())
        return real_spec(module_name, path)

    def second_call():
        calling.set()
        return load().process_token

    monkeypatch.setattr(importlib.util, "spec_from_file_location", spec_for)
    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(load)
            try:
                assert entered.wait(5)
                second = pool.submit(second_call)
                assert calling.wait(5)
                with pytest.raises(TimeoutError):
                    second.result(timeout=0.1)
            finally:
                release.set()
            if fail:
                for future in (first, second):
                    with pytest.raises(RuntimeError, match="import did not finish"):
                        future.result(timeout=5)
                assert name not in sys.modules
                assert name + ".partial" not in sys.modules
                assert load().process_token is attempts[1].process_token
                assert len(attempts) == 2
            else:
                assert first.result(timeout=5).process_token is second.result(timeout=5)
                assert load() is attempts[0]
                assert len(attempts) == 1
    finally:
        sys.modules.pop(name, None)
        sys.modules.pop(name + ".partial", None)


def test_recursive_take_owner_load_can_see_its_own_module(monkeypatch):
    plain, name = "film_suite_take_owner", own_name("film_suite_take_owner")
    monkeypatch.delitem(sys.modules, name, raising=False)
    load = _take_owner_loader()
    real_spec = importlib.util.spec_from_file_location

    class Loader:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            assert sys.modules[name] is module
            assert load() is module
            module.process_token = object()

    monkeypatch.setattr(importlib.util, "spec_from_file_location",
                        lambda module_name, path: real_spec(module_name, path, loader=Loader()))
    try:
        assert load().process_token is not None
    finally:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("same_name", [False, True])
def test_queued_imports_keep_dependency_and_source_identity(monkeypatch, same_name):
    owner, peer = _helper("test_lazy_owner"), _helper("test_lazy_peer")
    assert owner._state is peer._state
    entered, waiting, release = Event(), Event(), Event()
    current_lock = owner._state.execution
    waiter = []

    class ObserveLock:
        def __enter__(self):
            if waiter and waiter[0] == threading.get_ident():
                waiting.set()
            current_lock.acquire()

        def __exit__(self, *_):
            current_lock.release()

    class Loader:
        def __init__(self, body):
            self.body = body

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            self.body(module)

    def body_a(module):
        entered.set()
        assert release.wait(5)
        module.label = "a"
        if not same_name:
            module.b = owner.load(b)

    name_a = "test_film_suite_module_a"
    name_b = name_a if same_name else "test_film_suite_module_b"
    a = importlib.util.spec_from_file_location(name_a, DASHBOARD / "a.py", loader=Loader(body_a))
    b = importlib.util.spec_from_file_location(name_b, DASHBOARD / "b.py", loader=Loader(lambda m: setattr(m, "label", "b")))
    monkeypatch.setattr(owner._state, "execution", ObserveLock())

    def run_peer():
        waiter.append(threading.get_ident())
        return peer.load(b, check_origin=same_name)

    try:
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(owner.load, a, check_origin=same_name)
            try:
                assert entered.wait(5)
                second = pool.submit(run_peer)
                assert waiting.wait(5)
            finally:
                release.set()
            module_a, module_b = first.result(timeout=5), second.result(timeout=5)
        assert (module_a.label, module_b.label) == ("a", "b")
        if same_name:
            assert module_a.__file__ == a.origin and module_b.__file__ == b.origin
        else:
            assert module_a.b is module_b
    finally:
        for name in {name_a, name_b}:
            sys.modules.pop(own_name(name), None)


# Already serialized, or run only while composing the facade. Keep exemptions
# specific to the loader; a new raw loader in the same file must still fail.
SERIAL_LOADERS = {
    "generation/paid_loader.py": {"load"},
    "routes/generation/bootstrap_1.py": {"<module>", "_load_comfy_lifecycle_modules"},
    "routes/image/producer_models_1.py": {"_image_contract_module"},
    "routes/media/control_1.py": {"_control_package"},
    "routes/planning/plan_1.py": {"_planning_module"},
    "routes/projects/script_1.py": {"_script_module"},
    "routes/projects/timeline_export_1.py": {"_timeline_export_package"},
    "routes/shared/bootstrap_1.py": {"_load_music_analysis", "_load_generation_package_unlocked",
                                     "_load_studio_core_package_unlocked", "_load_music_core_package_unlocked",
                                     "_load_private_operations_module"},
    "studio_core/project_store.py": {"_default_generation_target", "_music_contracts", "_timeline_document", "_chain_module"},
}


def _early_registrations(tree):
    class Visit(ast.NodeVisitor):
        scope = "<module>"

        def visit_FunctionDef(self, node):
            outer, self.scope = self.scope, node.name
            self.generic_visit(node)
            self.scope = outer

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_Subscript(self, node):
            if isinstance(node.ctx, ast.Store) and isinstance(node.value, ast.Attribute) and node.value.attr == "modules":
                registrations.setdefault(self.scope, []).append(node.lineno)
            self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == "exec_module":
                    executions.setdefault(self.scope, []).append(node.lineno)
                if (node.func.attr in {"setdefault", "update"} and isinstance(node.func.value, ast.Attribute)
                        and node.func.value.attr == "modules"):
                    registrations.setdefault(self.scope, []).append(node.lineno)
            self.generic_visit(node)

    registrations, executions = {}, {}
    Visit().visit(tree)
    return {(scope, line) for scope, lines in registrations.items() for line in lines
            if any(execution > line for execution in executions.get(scope, ()))}


@pytest.mark.parametrize("registration", ["sys.modules[name] = module", "sys.modules.setdefault(name, module)",
                                           "sys.modules.update({name: module})"])
def test_registration_guard_detects_publish_before_exec_only(registration):
    execution = "spec.loader.exec_module(module)"
    assert _early_registrations(ast.parse(f"{registration}\n{execution}")) == {("<module>", 1)}
    assert not _early_registrations(ast.parse(f"{execution}\n{registration}"))


def test_manual_lazy_registration_must_use_the_shared_loader():
    violations = []
    for path in sorted(DASHBOARD.rglob("*.py")):
        relative = path.relative_to(DASHBOARD).as_posix()
        if relative == "lazy_module.py":
            continue
        for scope, line in sorted(_early_registrations(ast.parse(path.read_bytes()))):
            if scope not in SERIAL_LOADERS.get(relative, ()):
                violations.append(f"{relative}:{line} ({scope})")
    assert not violations, "Raw module registration before exec_module:\n" + "\n".join(violations)
