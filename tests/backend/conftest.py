"""Guard against process state that one test module leaks into the next.

A module that leaves ``sys.path``, ``os.environ``, the working directory, the
``tests`` package binding or a child process behind makes LATER modules red in
the full order while every module is green alone (seen once: test_image_batch_lora
loaded the plugin, Hermes' gateway/platforms/base.py prepended its root to
sys.path, and spawned children of test_project_store imported Hermes' own
``tests`` package). This guard fails the leaking module itself, names the exact
delta, and hands the next module the state it started with.

Checked per module, after its own teardown (setUpModule/tearDownModule and
module fixtures run inside this one):
- sys.path: the first 5 entries in order, and the membership of the rest;
- os.environ: every key and value;
- os.getcwd();
- the file of sys.modules["tests"];
- child processes of this pytest process that were started during the module
  and are still alive once they had GRACE_S to exit.
"""
from __future__ import annotations

import os
import sys

import psutil
import pytest

# The repository root, for files the guard loads. A copy planted outside the repository
# (test_leak_guard's runs) cannot import helpers; it inherits the root through REPOSITORY_ROOT_ENV,
# which the in-repository guard sets once for its whole session and every child process.
REPOSITORY_ROOT_ENV = "FILM_SUITE_TEST_REPOSITORY_ROOT"
try:
    from tests.backend.helpers import (add_hermes_agent_to_sys_path, close_repository_previews, repository_root,
                                       stop_repository_image_follower)
except ModuleNotFoundError:  # the guard copied outside this repository (test_leak_guard's planted runs)
    def add_hermes_agent_to_sys_path() -> None:
        return None

    def repository_root():
        from pathlib import Path
        return Path(os.environ[REPOSITORY_ROOT_ENV])

    def close_repository_previews() -> None:
        pass

    def stop_repository_image_follower() -> None:
        pass
os.environ[REPOSITORY_ROOT_ENV] = str(repository_root())

# Session state, set once before any module snapshot: the Hermes Agent root APPENDED to sys.path
# (helpers.add_hermes_agent_to_sys_path; plugin_api imports Hermes modules). 134 modules call it;
# set here, it is the same for every module instead of a per-module difference. A module that
# moves it to the front (the leak above) still changes sys.path[:5] and fails.
add_hermes_agent_to_sys_path()

# w39-p2-tester item 4: clients find ComfyUI by asking 127.0.0.1:8188 then :8000. The artist's engine there is shared;
# no test may reach it: the endpoint never asks those two in this process (tests use a closed port or their own fake).
import importlib.util as _endpoint_util
from pathlib import Path as _EndpointPath
_endpoint_spec = _endpoint_util.spec_from_file_location("film_suite_comfy_endpoint_guard", _EndpointPath(repository_root()) / "backend" / "film-suite" / "dashboard" / "generation" / "comfy_endpoint.py")
_endpoint_guard = _endpoint_util.module_from_spec(_endpoint_spec)
_endpoint_spec.loader.exec_module(_endpoint_guard)
_endpoint_guard.block(_endpoint_guard.LOCAL_CANDIDATES)
os.environ[_endpoint_guard.NO_PROBE_ENV] = "1"  # child processes inherit it

# The block above stops the search for an engine. With no engine found, every client still uses the first candidate
# (127.0.0.1:8188) for its requests, so on a machine where the artist's ComfyUI is running a test read that engine's
# real model lists: its submit was refused model_file_missing for the session's placeholder models, and the shared
# engine was asked by tests. To this process those two local ports are therefore closed: a connect is refused, as on
# a machine with no ComfyUI. A test that needs an engine runs its own fake on a free port (test_w39_comfy_port.py).
import errno as _engine_errno
import socket as _engine_socket
from urllib.parse import urlsplit as _engine_urlsplit

ENGINE_PORTS_REFUSED = {_engine_urlsplit(origin).port for origin in _endpoint_guard.LOCAL_CANDIDATES}
_ENGINE_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_engine_connect = _engine_socket.socket.connect
_engine_connect_ex = _engine_socket.socket.connect_ex


def _engine_port_refused(address) -> bool:
    return (isinstance(address, tuple) and len(address) >= 2 and address[1] in ENGINE_PORTS_REFUSED
            and address[0] in _ENGINE_LOCAL_HOSTS)


def _engine_refusing_connect(self, address):
    if _engine_port_refused(address):
        raise ConnectionRefusedError(_engine_errno.ECONNREFUSED, "test isolation: this machine's ComfyUI is not asked")
    return _engine_connect(self, address)


def _engine_refusing_connect_ex(self, address):
    if _engine_port_refused(address):
        return _engine_errno.ECONNREFUSED
    return _engine_connect_ex(self, address)


_engine_socket.socket.connect = _engine_refusing_connect
_engine_socket.socket.connect_ex = _engine_refusing_connect_ex

# w45-s8: the product keeps this machine's own records (job authors, voice and music state, footage indexes, model
# hashes) under <LOCALAPPDATA>/hermes (dashboard/local_data records_base; LOCALAPPDATA wins on every platform), and
# Hermes' own default home is <LOCALAPPDATA>/hermes when HERMES_HOME is unset. A test that did not point LOCALAPPDATA
# at its own folder wrote into the live records of whoever started pytest. For the whole session it is a folder of
# this session's own temp, set here before any test module loads the plugin; a test that sets its own folder keeps
# doing so. What a test needs from the machine comes through its own variable, read from the STARTING environment
# here and never through the records base: HERMES_AGENT_ROOT (the agent code), NODE_EXE (a Hermes-managed Node when
# none is on PATH), FCPXML_DTD (the pinned DTD); installed engines through their FILM_SUITE_*_ENGINE_DIR overrides.
import atexit as _records_atexit
import shutil as _records_shutil
import tempfile as _records_tempfile
from pathlib import Path as _RecordsPath

RECORDS_ENV = "LOCALAPPDATA"
SESSION_RECORDS_ENV = "FILM_SUITE_TEST_SESSION_RECORDS"
# Under <base>/hermes of the machine: the product's record roots (state_root ids, Hermes' plugin data) and the files
# Hermes writes into its default home when HERMES_HOME is unset (the base run of w45-s8 wrote SOUL.md and auth.lock).
MACHINE_RECORD_LEAVES = ("film-suite", "flux3-console", "plugin-data", "plugins", "desktop-plugins", "skills", "memories",
                         "config.yaml", ".env", "SOUL.md", "auth.json", "auth.lock", "state.db")


def _starting_machine_base() -> str:
    """The records base the product would use without this guard (local_data.records_base, starting environment)."""
    configured = os.environ.get(RECORDS_ENV)
    if configured:
        return configured
    if sys.platform == "darwin":
        return os.path.join(os.path.expanduser("~"), "Library", "Application Support")
    return _records_tempfile.gettempdir()


def _from_starting_environment() -> None:
    base = _RecordsPath(_starting_machine_base())
    if not os.environ.get("HERMES_AGENT_ROOT", "").strip():
        try:
            from tests.backend.helpers import hermes_agent_root as _agent_root
            os.environ["HERMES_AGENT_ROOT"] = str(_agent_root())
        except ModuleNotFoundError:  # the guard copied outside this repository
            pass
    if not os.environ.get("NODE_EXE", "").strip() and not _records_shutil.which("node"):
        try:
            from tests.backend.helpers import node_executable as _node
            found = _node()
        except ModuleNotFoundError:
            found = None
        if found:
            os.environ["NODE_EXE"] = found
    dtd = base / "hermes" / "cache" / "reference" / "FCPXMLv1_9.dtd"
    if not os.environ.get("FCPXML_DTD", "").strip() and dtd.is_file():
        os.environ["FCPXML_DTD"] = str(dtd)


# An installed optional engine is read (never written) through its own override variable; the real-engine proofs
# take the machine's engines folder from this one (test_song_map, test_music_beat_engine).
MACHINE_ENGINES_ENV = "FILM_SUITE_TEST_MACHINE_ENGINES"
os.environ.setdefault(MACHINE_ENGINES_ENV, os.path.join(
    os.environ.get(RECORDS_ENV) or (os.path.join(os.path.expanduser("~"), "Library", "Application Support")
                                    if sys.platform == "darwin" else str(_RecordsPath.home() / "AppData" / "Local")),
    "hermes", "film-suite", "engines"))
MACHINE_RECORDS = tuple(os.path.normcase(os.path.abspath(os.path.join(_starting_machine_base(), "hermes", leaf)))
                        for leaf in MACHINE_RECORD_LEAVES)
_from_starting_environment()
SESSION_RECORDS = _records_tempfile.mkdtemp(prefix="film-suite-test-records-")
os.environ[RECORDS_ENV] = SESSION_RECORDS
os.environ[SESSION_RECORDS_ENV] = SESSION_RECORDS
_records_atexit.register(_records_shutil.rmtree, SESSION_RECORDS, True)

# Writes into the machine's own record roots are refused in this process and named (the test fails even when the
# product swallows the error). An audit hook cannot be removed; it only reads paths, and writes nothing itself.
MACHINE_RECORD_WRITES: list[str] = []
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_PATH_EVENTS = frozenset({"open", "sqlite3.connect", "os.mkdir", "os.rename", "os.replace", "os.remove", "os.rmdir",
                          "shutil.rmtree", "shutil.copyfile", "shutil.move"})


# The installed optional engines are software, not records: a real-engine proof runs one (its run lock lives there).
_MACHINE_ENGINES = os.path.normcase(os.path.abspath(os.environ[MACHINE_ENGINES_ENV]))


def _machine_record(path) -> bool:
    if isinstance(path, int) or path is None:
        return False
    try:
        text = os.path.normcase(os.path.abspath(os.fsdecode(os.fspath(path))))
    except (TypeError, ValueError):
        return False
    if text == _MACHINE_ENGINES or text.startswith(_MACHINE_ENGINES + os.sep):
        return False
    return any(text == root or text.startswith(root + os.sep) for root in MACHINE_RECORDS)


def _records_audit(event, args):
    if event not in _PATH_EVENTS:
        return
    if event == "open":
        path, mode, flags = (tuple(args) + (None, None, None))[:3]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            mode is None and isinstance(flags, int) and bool(flags & _WRITE_FLAGS))
        paths = (path,) if writing else ()
    elif event in ("os.rename", "os.replace", "shutil.move"):
        paths = tuple(args[:2])
    elif event == "shutil.copyfile":  # reading the source is allowed; the copy is a write
        paths = tuple(args[1:2])
    else:
        paths = tuple(args[:1])
    for path in paths:
        if _machine_record(path):
            MACHINE_RECORD_WRITES.append(f"{event} {os.fsdecode(os.fspath(path))}")
            raise PermissionError(f"test isolation (tests/backend/conftest.py): {event} of a machine-local record "
                                  f"outside this session's own records folder: {os.fsdecode(os.fspath(path))}")


sys.addaudithook(_records_audit)


def records_outside_session(environ=None, extra_roots=()) -> str | None:
    """The records base in effect when it lies outside this session's own temp (its records folder, the temp folder,
    pytest's base temp), else None."""
    environ = os.environ if environ is None else environ
    base = environ.get(RECORDS_ENV) or ""
    if not base:
        return "<unset>"
    roots = (environ.get(SESSION_RECORDS_ENV) or SESSION_RECORDS, _records_tempfile.gettempdir(), *extra_roots)
    target = os.path.normcase(os.path.abspath(base))
    for root in roots:
        root = os.path.normcase(os.path.abspath(str(root)))
        if target == root or target.startswith(root.rstrip(os.sep) + os.sep):
            return None
    return base


@pytest.fixture(autouse=True)
def _records_stay_in_the_session(request, tmp_path_factory):
    """Fails a test loudly when the records base in effect is outside the session temp before or after it, or when it
    wrote (or tried to write) a machine-local record of the machine."""
    roots = (tmp_path_factory.getbasetemp(),)
    outside = records_outside_session(extra_roots=roots)
    if outside is not None:
        pytest.fail(f"{request.node.nodeid}: the records base LOCALAPPDATA={outside} is outside this session's own "
                    f"temp; machine-local records would land in a live folder", pytrace=False)
    written = len(MACHINE_RECORD_WRITES)
    yield
    problems = MACHINE_RECORD_WRITES[written:]
    outside = records_outside_session(extra_roots=roots)
    if outside is not None:
        problems.append(f"left the records base LOCALAPPDATA={outside} outside this session's own temp")
    if problems:
        pytest.fail(f"{request.node.nodeid} reached the machine's own records:\n  " + "\n  ".join(problems), pytrace=False)

# Changes a module may make without failing. Keep empty: every entry hides a leak.
ALLOWED_ENV_KEYS: frozenset[str] = frozenset()
# pytest's own bookkeeping (set per test phase by pytest itself), not test state.
HARNESS_ENV_KEYS = frozenset({"PYTEST_CURRENT_TEST"})
HEAD = 5
# A child that a test terminated is reaped asynchronously; wait for its exit event at most this long.
GRACE_S = 3.0


def _tests_file() -> str | None:
    module = sys.modules.get("tests")
    if module is None:
        return None
    path = getattr(module, "__file__", None)
    return str(path) if path else f"<module {module.__name__!r} (no file)>"


def _env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in HARNESS_ENV_KEYS}


def _children() -> dict[int, psutil.Process]:
    try:
        return {p.pid: p for p in psutil.Process().children(recursive=True)}
    except psutil.Error:
        return {}


def _describe(proc: psutil.Process) -> str:
    try:
        return f"pid {proc.pid} {proc.name()} {' '.join(proc.cmdline())[:200]!r}"
    except psutil.Error:
        return f"pid {proc.pid}"


def _is_resource_tracker(proc: psutil.Process) -> bool:
    """The standard library's own helper: multiprocessing starts it once per interpreter under the spawn start method
    (the default on macOS) and it lives until the interpreter exits. No test owns it."""
    try:
        return "multiprocessing.resource_tracker import main" in " ".join(proc.cmdline())
    except psutil.Error:
        return False


def _path_delta(before: list[str], after: list[str]) -> list[str]:
    out = []
    if before[:HEAD] != after[:HEAD]:
        out.append(f"sys.path[:{HEAD}] {before[:HEAD]!r} -> {after[:HEAD]!r}")
    added = [p for p in after if p not in before]
    removed = [p for p in before if p not in after]
    if added:
        out.append(f"sys.path added {added!r}")
    if removed:
        out.append(f"sys.path removed {removed!r}")
    return out


def _env_delta(before: dict[str, str], after: dict[str, str]) -> list[str]:
    out = []
    for key in sorted(set(before) | set(after)):
        if key in ALLOWED_ENV_KEYS or before.get(key) == after.get(key):
            continue
        if key not in after:
            out.append(f"os.environ removed {key}={before[key]!r}")
        elif key not in before:
            out.append(f"os.environ added {key}={after[key]!r}")
        else:
            out.append(f"os.environ changed {key}: {before[key]!r} -> {after[key]!r}")
    return out


@pytest.fixture(autouse=True)
def _stop_repository_background_readers():
    yield
    close_repository_previews()  # a real hub outlives the tool or request loop used by a test
    stop_repository_image_follower()  # as does the thread that follows open pictures


@pytest.fixture(scope="module", autouse=True)
def _no_leaked_process_state(request):
    path = list(sys.path)
    env = _env()
    cwd = os.getcwd()
    tests_module = sys.modules.get("tests")
    tests_file = _tests_file()
    children = set(_children())
    yield
    delta = _path_delta(path, list(sys.path)) + _env_delta(env, _env())
    if os.getcwd() != cwd:
        delta.append(f"os.getcwd() {cwd!r} -> {os.getcwd()!r}")
    if _tests_file() != tests_file:
        delta.append(f"sys.modules['tests'] {tests_file} -> {_tests_file()}")
    new = [p for pid, p in _children().items() if pid not in children and not _is_resource_tracker(p)]
    _gone, alive = psutil.wait_procs(new, timeout=GRACE_S) if new else ([], [])
    delta += [f"child process left running: {_describe(p)}" for p in alive]
    # Hand the next module the state this one started with, whatever the verdict.
    sys.path[:] = path
    for key in [k for k in os.environ if k not in env and k not in HARNESS_ENV_KEYS]:
        del os.environ[key]
    for key, value in env.items():
        if os.environ.get(key) != value:
            os.environ[key] = value
    if os.getcwd() != cwd:
        os.chdir(cwd)
    if tests_module is None:
        sys.modules.pop("tests", None)
    else:
        sys.modules["tests"] = tests_module
    for proc in alive:
        try:
            proc.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=GRACE_S)
    if delta:
        pytest.fail(f"{request.node.nodeid} leaked process state:\n  " + "\n  ".join(delta), pytrace=False)
