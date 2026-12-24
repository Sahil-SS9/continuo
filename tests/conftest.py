"""Test tiers and the quarantine list for every test under ``tests/``.

Each test gets exactly one tier marker, by what it needs from the machine:

    core    nothing beyond the Python packages in ci/requirements.txt (no Hermes, no Node, no ffmpeg)
    media   ffmpeg and ffprobe on PATH (or FFMPEG_PATH)
    hermes  a Hermes Agent checkout at the pinned commit (HERMES_AGENT_ROOT) and its Node packages; ffmpeg too
    local   a GPU, ComfyUI, model files, an installed engine, private material or a Chrome UI run: never in CI

The tier of a test comes from ``tests/tiers.txt`` (longest matching node-id prefix wins); a test that is not listed
there is ``core``. Select a tier with pytest's marker filter, for example ``pytest tests/backend -m core``.
``--shard=I/N`` runs one of N parts of the selection (split by test file), so CI can run a long tier as several jobs.
``--reverse-files`` runs the selected files in reverse name order: a test that depends on what another file's tests leave
behind turns red. What a file does while it is imported is there in both orders; running the dependent file alone shows that.

``tests/known-failures.txt`` lists known red tests. A listed test still runs and is reported (XFAIL while red,
XPASS once it passes again); it does not fail the run. The list is not a place to hide a new failure: every line names
the cause and says "fix or delete". Remove a line in the same change that fixes the test.

Isolation: no test reads the profile of whoever started pytest. Before any test module is imported, this file points
HOME, USERPROFILE, LOCALAPPDATA, APPDATA, the XDG folders, HERMES_HOME and the temp folder at fresh folders of this
session (``CONTINUO_TEST_SESSION``), and drops every ``FILM_SUITE_*``, ``COMFY*`` and Hermes session variable of the
outer environment. What a test may take from the machine comes only through an explicit input variable (``INPUTS``
below: the Hermes checkout, Node, Chrome, ffmpeg, the FCPXML DTD); the private overlay is an opt-in input (``OPT_IN_INPUTS``,
removed from the environment, read through helpers or the ``private_overlay`` fixture); a further variable is kept only
when named in ``CONTINUO_TEST_KEEP_ENV`` (comma separated), for a ``local`` run on purpose. The session home holds a
ComfyUI folder with small placeholder model files (``FIXTURE_MODELS``): the code under test checks only that a file is
there, never its bytes.
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
import tempfile
import zlib
from functools import cache
from pathlib import Path

import pytest

# --- session isolation (runs at import, before tests/backend/conftest.py and every test module) -----------------
SESSION_ENV = "CONTINUO_TEST_SESSION"
KEEP_ENV = "CONTINUO_TEST_KEEP_ENV"
INPUTS = frozenset({"HERMES_AGENT_ROOT", "HERMES_PYTHON", "NODE_EXE", "NODE_PATH", "CHROME_EXE", "FFMPEG_PATH",
                    "FFPROBE_PATH", "FCPXML_DTD", "CONTINUO_PRIVATE_EXPORTER", "CONTINUO_PRIVATE_GUARD_LIST"})
# Inputs a test must ask for: taken out of os.environ at session start and kept here. The private overlay is one: the
# installer reads CONTINUO_PRIVATE_OVERLAY by default, so in os.environ it would reach every test that builds its own
# fake repository and installs it. Tests read it through tests/backend/helpers.py (private_builder_dir) or put it back
# for one test with the ``private_overlay`` fixture.
OPT_IN_INPUTS = frozenset({"CONTINUO_PRIVATE_OVERLAY"})
OPT_IN: dict[str, str] = {}
PROFILE_VARS = ("HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "APPDATA", "XDG_CONFIG_HOME",
                "XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR", "HERMES_HOME", "TMPDIR", "TMP",
                "TEMP")
DROPPED_PREFIXES = ("FILM_SUITE_", "COMFY", "HERMES_", "CONTINUO_", "XDG_")
# Krea 2 files the public model catalog names (generation/model_catalog.py): placeholders, presence is all that is read.
FIXTURE_MODELS = ("diffusion_models/krea2_turbo_int8_convrot.safetensors",
                  "diffusion_models/krea2_raw_int8_convrot.safetensors",
                  "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
                  "vae/qwen_image_vae.safetensors")


# The outer values this session removed (names and values; read by tests/backend/test_w48_test_isolation.py only).
DROPPED: dict[str, str] = {}


def _isolate() -> Path:
    if os.environ.get(SESSION_ENV) and Path(os.environ[SESSION_ENV]).is_dir():
        return Path(os.environ[SESSION_ENV])  # a child pytest of this session (test_leak_guard): already isolated
    keep = {name.strip() for name in os.environ.get(KEEP_ENV, "").split(",") if name.strip()}
    # A short name: a test that binds a Unix socket under the temp folder must stay below the 108-byte sun_path limit.
    # On POSIX a long outer temp (a CI runner's work folder) is replaced by /tmp for the same reason.
    outer = tempfile.gettempdir()
    base = "/tmp" if os.name == "posix" and len(outer) > 24 and os.path.isdir("/tmp") else None
    session = Path(tempfile.mkdtemp(prefix="cts-", dir=base)).resolve()
    atexit.register(shutil.rmtree, session, True)
    for name in list(os.environ):
        upper = name.upper()
        if name in OPT_IN_INPUTS:
            OPT_IN[name] = os.environ.pop(name)
            continue
        if name in INPUTS or name in keep:
            continue
        if upper.startswith(DROPPED_PREFIXES) or upper in PROFILE_VARS:
            DROPPED[name] = os.environ.pop(name)
    folders = {"HOME": "home", "USERPROFILE": "home", "LOCALAPPDATA": "home/AppData/Local",
               "APPDATA": "home/AppData/Roaming", "XDG_CONFIG_HOME": "home/.config", "XDG_DATA_HOME": "home/.local/share",
               "XDG_CACHE_HOME": "home/.cache", "XDG_STATE_HOME": "home/.local/state", "XDG_RUNTIME_DIR": "run",
               "HERMES_HOME": "hermes-home", "TMPDIR": "t", "TMP": "t", "TEMP": "t"}
    for name, rel in folders.items():
        folder = session / rel
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(folder)
    os.chmod(session / "run", 0o700)
    models = session / "home" / "Documents" / "ComfyUI-Easy-Install" / "ComfyUI" / "models"
    for rel in FIXTURE_MODELS:
        (models / rel).parent.mkdir(parents=True, exist_ok=True)
        (models / rel).write_bytes(b"placeholder model file for tests\n")
    os.environ[SESSION_ENV] = str(session)
    tempfile.tempdir = None  # gettempdir() caches the first answer; the next call reads TMPDIR/TEMP again
    return session


SESSION = _isolate()

# scikit-learn (pulled in by librosa) sets KMP_INIT_AT_FORK in os.environ the first time it is imported. Whichever test
# module imports it first would then fail the per-module leak guard (tests/backend/conftest.py) for a change it did not
# make, depending on which tier and order ran; importing it once here makes that a session-wide, identical state.
try:
    import sklearn  # noqa: F401
except ImportError:
    pass



@pytest.fixture
def private_overlay(monkeypatch) -> Path:
    """Put the outer CONTINUO_PRIVATE_OVERLAY back into os.environ for this one test (skip without it)."""
    raw = OPT_IN.get("CONTINUO_PRIVATE_OVERLAY", "").strip()
    if not raw or not Path(raw).is_dir():
        pytest.skip("needs the private overlay: set CONTINUO_PRIVATE_OVERLAY to the private overlay folder")
    monkeypatch.setenv("CONTINUO_PRIVATE_OVERLAY", raw)
    return Path(raw)


TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
TIERS_FILE = TESTS / "tiers.txt"
QUARANTINE_FILE = TESTS / "known-failures.txt"
PLATFORM_FILE = TESTS / "platform-only.txt"
TIERS = ("core", "media", "hermes", "local")
TIER_HELP = {
    "core": "needs nothing beyond ci/requirements.txt",
    "media": "needs ffmpeg and ffprobe",
    "hermes": "needs a Hermes Agent checkout (HERMES_AGENT_ROOT) and its Node packages",
    "local": "needs a GPU, ComfyUI, model files, an installed engine, private material or a Chrome UI run (not in CI)",
}
PLATFORMS = {"windows": "win32", "linux": "linux", "macos": "darwin"}


def _lines(path: Path):
    if not path.is_file():
        return
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if line and not line.startswith("#"):
            yield number, line


def load_tiers(path: Path = TIERS_FILE) -> dict[str, str]:
    """``node-id prefix -> tier`` from ``tests/tiers.txt`` (``<prefix> | <tier> | <why>`` per line)."""
    tiers: dict[str, str] = {}
    for number, line in _lines(path):
        parts = [p.strip() for p in line.split(" | ")]
        if len(parts) != 3 or parts[1] not in TIERS or not parts[2]:
            raise pytest.UsageError(f"{path.name}:{number}: expected '<node id or prefix> | <tier> | <why>', tier one of "
                                    f"{', '.join(TIERS)}: {line!r}")
        tiers[parts[0]] = parts[1]
    return tiers


def load_quarantine(path: Path = QUARANTINE_FILE) -> dict[str, str]:
    """``node id -> cause`` for the known failures that apply on this platform.

    Line: ``<node id> | <cause> | fix or delete``; a cause may start with ``[linux]``, ``[windows]`` or ``[macos]``
    (one or more, comma separated) when the test is red on those platforms only."""
    out: dict[str, str] = {}
    for number, line in _lines(path):
        parts = [p.strip() for p in line.split(" | ")]
        if len(parts) != 3 or not parts[1] or parts[2] != "fix or delete":
            raise pytest.UsageError(f"{path.name}:{number}: expected '<node id> | <cause> | fix or delete': {line!r}")
        cause = parts[1]
        if cause.startswith("["):
            names, _, cause = cause[1:].partition("]")
            wanted = {PLATFORMS.get(n.strip()) for n in names.split(",")}
            if None in wanted:
                raise pytest.UsageError(f"{path.name}:{number}: platforms are {', '.join(PLATFORMS)}: {line!r}")
            if sys.platform not in wanted:
                continue
        out[parts[0]] = cause.strip()
    return out


def load_platform_only(path: Path = PLATFORM_FILE) -> dict[str, tuple[set[str], str]]:
    """``node-id prefix -> (platforms, why)``: tests whose assertions hold on those platforms only (``tests/platform-only.txt``).

    Line: ``<node id or prefix> | <platform[,platform]> | <why>``. Elsewhere the test is skipped with the reason; it keeps
    its tier. Use it only for a test that asserts one platform's semantics (drive letters, delete-by-handle, ...), never
    for a product bug: that is a known failure."""
    out: dict[str, tuple[set[str], str]] = {}
    for number, line in _lines(path):
        parts = [p.strip() for p in line.split(" | ")]
        names = {n.strip() for n in parts[1].split(",")} if len(parts) == 3 else set()
        if len(parts) != 3 or not names or not names <= set(PLATFORMS) or not parts[2]:
            raise pytest.UsageError(f"{path.name}:{number}: expected '<node id or prefix> | <platform[,platform]> | <why>', "
                                    f"platforms {', '.join(PLATFORMS)}: {line!r}")
        out[parts[0]] = ({PLATFORMS[n] for n in names}, parts[2])
    return out


def _matches(nodeid: str, prefix: str) -> bool:
    return (nodeid == prefix or nodeid.startswith(prefix + "::") or nodeid.startswith(prefix + "[")
            or (prefix.endswith("/") and nodeid.startswith(prefix)))


def tier_of(nodeid: str, tiers: dict[str, str]) -> str:
    best, tier = -1, "core"
    for prefix, name in tiers.items():
        if (nodeid == prefix or nodeid.startswith(prefix + "::") or nodeid.startswith(prefix + "[")
                or (prefix.endswith("/") and nodeid.startswith(prefix))) and len(prefix) > best:
            best, tier = len(prefix), name
    return tier


def parse_shard(text: str) -> tuple[int, int] | None:
    """``--shard=I/N`` as ``(I, N)``; None when the option is not given."""
    if not text:
        return None
    index, _, count = text.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        raise pytest.UsageError(f"--shard expects I/N with 1 <= I <= N, for example 2/3: {text!r}")
    return int(index), int(count)


@cache
def hermes_shard_weights() -> tuple[int, dict[str, dict[str, int]]]:
    """The hosted shard count and a small set of timing-based file placements."""
    data = json.loads((ROOT / "ci" / "hermes-shards.json").read_text(encoding="utf-8"))
    return data["count"], data["files"]


def shard_of(nodeid: str, count: int) -> int:
    """Assign a whole file to one shard. Unlisted files and other splits use the stable path hash."""
    path = nodeid.split("::", 1)[0]
    hosted_count, weights = hermes_shard_weights()
    if count == hosted_count and path in weights:
        return weights[path]["shard"]
    return zlib.crc32(path.encode("utf-8")) % count + 1


def _selected(config, tier: str) -> bool:
    """Whether ``-m`` selects a test that carries only this tier marker (True when no ``-m`` is given)."""
    expr = config.getoption("markexpr", "") or ""
    if not expr.strip():
        return True
    from _pytest.mark.expression import Expression
    compiled = Expression.compile(expr)
    try:
        return compiled.evaluate(lambda name, **kwargs: name == tier)
    except TypeError:  # pytest before 8.x: the matcher takes the name only
        return compiled.evaluate(lambda name: name == tier)


def pytest_ignore_collect(collection_path, config):
    """A module whose whole file is in a tier that ``-m`` leaves out is not imported at all.

    Several media and local modules check for ffmpeg, an engine or a model file when they are imported; on a machine
    without them, importing the file would be a collection error even though none of its tests was selected."""
    if collection_path.suffix != ".py" or not collection_path.name.startswith("test_"):
        return None
    try:
        rel = collection_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None
    tiers = config._continuo_tiers
    tier = tiers.get(rel)
    if tier is None:
        return None
    # The file's own tier and every single-test exception inside it: the file is skipped only when none is selected.
    inside = {name for prefix, name in tiers.items() if prefix.startswith(rel + "::")}
    if any(_selected(config, name) for name in {tier} | inside):
        return None
    return True


def pytest_addoption(parser):
    parser.addoption("--shard", default="", metavar="I/N",
                     help="run only the test files of shard I of N (a stable split by file path)")
    parser.addoption("--reverse-files", action="store_true",
                     help="run the test files in reverse name order (finds tests that depend on another file's leftovers)")


def pytest_configure(config):
    for name in TIERS:
        config.addinivalue_line("markers", f"{name}: test tier, {TIER_HELP[name]} (tests/conftest.py)")
    config._continuo_quarantine = load_quarantine()
    config._continuo_tiers = load_tiers()
    config._continuo_platform_only = load_platform_only()
    config._continuo_shard = parse_shard(config.getoption("shard", "") or "")


def pytest_collection_modifyitems(config, items):
    tiers = config._continuo_tiers
    quarantine = config._continuo_quarantine
    for item in items:
        item.add_marker(getattr(pytest.mark, tier_of(item.nodeid, tiers)))
        only = [(len(p), v) for p, v in config._continuo_platform_only.items() if _matches(item.nodeid, p)]
        if only:
            platforms, why = max(only, key=lambda x: x[0])[1]
            if sys.platform not in platforms:
                item.add_marker(pytest.mark.skip(reason=f"platform-only (tests/platform-only.txt): {why}"))
        cause = quarantine.get(item.nodeid)
        if cause is not None:
            item.add_marker(pytest.mark.xfail(reason=f"known failure (tests/known-failures.txt): {cause}", strict=False))
    if config._continuo_shard:
        index, count = config._continuo_shard
        other = [item for item in items if shard_of(item.nodeid, count) != index]
        if other:
            items[:] = [item for item in items if shard_of(item.nodeid, count) == index]
            config.hook.pytest_deselected(items=other)
    if config.getoption("reverse_files", False):
        # Sorted, not turned round: a worker of scripts/run-tests-parallel.py gets its files in this order already. The
        # sort is stable, so the tests of one file keep theirs.
        items.sort(key=lambda item: item.nodeid.split("::", 1)[0], reverse=True)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    quarantine = config._continuo_quarantine
    if not quarantine:
        return
    stats = terminalreporter.stats
    red = sorted({r.nodeid for r in stats.get("xfailed", []) if r.nodeid in quarantine})
    # A test with subtests reports its parent and each subtest under the same node id: one red subtest keeps the test
    # red even though the parent report passed (XPASS), so it is never listed as fixed.
    green = sorted({r.nodeid for r in stats.get("xpassed", []) if r.nodeid in quarantine} - set(red))
    ran = set(red) | set(green)
    terminalreporter.section("known failures (tests/known-failures.txt)")
    terminalreporter.line(f"{len(ran)} of {len(quarantine)} listed tests ran here: {len(red)} still red, "
                          f"{len(green)} passed (remove those lines in the change that fixed them)")
    for nodeid in red:
        terminalreporter.line(f"RED   {nodeid}  ({quarantine[nodeid]})")
    for nodeid in green:
        terminalreporter.line(f"GREEN {nodeid}  (fixed? remove it from the list)")
