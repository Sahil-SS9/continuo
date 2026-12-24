from __future__ import annotations

import asyncio
import functools
import gc
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from weakref import WeakSet


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_PLUGIN_API_MODULE_NAME = "artist_agent_studio_repository_plugin_api"
_AGENT_ROOT_ON_PATH: Path | None = None
_repository_previews = WeakSet()
_repository_facades = WeakSet()  # a later load takes the same sys.modules name; a test may keep the earlier one


def repository_root() -> Path:
    """Return the repository root without depending on the current directory."""
    return REPOSITORY_ROOT


def hermes_agent_root() -> Path:
    """Return the installed Hermes Agent root used for runtime imports."""
    configured = os.environ.get("HERMES_AGENT_ROOT")
    if configured and configured.strip():
        return Path(configured).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    return (base / "hermes" / "hermes-agent").resolve()


def node_executable() -> str | None:
    """Node for tests that run JS: NODE_EXE, else node on PATH, else the newest Node Hermes keeps under
    <LOCALAPPDATA>/hermes/tools/node-<version>-win32-x64 (the installer's rule, scripts/install-local.py)."""
    configured = os.environ.get("NODE_EXE")
    if configured and configured.strip():
        return configured.strip()
    on_path = shutil.which("node")
    if on_path:
        return on_path
    local_app_data = os.environ.get("LOCALAPPDATA")
    tools = (Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local") / "hermes" / "tools"
    found = sorted(
        (p for p in tools.glob("node-*-win32-x64/node.exe") if p.is_file()),
        key=lambda p: tuple(int(x) for x in "".join(c if c.isdigit() else " " for c in p.parent.name.split("-")[1]).split()),
    ) if tools.is_dir() else []
    return str(found[-1]) if found else None


def node_modules(*packages: str) -> Path:
    """The Node packages folder by the one lookup of build, checks and installer (tools/node-packages.cjs).

    Raises ``AssertionError`` with the lookup's own refusal (missing packages, every folder looked in)."""
    node = node_executable()
    assert node, "Node is required: NODE_EXE, node on PATH, or a Hermes-managed Node under hermes/tools"
    result = subprocess.run(
        [node, str(REPOSITORY_ROOT / "tools" / "node-packages.cjs"), *packages],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    assert result.returncode == 0, result.stderr.strip() or result.stdout.strip()
    return Path(result.stdout.strip())


def add_hermes_agent_to_sys_path() -> Path:
    """Expose only the installed Hermes Agent root needed by plugin_api imports.

    Appended, never prepended: Hermes Agent ships its own top-level ``tests``
    package, and multiprocessing ``spawn`` children inherit the parent's
    ``sys.path``.  Prepending made those children resolve ``tests`` to the
    Hermes copy and fail with ``No module named 'tests.backend'``.  Hermes'
    own top-level modules (``tools``, ``utils``, ``hermes_yaml`` ...) stay
    importable; this repository has no regular package that shadows them.
    """
    # One root per process: the first call decides (conftest makes it before any test runs). A test that
    # points LOCALAPPDATA or HERMES_AGENT_ROOT at its tmp_path and then loads the plugin API used to append
    # a second, non-existent "<tmp>/hermes/hermes-agent" here, one per test, left on sys.path for the rest
    # of the run (test_w39_agent_root_once).
    global _AGENT_ROOT_ON_PATH
    if _AGENT_ROOT_ON_PATH is None:
        _AGENT_ROOT_ON_PATH = hermes_agent_root()
    root_text = str(_AGENT_ROOT_ON_PATH)
    if root_text not in sys.path:
        sys.path.append(root_text)
    return _AGENT_ROOT_ON_PATH


@functools.lru_cache(maxsize=None)
def own_name(name: str) -> str:
    """The name the repository's copy of the backend registers ``name`` under (dashboard/lazy_module.py)."""
    spec = importlib.util.spec_from_file_location(
        "test_own_name_lazy_module", repository_root() / "backend" / "film-suite" / "dashboard" / "lazy_module.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.own_name(name)


def load_repository_plugin_api() -> ModuleType:
    """Load the backend plugin API from this checkout, not from live installation."""
    add_hermes_agent_to_sys_path()
    path = repository_root() / "backend" / "film-suite" / "dashboard" / "plugin_api.py"
    spec = importlib.util.spec_from_file_location(_PLUGIN_API_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load repository plugin API: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _repository_previews.add(module._IMAGE_PREVIEW_HUB)
    _repository_facades.add(module)
    # The picture follower looks every few seconds on its own thread. A slow test with an open picture job would meet it
    # by chance (it fetched one of four pictures that one Jobs list call was to fetch). A test about it sets the pace;
    # the shipped one stays readable.
    module.SHIPPED_IMAGE_FOLLOW_SECONDS = module._IMAGE_FOLLOW_SECONDS
    module._IMAGE_FOLLOW_SECONDS = 3600.0
    # Loaded API copies stay alive in this test process; a full collection walked
    # them all (~1.3 s after 24 loads). Leave new objects to the regular collector.
    gc.freeze()
    return module


def close_repository_previews() -> None:
    for hub in tuple(_repository_previews):
        thread = hub._thread
        if thread is not None and thread.is_alive():
            hub.close()


def stop_repository_image_follower() -> None:
    """End a picture follower a test left waiting, whichever loaded backend started it (they share one state)."""
    ledgers = getattr(sys.modules.get("_film_suite_profile_watchers_v1"), "ledgers", {})
    for (kind, _), state in tuple(ledgers.items()):
        if kind != "pictures":
            continue
        with state["lock"]:
            thread, stop = state["thread"], state["stop"]
            if thread is not None and thread.is_alive():
                stop.set()
        if thread is not None and thread.is_alive():
            thread.join(10)


def start_backend_fresh() -> None:
    """For a test that gives the backend a new Hermes home: every loaded facade forgets the profile it is bound to and
    the stores it kept for it, as in a new Hermes process. The refusal of a second home stays as it is."""
    for module in {*sys.modules.values(), *_repository_facades}:
        state = getattr(module, "__dict__", {})
        if "_BACKEND_PROFILE" not in state or "_require_backend_profile" not in state:
            continue
        state["_BACKEND_PROFILE"].clear()
        for name in ("_comfy_job_store", "_private_operations", "_private_operations_store_marker",
                     "_IMAGE_FILM_ROOT", "_IMAGE_FILM_ROOT_PROFILE", "_IMAGE_FILM_ROOT_FAILED"):
            if name in state:
                state[name] = None
        for name in ("_EDIT_STORES", "_IMAGE_STEP_STORES", "_IMAGE_LORA_LIBRARIES", "_CONTROL_SERVICE"):
            if name in state:
                state[name].clear()


def fetch_lock_free(collector, job_id: str) -> bool:
    """Whether the next caller gets the picture collector's lock of this job, asked the way that caller asks (on a
    thread of its own, so it works with and without a running loop)."""
    import threading

    answer: list[bool] = []

    async def take() -> None:
        try:
            (await asyncio.wait_for(collector._hold(job_id), 0.2)).release()
        except asyncio.TimeoutError:
            answer.append(False)
        else:
            answer.append(True)

    asker = threading.Thread(target=asyncio.run, args=(take(),), daemon=True)
    asker.start()
    asker.join(10)
    assert answer, "the lock question did not end"
    return answer[0]


def run_async(awaitable):
    return asyncio.run(awaitable)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


PRIVATE_OVERLAY_ENV = "CONTINUO_PRIVATE_OVERLAY"
BUILDER_CATALOG_NAME = "krea2-builder-catalog.v1.json"


FCPXML_DTD_SHA256 = "a93b8974035de3b7da4956800db64078c5dee0dab5e5d985f4b21be9ea912db2"


def pinned_fcpxml_dtd() -> Path | None:
    """The FCPXML 1.9 DTD the export tests validate against, or None when this machine has no pinned copy.

    One lookup for every FCPXML test: ``FCPXML_DTD``, then the sha-pinned cache ``<temp>/fcpxml-dtd-cache/<sha256>.dtd``
    that ``ci/fetch-fcpxml-dtd.py`` and ``checks/fcpxml-dtd.cjs`` fill. ``<temp>`` is the temp folder pytest was started
    with: tests/conftest.py points TMPDIR at the session's own folder, where no cache can be. The DTD text is Apple's
    and is never committed. Only a file with the pinned sha256 is used; ``FCPXML_DTD`` naming anything else is a
    broken bench and fails (fail closed), it is never a reason to skip.
    """
    named = os.environ.get("FCPXML_DTD", "").strip()
    if named:
        assert Path(named).is_file(), f"the pinned FCPXML 1.9 DTD is missing at {named} (FCPXML_DTD; fail closed)"
        assert sha256(Path(named)) == FCPXML_DTD_SHA256, f"FCPXML_DTD={named} is not the pinned FCPXML 1.9 DTD"
        return Path(named)
    from tests.conftest import DROPPED
    for temp in dict.fromkeys(t for t in (DROPPED.get("TMPDIR"), DROPPED.get("TEMP"), DROPPED.get("TMP")) if t):
        cached = Path(temp) / "fcpxml-dtd-cache" / f"{FCPXML_DTD_SHA256}.dtd"
        if cached.is_file() and sha256(cached) == FCPXML_DTD_SHA256:
            return cached
    return None


def private_builder_dir() -> Path | None:
    """The private overlay's Image Builder folder (full preset catalog + thumbnails), or None.

    The public source ships the builder catalog without presets; tests about the maintainer's presets read the
    overlay named by CONTINUO_PRIVATE_OVERLAY (the folder scripts/install-local.py --overlay copies) and skip
    without it."""
    # tests/conftest.py takes the variable out of os.environ (opt-in input) so fake repositories never install it.
    try:
        from tests.conftest import OPT_IN
    except ImportError:  # helpers imported outside a pytest session
        OPT_IN = {}
    raw = OPT_IN.get(PRIVATE_OVERLAY_ENV) or os.environ.get(PRIVATE_OVERLAY_ENV)
    if not raw or not raw.strip():
        return None
    folder = Path(raw) / "dashboard" / "image_builder"
    return folder if (folder / BUILDER_CATALOG_NAME).is_file() else None


def private_builder_catalog_or_skip() -> tuple[dict, Path]:
    import json

    import pytest

    folder = private_builder_dir()
    if folder is None:
        pytest.skip(f"needs the private Image Builder presets: set {PRIVATE_OVERLAY_ENV} to the private overlay folder")
    return json.loads((folder / BUILDER_CATALOG_NAME).read_text(encoding="utf-8")), folder


def ffmpeg_path() -> Path:
    configured = os.environ.get("FFMPEG_PATH")
    if configured and configured.strip():
        return Path(configured)
    discovered = shutil.which("ffmpeg")
    return Path(discovered) if discovered else Path(r"C:\ffmpeg\bin\ffmpeg.exe")


def make_clip(path: Path, duration: float = 1, fps: int = 25) -> None:
    subprocess.run(
        [
            str(ffmpeg_path()),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=blue:s=32x32:d={duration}",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-g",
            str(fps * 3),
            "-pix_fmt",
            "yuv420p",
            "-an",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
