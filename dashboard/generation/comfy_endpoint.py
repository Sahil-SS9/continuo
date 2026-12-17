"""The one ComfyUI address every Continuo client reads (lane w39-p2-tester item 4).

Order (lane w41-settings item 1, BCK-231): ``FILM_SUITE_COMFY_URL`` when set (the artist's own environment, the
override; it may name another host); else the plugin setting ``plugins.entries.film-suite.settings.comfy_url`` when
set (Hermes Settings > Plugins > Continuo, the Desktop form or the agent; one writer, Hermes' own); otherwise this
machine only - ``127.0.0.1:8188`` (ComfyUI's default), then ``127.0.0.1:8000`` (the Windows desktop ComfyUI). The
first that answers ``GET /system_stats`` wins and is kept for the process; when neither answers the default is used
and asked again after ``RETRY_SECONDS``.

The setting is read at every call through Hermes' config cache (keyed by the file's signature), so a saved change
reaches the next request of every client in every process that loads this file, without a restart. An invalid
variable or setting raises ValueError (a stated fact), never a silent fallback to another address.

Trust rule: an origin is scheme + host + port only - no credentials, no path, no query, no fragment; redirects are
never followed. Without the variable or the setting no other host is ever reached.

Every client sends its graph through ``engine_graph``: a model file in a subfolder goes with the separator of the
computer the engine runs on (``engine_system``), not with this computer's.

Standalone (stdlib only, no package-relative imports): modules that are loaded by path import it by path.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import os
import secrets
import sys
import threading
import time
import types
import socket
import urllib.error
import urllib.request
from collections.abc import Mapping
from urllib.parse import urlencode, urlsplit, urlunsplit

URL_ENV = "FILM_SUITE_COMFY_URL"
ENV = URL_ENV
PLUGIN_ID = "film-suite"
SETTING_KEY = "comfy_url"  # plugin.yaml config_schema: plugins.entries.film-suite.settings.comfy_url
SOURCE_VARIABLE, SOURCE_SETTING, SOURCE_LOCAL = "variable", "setting", "local"
NO_PROBE_ENV = "FILM_SUITE_COMFY_NO_PROBE"  # set by the test session (inherited by its children): never ask 8188 / 8000
NO_PROBE_WITH_SETTINGS = "settings"  # value of NO_PROBE_ENV in a test that reads the setting from its own Hermes home
DEFAULT_ORIGIN = "http://127.0.0.1:8188"
DESKTOP_ORIGIN = "http://127.0.0.1:8000"
LOCAL_CANDIDATES = (DEFAULT_ORIGIN, DESKTOP_ORIGIN)
PROBE_TIMEOUT_SECONDS = 0.6
RETRY_SECONDS = 10.0

# Modules loaded by path get their own copy of this file; the probe result lives in ONE process-wide holder so every
# copy agrees on the address. ``candidates`` is the local probe order (tests point it at a closed port).
_STATE = sys.modules.setdefault("film_suite_comfy_endpoint_state", types.ModuleType("film_suite_comfy_endpoint_state"))
if not hasattr(_STATE, "lock"):
    _STATE.lock = threading.Lock()
    _STATE.found = None  # an answering local origin, kept for the process
    _STATE.missed_at = None  # monotonic time of the last probe in which nothing answered
    _STATE.candidates = LOCAL_CANDIDATES
    _STATE.blocked = frozenset()  # origins never asked (the test session blocks the artist's 8188 and 8000)
if not hasattr(_STATE, "systems"):
    _STATE.systems = {}  # origin -> (monotonic time read, the engine's system.os or None, seconds kept): engine_system
if not hasattr(_STATE, "systems_lock"):
    # engine_system's short writes; not _STATE.lock, which comfy_origin holds while it probes the local ports
    _STATE.systems_lock = threading.Lock()

# BCK-249: the client id this process sends with its prompts and listens under. ComfyUI sends a prompt's progress and
# preview frames only to the websocket whose clientId is the prompt's client_id, and a second websocket with the same
# id replaces the first; one fixed id let a second Continuo process on the same ComfyUI take the first one's live
# picture and steps. One id per process, kept in the process-wide holder (every copy of this file agrees), with one
# prefix for every process. A prompt of 1.2.x carries the bare prefix.
CLIENT_ID_PREFIX = "filmsuite-image-preview"
if not getattr(_STATE, "client_id", None):
    _STATE.client_id = f"{CLIENT_ID_PREFIX}-{secrets.token_hex(8)}"


def process_client_id() -> str:
    """``filmsuite-image-preview-<16 hex>``: the same for every module of this process, another in every process."""
    return _STATE.client_id


def is_product_client_id(value: object) -> bool:
    """A client id Continuo sends: the bare prefix (1.2.x) or the prefix with a process id."""
    if type(value) is not str:
        return False
    if value == CLIENT_ID_PREFIX:
        return True
    tail = value[len(CLIENT_ID_PREFIX) + 1:] if value.startswith(CLIENT_ID_PREFIX + "-") else ""
    return len(tail) == 16 and all(char in "0123456789abcdef" for char in tail)


def normalize(value: str) -> str:
    """``scheme://host:port`` or ValueError: never credentials, a path, a query or a fragment."""
    if not isinstance(value, str) or value != value.strip() or any(ord(c) < 33 for c in value):
        raise ValueError("Invalid ComfyUI address")
    parts = urlsplit(value)
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError("Invalid ComfyUI port") from exc
    if (parts.scheme not in ("http", "https", "ws", "wss") or not parts.hostname
            or parts.username is not None or parts.password is not None
            or parts.path not in ("", "/") or parts.query or parts.fragment
            or port is None or port == 0 or "\\" in parts.netloc):
        raise ValueError("Invalid ComfyUI address")
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    return urlunsplit((scheme, parts.netloc.lower(), "", "", ""))


def is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.lower() == "localhost"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - urllib hook
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def reachable(origin: str, timeout: float = PROBE_TIMEOUT_SECONDS) -> bool:
    """Whether a ComfyUI answers ``GET <origin>/system_stats`` (a read; never queues work)."""
    try:
        if normalize(origin) in _STATE.blocked or (os.environ.get(NO_PROBE_ENV, "") and normalize(origin) in LOCAL_CANDIDATES):
            return False
        with _opener.open(normalize(origin) + "/system_stats", timeout=timeout) as response:  # noqa: S310
            data = json.loads(response.read(1024 * 1024))
            return isinstance(data, dict) and isinstance(data.get("system"), dict)
    except (OSError, ValueError, TypeError):
        return False


def plugin_setting(key: str) -> object:
    """``plugins.entries.film-suite.settings.<key>`` of the active Hermes profile, or None.

    Read through Hermes' own config reader (cached on the file's signature: a saved change is seen at the next call).
    Without Hermes (a standalone load) there is no setting. The test session (``NO_PROBE_ENV``) reads no setting,
    so the artist's config stays unread; a test that made its own Hermes home says so with the value
    ``NO_PROBE_WITH_SETTINGS``. The Hermes home itself is never taken from the environment here (a gateway serving
    several profiles keeps the launch profile there): Hermes' reader resolves the active profile.
    """
    if os.environ.get(NO_PROBE_ENV, "") not in ("", NO_PROBE_WITH_SETTINGS):
        return None
    try:
        from hermes_cli.config import load_config_readonly
        node = load_config_readonly()
    except Exception:  # noqa: BLE001 - no Hermes in this process, or an unreadable config: no setting
        return None
    for part in ("plugins", "entries", PLUGIN_ID, "settings", key):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def setting_text() -> str:
    """The saved address setting as text ('' = not set); a value that is no text reads as invalid."""
    value = plugin_setting(SETTING_KEY)
    if value is None:
        return ""
    if not isinstance(value, str):
        return "\x00"  # normalize refuses control characters: a stated fact, never another host
    return value.strip()


def origin_source() -> str:
    """Where the address in use comes from: ``variable``, ``setting`` or ``local`` (the probe on this machine)."""
    if os.environ.get(URL_ENV, ""):
        return SOURCE_VARIABLE
    return SOURCE_SETTING if setting_text() else SOURCE_LOCAL


TEST_TIMEOUT_SECONDS = 3.0


def ask(origin: str, timeout: float = TEST_TIMEOUT_SECONDS) -> dict[str, object]:
    """``GET <origin>/system_stats`` under the trust rule (no redirect, a timeout, 1 MB at most):
    ``{ok, address, version, reason}``; the reason is one fact. Never queues work."""
    try:
        normalized = normalize(origin)
    except ValueError:
        return {"ok": False, "address": None, "version": None, "reason": "Not a valid address (scheme://host:port)"}
    label = label_of(normalized)
    answer = {"ok": False, "address": label, "version": None, "reason": f"No ComfyUI answers at {label}"}
    if normalized in _STATE.blocked or (os.environ.get(NO_PROBE_ENV, "") and normalized in LOCAL_CANDIDATES):
        return answer
    try:
        with _opener.open(normalized + "/system_stats", timeout=timeout) as response:  # noqa: S310 - trust rule above
            data = json.loads(response.read(1024 * 1024))
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            return {**answer, "reason": f"{label} answers with a redirect; redirects are not followed"}
        return {**answer, "reason": f"{label} answers HTTP {exc.code}, not ComfyUI"}
    except (TimeoutError, socket.timeout):
        return {**answer, "reason": f"No answer from {label} within {timeout:g} s"}
    except (OSError, ValueError, TypeError):
        return answer
    system = data.get("system") if isinstance(data, dict) else None
    if not isinstance(system, dict):
        return {**answer, "reason": f"{label} answers, but not as ComfyUI"}
    version = system.get("comfyui_version")
    return {"ok": True, "address": label, "version": version if isinstance(version, str) and len(version) <= 64 else None,
            "reason": None}


# A model file in a subfolder is named with the path separator of the computer ComfyUI runs on: it lists
# "krea2\\x.safetensors" on Windows and "krea2/x.safetensors" elsewhere, and refuses any other spelling ("Value not in
# list"). A graph carries the separator of the computer Continuo runs on (LoRA chains) or a fixed one (pinned workflow
# files), so every client sends its copy with the engine's own separator, taken from ``system.os`` of /system_stats
# (sys.platform; older ComfyUI reports os.name). The engine's file lists would give the exact spelling, but they are not
# at hand when a job is sent (a read per loader and per job); the system is one read per address, kept as briefly as
# the engine's live lists (model_availability) so a restarted engine is read anew. Only a loader's model file changes:
# an input named like ComfyUI's file lists (lora_name, unet_name, clip_name2, ModelPatchLoader's name, ...) whose value
# is a relative path with a model file suffix. Prompts and every other text stay as they are, and so do the caller's
# graph, snapshots and pins. Without an answer, or with a system not named here, the graph goes as it is. A read
# without a usable answer (no answer, an error, no or an unknown system.os) is kept for MISS_SECONDS (as long as the
# local probe keeps a miss), so a switched-off, starting or hanging engine costs each submit no second wait and is
# asked again soon. Every check of a model file against the engine's lists compares by path (model_listed),
# so readiness admits what engine_graph then sends in the engine's spelling.
SYSTEM_SECONDS = 30.0
MISS_SECONDS = RETRY_SECONDS
MODEL_FILE_SUFFIXES = (".safetensors", ".ckpt", ".pt", ".pt2", ".pth", ".bin", ".pkl", ".gguf", ".sft", ".onnx")
WINDOWS_SYSTEMS = frozenset({"win32", "nt"})
POSIX_SYSTEMS = ("linux", "darwin", "posix", "freebsd", "openbsd", "netbsd", "dragonfly", "sunos", "aix", "cygwin", "msys")


def engine_separator(system: object) -> str | None:
    """The separator of an engine on ``system`` (its ``system.os``); None for a system not named above."""
    if type(system) is not str:
        return None
    if system in WINDOWS_SYSTEMS:
        return "\\"
    return "/" if system.startswith(POSIX_SYSTEMS) else None


def model_file(value: object) -> bool:
    """Whether ``value`` names a model file in a subfolder: a relative path with a model file suffix."""
    return (type(value) is str and ("/" in value or "\\" in value) and value.lower().endswith(MODEL_FILE_SUFFIXES)
            and value[:1] not in "/\\" and ":" not in value and not any(ord(ch) < 32 for ch in value))


def model_file_input(name: object, value: object) -> bool:
    """Whether ``name: value`` is a loader's model file in a subfolder (``lora_name: "krea2/x.safetensors"``)."""
    if type(name) is not str:
        return False
    key = name.rstrip("0123456789")
    return (key == "name" or key.endswith("_name")) and model_file(value)


def model_path(value: object) -> object:
    """``value`` as a path: a model file in a subfolder with ``/`` for either separator, any other value as it is."""
    return value.replace("\\", "/") if model_file(value) else value


def model_listed(value: object, options: object) -> bool:
    """Whether the engine's file list ``options`` holds the model file ``value``, compared by path: ``krea2\\x`` of a
    pinned graph is ``krea2/x`` on a Linux engine and goes with that spelling (engine_graph). Text that is no model file
    in a subfolder is compared as it is. Callers keep naming ``value`` as the graph has it."""
    if not isinstance(options, (list, tuple)):
        return False
    if value in options:
        return True
    wanted = model_path(value)
    return model_file(value) and any(model_path(option) == wanted for option in options)


def names_model_folders(graph: object) -> bool:
    """Whether an API-format graph names a model file in a subfolder."""
    return isinstance(graph, Mapping) and any(
        model_file_input(name, value) for node in graph.values() if isinstance(node, Mapping)
        and isinstance(node.get("inputs"), Mapping) for name, value in node["inputs"].items())


def engine_spelling(graph: object, system: object) -> object:
    """``graph`` with every model file in a subfolder spelled with the separator of an engine on ``system`` (its
    ``system.os``): a new graph sharing every unchanged node, or ``graph`` itself when nothing changes or the system is
    unknown. ``graph`` is never changed."""
    separator = engine_separator(system)
    if separator is None or not isinstance(graph, Mapping):
        return graph
    other = "/" if separator == "\\" else "\\"
    changed = {}
    for node_id, node in graph.items():
        inputs = node.get("inputs") if isinstance(node, Mapping) else None
        if not isinstance(inputs, Mapping):
            continue
        spelled = {name: value.replace(other, separator) for name, value in inputs.items()
                   if model_file_input(name, value) and other in value}
        if spelled:
            changed[node_id] = {**node, "inputs": {**inputs, **spelled}}
    return {**graph, **changed} if changed else graph


def same_graph(echoed: object, sent: object) -> bool:
    """Whether ComfyUI's stored copy of a prompt (``prompt[2]`` in /history and /queue) is the graph Continuo compiled:
    equal, or equal once model files in subfolders are spelled alike (the client sends them with the engine's separator)."""
    return echoed == sent or engine_spelling(echoed, "linux") == engine_spelling(sent, "linux")


def engine_system(origin: str, timeout: float = TEST_TIMEOUT_SECONDS) -> str | None:
    """``system.os`` of the engine at ``origin`` (``GET /system_stats`` under the trust rule), kept per address for
    ``SYSTEM_SECONDS`` when it names a system with a known separator, otherwise (no answer, an error, no or an unknown
    ``system.os``) for ``MISS_SECONDS``. A read without a usable answer never replaces what a later read kept while it
    ran. Another address is always read anew, and ``forget`` drops every kept answer. None when the engine does not
    answer or does not say."""
    try:
        normalized = normalize(origin)
    except ValueError:
        return None
    kept_in = _STATE.systems  # forget() during the read replaces it: the answer then goes with the dropped one
    kept = kept_in.get(normalized)
    if kept is not None and time.monotonic() - kept[0] < kept[2]:
        return kept[1]
    if normalized in _STATE.blocked or (os.environ.get(NO_PROBE_ENV, "") and normalized in LOCAL_CANDIDATES):
        return None
    try:
        with _opener.open(normalized + "/system_stats", timeout=timeout) as response:  # noqa: S310 - trust rule above
            data = json.loads(response.read(1024 * 1024))
    except (OSError, ValueError, TypeError, http.client.HTTPException):
        data = None  # no answer: kept briefly, the next submits do not wait for it again
    system = data.get("system") if isinstance(data, dict) else None
    value = system.get("os") if isinstance(system, dict) else None
    value = value if type(value) is str and 0 < len(value) <= 32 else None
    seconds = SYSTEM_SECONDS if engine_separator(value) else MISS_SECONDS
    with _STATE.systems_lock:  # the write only; the read above holds no lock
        current = kept_in.get(normalized)
        if seconds == SYSTEM_SECONDS or current is kept:
            kept_in[normalized] = (time.monotonic(), value, seconds)
            return value
    return current[1]  # a later read kept its answer while this one ran


def engine_graph(graph: object, origin: str) -> object:
    """What a client sends to the engine at ``origin`` for ``graph``: model files in subfolders with the engine's
    separator (engine_spelling); the engine is asked only when the graph names one."""
    return engine_spelling(graph, engine_system(origin)) if names_model_folders(graph) else graph


def configured_origin() -> str | None:
    """The variable's address, else the setting's, normalized; None when neither is set. Invalid raises ValueError."""
    value = os.environ.get(URL_ENV, "")
    if value:
        return normalize(value)
    value = setting_text()
    return normalize(value) if value else None


def invalid_reason() -> str:
    """The fact when the address in use is invalid (the variable's or the setting's)."""
    return f"{ENV} is not a valid address" if os.environ.get(URL_ENV, "") else "The ComfyUI address setting is not a valid address"


def comfy_origin() -> str:
    """The address every client uses now."""
    configured = configured_origin()
    if configured:
        return configured
    candidates = tuple(_STATE.candidates)
    with _STATE.lock:
        if _STATE.found:
            return _STATE.found
        if _STATE.missed_at is not None and time.monotonic() - _STATE.missed_at < RETRY_SECONDS:
            return candidates[0]
        for candidate in candidates:
            if reachable(candidate):
                _STATE.found = candidate
                return candidate
        _STATE.missed_at = time.monotonic()
        return candidates[0]


def current_label() -> str:
    """``host:port`` in use WITHOUT asking any engine (registration at import time must not reach the network)."""
    configured = configured_origin()
    return label_of(configured or _STATE.found or tuple(_STATE.candidates)[0])


def label_of(origin: str) -> str:
    return urlsplit(normalize(origin)).netloc


def comfy_label() -> str:
    """``host:port`` of the address in use (public text: never a path or credentials)."""
    return label_of(comfy_origin())


def comfy_ws_url(client_id: str) -> str:
    parts = urlsplit(comfy_origin())
    return urlunsplit(("wss" if parts.scheme == "https" else "ws", parts.netloc, "/ws", urlencode({"clientId": client_id}), ""))


def is_engine_label(text: str) -> bool:
    """A provider ``endpoint_label`` the registry accepts: the configured address, or this machine on any port."""
    if not isinstance(text, str):
        return False
    try:
        if text == current_label():
            return True
    except ValueError:
        pass
    try:
        return is_loopback_host(urlsplit(normalize("http://" + text)).hostname)
    except ValueError:
        return False


def tried_labels() -> list[str]:
    """The addresses Continuo asks, in order (the variable's or the setting's alone, else the two local ports)."""
    configured = configured_origin()
    return [label_of(configured)] if configured else [label_of(origin) for origin in _STATE.candidates]


def unreachable_reason() -> str:
    """One fact: which address(es) did not answer."""
    return "No ComfyUI answers at " + " or ".join(tried_labels())


def engine_state(*, answered: bool | None = None) -> dict[str, object]:
    """``{reachable, address, tried, reason}``; ``answered`` = a probe the caller already made (skips asking again)."""
    try:
        origin = comfy_origin()
        ok = reachable(origin) if answered is None else bool(answered)
        address = label_of(origin)
        tried = tried_labels()
    except ValueError:
        return {"reachable": False, "address": None, "tried": [], "reason": invalid_reason()}
    return {"reachable": ok, "address": address, "tried": tried, "reason": None if ok else unreachable_reason()}


def block(origins) -> None:
    """Never ask these origins (test sessions: the shared engine at 8188 / 8000 stays untouched)."""
    _STATE.blocked = frozenset(normalize(origin) for origin in origins)


def forget() -> None:
    """Drop the kept probe result and every engine's kept system (the next client asks again)."""
    with _STATE.lock:
        _STATE.found, _STATE.missed_at = None, None
        _STATE.systems = {}


__all__ = [
    "CLIENT_ID_PREFIX", "DEFAULT_ORIGIN", "DESKTOP_ORIGIN", "ENV", "LOCAL_CANDIDATES", "ask", "comfy_label", "comfy_origin", "comfy_ws_url",
    "is_product_client_id", "process_client_id",
    "block", "configured_origin", "current_label", "engine_state", "forget", "invalid_reason", "is_engine_label", "is_loopback_host", "label_of", "normalize", "origin_source",
    "plugin_setting", "reachable", "setting_text", "tried_labels", "unreachable_reason",
    "MISS_SECONDS", "MODEL_FILE_SUFFIXES", "SYSTEM_SECONDS", "engine_graph", "engine_separator", "engine_spelling", "engine_system",
    "model_file", "model_file_input", "model_listed", "model_path", "names_model_folders", "same_graph",
]
