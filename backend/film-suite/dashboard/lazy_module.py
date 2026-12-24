"""Serialize manual lazy imports and keep the modules of two plugin copies in one process apart."""

import _thread
import hashlib
import importlib.util
import os
import sys
from importlib.machinery import SourceFileLoader
from importlib.util import spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace

# The facade and standalone leaves can execute this file under different names.
# Publish only the locks and in-flight attempts, not the helper's code or a
# second module cache. Reloads still find (or miss) the original sys.modules keys.
_state_name = "_film_suite_lazy_import_state"
_state = ModuleType(_state_name)
_state.guard = _thread.allocate_lock()
_state.execution = _thread.RLock()
_state.pending = {}
_state = sys.modules.setdefault(_state_name, _state)


def _copy_id():
    """This plugin copy: its folder and its release. Hermes can hold several in one process (a profile each, or the
    release before an update in the same folder); a module of one must never serve the routes of another."""
    folder = Path(__file__).resolve().parent
    try:
        release = (folder.parent / "plugin.yaml").read_bytes()
    except OSError:
        release = b""
    return hashlib.sha256(os.fsencode(os.path.normcase(folder)) + b"\0" + release).hexdigest()[:8]


_COPY = _copy_id()


def own_name(name):
    """``name`` in sys.modules for this copy alone."""
    return f"{name}_{_COPY}"


def _own_spec(spec):
    """The file of ``spec`` under this copy's own name. The plain name stays free: a release up to 1.2.14 takes what it
    finds there for its own."""
    loader = None if type(spec.loader) is SourceFileLoader else spec.loader  # that one is bound to the plain name
    return spec_from_file_location(own_name(spec.name), spec.origin, loader=loader)


def load(spec, *, temporary=False, check_origin=False):
    """Return a finished module, or the same attempt's error to all its callers.

    Claim the attempt before waiting for the execution lock, but pick the owner
    only inside that reentrant lock. A module body can then load a dependency
    even if another thread has already queued an attempt for that dependency.
    """
    if spec is None or spec.loader is None:
        raise ImportError("Local module is unavailable.")
    # Standalone copies can use the same synthetic name for different files.
    # They share the execution lock, but not a result or failure across origins.
    if not temporary:
        spec = _own_spec(spec)
    name = spec.name
    pending_key = (name, spec.origin, _COPY)
    with _state.guard:
        attempt = _state.pending.get(pending_key)
        if attempt is None:
            cached = None if temporary else sys.modules.get(name)
            if cached is not None and (not check_origin or getattr(cached, "__file__", None) == spec.origin):
                return cached
            attempt = SimpleNamespace(module=None, error=None, running=False, done=False)
            _state.pending[pending_key] = attempt

    with _state.execution:
        if attempt.done:
            if attempt.error is not None:
                raise attempt.error
            return attempt.module
        if attempt.running:
            # Only the executing thread can reenter this lock during exec.
            return attempt.module
        attempt.running = True
        prefix = name + "."
        previous = {key: value for key, value in tuple(sys.modules.items()) if key == name or key.startswith(prefix)}
        try:
            attempt.module = importlib.util.module_from_spec(spec)
            sys.modules[name] = attempt.module
            spec.loader.exec_module(attempt.module)
        except BaseException as exc:
            attempt.error = exc
            raise
        finally:
            if temporary or attempt.error is not None:
                for key in tuple(sys.modules):
                    if key == name or key.startswith(prefix):
                        sys.modules.pop(key, None)
                sys.modules.update(previous)
            with _state.guard:
                attempt.done = True
                del _state.pending[pending_key]
        return attempt.module
