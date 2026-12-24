"""Serialize manual lazy imports and keep the modules of two plugin copies in one process apart."""

import _thread
import hashlib
import importlib.util
import os
import sys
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


def _own(module, spec):
    """Whether ``module``, found under the plain name, is this copy's (one without a file has no other owner)."""
    return (getattr(module, "__file__", None) in (None, spec.origin)
            and getattr(module, "_continuo_copy", _COPY) == _COPY)


def _own_spec(spec):
    """``spec``, or the same file under this copy's own name while another copy holds the plain one."""
    holder = sys.modules.get(spec.name)
    if holder is None or _own(holder, spec):
        return spec
    return importlib.util.spec_from_file_location(own_name(spec.name), spec.origin)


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
    pending_key = (spec.name, spec.origin, _COPY)
    apart = not (temporary or check_origin)
    with _state.guard:
        attempt = _state.pending.get(pending_key)
        if attempt is None:
            cached = None if temporary else sys.modules.get((_own_spec(spec) if apart else spec).name)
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
        if apart:  # again: another copy may have taken the plain name while this one waited
            spec = _own_spec(spec)
        name = spec.name
        prefix = name + "."
        previous = {key: value for key, value in tuple(sys.modules.items()) if key == name or key.startswith(prefix)}
        try:
            attempt.module = importlib.util.module_from_spec(spec)
            attempt.module._continuo_copy = _COPY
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
