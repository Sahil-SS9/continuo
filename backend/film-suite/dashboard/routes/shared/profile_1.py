from __future__ import annotations

from contextlib import contextmanager


def _active_hermes_home() -> Path | None:
    from hermes_constants import get_hermes_home

    value = get_hermes_home()
    return None if value is None else Path(value)


def _profile_context() -> contextvars.Context:
    """For work on a thread of its own: the caller's profile, not the authority of the request that started it. Hermes
    serves several profiles from one process, and a new thread falls back to the profile of the process."""
    context = contextvars.Context()
    setter = getattr(sys.modules.get("hermes_constants"), "set_hermes_home_override", None)
    if setter is not None:
        context.run(setter, _active_hermes_home())
    return context


def _profile_thread(target: Any, args: tuple = ()) -> None:
    """Start background work of a request in the profile of that request."""
    _thread.start_new_thread(_profile_context().run, (target, *args))


def _profile_home_key() -> Path | None:
    home = _active_hermes_home()
    return home.resolve() if home is not None else None


_BACKEND_PROFILE: dict[str, Path] = {}


def _require_backend_profile() -> Path:
    # Bind this facade before its first request or store access. A second profile can legitimately point
    # at the same plugin files, but it must never use this facade's cached stores and queues.
    from hermes_constants import get_hermes_home

    active = get_hermes_home()
    home = Path(active).resolve() if active is not None else None
    if home is None or home != _BACKEND_PROFILE.setdefault("home", home):
        raise HTTPException(status_code=409, detail={"code": "backend_profile_mismatch",
                                                     "message": "This Continuo backend is open for another Hermes profile"})
    return home


# Only these simple fields are shared across releases. Older releases keep their own plain state keys.
_PROFILE_WATCHES = vars(sys.modules.setdefault(
    "_film_suite_profile_watchers_v1", type(sys)("_film_suite_profile_watchers_v1")
)).setdefault("ledgers", {})
_PROFILE_WATCH_EPOCH = time.monotonic_ns()


def _profile_watch_state(kind: str, **fields: Any) -> dict[str, Any]:
    key = kind, _profile_home_key()
    state = _PROFILE_WATCHES.get(key)
    if state is None:
        state = _PROFILE_WATCHES.setdefault(key, dict(lock=threading.Lock(), thread=None, halt=False,
                                                      release=None, owner=0, **fields))
    return state


def _profile_watch_can_start(state: dict[str, Any], *, fresh: bool = True) -> bool:
    """Under the watch lock: a later release can take over, but stale callbacks cannot take it back."""
    if state["halt"]:
        return False
    if state["release"] != _lazy_module._COPY:
        return _PROFILE_WATCH_EPOCH > state["owner"]
    thread = state["thread"]
    return thread is None or not thread.is_alive() or not fresh


def _profile_watch_launch(state: dict[str, Any], target: Any, args: tuple, name: str, *, drain: bool = True) -> None:
    """Under the watch lock: replace ownership now, finish any in-flight look before the new worker looks."""
    previous, release, owner = state["thread"], state["release"], state["owner"]

    def run() -> None:
        me = threading.current_thread()
        try:
            if drain and previous is not None:
                previous.join()
            if state["thread"] is me and not state["halt"]:
                target(*args)
        finally:
            with state["lock"]:
                if state["thread"] is me:
                    state["thread"] = None

    thread = threading.Thread(target=_profile_context().run, args=(run,), name=name, daemon=True)
    state.update(thread=thread, release=_lazy_module._COPY, owner=_PROFILE_WATCH_EPOCH)
    try:
        thread.start()
    except BaseException:
        state.update(thread=previous, release=release, owner=owner)
        raise


@contextmanager
def _profile_watch_halt(state: dict[str, Any], timeout: float):
    """Unload stops this release's worker for this profile, never a later release's replacement."""
    with state["lock"]:
        owned = state["release"] == _lazy_module._COPY and not state["halt"]
        thread = state["thread"] if owned else None
        if owned:
            state["halt"] = True
            if state.get("stop") is not None:
                state["stop"].set()
    try:
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        yield
    finally:
        if owned:
            with state["lock"]:
                state["halt"] = False
