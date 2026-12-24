"""After submit or restart, follow open pictures until none remain; never submit or choose an output."""
from __future__ import annotations

import sqlite3

_image_follow_endpoint = importlib.import_module(_GENERATION_PACKAGE_NAME + ".comfy_endpoint")

_IMAGE_FOLLOW_STATES = {"queued", "running", "ready", "ingested"}
_IMAGE_FOLLOW_SECONDS = 8.0
# One follower per plugin copy, kept across its reloads. Each copy follows the ledger of its own profile: one state for
# the process let the follower of one profile end the other's, whose finished pictures then waited until somebody asked.
_IMAGE_FOLLOW = vars(sys.modules.setdefault("_film_suite_image_follower", type(sys)("_film_suite_image_follower"))).setdefault(
    _lazy_module.own_name("state"), SimpleNamespace(lock=threading.Lock(), thread=None, stop=None, beat=0.0, wake=set(), home=None))


def _image_follow_scopes(*, detail: bool = False) -> list:
    open_takes = importlib.import_module(_GENERATION_PACKAGE_NAME + ".open_takes")
    home = _active_hermes_home()
    return open_takes.picture_scopes(state_root(home / "plugin-data"), detail=detail) if home is not None else []


def _image_follow_services(scope: str) -> tuple[Any, Any, Any]:
    root = _image_film_root()
    try:
        handoff = _image_operations_handoff(root, scope)
        return handoff, handoff.producer_jobs(), handoff.image_states()
    except _ImageFilmCompositionError:
        # Publication is profile-wide. The owner's media need not have an open project bundle.
        media = root.read_project_media(scope.removeprefix("film_owner:"))
        return root.scratch_operations(), media.producer_jobs(), media.image_states()


async def _image_follow_round(scope, swept, cursors, blocked, delay) -> None:
    missed: dict[str, str | None] = {}
    _image_follow_endpoint.IMAGE_FOLLOWING.set(({}, missed))
    services = await asyncio.to_thread(_image_follow_services, scope)
    _, jobs, states = services
    rows = await asyncio.to_thread(_oldest_owned_collect_rows, scope, jobs, states, blocked,
                                   unfinished=True, after=cursors.get(scope))
    touched = await _reconcile_owned_unfinished_image_jobs(scope, rows, services, swept=swept)
    if touched:
        cursors[scope] = touched[-1]
    observed = {row["image_producer_job_id"]: row for row in rows if row["image_producer_job_id"] in touched}
    touched += await _collect_owned_ready_image_jobs(scope, services=services, observed=observed, blocked=blocked)
    for job in set(touched):
        count = delay.pop(job, (0, 0))[0] + 1
        if job in missed:
            delay[job] = count, _ready_collect_clock() + _image_follow_wait(count), missed[job]
    _, changes = await asyncio.to_thread(_jobs_list_reread, jobs, list(observed.values()), set(touched))
    _announce_image_jobs(changes, scope)


def _image_follow_wait(misses: int) -> float:
    return min(1800.0, _IMAGE_FOLLOW_SECONDS * 2 ** min(misses, 8))


def _image_follow_loop(stop: threading.Event, home: Path) -> None:
    previous, swept, cursors, delay, faults, hint = "", set(), {}, {}, 0, 0.0
    while not stop.wait(_image_follow_wait(faults)) and home == _active_hermes_home():
        with _IMAGE_FOLLOW.lock:
            if _IMAGE_FOLLOW.stop is not stop:
                return
            reset, _IMAGE_FOLLOW.wake = _IMAGE_FOLLOW.wake, set()
            _IMAGE_FOLLOW.beat = time.monotonic()
        try:
            rows = _image_follow_scopes(detail=True)
            if not rows:
                with _IMAGE_FOLLOW.lock:
                    if not _IMAGE_FOLLOW.wake and _IMAGE_FOLLOW.stop is stop:
                        _IMAGE_FOLLOW.thread = None
                        return
                continue
            delay = {job: delay[job] for scope, job, _state in rows if job in delay and scope not in reset}
            now = _ready_collect_clock()
            blocked = {job for _scope, job, state in rows if delay.get(job, (0, 0))[1] > now or
                       (now - (_RECONCILE_LAST_TRY if state in _RECONCILE_STATES else _READY_COLLECT_LAST_TRY)
                        .get(job, -math.inf) < (_RECONCILE_RETRY_SECONDS if state in _RECONCILE_STATES else _READY_COLLECT_RETRY_SECONDS))}
            scopes = sorted({scope for scope, job, _state in rows if job not in blocked})
            if scopes and not stop.is_set():
                previous = next((scope for scope in scopes if scope > previous), scopes[0])
                _vq_loop_run(_image_follow_round(previous, swept, cursors, blocked, delay))
            elif now >= hint and not stop.is_set() and any(entry[2] for entry in delay.values()):
                # While idle, one light check can wake all delayed jobs on the current engine.
                hint = now + 64
                origin = _image_follow_endpoint.current_origin_hint()
                if any(entry[2] == origin for entry in delay.values()) and _image_follow_endpoint.reachable(origin):
                    delay = {job: entry for job, entry in delay.items() if entry[2] != origin}
        except Exception:  # noqa: BLE001 - the ledger may be temporarily unreadable
            faults += 1
        else:
            faults = 0


def _image_follow_start(*, startup: bool = False, scope: str | None = None) -> None:
    home = _active_hermes_home()
    try:
        if home is None or (startup and not _image_follow_scopes()):
            return
    except (OSError, sqlite3.Error):
        pass  # The worker backs off and retries an unreadable ledger.
    with _IMAGE_FOLLOW.lock:
        state = _IMAGE_FOLLOW
        state.wake.add(scope)
        if state.thread is not None and state.thread.is_alive():
            if state.home == home and time.monotonic() - state.beat < 300:
                return
            state.stop.set()
        stop = threading.Event()
        state.stop, state.beat, state.home = stop, time.monotonic(), home
        state.thread = threading.Thread(target=_profile_context().run, args=(_image_follow_loop, stop, home),
                                        name="fs-image-follower", daemon=True)
        state.thread.start()


def _image_follow_stop(timeout: float = 10.0) -> None:
    with _IMAGE_FOLLOW.lock:
        thread = _IMAGE_FOLLOW.thread
        if thread is not None:
            _IMAGE_FOLLOW.stop.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout)


router.on_shutdown.append(_image_follow_stop)
