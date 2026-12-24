"""After submit or restart, follow open pictures until none remain; never submit or choose an output."""
from __future__ import annotations

import sqlite3

_image_follow_endpoint = importlib.import_module(_GENERATION_PACKAGE_NAME + ".comfy_endpoint")

_IMAGE_FOLLOW_STATES = {"queued", "running", "ready", "ingested"}
_IMAGE_FOLLOW_SECONDS = 8.0


def _image_follow_state() -> dict[str, Any]:
    return _profile_watch_state("pictures", stop=None, beat=0.0, wake=set())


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
    state = _image_follow_state()
    previous, swept, cursors, delay, faults, hint = "", set(), {}, {}, 0, 0.0
    while not stop.wait(_image_follow_wait(faults)) and home == _active_hermes_home():
        with state["lock"]:
            if state["stop"] is not stop:
                return
            reset, state["wake"] = state["wake"], set()
            state["beat"] = time.monotonic()
        try:
            rows = _image_follow_scopes(detail=True)
            if not rows:
                with state["lock"]:
                    if not state["wake"] and state["stop"] is stop:
                        state["thread"] = None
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
    state = _image_follow_state()
    with state["lock"]:
        state["wake"].add(scope)
        fresh = time.monotonic() - state["beat"] < 300
        if not _profile_watch_can_start(state, fresh=fresh):
            return
        if state["stop"] is not None:
            state["stop"].set()
        stop = threading.Event()
        state["stop"], state["beat"] = stop, time.monotonic()
        _profile_watch_launch(state, _image_follow_loop, (stop, home), "fs-image-follower", drain=fresh)


def _image_follow_stop(timeout: float = 10.0) -> None:
    with _profile_watch_halt(_image_follow_state(), timeout):
        pass


router.on_shutdown.append(_image_follow_stop)
