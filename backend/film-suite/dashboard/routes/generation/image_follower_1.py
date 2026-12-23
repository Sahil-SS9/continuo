from __future__ import annotations

from film_suite_generation.comfy_endpoint import IMAGE_FOLLOWING

_IMAGE_FOLLOW_STATES = {"queued", "running", "ready", "ingested"}
_IMAGE_FOLLOW_SECONDS = 8.0
_IMAGE_FOLLOW = vars(sys.modules.setdefault("_film_suite_image_follower", type(sys)("_film_suite_image_follower"))).setdefault(
    "state", SimpleNamespace(lock=threading.Lock(), thread=None, stop=None, beat=0.0, wake=False, home=None))


def _image_follow_scopes() -> list[str]:
    from film_suite_generation.open_takes import picture_scopes

    home = _active_hermes_home()
    return picture_scopes(state_root(home / "plugin-data")) if home is not None else []


def _image_follow_services(scope: str) -> tuple[Any, Any, Any]:
    root = _image_film_root()
    try:
        handoff = _image_operations_handoff(root, scope)
        return handoff, handoff.producer_jobs(), handoff.image_states()
    except _ImageFilmCompositionError:
        # Publication is profile-wide. The owner's media need not have an open project bundle.
        media = root.read_project_media(scope.removeprefix("film_owner:"))
        return root.scratch_operations(), media.producer_jobs(), media.image_states()


async def _image_follow_round(scope: str, swept: set[str], cursors: dict[str, str]) -> None:
    services = await asyncio.to_thread(_image_follow_services, scope)
    _, jobs, states = services
    cutoff = _ready_collect_clock() - _RECONCILE_RETRY_SECONDS
    excluded = {job_id for job_id, last in _RECONCILE_LAST_TRY.copy().items() if last > cutoff}
    rows = await asyncio.to_thread(_oldest_owned_collect_rows, scope, jobs, states, excluded,
                                   unfinished=True, after=cursors.get(scope))
    touched = await _reconcile_owned_unfinished_image_jobs(scope, rows, services, swept=swept)
    if touched:
        cursors[scope] = touched[-1]
    observed = {row["image_producer_job_id"]: row for row in rows if row["image_producer_job_id"] in touched}
    touched += await _collect_owned_ready_image_jobs(scope, services=services, observed=observed)
    _, changes = await asyncio.to_thread(_jobs_list_reread, jobs, list(observed.values()), set(touched))
    _announce_image_jobs(changes, scope)


def _image_follow_loop(stop: threading.Event, home: Path) -> None:
    IMAGE_FOLLOWING.set(True)  # Only this worker may defer an undecided engine answer.
    previous, swept, cursors = "", set(), {}
    while not stop.wait(_IMAGE_FOLLOW_SECONDS) and home == _active_hermes_home():
        with _IMAGE_FOLLOW.lock:
            if _IMAGE_FOLLOW.stop is not stop:
                return
            _IMAGE_FOLLOW.beat, _IMAGE_FOLLOW.wake = time.monotonic(), False
        try:
            scopes = _image_follow_scopes()
            if not scopes:
                with _IMAGE_FOLLOW.lock:
                    if not _IMAGE_FOLLOW.wake and _IMAGE_FOLLOW.stop is stop:
                        _IMAGE_FOLLOW.thread = None
                        return
                continue
            previous = next((scope for scope in scopes if scope > previous), scopes[0])
            if not stop.is_set():
                _vq_loop_run(_image_follow_round(previous, swept, cursors))
        except Exception:  # noqa: BLE001 - open work can be retried next round
            pass


def _image_follow_start(*, startup: bool = False) -> None:
    home = _active_hermes_home()
    if home is None or (startup and not _image_follow_scopes()):
        return
    with _IMAGE_FOLLOW.lock:
        state = _IMAGE_FOLLOW
        state.wake = True
        if state.thread is not None and state.thread.is_alive():
            if state.home == home and time.monotonic() - state.beat < 300:
                return
            state.stop.set()
        stop = threading.Event()
        state.stop, state.beat, state.home = stop, time.monotonic(), home
        state.thread = threading.Thread(target=contextvars.copy_context().run, args=(_image_follow_loop, stop, home),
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
