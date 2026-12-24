from __future__ import annotations


_AUDIO_STOPPED = "The take was stopped"
_AUDIO_STOP_LOST = "The take was stopped here, but the engine did not confirm the stop"
_AUDIO_STOP_REFUSED = "The engine could not stop this take"


def _audio_stop_receipt(state: str, reason: str | None = None) -> dict[str, Any]:
    if state == "cancelled":
        confirmed = reason not in ("unreachable", "unknown")
        return {"state": state, "engine_stopped": confirmed, "message": _AUDIO_STOPPED if confirmed else _AUDIO_STOP_LOST}
    return {"state": state, "message": "The take already finished" if state == "ready" else "The take is no longer running"}


async def _audio_cancel_prompt(origin: str, prompt: str) -> bool:
    # Never use an interrupt endpoint: older engines may ignore its prompt ID.
    with _comfy_endpoint_module.job_engine(origin) as kept:
        if kept is None:
            return False
        client = _comfy_client_module.ComfyUIClient()
        try:
            reply = await client.cancel_prompt(prompt)
        except _comfy_client_module.ComfyClientError as exc:
            if exc.http_status not in (404, 405):
                return False
            # A legacy engine can delete one waiting prompt, without ever interrupting its runner.
            # After deletion, check again: the prompt might have started in the meantime.
            return await client.delete_waiting_prompt(prompt)
        return isinstance(reply, dict) and reply.get("cancelled") is True


class _AudioTakeStopped(Exception):
    pass


class _AudioTakeStop:
    """One Continuo take, including every prompt of a multi-stage song. Only the worker supplies engine IDs."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self.requested = threading.Event()
        self.origin: str | None = None
        self.prompt: str | None = None
        self._sending = self._lost_reply = self._publishing = self._finished = False
        self.reason: str | None = None

    def guard(self) -> None:
        with self._changed:
            self._changed.wait_for(lambda: not self.requested.is_set())
            if self.reason:
                raise _AudioTakeStopped()

    def submit(self, inner: Any, graph: Mapping[str, Any]) -> str:
        with self._changed:
            self.guard()
            self.origin = getattr(inner, "origin", None)
            self._sending = True
        prompt = None
        try:
            prompt = inner.submit(graph)
        finally:
            with self._changed:
                self.prompt = prompt
                self._lost_reply = prompt is None
                self._sending = False
                self._changed.notify_all()
        self.guard()
        return prompt

    def history(self, inner: Any, prompt: str) -> Any:
        self.guard()
        try:
            result = inner.history(prompt)
        finally:
            self.guard()
        with self._changed:
            self.guard()
            if result is not None and self.prompt == prompt:
                self.prompt = None
        return result

    def claim(self, create: Callable[[], Any]) -> Any:
        with self._changed:
            self.guard()
            return create()

    def commit(self) -> None:
        # The last cancellable boundary is before the final file (or score) becomes visible.
        with self._changed:
            self.guard()
            self._publishing = True

    def finish(self) -> None:
        with self._changed:
            self._finished = True
            self._changed.notify_all()

    def stop(self, stopped: Callable[[str], None], terminal: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        with self._changed:
            self._changed.wait_for(lambda: not self.requested.is_set() and (not self._publishing or self._finished))
            if self.reason:
                stopped(self.reason)  # safe retry if the first storage write failed
                return _audio_stop_receipt("cancelled", self.reason)
            if self._finished:
                return terminal()
            self.requested.set()
            try:
                self._changed.wait_for(lambda: not self._sending)
                origin, prompt = self.origin, self.prompt
                if self._lost_reply or (prompt and not origin):
                    reason = "unknown"
                elif not prompt:
                    reason = "cancelled"
                elif _comfy_endpoint_module.engine_gone(origin):
                    _vq_ended_keep(origin, prompt)
                    reason = "unreachable"
                elif asyncio.run(_audio_cancel_prompt(origin, prompt)):
                    reason = "cancelled"
                else:
                    return {"state": "not_stopped", "engine_stopped": False, "message": _AUDIO_STOP_REFUSED}
                self.reason = reason
                stopped(reason)
                return _audio_stop_receipt("cancelled", reason)
            finally:
                self.requested.clear()
                self._changed.notify_all()


class _AudioTakeWatch:
    """Expose the worker's own prompt and use the same gate before consuming history or submitting another stage."""

    def __init__(self, inner: Any, stop: _AudioTakeStop) -> None:
        self._inner = inner
        self._stop = stop

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def submit(self, graph: Mapping[str, Any]) -> str:
        prompt = self._stop.submit(self._inner, graph)
        try:
            _image_preview_hub().watch(prompt)
        except Exception:  # noqa: BLE001 - progress is optional
            pass
        return prompt

    def history(self, prompt: str) -> Any:
        return self._stop.history(self._inner, prompt)

    def queue(self) -> Any:
        self._stop.guard()
        return self._inner.queue()


def _audio_run_take(item: dict[str, Any], run: Callable[..., None]) -> None:
    try:
        run(item)
    finally:
        item["stop"].finish()


def _audio_cancel_row(store: Any, job_id: str | None, reason: str) -> None:
    if job_id and not store.get_job(job_id).is_terminal:
        store.transition(job_id, "cancelled", reason_code=reason)


def _audio_route_fault(area: str, exc: BaseException) -> JSONResponse:
    """Lane w45-s6 item 2 (P3): what an Audio route answers for an error its own mapping does not know (voice, music,
    stems). A file the route could not read or write is 503 <area>_files_unavailable; anything else is a fault of this
    code: 500 <area>_internal_error. Neither claims the engine is down; no path is answered.
    Lane w45-s19 item 4: the page sentence is neutral (no exception class, no code name); the class goes only to the
    agent ``hint`` and to the log."""
    if isinstance(exc, OSError):
        return JSONResponse(status_code=503, content={"error": {"code": f"{area}_files_unavailable",
                                                                "message": f"A {area} file of this project could not be read or written"}})
    _AUDIO_FAULT_LOG.warning("%s route failed with %s", area, type(exc).__name__, exc_info=exc)
    return JSONResponse(status_code=500, content={"error": {"code": f"{area}_internal_error",
                                                            "message": f"Continuo could not finish this {area} request",
                                                            "hint": f"internal fault in the {area} route: {type(exc).__name__}; see the Hermes log"}})


_AUDIO_FAULT_LOG = __import__("logging").getLogger("film_suite.audio")


# --- Lane w45-s6 item 3 (release run finding P2): a take row left by a dead process never blocks a later take ---
# Music and voice takes run on a worker thread of this process; their ledger row is the one active row the ledger
# allows per connection (local-music / local-voice). generation/take_owner.py records who holds each row (an owner
# file written before the row) and closes, before a new take is admitted and when the takes are listed, every active
# row of the connection whose owner is gone: failed job_lost, shown as take_interrupted. A row a live process holds
# (this one or another Hermes sharing the home) is never closed.

def _take_owner_module() -> Any:
    spec = importlib.util.spec_from_file_location("film_suite_take_owner", Path(__file__).with_name("generation") / "take_owner.py")
    return _lazy_module.load(spec)


def _take_owners(store: Any) -> Any:
    """The owner files of one ledger, beside it (<ledger folder>/take-owners)."""
    return _take_owner_module().TakeOwners(Path(store.path).parent / "take-owners")


def _take_admit(store: Any, connection_id: str, client_request_id: str) -> None:
    """Record this process as the take's owner, then close the connection's rows no live owner holds."""
    owners = _take_owners(store)
    owners.claim(client_request_id)
    _take_interrupted_note(_take_owner_module().settle(store, connection_id, owners))


def _take_settle(store: Any, connection_id: str) -> list[Any]:
    """Close the connection's rows no live owner holds (the takes lists call it before they read the ledger)."""
    try:
        closed = _take_owner_module().settle(store, connection_id, _take_owners(store))
    except Exception:  # noqa: BLE001 - a list still answers; the next admission settles again
        return []
    _take_interrupted_note(closed)
    return closed


def _take_release(store: Any, client_request_id: str) -> None:
    try:
        _take_owners(store).release(client_request_id)
    except Exception:  # noqa: BLE001 - an owner file left behind names a finished row: never closed again
        pass


# The sentence an interrupted take carries (the music takes list's own words since w16-mus) and its Jobs cause.
_TAKE_INTERRUPTED = "The take was stopped"
_TAKE_INTERRUPTED_CAUSE = "The Hermes process that made this take stopped before the take finished"


def _take_interrupted_note(closed: list[Any]) -> None:
    for row in closed:
        _job_cause_note(row.studio_job_id, _TAKE_INTERRUPTED_CAUSE)


# --- Lane w45-s8 item 3: one worker per take queue (music, voice), decided under the queue lock ---
# Asking the thread is_alive() lost a take: a worker that had already found its queue empty was still alive for a
# moment, a take queued then started no worker and stayed waiting for ever (no row, no prompt). Now the worker clears
# the flag itself, under the lock, in the same step in which it finds no waiting take. A take whose start raised ends
# only that take (``failed`` records it); the worker goes on with the next one.

def _take_worker(queue: list, lock: Any, flag: dict, run_one: Any, failed: Any) -> None:
    try:
        while True:
            with lock:
                item = next((entry for entry in queue if entry["state"] == "waiting"), None)
                if item is None:
                    flag["active"] = False
                    return
                item["state"] = "started"
            try:
                run_one(item)
            except Exception as exc:  # noqa: BLE001 - this take only; the next one still runs
                failed(item, exc)
            finally:
                with lock:
                    queue.remove(item)
    except BaseException:
        with lock:
            flag["active"] = False
        raise


def _take_wake(lock: Any, flag: dict, threads: list, worker: Any, name: str, stale: Any = None) -> None:
    """Start the queue's worker unless one is active. w47-t1 item 3 (cr50 H9): ``stale`` (the video line) names an
    active worker whose heartbeat is older than its deadline: a replacement starts under a new epoch, and the old one
    leaves at its next look (its claims are fenced by recovery; its late writes miss)."""
    with lock:
        if flag["active"] and not (stale is not None and stale()):
            return
        thread = threading.Thread(target=_profile_context().run, args=(worker,), name=name, daemon=True)
        if stale is None:
            threads[:] = [thread]
        else:
            flag["epoch"] = flag.get("epoch", 0) + 1
            flag["beat"] = time.time()
            thread.take_epoch = flag["epoch"]
            threads[:] = [thread] + [old for old in threads if old.is_alive()]
        flag["active"] = True
        try:
            thread.start()
        except BaseException:
            flag["active"] = False
            raise


def _take_start_failed(failed: dict, lock: Any, item: dict, exc: BaseException | None, keep: int = 64) -> None:
    """A take whose start failed before it had a ledger row: kept (by its request id) with its cause, so the takes
    list names it failed instead of the take vanishing while its caller waits."""
    item["error"] = item.get("error") or "The take could not be started"
    if exc is not None:  # w45-s19 item 4: the class goes to the log, never into the listed sentence
        _AUDIO_FAULT_LOG.warning("take %s could not be started: %s", item.get("client_request_id"), type(exc).__name__, exc_info=exc)
    with lock:
        failed[item["client_request_id"]] = {**item, "state": "failed", "error": item["error"]}
        for key in list(failed)[:-keep]:
            failed.pop(key, None)
