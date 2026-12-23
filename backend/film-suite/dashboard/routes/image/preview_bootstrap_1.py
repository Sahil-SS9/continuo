from __future__ import annotations

import atexit
import threading


# --- Live render preview (masterplan 2.2) ------------------------------------
# One websocket reader for the whole plugin, loaded unregistered like the
# model catalog.  It only ever watches prompt ids the ledger hands it.
def _load_comfyui_preview_module() -> Any:
    module_path = Path(__file__).with_name("generation") / "comfyui_preview.py"
    spec = importlib.util.spec_from_file_location("film_suite_comfyui_preview", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("The live preview module is unavailable.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_comfyui_preview_module = _load_comfyui_preview_module()
_IMAGE_PREVIEW_HUB = _comfyui_preview_module.PreviewHub()
atexit.register(_IMAGE_PREVIEW_HUB.close)
_IMAGE_PREVIEW_LOCK = threading.Lock()
# prompt id -> image_producer_job_id, for preview.frame payloads (bounded).
_IMAGE_PREVIEW_JOBS: dict[str, str] = {}


def _image_preview_changed(prompt_id: str, rev: int, state: str) -> None:
    with _IMAGE_PREVIEW_LOCK:
        job_id = _IMAGE_PREVIEW_JOBS.get(prompt_id)
    film_events.preview_frame(prompt_id, rev, state, job_id)


_IMAGE_PREVIEW_HUB.on_change = _image_preview_changed


def _image_preview_hub() -> Any:
    return _IMAGE_PREVIEW_HUB


def _image_preview_prepare(local: bool = True) -> Any:
    """Start during admission; the returned gate waits only just before a local send."""
    try:
        hub = _image_preview_hub() if local and importlib.util.find_spec("websockets") is not None else None
        if hub is not None:
            hub.ensure_started()
    except Exception:  # noqa: BLE001 - a picture never depends on preview
        hub = None

    async def before_send() -> None:
        try:
            if hub is not None:
                await hub.wait_ready()
        except Exception:  # noqa: BLE001 - a picture never depends on preview
            pass

    return before_send


def _image_preview_watch(job: Mapping[str, Any] | None) -> None:
    """Watch one ledger job's own prompt; never raises into a route."""
    try:
        prompt_id = ((job or {}).get("provider") or {}).get("prompt_id")
        if type(prompt_id) is str and (job or {}).get("state") in {"queued", "running", "submitting"}:
            hub = _image_preview_hub()
            job_id = (job or {}).get("image_producer_job_id")
            if type(job_id) is str:
                with _IMAGE_PREVIEW_LOCK:
                    _IMAGE_PREVIEW_JOBS.pop(prompt_id, None)
                    _IMAGE_PREVIEW_JOBS[prompt_id] = job_id
                    if len(_IMAGE_PREVIEW_JOBS) > 64:
                        _IMAGE_PREVIEW_JOBS.pop(next(iter(_IMAGE_PREVIEW_JOBS)))
            if getattr(hub, "on_change", None) is None:
                hub.on_change = _image_preview_changed
            effective = ((job or {}).get("request_snapshot") or {}).get("effective_input") or {}
            passes = (effective.get("sampling") or {}).get("passes") or ()
            if len(passes) > 1:
                hub.watch(prompt_id, pass_steps=sum(row["steps"] for row in passes),
                          pass_nodes=_image_workflow_module().image_sampling.PREVIEW_PASSES.get(prompt_id))
            else:
                hub.watch(prompt_id)
            hub.ensure_started()
    except Exception:  # noqa: BLE001 - preview is a convenience, never a failure
        pass


_IMAGE_STEP_STORES: dict[str, Any] = {}
_IMAGE_STEP_SAVING: set[str] = set()


def _image_step_store() -> Any:
    """R2d: the take step-history store in the plugin's own data dir (never user folders)."""
    home = _active_hermes_home()
    if home is None:
        return None
    root = str(state_root(Path(home) / "plugin-data") / "image-step-history")
    store = _IMAGE_STEP_STORES.get(root)
    if store is None:
        store = _IMAGE_STEP_STORES[root] = _comfyui_preview_module.StepHistoryStore(root)
    return store


async def _image_steps_persist(job: Mapping[str, Any] | None) -> bool:
    """Write a published take's step history to disk once; never raises into a route.

    The hub keeps every step frame past completion until this ran, so the
    history is never dropped before it is on disk.
    """
    try:
        job = job or {}
        job_id = job.get("image_producer_job_id")
        prompt_id = (job.get("provider") or {}).get("prompt_id")
        if job.get("state") != "published" or type(prompt_id) is not str or type(job_id) is not str or job_id in _IMAGE_STEP_SAVING:
            return False
        hub = _image_preview_hub()
        history = hub.history(prompt_id)
        store = _image_step_store()
        if history is None or store is None:
            return False
        _IMAGE_STEP_SAVING.add(job_id)
        try:
            saved = await asyncio.to_thread(store.save, job_id, history)
        finally:
            _IMAGE_STEP_SAVING.discard(job_id)
        if saved or store.has(job_id):
            hub.mark_persisted(prompt_id)
        return bool(saved)
    except Exception:  # noqa: BLE001 - history is a convenience, never a failure
        return False
