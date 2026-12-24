from __future__ import annotations


# --- Audio page, Edit: effects -------------------------------------------------------------------------------------
#
# Run a saved chain of the artist's own VST3 plugins on one sound file of the approved folders, on the local ComfyUI,
# with the comfyui-vst-chain node pack installed there (generation/audio_effects.py; graph pinned in
# workflows/audio-effects-v1). A job like the stems (start / status / stop): start answers at once, the work reads
# GET /queue before its submit and only appends; Stop stops waiting, it never cancels the engine, and nothing is kept
# on stop or error. Each result is kept per render key (chain revision, source bytes, settings, graph, engine) and
# reused; Play and "Add to Media" act on the exact result the artist auditioned (its result_id). Every route is an
# agent tool (agent_tools.ROUTE_TOOLS) with the answer the page reads.

def _audio_effects_load() -> Any:
    spec = importlib.util.spec_from_file_location("film_suite_audio_effects", Path(__file__).with_name("generation") / "audio_effects.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("The effects module is unavailable.")
    return _lazy_module.load(spec)


_audio_effects_module = _audio_effects_load()
_AUDIO_EFFECTS_JOBS: dict[str, dict[str, Any]] = {}
_AUDIO_EFFECTS_LOCK = _thread.allocate_lock()
_AUDIO_EFFECTS_KEEP = 16
_AUDIO_EFFECTS_CHAIN = r"^[A-Za-z0-9][\w.-]{0,79}$"


class AudioEffectsChainsRequest(BaseModel):
    pass


class AudioEffectsLane(BaseModel):
    # One knob of one stage moving over the song: stage = its place in the chain (from 0), param = the knob's key from
    # /audio/effects/stage/knobs, points = [seconds, position 0..1] or [seconds, position, "linear"|"smooth"|"hold"].
    stage: int = Field(ge=0, le=31)
    param: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,99}$")
    points: list[list[float | str]] = Field(min_length=1, max_length=5000)


class AudioEffectsRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)
    approved_roots: list[str] = Field(default_factory=list, max_length=32)
    project_ref: ProjectReference | None = None
    # A chain is chosen by its name from the chain list: never inline JSON and never a path.
    chain: str | None = Field(default=None, pattern=_AUDIO_EFFECTS_CHAIN)
    loudness: Literal["chain", "off", "target"] = "chain"
    target_lufs: float | None = None
    # Knobs moving over the song (the Effects automation lanes); part of what a kept result answers for.
    automation: list[AudioEffectsLane] | None = Field(default=None, max_length=64)


class AudioEffectsPreview(BaseModel):
    # Only IN -> OUT of the song (seconds in the song), up to a minute: a quick listen before the whole render.
    start: float = Field(ge=0, le=3 * 3600)
    end: float = Field(gt=0, le=3 * 3600)


class AudioEffectsStartRequest(AudioEffectsRequest):
    chain: str = Field(pattern=_AUDIO_EFFECTS_CHAIN)
    # The revision the chain had when it was listed; a chain edited since is refused, not rendered unseen.
    revision: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9-]+$")
    preview: AudioEffectsPreview | None = None


class AudioEffectsJobRequest(BaseModel):
    job_id: str = Field(pattern=r"^fx_[0-9a-f]{32}$")


class AudioEffectsResultRequest(AudioEffectsRequest):
    result_id: str = Field(pattern=r"^[0-9a-f]{64}$")


class AudioEffectsSoundRequest(AudioEffectsResultRequest):
    which: Literal["result", "source"] = "result"


class AudioEffectsToMediaRequest(AudioEffectsResultRequest):
    project_ref: ProjectReference


# --- Chain builder: the engine's installed plugins, one chain's stages, saving a chain by plugin NAMES -------------
_AUDIO_EFFECTS_PLUGIN = r"^[^/\\:\x00-\x1f]{1,120}$"


class AudioEffectsPluginsRequest(BaseModel):
    pass


class AudioEffectsChainRequest(BaseModel):
    name: str = Field(pattern=_AUDIO_EFFECTS_CHAIN)


class AudioEffectsStage(BaseModel):
    # Exactly one of: an installed plugin by name, a built-in effect, or a stage of the chain being edited (by index,
    # kept with every setting it has).
    plugin: str | None = Field(default=None, pattern=_AUDIO_EFFECTS_PLUGIN)
    builtin: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9]{0,39}$")
    keep: int | None = Field(default=None, ge=0, le=31)
    bypass: bool | None = None
    stage_mix: float | None = Field(default=None, ge=0.0, le=1.0)
    # Knobs moved in the chain builder, by key from the stage's knob list: position 0..1 (a plugin's are saved on top
    # of its state; a built-in's become its settings).
    knobs: dict[str, float] | None = Field(default=None, max_length=512)

    @field_validator("knobs")
    @classmethod
    def _knob_positions(cls, knobs: dict[str, float] | None) -> dict[str, float] | None:
        import math
        for key, pos in (knobs or {}).items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,99}", key):
                raise ValueError("a knob is a key from the stage's knob list")
            if not math.isfinite(pos) or not 0.0 <= pos <= 1.0:
                raise ValueError(f"knob {key} is a position from 0 to 1")
        return knobs


class AudioEffectsStageKnobsRequest(BaseModel):
    # Exactly one of: an installed plugin by name, a built-in effect, or stage `stage` of a saved chain.
    plugin: str | None = Field(default=None, pattern=_AUDIO_EFFECTS_PLUGIN)
    builtin: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9]{0,39}$")
    chain: str | None = Field(default=None, pattern=_AUDIO_EFFECTS_CHAIN)
    stage: int | None = Field(default=None, ge=0, le=31)


class AudioEffectsChainBase(BaseModel):
    name: str = Field(pattern=_AUDIO_EFFECTS_CHAIN)
    revision: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9-]+$")


class AudioEffectsSaveRequest(BaseModel):
    name: str = Field(pattern=_AUDIO_EFFECTS_CHAIN)
    stages: list[AudioEffectsStage] = Field(min_length=1, max_length=32)
    base: AudioEffectsChainBase | None = None
    description: str | None = Field(default=None, max_length=300)
    replace: bool = False


class _AudioEffectsEngine:
    """The configured local engine: the voice runner's loopback client (upload, queue, submit, history, view) plus the
    node pack's read-only routes and the engine's own facts, each answered without queueing anything."""

    def __init__(self) -> None:
        self.http = _voice_runner_module.ComfyHTTP(client_id=_comfyui_preview_module.PREVIEW_CLIENT_ID, progress=_voice_progress)
        self.origin = self.http.origin

    def __getattr__(self, name: str) -> Any:
        return getattr(self.http, name)

    def _get(self, path: str) -> tuple[int, Any]:
        import urllib.error
        try:
            return 200, self.http._json("GET", path)
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read(1 << 20).decode("utf-8"))
            except ValueError:
                return exc.code, None

    def reachable(self) -> bool:
        try:
            return self._get("/system_stats")[0] == 200
        except Exception:  # noqa: BLE001 - unreachable
            return False

    def object_info(self, name: str) -> dict[str, Any] | None:
        from urllib.parse import quote
        code, answer = self._get("/object_info/" + quote(name, safe=""))
        return answer if code == 200 and isinstance(answer, dict) and name in answer else None

    def pack_health(self) -> dict[str, Any] | None:
        code, answer = self._get("/vst_chain/health")
        return answer if code in (200, 503) and isinstance(answer, dict) else None

    def chains(self) -> dict[str, Any] | None:
        code, answer = self._get("/vst_chain/chains")
        return answer if code == 200 and isinstance(answer, dict) else None

    def plugins(self) -> dict[str, Any] | None:
        code, answer = self._get("/vst_chain/plugins")
        return answer if code == 200 and isinstance(answer, dict) else None

    def chain(self, name: str) -> tuple[int, Any]:
        from urllib.parse import quote
        return self._get("/vst_chain/chain?name=" + quote(name, safe=""))

    def save_chain(self, doc: Mapping[str, Any]) -> tuple[int, Any]:
        return self._post("/vst_chain/chain", doc)

    def stage_knobs(self, spec: Mapping[str, Any]) -> tuple[int, Any]:
        return self._post("/vst_chain/stage_knobs", spec)

    def _post(self, path: str, doc: Mapping[str, Any]) -> tuple[int, Any]:
        import urllib.error
        body = json.dumps(doc).encode("utf-8")
        try:
            return 200, self.http._json("POST", path, body, {"Content-Type": "application/json"})
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read(1 << 20).decode("utf-8"))
            except ValueError:
                return exc.code, None

    def is_local(self) -> bool:
        return bool(_comfy_endpoint_module.is_loopback_host(urlparse(self.origin).hostname))


def _audio_effects_engine() -> Any:
    return _AudioEffectsEngine()


def _audio_effects_dir(result_id: str) -> Path:
    base = _local_data.records_base()
    return Path(state_root(Path(base) / "hermes")) / "effects" / result_id


def _audio_effects_error(exc: BaseException) -> JSONResponse:
    code = getattr(exc, "code", None)
    if isinstance(exc, _audio_effects_module.EffectsError):
        return JSONResponse(status_code=422, content={"error": {"code": code, "message": str(exc)}})
    if isinstance(exc, _FolderNotApproved):
        return JSONResponse(status_code=403, content=_folder_refusal(exc))
    if isinstance(exc, RecipeError):
        return JSONResponse(status_code=422, content={"error": {"code": "effects_source_refused", "message": str(exc)}})
    if isinstance(exc, studio_core.ProjectError):
        return JSONResponse(status_code=404 if exc.code == "project_not_found" else 503, content={"error": {"code": exc.code, "message": "The project could not be read"}})
    return _audio_route_fault("effects", exc)


def _audio_effects_source(request: AudioEffectsRequest) -> tuple[Path, str]:
    source = _confined_local_path(request.path, _request_roots(request.approved_roots, request.project_ref, path=request.path, server_list=True))
    if MEDIA_EXTENSIONS.get(source.suffix.lower()) != "audio":
        raise _audio_effects_module.EffectsError("effects_not_sound", "Effects run on a sound file")
    return source, _sha256_file_hex(source)


def _audio_effects_inspect(engine: Any, chain: str | None = None) -> dict[str, Any]:
    """The engine's state for effects: reachable, the pack's classes, its health, its chains; one readiness."""
    reachable = bool(engine.reachable())
    info: dict[str, Any] | None = None
    health = None
    rows: list[dict[str, Any]] = []
    if reachable:
        entry, _graph = _audio_effects_module.load_apply()
        info = {}
        for name in entry["required_classes"]:
            answer = engine.object_info(name)
            if answer is not None:
                info[name] = answer.get(name, {})
        if all(name in info for name in entry["required_classes"]):
            health = engine.pack_health()
            rows = _audio_effects_module.chain_rows(engine.chains())
    state = _audio_effects_module.readiness(reachable=reachable, object_info=info, pack_health=health, chains=rows if health else None, chain=chain)
    return {"readiness": state, "chains": rows, "local": bool(engine.is_local()) if reachable else False}


def _audio_effects_kept_for(request: AudioEffectsRequest, inspected: Mapping[str, Any], engine: Any, digest: str) -> dict[str, Any] | None:
    """The kept result for this file, chain and settings at the chain's CURRENT revision (null when none)."""
    if not request.chain:
        return None
    row = next((r for r in inspected["chains"] if r["name"] == request.chain and r["runnable"]), None)
    if row is None:
        return None
    effective, _automation = _audio_effects_effective(request, row)
    key = _audio_effects_module.render_key(revision=row["revision"], source_digest=digest, effective=effective, engine=engine.origin)
    return _audio_effects_module.stored(_audio_effects_dir(key))


def _audio_effects_effective(request: AudioEffectsRequest, row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The effective settings (loudness, ceiling and, with lanes, the automation's count and digest) and the checked
    automation document the engine is sent."""
    effective = _audio_effects_module.settings(request.loudness, request.target_lufs, row)
    automation = _audio_effects_module.automation_doc([lane.model_dump() for lane in request.automation] if request.automation else None)
    if automation:
        effective["automation"] = _audio_effects_module.automation_facts(automation)
    return effective, automation


def _audio_effects_public(job: dict[str, Any]) -> dict[str, Any]:
    out = {"ok": True, "job_id": job["job_id"], "chain": job["chain"], "status": job["status"], "progress": round(float(job["progress"]), 3), "stage": job["stage"]}
    if job["status"] == "done":
        out["result"] = job["result"]
    if job["status"] == "error":
        out["error"] = job["error"]
    return out


def _audio_effects_run(job: dict[str, Any], engine: Any, source: Path, source_info: Mapping[str, Any], digest: str) -> None:
    def progress(fraction: float, stage: str) -> None:
        job["progress"], job["stage"] = max(job["progress"], min(0.99, float(fraction))), stage
    window = job.get("window")
    cut = None
    try:
        if window:  # a preview: the engine gets only the run-up and IN -> OUT
            out_dir = _audio_effects_dir(job["key"])
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            cut = _audio_effects_module.cut_source(source, window["from"], window["seconds"], out_dir.with_name(f".{out_dir.name}.{uuid.uuid4().hex}.src.wav"), FFMPEG_PATH)
            source, source_info = cut, _audio_effects_module.probe(cut, FFMPEG_PATH)
        result = _audio_effects_module.run(source=source, source_info=source_info, source_digest=digest, chain=job["chain"], revision=job["revision"],
                                           effective=job["settings"], comfy=engine, out_dir=_audio_effects_dir(job["key"]), ffmpeg=FFMPEG_PATH,
                                           on_progress=progress, should_stop=lambda: job["stop"], automation=job.get("automation"),
                                           trim_head=window["run_up"] if window else 0.0, keep_seconds=window["keep"] if window else None)
        job["result"] = result
        job["status"], job["progress"], job["stage"] = "done", 1.0, "done"
    except _audio_effects_module.EffectsError as exc:
        if exc.code == "effects_stopped":
            job["status"], job["stage"] = "stopped", "stopped"
        else:
            job["status"], job["stage"], job["error"] = "error", "error", {"code": exc.code, "message": str(exc)}
    except Exception:  # noqa: BLE001 - the job reports a plain failure
        job["status"], job["stage"], job["error"] = "error", "error", {"code": "effects_failed", "message": "The chain could not be applied"}
    finally:
        if cut is not None:
            cut.unlink(missing_ok=True)  # the preview's own cut input, made above


def _audio_effects_start_sync(request: AudioEffectsStartRequest) -> dict[str, Any]:
    source, digest = _audio_effects_source(request)
    source_info = _audio_effects_module.check_source(source, FFMPEG_PATH)  # mono or stereo, before anything is queued
    engine = _audio_effects_engine()
    inspected = _audio_effects_inspect(engine, request.chain)
    state = inspected["readiness"]
    if not state["ready"]:
        raise _audio_effects_module.EffectsError("effects_not_ready", state["reason"] or "The engine is not ready")
    row = next(r for r in inspected["chains"] if r["name"] == request.chain)
    if row["revision"] != request.revision:
        raise _audio_effects_module.EffectsError("effects_chain_changed", f"{request.chain} changed since it was listed: the listed revision is out of date")
    effective, automation = _audio_effects_effective(request, row)
    if automation and not _audio_effects_module.pack_can_automate(engine.pack_health()):
        raise _audio_effects_module.EffectsError("effects_automation_refused", "Automation needs the VST chain pack 0.3 or later on the engine")
    window = None
    if request.preview is not None:
        start, end = round(float(request.preview.start), 3), round(min(float(request.preview.end), float(source_info["seconds"])), 3)
        if not 0.25 <= end - start <= _audio_effects_module.PREVIEW_MAX_SECONDS:
            raise _audio_effects_module.EffectsError("effects_preview_refused", f"A preview is IN to OUT inside the song, from 0.25 to {int(_audio_effects_module.PREVIEW_MAX_SECONDS)} s")
        run_up = min(_audio_effects_module.PREVIEW_RUN_UP, start)
        effective = _audio_effects_module.settings("off", None, row)
        if automation:
            effective["automation"] = _audio_effects_module.automation_facts(automation)
        effective["preview"] = {"start": start, "end": end}
        automation = _audio_effects_module.automation_window(automation, start - run_up, end - start + run_up)
        window = {"from": round(start - run_up, 3), "seconds": round(end - start + run_up, 3), "run_up": round(run_up, 3), "keep": round(end - start, 3)}
    key = _audio_effects_module.render_key(revision=row["revision"], source_digest=digest, effective=effective, engine=engine.origin)
    kept = _audio_effects_module.stored(_audio_effects_dir(key))
    if kept is not None:
        return {"ok": True, "job_id": None, "chain": request.chain, "status": "done", "progress": 1.0, "stage": "stored", "result": kept}
    with _AUDIO_EFFECTS_LOCK:
        for job in _AUDIO_EFFECTS_JOBS.values():
            if job["key"] == key and job["status"] == "running":
                return _audio_effects_public(job)
        job = {"job_id": f"fx_{uuid.uuid4().hex}", "key": key, "chain": request.chain, "revision": row["revision"], "settings": effective, "automation": automation, "window": window,
               "status": "running", "progress": 0.0, "stage": "starting", "stop": False, "result": None, "error": None, "started": time.time(), "by": _film_caller()}
        _AUDIO_EFFECTS_JOBS[job["job_id"]] = job
        for old in sorted(_AUDIO_EFFECTS_JOBS.values(), key=lambda row_: row_["started"])[:-_AUDIO_EFFECTS_KEEP]:
            if old["status"] != "running":
                _AUDIO_EFFECTS_JOBS.pop(old["job_id"], None)
    _profile_thread(_audio_effects_run, (job, engine, source, source_info, digest))
    return _audio_effects_public(job)


@router.post("/audio/effects/chains")
async def audio_effects_chains(request: AudioEffectsChainsRequest):
    """The chains the engine can run (name, description, stages, the chain's own loudness, revision, runnable and why
    not) and the engine's readiness; read from the node pack's own route, never a queue job."""
    try:
        inspected = await asyncio.to_thread(_audio_effects_inspect, _audio_effects_engine())
        return {"ok": True, **inspected}
    except Exception as exc:  # noqa: BLE001 - finite boundary
        return _audio_effects_error(exc)


def _audio_effects_engine_up() -> Any:
    engine = _audio_effects_engine()
    if not engine.reachable():
        raise _audio_effects_module.EffectsError("effects_not_ready", "The engine is not reachable")
    return engine


def _audio_effects_engine_refusal(code: int, answer: Any, fallback: str) -> Any:
    # The pack's own words for a refused chain (they never carry a path); a pack without these routes is older than 0.3.
    if code == 404 and not (isinstance(answer, Mapping) and answer.get("error")):
        return _audio_effects_module.EffectsError("effects_browser_unavailable", "The engine's VST chain pack is older than 0.3: it cannot build chains")
    message = str(answer.get("error"))[:300] if isinstance(answer, Mapping) and answer.get("error") else fallback
    return _audio_effects_module.EffectsError("effects_chain_refused" if code in (400, 404, 413, 422) else "effects_not_ready", message)


def _audio_effects_plugins_sync() -> dict[str, Any]:
    return {"ok": True, **_audio_effects_module.plugin_list(_audio_effects_engine_up().plugins())}


def _audio_effects_chain_sync(request: AudioEffectsChainRequest) -> dict[str, Any]:
    code, answer = _audio_effects_engine_up().chain(request.name)
    if code != 200:
        raise _audio_effects_engine_refusal(code, answer, "That chain could not be read")
    return {"ok": True, "chain": _audio_effects_module.chain_detail(answer)}


def _audio_effects_save_sync(request: AudioEffectsSaveRequest) -> dict[str, Any]:
    stages = []
    for n, stage in enumerate(request.stages, 1):
        kinds = [k for k in ("plugin", "builtin", "keep") if getattr(stage, k) is not None]
        if len(kinds) != 1:
            raise _audio_effects_module.EffectsError("effects_chain_refused", f"Stage {n} is one plugin, one built-in effect or one kept stage")
        if kinds == ["keep"] and request.base is None:
            raise _audio_effects_module.EffectsError("effects_chain_refused", f"Stage {n} keeps a stage, but no chain is being edited")
        stages.append(stage.model_dump(exclude_none=True))
    doc = {"name": request.name, "stages": stages, "replace": request.replace,
           **({"base": request.base.model_dump()} if request.base else {}),
           **({"description": request.description} if request.description is not None else {})}
    code, answer = _audio_effects_engine_up().save_chain(doc)
    if code != 200 or not isinstance(answer, Mapping) or answer.get("saved") != request.name:
        raise _audio_effects_engine_refusal(code, answer, "The chain could not be saved")
    row = _audio_effects_module.chain_rows({"chains": [answer.get("chain")]})
    return {"ok": True, "saved": request.name, "replaced": answer.get("replaced") is True, "chain": row[0] if row else None}


def _audio_effects_stage_knobs_sync(request: AudioEffectsStageKnobsRequest) -> dict[str, Any]:
    given = {k: v for k, v in request.model_dump().items() if v is not None}
    if not (set(given) in ({"plugin"}, {"builtin"}, {"chain", "stage"})):
        raise _audio_effects_module.EffectsError("effects_chain_refused", "Knobs are read for one plugin, one built-in effect or one stage of a chain")
    code, answer = _audio_effects_engine_up().stage_knobs(given)
    if code == 404 and not (isinstance(answer, Mapping) and answer.get("error")):
        raise _audio_effects_module.EffectsError("effects_browser_unavailable", "The engine's VST chain pack is older than 0.4: it cannot list knobs")
    if code != 200:
        raise _audio_effects_engine_refusal(code, answer, "That stage's knobs could not be read")
    return {"ok": True, **_audio_effects_module.stage_knobs(answer)}


@router.post("/audio/effects/stage/knobs")
async def audio_effects_stage_knobs(request: AudioEffectsStageKnobsRequest):
    """Every knob of one stage for the chain builder (plugin, builtin, or chain + stage of a saved chain, with its
    state applied): key, the plugin's own label, position 0..1 and text, and a table of its text per step or percent.
    The first read of a plugin loads it on the engine (seconds); the engine keeps the answer."""
    try:
        return await asyncio.to_thread(_audio_effects_stage_knobs_sync, request)
    except Exception as exc:  # noqa: BLE001
        return _audio_effects_error(exc)


@router.post("/audio/effects/plugins")
async def audio_effects_plugins(request: AudioEffectsPluginsRequest):
    """The engine's installed VST3 plugins (name, effect / instrument / unknown, vendor; never a path) and its built-in
    effects, for the chain builder. Read from the node pack's own route, never a queue job."""
    try:
        return await asyncio.to_thread(_audio_effects_plugins_sync)
    except Exception as exc:  # noqa: BLE001 - finite boundary
        return _audio_effects_error(exc)


@router.post("/audio/effects/chain")
async def audio_effects_chain(request: AudioEffectsChainRequest):
    """One saved chain's stages for the chain builder: kind, name, bypass, mix and its kept settings in words, its
    revision (a save that edits it sends that back) and whether it can be edited here."""
    try:
        return await asyncio.to_thread(_audio_effects_chain_sync, request)
    except Exception as exc:  # noqa: BLE001
        return _audio_effects_error(exc)


@router.post("/audio/effects/chain/save")
async def audio_effects_chain_save(request: AudioEffectsSaveRequest):
    """Save a chain on the engine from installed plugins by NAME, built-in effects and kept stages of the chain being
    edited (base: its name and the revision it was read at; a chain changed since is refused). A name in use needs
    replace; the engine keeps the replaced chain. Only when the artist asks."""
    try:
        return await asyncio.to_thread(_audio_effects_save_sync, request)
    except Exception as exc:  # noqa: BLE001
        return _audio_effects_error(exc)


@router.post("/audio/effects/read")
async def audio_effects_read(request: AudioEffectsRequest):
    """The engine's readiness, the chain list, the fixed contract (loudness targets, true-peak ceiling) and the kept
    result of this file for the chosen chain and settings (null when not applied yet)."""
    try:
        source, digest = await asyncio.to_thread(_audio_effects_source, request)
        try:  # the file's own length, for the automation lanes (a song need not be analysed)
            seconds = float((await asyncio.to_thread(_audio_effects_module.probe, source, FFMPEG_PATH))["seconds"])
        except Exception:  # noqa: BLE001 - the page then waits for the analysis' length
            seconds = None
        engine = _audio_effects_engine()
        inspected = await asyncio.to_thread(_audio_effects_inspect, engine, request.chain)
        kept = await asyncio.to_thread(_audio_effects_kept_for, request, inspected, engine, digest) if inspected["readiness"]["ready"] else None
        contract = _audio_effects_module.manifest()["contract"]
        return {"ok": True, "engine": {"label": _audio_effects_module.manifest()["engine_label"], "local": inspected["local"]},
                "readiness": inspected["readiness"], "chains": inspected["chains"], "result": kept, "source": {"seconds": seconds},
                "contract": {"loudness_targets": contract["loudness_targets"], "ceiling_dbtp": contract["ceiling_dbtp"], "max_channels": contract["max_channels"]}}
    except Exception as exc:  # noqa: BLE001
        return _audio_effects_error(exc)


@router.post("/audio/effects/start")
async def audio_effects_start(request: AudioEffectsStartRequest):
    """Apply a chain (by name, at the revision it was listed with) to a sound file on the local engine, or answer the
    kept result at once. Mono or stereo only; the source is never changed."""
    try:
        return await asyncio.to_thread(_audio_effects_start_sync, request)
    except Exception as exc:  # noqa: BLE001 - finite boundary
        return _audio_effects_error(exc)


@router.post("/audio/effects/status")
async def audio_effects_status(request: AudioEffectsJobRequest):
    job = _AUDIO_EFFECTS_JOBS.get(request.job_id)
    if job is None:
        return {"ok": False, "reason_code": "effects_job_unknown", "message": "No such effects job (it ended long ago or the backend restarted)."}
    return _audio_effects_public(job)


@router.post("/audio/effects/stop")
async def audio_effects_stop(request: AudioEffectsJobRequest):
    """Stop waiting for an effects job; the engine is never cancelled and nothing is kept."""
    job = _AUDIO_EFFECTS_JOBS.get(request.job_id)
    if job is None:
        return {"ok": False, "reason_code": "effects_job_unknown", "message": "No such effects job."}
    job["stop"] = True
    return _audio_effects_public(job)


def _audio_effects_result(request: AudioEffectsResultRequest) -> tuple[Path, str, Path, dict[str, Any]]:
    """The kept result the request names, and only if it was made from THIS file (the result the artist auditioned)."""
    source, digest = _audio_effects_source(request)
    folder = _audio_effects_dir(request.result_id)
    kept = _audio_effects_module.stored(folder)
    if kept is None or kept.get("source_sha256") != digest:
        raise _audio_effects_module.EffectsError("effects_missing", "That result is not kept for this file")
    return source, digest, folder, kept


def _audio_effects_sound_sync(request: AudioEffectsSoundRequest) -> dict[str, Any]:
    source, _digest, folder, kept = _audio_effects_result(request)
    if request.which == "result":
        data = _win_io.read_bytes(folder / "result.flac")
    else:  # A/B: the source as FLAC, so both sides play the same way
        scratch = folder.parent / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        target = scratch / f"source-{uuid.uuid4().hex}.flac"
        done = subprocess.run([str(FFMPEG_PATH), "-v", "error", "-y", "-i", str(source), "-vn", "-c:a", "flac", str(target)],
                              capture_output=True, timeout=600, check=False, env=_audio_effects_module.child_env())
        try:
            if done.returncode != 0:
                raise _audio_effects_module.EffectsError("effects_decode_failed", "The sound file could not be read")
            data = target.read_bytes()
        finally:
            target.unlink(missing_ok=True)
    return {"ok": True, "mime": "audio/flac", "which": request.which, "result_id": kept["result_id"], "data_b64": base64.b64encode(data).decode("ascii")}


@router.post("/audio/effects/sound")
async def audio_effects_sound(request: AudioEffectsSoundRequest):
    """The kept result (or, for A/B, the source) as FLAC (base64) for listening; never a path."""
    try:
        return await asyncio.to_thread(_audio_effects_sound_sync, request)
    except Exception as exc:  # noqa: BLE001
        return _audio_effects_error(exc)


def _audio_effects_to_media_sync(request: AudioEffectsToMediaRequest) -> dict[str, Any]:
    source, _digest, folder, kept = _audio_effects_result(request)
    directory = _project_reference_directory(request.project_ref)
    # A generated result: in the project's output folder, Effects/, where Media lists it as a sound. The song is named in
    # the file, not as a folder of its own: Media reads folders two levels below an approved root (root/output/Effects).
    target = _project_output_dir(directory, request.project_ref.project_id, create=True) / "Effects"
    target.mkdir(parents=True, exist_ok=True)
    data = _win_io.read_bytes(folder / "result.flac")
    chain = kept["chain"]
    song = _voice_runner_module.safe_name(source.stem, 48) or "song"
    # The project naming rule, "<rule> · <song> · <chain>.flac"; the same bytes added again keep their file.
    out = next((p for p in sorted(target.glob(f"* · {song} · {chain}.flac")) if p.is_file() and _win_io.read_bytes(p) == data), None)
    if out is None:
        rule_stem = _project_result_name(directory, target, _voice_project_name(directory, request.project_ref.project_id), "audio", "")
        out = target / f"{rule_stem} · {song} · {chain}.flac"
        temporary = out.with_name(f".{out.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_bytes(data)
        _win_io.replace(temporary, out)
    try:
        film_events.media_changed(f"film_owner:{request.project_ref.project_id}")
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True, "folder": target.name, "added": {"name": out.name, "path": str(out), "chain": chain, "result_id": kept["result_id"],
                                                         "item_id": "file:" + hashlib.sha256(data).hexdigest()}}


@router.post("/audio/effects/to-media")
async def audio_effects_to_media(request: AudioEffectsToMediaRequest):
    """Add the auditioned result to Media: copied into the project's output folder (Effects/, the song in its name)."""
    try:
        return await asyncio.to_thread(_audio_effects_to_media_sync, request)
    except Exception as exc:  # noqa: BLE001
        return _audio_effects_error(exc)
