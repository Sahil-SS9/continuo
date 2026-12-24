from __future__ import annotations

# --- Generation jobs of a clip's own place ---------------------------------------------------------------------------
#
# A generation request made for a bound clip records its binding (project, timeline, clip, place, revision, source
# take) by job id: /projects/timeline/place-job/bind, the same for the artist's hand and Hermes. The job layer reports
# the finished job's result by job id (_timeline_place_job_finished); the result then joins exactly that place through
# ops_place.accept and one timeline write with expected_revision (retried at most _PLACE_JOB_TRIES times on
# timeline_conflict), never selected, never matched by file name or order. A late result (clip deleted, split, bound
# again) is refused with its code and kept in the job record; the take stays in the Video shot's list as the Video
# page lists it. The job record is written before the timeline (job end first), the attachment after it, so a crash in
# between leaves a finished job that a read shows (place_jobs) without writing and /place-job/reconcile attaches once.

_PLACE_JOB_TRIES = 3


class TimelinePlaceJobBindRequest(_ProjectRequest):
    project_ref: ProjectReference
    expected_revision: int = Field(ge=0)
    clip: str = Field(min_length=1, max_length=64)
    timeline: str | None = Field(default=None, min_length=1, max_length=64)
    job_id: str = Field(min_length=1, max_length=64)
    by: Literal["artist", "hermes"] = "hermes"


class TimelineReplaceTakeRequest(_ProjectRequest):
    project_ref: ProjectReference
    expected_revision: int = Field(ge=0)
    clip: str = Field(min_length=1, max_length=64)
    timeline: str | None = Field(default=None, min_length=1, max_length=64)
    job_id: str | None = Field(default=None, min_length=1, max_length=64)
    by: Literal["artist", "hermes"] = "hermes"


class TimelinePlaceJobReconcileRequest(_ProjectRequest):
    project_ref: ProjectReference
    job_id: str | None = Field(default=None, min_length=1, max_length=64)


def _timeline_place_jobs_public(store: Any, directory: str, project_id: str) -> list[dict[str, Any]] | None:
    """The read answer's place_jobs (None when the project has no place job): read only."""
    ledger = store.read_place_jobs(directory, project_id=project_id)
    if not ledger["jobs"]:
        return None
    jobs = _timeline_module("place_jobs")
    return [jobs.public(entry) for entry in ledger["jobs"]]


def _timeline_place_job_bind(store: Any, directory: str, project_id: str, request: TimelinePlaceJobBindRequest, by: str) -> dict[str, Any]:
    place, jobs = _timeline_module("ops_place"), _timeline_module("place_jobs")
    revision, state = _timeline_current(store, directory, project_id)
    if request.expected_revision != revision:
        raise studio_core.ProjectError("timeline_conflict", f"the timeline is at revision {revision}")
    state = _timeline_shot_link(state, store, directory, project_id)
    args = {"clip": request.clip, **({"timeline": request.timeline} if request.timeline is not None else {})}
    binding = place.binding(state, args, project_id=project_id, revision=revision)
    for _attempt in range(_PLACE_JOB_TRIES):
        ledger = store.read_place_jobs(directory, project_id=project_id)
        after, entry = jobs.register(ledger, request.job_id, binding, by)
        if after is ledger:
            return {"binding": binding, "job": jobs.public(entry)}
        try:
            store.write_place_jobs(directory, project_id=project_id, expected_revision=ledger["revision"], ledger=after)
        except studio_core.ProjectError as exc:
            if exc.code == "place_jobs_conflict":
                continue
            raise
        return {"binding": binding, "job": jobs.public(entry)}
    raise studio_core.ProjectError("place_jobs_conflict", "the place jobs kept changing")


def _timeline_place_job_save(store: Any, directory: str, project_id: str, change: Any) -> dict[str, Any]:
    """Read the ledger, apply ``change`` (ledger -> new ledger), write it with its revision; retried on a race."""
    for _attempt in range(_PLACE_JOB_TRIES):
        ledger = store.read_place_jobs(directory, project_id=project_id)
        after = change(ledger)
        if after is ledger:
            return ledger
        try:
            return store.write_place_jobs(directory, project_id=project_id, expected_revision=ledger["revision"], ledger=after)
        except studio_core.ProjectError as exc:
            if exc.code != "place_jobs_conflict":
                raise
    raise studio_core.ProjectError("place_jobs_conflict", "the place jobs kept changing")


def _timeline_place_job_landed(store: Any, directory: str, project_id: str, entry: dict[str, Any]) -> Any:
    """F2: the revision a finished job's recorded attach landed in, "unknown" when that revision is no longer kept but
    the timeline went past it, or None (never written: no intent, or that revision is another edit / not there yet)."""
    jobs, place = _timeline_module("place_jobs"), _timeline_module("ops_place")
    target = entry.get(jobs.INTENT_KEY)
    if target is None:
        return None
    try:
        kept = store.read_timeline_revision(directory, project_id=project_id, revision=target)
    except studio_core.ProjectError as exc:
        if exc.code != "revision_unknown":
            raise
        current = store.read_timeline(directory, project_id=project_id)
        return "unknown" if current["revision"] >= target else None
    slot = next((s for s in kept["state"]["slots"] if s["id"] == entry["binding"]["place"]), None)
    if kept.get("reason") == jobs.attach_reason(entry) and slot is not None and entry["result"] in slot["takes"]:
        return target
    return None


def _place_ref_sha256(project_id: str, ref: str, image_job: Any) -> str | None:
    """The sha256 of the file behind one alternative, from what was recorded when it was made: footage names it in its
    ref, a picture in its artifact (artifact_sha256 = the PNG's bytes), a ledger take in its row (Contract 3
    published_file_sha256, Contract 4 provider_output_identity_json.sha256). Only a take without a recorded hash (a
    project take with no ledger row) is hashed, once per file version per process (_take_sha256). None = unknown."""
    kind = _timeline_module("ops_place").ref_kind(ref)
    try:
        if kind == "media":
            return ref[len("file:"):]
        if kind == "picture":
            job, _path = image_job(ref)
            digest = (job.get("artifact") or {}).get("artifact_sha256") if job.get("state") == "published" else None
            return digest if type(digest) is str and len(digest) == 64 else None
        if kind != "take":
            return None
        try:
            row = _read_ledger_row(ref)
        except Exception:  # noqa: BLE001 - no ledger row (a project take) or no ledger: the file is looked at below
            row = None
        if row is not None and getattr(row, "state", None) == "ready":
            recorded = getattr(row, "published_file_sha256", None) if getattr(row, "row_contract", None) == 3 else \
                (json.loads(getattr(row, "provider_output_identity_json", None) or "{}") or {}).get("sha256")
            if type(recorded) is str and len(recorded) == 64:
                return recorded
        path = getattr(_shoot_take(ref, project_id), "published_path", None)
        return _take_sha256(Path(path)) if path and Path(path).is_file() else None
    except Exception:  # noqa: BLE001 - an unreadable alternative is no duplicate
        return None


def _place_same_bytes(project_id: str) -> Any:
    """accept's same_bytes for one attach: each ref's hash looked up at most once; the image lookup made on first use."""
    hashes: dict[str, str | None] = {}
    image: list[Any] = []

    def image_job(ref: str) -> Any:
        if not image:
            image.append(_timeline_lookups(project_id)["image_job"])
        return image[0](ref)

    def digest(ref: str) -> str | None:
        if ref not in hashes:
            hashes[ref] = _place_ref_sha256(project_id, ref, image_job)
        return hashes[ref]

    def same_bytes(ref: str, alternatives: list[str]) -> str | None:
        mine = digest(ref)
        return None if mine is None else next((alt for alt in alternatives if alt != ref and digest(alt) == mine), None)
    return same_bytes


def _timeline_place_job_attach(store: Any, directory: str, project_id: str, job_id: str) -> dict[str, Any]:
    """A finished job's result joins its place once (accept + one timeline write with expected_revision), or the job is
    refused with the code accept or the write boundary answers. Settled jobs answer as they are."""
    place, jobs = _timeline_module("ops_place"), _timeline_module("place_jobs")
    TimelineError = _timeline_module("schema").TimelineError
    for _attempt in range(_PLACE_JOB_TRIES):
        entry = jobs.entry_of(store.read_place_jobs(directory, project_id=project_id), job_id)
        if entry["status"] != "finished":
            return {"job": jobs.public(entry)}
        landed = _timeline_place_job_landed(store, directory, project_id, entry)
        if landed is not None:  # written before, the record update was lost; never added a second time
            if landed == "unknown":
                refusal = TimelineError("attach_unknown", f"{job_id}: whether its attach landed in revision {entry[jobs.INTENT_KEY]} is no longer kept")
                saved = _timeline_place_job_save(store, directory, project_id, lambda l: jobs.settle(l, job_id, refusal=refusal))
            else:
                saved = _timeline_place_job_save(store, directory, project_id, lambda l: jobs.settle(l, job_id, revision=landed))
            return {"job": jobs.public(jobs.entry_of(saved, job_id))}
        revision, before = _timeline_current(store, directory, project_id)
        before = _timeline_shot_link(before, store, directory, project_id)
        try:
            after, result = place.accept(before, entry["binding"], entry["result"], project_id=project_id,
                                         same_bytes=_place_same_bytes(project_id))
            if result["added"]:
                _timeline_write_check(store, directory, project_id, before, after)
        except (TimelineError, studio_core.ProjectError) as exc:
            if getattr(exc, "code", None) not in {"place_gone", "place_changed", "locked", "too_many_alternatives", "source_offline",
                                                   "source_mismatch", "unverified_ref", "wrong_project", "invalid_binding",
                                                   jobs.DUPLICATE_CODE}:
                raise
            refusal = exc if isinstance(exc, TimelineError) else TimelineError(exc.code, str(exc))
            saved = _timeline_place_job_save(store, directory, project_id, lambda l: jobs.settle(l, job_id, refusal=refusal))
            return {"job": jobs.public(jobs.entry_of(saved, job_id))}
        landed = revision
        if result["added"]:
            by = entry["by"]
            label = _timeline_module("words").label_for([{"op": "add_alternative"}], by)
            # The revision this write makes is recorded first, so a lost record update is recognised later.
            _timeline_place_job_save(store, directory, project_id, lambda l: jobs.intend(l, job_id, revision + 1))
            try:
                written = store.write_timeline(directory, project_id=project_id, expected_revision=revision, state=after, label=label, by=by,
                                               reason=jobs.attach_reason(entry))
            except studio_core.ProjectError as exc:
                if exc.code == "timeline_conflict":
                    continue
                raise
            landed = written["revision"]
            film_events.timeline_changed(project_id, landed, by)
        saved = _timeline_place_job_save(store, directory, project_id, lambda l: jobs.settle(l, job_id, revision=landed))
        return {"job": jobs.public(jobs.entry_of(saved, job_id))}
    raise studio_core.ProjectError("timeline_conflict", f"the timeline kept changing; {job_id} stays finished for reconcile")


def _timeline_place_job_finished(project_id: str, job_id: str, ref: str) -> dict[str, Any]:
    """The job layer's hook: ``job_id`` finished with result ``ref``. The job record first, then the attachment."""
    directory = _project_reference_directory(ProjectReference(project_id=project_id))
    store = _project_store_factory()
    jobs = _timeline_module("place_jobs")
    try:
        saved = _timeline_place_job_save(store, directory, project_id, lambda l: jobs.finish(l, job_id, ref)[0])
    except _timeline_module("schema").TimelineError as exc:
        raise studio_core.ProjectError(exc.code, str(exc)) from exc
    entry = jobs.entry_of(saved, job_id)
    if entry["status"] != "finished":
        return {"job": jobs.public(entry)}
    return _timeline_place_job_attach(store, directory, project_id, job_id)


def _timeline_replace_context(state: dict[str, Any], args: dict[str, Any], project_id: str, revision: int) -> dict[str, Any]:
    """What a generator needs to make another take for exactly this clip occurrence (CUT-129)."""
    place, ops, schema = _timeline_module("ops_place"), _timeline_module("ops"), _timeline_module("schema")
    binding = place.binding(state, args, project_id=project_id, revision=revision)
    timeline = ops._timeline(state, args)
    track, _index, item = ops._picture(timeline, args["clip"])
    clips = [i for i in track["items"] if i["type"] == "clip"]
    at = clips.index(item)
    used = schema.clip_source_frames(item, timeline["rate"])
    slot = next(s for s in state["slots"] if s["id"] == binding["place"])
    retime = item.get("retime")
    return {**binding, "kind": item["source"]["kind"], "source_in_frame": item["source_in_frame"], "source_frames": used,
            "source_out_frame": item["source_in_frame"] + used, "duration_frames": item["duration_frames"],
            "source_rate": copy.deepcopy(item["source_rate"]), "timeline_rate": copy.deepcopy(timeline["rate"]),
            "media_frames": item["media_info"]["frames"], "previous_clip": clips[at - 1]["id"] if at > 0 else None,
            "next_clip": clips[at + 1]["id"] if at + 1 < len(clips) else None, "alternatives": list(slot["takes"]), "selected": slot["selected"],
            # Direction and speed of the clip (a reversed clip shows source_out_frame - 1 first; a curve is the speed).
            "retime": copy.deepcopy(retime), "reverse": bool((retime or {}).get("reverse")),
            "speed": copy.deepcopy((retime or {}).get("speed") or {"num": 1, "den": 1}), "speed_curve": copy.deepcopy((retime or {}).get("curve"))}


def _timeline_replace_take(store: Any, directory: str, project_id: str, request: TimelineReplaceTakeRequest, by: str,
                           job_request: dict[str, Any] | None = None, refuse_locked: bool = False,
                           submitting: str | None = None) -> dict[str, Any]:
    """CUT-129 replace_take: bind the clip's own place when it has none (one revision, the apply route's checks), answer
    the generator context, and with job_id register the pending job binding. Nothing visible changes, nothing is chosen."""
    place, jobs = _timeline_module("ops_place"), _timeline_module("place_jobs")
    revision, state = _timeline_current(store, directory, project_id)
    if request.expected_revision != revision:  # a stale revision is answered first
        raise studio_core.ProjectError("timeline_conflict", f"the timeline is at revision {revision}")
    if request.job_id is not None and place.ref_kind(request.job_id) not in ("take", "picture"):
        raise studio_core.ProjectError("invalid_op", "job_id must be the take or picture id of the generation job")
    state = _timeline_shot_link(state, store, directory, project_id)
    args = {"clip": request.clip, **({"timeline": request.timeline} if request.timeline is not None else {})}
    if refuse_locked:  # a take for a place is not started for a clip whose lane is locked
        ops_module = _timeline_module("ops")
        track, _index, _item = ops_module._picture(ops_module._timeline(state, args), request.clip)
        if track["locked"]:
            raise _timeline_module("schema").TimelineError("locked", f"the lane of {request.clip} is locked")
    op = {"op": "bind_place", **args}
    reserved = _timeline_reserved_places(store, directory, project_id, state)
    ops = _timeline_enrich([op], project_id, state, reserved)
    after, results = _timeline_module("ops").apply_ops(state, ops, reserved_places=reserved)
    bound = {"place": results[0]["place"], "created": results[0]["created"]}
    if request.job_id is not None:  # the job registration is checked before anything is written
        prospective = _timeline_replace_context(after, args, project_id, revision + 1 if results[0]["created"] else revision)
        jobs.register(store.read_place_jobs(directory, project_id=project_id), request.job_id,
                      {k: prospective[k] for k in ("project_id", "timeline", "clip", "place", "revision", "source_ref")}, by, job_request)
    if results[0]["created"]:
        after = _timeline_shot_link(after, store, directory, project_id)
        _timeline_write_check(store, directory, project_id, state, after)
        label = _timeline_module("words").label_for(ops, by)
        written = store.write_timeline(directory, project_id=project_id, expected_revision=revision, state=after, label=label, by=by,
                                       reason="Replace take: the clip's own alternatives")
        film_events.timeline_changed(project_id, written["revision"], by)
        revision, state = written["revision"], after
    context = _timeline_replace_context(state, args, project_id, revision)
    answer: dict[str, Any] = {"revision": revision, "bound": bound, "context": context}
    if request.job_id is not None:
        binding = {k: context[k] for k in ("project_id", "timeline", "clip", "place", "revision", "source_ref")}
        saved = _timeline_place_job_save(store, directory, project_id,
                                         lambda l: jobs.register(l, request.job_id, binding, by, job_request, submitting)[0])
        answer["job"] = jobs.public(jobs.entry_of(saved, request.job_id))
    return answer


# --- the real completion paths (CUT-129) ------------------------------------------------------------------------------
# A Video take's job id and an Image picture's job id are the result's own ref. Where a job is seen finished:
# * Video: the /poll route (generation/lifecycle_1.py) answers each receipt; its status "ready" means the take is
#   published (Contract 3 after the Comfy publisher, Contract 4 after the private operation). poll calls
#   _timeline_place_jobs_after_shoot(result) right after _announce_shoot_job.
# * Image: every Image route that moves a producer job reports the change through _announce_image_jobs
#   (shared/events_1.py), the one funnel for "published"; it calls _timeline_place_jobs_after_image(changes, scope).
# Neither hook ever fails its route; a missed completion stays pending and reconcile finds it (the job's take resolves).

def _timeline_place_jobs_published(project_id: Any, job_id: Any) -> dict[str, Any] | None:
    """A job of this project is published: a pending place job of that id finishes with its own result. Answers the
    place job as a read shows it (None when the job is no place job)."""
    if type(project_id) is not str or not project_id or type(job_id) is not str:
        return None
    directory = _project_reference_directory(ProjectReference(project_id=project_id))
    ledger = _project_store_factory().read_place_jobs(directory, project_id=project_id)
    entry = next((e for e in ledger["jobs"] if e["job_id"] == job_id), None)
    if entry is not None and entry["status"] in ("pending", "finished"):
        return _timeline_place_job_finished(project_id, job_id, job_id)["job"]
    return None if entry is None else _timeline_module("place_jobs").public(entry)


def _place_job_read(project_id: Any, job_id: Any) -> dict[str, Any] | None:
    """Read only: the place job of ``job_id`` as place_jobs lists it, or None (no place job, no readable ledger)."""
    try:
        directory = _project_reference_directory(ProjectReference(project_id=project_id))
        return _place_job_of(_project_store_factory(), directory, project_id, job_id)
    except Exception:  # noqa: BLE001 - a status answer never fails for the place ledger
        return None


def _image_status_links(job_id: str, owner_scope: Any) -> dict[str, Any]:
    """The Image status answer's links: the Video shot the picture was made for and its place job (read only; the place
    job shows the attach once the hook ran, which an Image route does not wait for)."""
    shot = _image_job_shot(job_id)
    place_job = _place_job_read(owner_scope[len("film_owner:"):], job_id) if type(owner_scope) is str and \
        owner_scope.startswith("film_owner:") and owner_scope != "film_owner:scratch" else None
    return {**({"shot_id": shot} if shot else {}), **({"place_job": place_job} if place_job is not None else {})}


def _timeline_place_jobs_after_shoot(result: Any) -> dict[str, Any] | None:
    """Answers the take's place job after the hook (None when it is no place job); the poll answer carries it."""
    try:
        details = result.get("details") if isinstance(result, dict) else None
        status = details.get("status") if isinstance(details, dict) else None
        if (status != "ready" and status not in _PLACE_VIDEO_ENDED) or type(details.get("id")) is not str:
            return None
        project_id = details.get("project_id")
        if not project_id:  # a Contract-3 receipt names no project: the ledger row does
            row = _read_ledger_row(details["id"])
            project_id = getattr(row, "project_id", None) or (getattr(row, "request", None) or {}).get("project_id")
        with _TIMELINE_PLACE_JOB_LOCK:  # one attach at a time per process, as the Image hook
            if status == "ready":
                return _timeline_place_jobs_published(project_id, details["id"])
            _place_job_ended(project_id, details["id"], _PLACE_VIDEO_ENDED[status],  # ended without a result
                             f"the take ended {status}: {result.get('reason_code') or status}")
            return _place_job_read(project_id, details["id"])
    except Exception:  # noqa: BLE001 - a place job never fails the Video page's poll; reconcile catches it up
        return None


# _announce_image_jobs is called inside async Image routes; the attach (store reads, a timeline
# write) runs off the event loop in the default executor, one at a time per process (_TIMELINE_PLACE_JOB_LOCK), so
# repeated reports of one publication still attach once. Called without a running loop (a worker thread, a test) it
# runs in place. Futures stay in _TIMELINE_PLACE_JOB_PENDING until done (tests and shutdown can await them).
_TIMELINE_PLACE_JOB_LOCK = __import__("threading").Lock()
_TIMELINE_PLACE_JOB_PENDING: set[Any] = set()


def _timeline_place_jobs_after_image(changes: Any, owner_scope: Any) -> None:
    try:
        if type(owner_scope) is not str or not owner_scope.startswith("film_owner:") or owner_scope == "film_owner:scratch":
            return
        project_id = owner_scope[len("film_owner:"):]
        published = [(job_id, after) for job_id, _before, after in changes or () if after == "published" or after in _PLACE_IMAGE_ENDED]
        if not published:
            return

        def work() -> None:
            with _TIMELINE_PLACE_JOB_LOCK:
                for job_id, after in published:
                    try:
                        if after == "published":
                            _timeline_place_jobs_published(project_id, job_id)
                        else:  # ended without a result
                            _place_job_ended(project_id, job_id, _PLACE_IMAGE_ENDED[after], f"the picture job ended {after}")
                    except Exception:  # noqa: BLE001 - the next job still gets its turn; reconcile catches this one up
                        continue

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            work()
            return
        future = loop.run_in_executor(None, contextvars.copy_context().run, work)  # in this request's profile
        _TIMELINE_PLACE_JOB_PENDING.add(future)
        future.add_done_callback(_TIMELINE_PLACE_JOB_PENDING.discard)
    except Exception:  # noqa: BLE001 - a place job never fails an Image route
        pass


def _timeline_place_jobs_unlocked(store: Any, directory: str, project_id: str) -> None:
    """Reconcile: a result refused because its clip's lane was locked is finished again once that lane is unlocked."""
    jobs = _timeline_module("place_jobs")
    waiting = [e for e in store.read_place_jobs(directory, project_id=project_id)["jobs"]
               if e["status"] == "refused" and (e["outcome"] or {}).get("code") == "locked"]
    if not waiting:
        return
    _revision, state = _timeline_current(store, directory, project_id)
    for entry in waiting:
        timeline = next((t for t in state["timelines"] if t["id"] == entry["binding"]["timeline"]), None)
        track = next((tr for tr in (timeline or {}).get("tracks") or () if any(i["id"] == entry["binding"]["clip"] for i in tr.get("items") or ())), None)
        if track is not None and track["locked"]:
            continue  # still locked: nothing written
        _timeline_place_job_save(store, directory, project_id, lambda l, j=entry["job_id"]: jobs.reopen(l, j))


def _timeline_place_jobs_catch_up(store: Any, directory: str, project_id: str) -> None:
    """Reconcile: a pending job whose own take or picture is now published (the hook missed it) is finished."""
    jobs = _timeline_module("place_jobs")
    resolver = _timeline_module("resolver")
    lookups = None
    for entry in store.read_place_jobs(directory, project_id=project_id)["jobs"]:
        if entry["status"] != "pending":
            continue
        if lookups is None:
            lookups = _timeline_lookups(project_id)
            lookups.pop("music_file", None)
        if resolver.resolve_ref(entry["job_id"], **lookups)["status"] == "online":
            _timeline_place_job_save(store, directory, project_id, lambda l, j=entry["job_id"]: jobs.finish(l, j, j)[0])


@project_router.post("/projects/timeline/replace-take")
async def projects_timeline_replace_take(request: TimelineReplaceTakeRequest) -> dict[str, Any]:
    try:
        directory = _project_reference_directory(request.project_ref)
        by = _caller_by(request.by)
        return await asyncio.to_thread(_timeline_replace_take, _project_store_factory(), directory, request.project_ref.project_id, request, by)
    except (studio_core.ProjectError, ValueError) as exc:
        return _timeline_error(exc)


@project_router.post("/projects/timeline/place-job/bind")
async def projects_timeline_place_job_bind(request: TimelinePlaceJobBindRequest) -> dict[str, Any]:
    try:
        directory = _project_reference_directory(request.project_ref)
        project_id = request.project_ref.project_id
        by = _caller_by(request.by)
        return await asyncio.to_thread(_timeline_place_job_bind, _project_store_factory(), directory, project_id, request, by)
    except (studio_core.ProjectError, ValueError) as exc:
        return _timeline_error(exc)


@project_router.post("/projects/timeline/place-job/reconcile")
async def projects_timeline_place_job_reconcile(request: TimelinePlaceJobReconcileRequest) -> dict[str, Any]:
    """The explicit recovery step: every finished job not yet attached (or the one named) is attached or refused."""
    try:
        directory = _project_reference_directory(request.project_ref)
        project_id = request.project_ref.project_id
        store = _project_store_factory()
        await asyncio.to_thread(_place_submit_orphans, store, directory, project_id)  # a submit that never made its job
        await asyncio.to_thread(_place_jobs_ended_catch_up, store, directory, project_id)  # ended without a result
        await asyncio.to_thread(_timeline_place_jobs_catch_up, store, directory, project_id)
        await asyncio.to_thread(_timeline_place_jobs_unlocked, store, directory, project_id)
        ledger = await asyncio.to_thread(store.read_place_jobs, directory, project_id=project_id)
        open_jobs = [e["job_id"] for e in ledger["jobs"] if e["status"] == "finished" and request.job_id in (None, e["job_id"])]
        if request.job_id is not None and not any(e["job_id"] == request.job_id for e in ledger["jobs"]):
            raise studio_core.ProjectError("job_unknown", f"{request.job_id[:80]} is not a job of a place of this project")
        done = [(await asyncio.to_thread(_timeline_place_job_attach, store, directory, project_id, job_id))["job"] for job_id in open_jobs]
        return {"jobs": done}
    except (studio_core.ProjectError, ValueError) as exc:
        return _timeline_error(exc)
