from __future__ import annotations

import copy


# --- Timeline (studio.timeline/1): read, write, apply verbs, revisions, refs ----------
#
# One document per project, state/timeline.json, through ProjectStore's timeline
# methods. Every edit, the artist's and Hermes', goes through the same algebra
# (dashboard/timeline/ops.py, twin of src/timeline/ops) and lands in the same revision
# history, labelled by who made it. apply answers with ids, changed items and the refs
# it newly placed, never with the whole document; dry_run validates and answers without
# writing. Errors are {code, message, retryable, next}. No route returns a file path.
# A landed write or apply announces timeline.changed {project_id, revision, by} once
# (film_events); a dry run or a refused write announces nothing.

_TIMELINE_LABEL_MAX = 120
_TIMELINE_REASON_MAX = 200  # document.REASON_MAX (lane w8-agent: why, kept in the revision)


class TimelineReadRequest(_ProjectRequest):
    project_ref: ProjectReference
    resolve: bool = False
    # Lane w8-agent: "summary" answers ids, kinds, labels and frames only (document.summary_of);
    # "full" (default) is the answer of before, byte for byte.
    # Lane w23-bins (CUT-180): "cuts" answers Media's facts of every cut (timeline/nest.py cuts_list).
    detail: Literal["full", "summary", "cuts"] = "full"


class TimelineWriteRequest(_ProjectRequest):
    project_ref: ProjectReference
    expected_revision: int = Field(ge=0)
    state: dict[str, Any]
    label: str = Field(default="", max_length=_TIMELINE_LABEL_MAX)
    by: Literal["artist", "hermes"] = "artist"
    reason: str = Field(default="", max_length=_TIMELINE_REASON_MAX)


class TimelineApplyRequest(_ProjectRequest):
    project_ref: ProjectReference
    expected_revision: int = Field(ge=0)
    ops: list[dict[str, Any]] = Field(min_length=1, max_length=500)
    label: str = Field(default="", max_length=_TIMELINE_LABEL_MAX)
    by: Literal["artist", "hermes"] = "hermes"
    dry_run: bool = False
    reason: str = Field(default="", max_length=_TIMELINE_REASON_MAX)
    # Lane w8-agent item 4: a retry with the same id and ops answers the kept answer (replayed).
    request_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class TimelineRevisionsRequest(_ProjectRequest):
    project_ref: ProjectReference
    revision: int | None = Field(default=None, ge=1)


class TimelineRefsRequest(_ProjectRequest):
    project_ref: ProjectReference
    resolve: bool = False


def _timeline_module(name: str) -> Any:
    studio_core.ProjectStore._timeline_document()
    return importlib.import_module(f"{studio_core.ProjectStore._TIMELINE_PACKAGE}.{name}")


def _timeline_error(exc: BaseException) -> dict[str, Any]:
    document = _timeline_module("document")
    code = getattr(exc, "code", None)
    if type(code) is not str or code not in document.ERRORS:
        code = "timeline_unavailable"
    message = str(exc) if isinstance(exc, ValueError) and code not in {"timeline_unavailable"} else "Timeline is unavailable"
    # A swap the kernel refuses carries its bounds (exc.choice); error_body keeps them only in the exact shape.
    return {"error": document.error_body(code, message, getattr(exc, "op_index", None), getattr(exc, "choice", None))}


def _timeline_lookups(project_id: str) -> dict[str, Any]:
    """Read-only lookups for the resolver: one ledger row by id, never a listing."""

    def image_job(ref: str) -> Any:
        scope = f"film_owner:{project_id}"
        with _IMAGE_FILM_ROOT_LOCK:
            root = _image_producer_root(scope)
            handoff = _image_operations_handoff(root, scope)
            jobs = handoff.producer_jobs()
            states = handoff.image_states()
            _collector, reader = handoff.result_services()
        job = _image_job_in_scope(jobs, states, ref)  # issue #44: a set-aside job is named as such to its own project only
        states.require_owned(((job.get("request_snapshot") or {}).get("context_basis") or {}).get("context_id"))
        digest = (job.get("artifact") or {}).get("artifact_sha256")
        materials = getattr(reader, "materials_root", None)
        path = Path(materials) / f"{digest}.png" if materials is not None and type(digest) is str else None
        return job, path

    return {
        "project_id": project_id,
        "video_job": lambda ref: _shoot_take(ref, project_id),  # lane p8-cut: the project's own takes (CUT-104)
        "music_file": _timeline_music_file,
        "image_job": image_job,
        "probe": lambda path: _timeline_module("resolver").ffprobe_facts(path, ffprobe=FFPROBE_PATH),
        # The artist's footage (file:<sha256>): projects/timeline_footage_1.py, loaded after this unit.
        "footage": _timeline_song_or_footage(_timeline_footage_lookup(project_id)),
    }


_TIMELINE_SONG_FACTS: dict[str, dict[str, Any]] = {}


def _timeline_song_or_footage(footage: Any) -> Any:
    """Lane w11-cut item 1 (M-99): the song is a sound clip file:<sha256> on the music-role track. A file of the
    project's folders resolves as footage; a song Music analysed (placed with place_music) resolves to the analysis
    cache's playback WAV of that very recording (named by its sha256), probed once per process."""

    def locate(ref: str) -> tuple[Path, dict[str, Any]]:
        try:
            return footage(ref)
        except Exception:
            proxy = _timeline_music_file(ref[5:]) if ref.startswith("file:") else None
            if proxy is None:
                raise
            if ref not in _TIMELINE_SONG_FACTS:
                facts = _timeline_module("footage").probe_audio(proxy, ffprobe=FFPROBE_PATH)
                _TIMELINE_SONG_FACTS[ref] = {**facts, "name": "Song"}
            return proxy, _TIMELINE_SONG_FACTS[ref]

    return locate


def _timeline_music_file(track_sha256: str) -> Path | None:
    """The pinned song's playback file: the Music analysis cache's WAV proxy, named by the
    recording's sha256 (routes/music/cache_1.py). The engine itself is not loaded."""
    base = _local_data.records_base()
    proxy = state_root(Path(base) / "hermes") / "analysis" / f"{track_sha256}.wav"
    return proxy if proxy.is_file() and proxy.stat().st_size >= 44 else None


def _timeline_music_refs(state: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for timeline in state.get("timelines") or ():
        for track in timeline.get("tracks") or ():
            music = track.get("music") if track.get("kind") == "music" else None
            sha = music.get("track_sha256") if isinstance(music, dict) else None
            if isinstance(sha, str) and sha not in found:
                found.append(sha)
    return found


def _timeline_facts(state: dict[str, Any], project_id: str) -> dict[str, dict[str, Any]]:
    """Every source of every timeline (clips, then music lanes), resolved once, with private paths."""
    document, resolver = _timeline_module("document"), _timeline_module("resolver")
    lookups = _timeline_lookups(project_id)
    music_file = lookups.pop("music_file", None)
    facts = resolver.resolve_refs(document.refs_of(state), **lookups)
    for sha in _timeline_music_refs(state):
        facts.setdefault(sha, resolver.resolve_music(sha, music_file=music_file))
    return facts


def _timeline_sources(state: dict[str, Any], project_id: str) -> list[dict[str, Any]]:
    resolver = _timeline_module("resolver")
    return [resolver.public(fact) for fact in _timeline_facts(state, project_id).values()]


def _timeline_sound_info(fact: dict[str, Any], rate: dict[str, int], index: int) -> tuple[dict[str, Any], dict[str, int]]:
    """(media_info, source_rate) of a sound clip from a resolved source: a sound file is read at the
    timeline rate (whole frames of its samples); a take or a video with sound at its own rate."""
    audio = fact.get("audio")
    if audio:
        frames = _timeline_module("footage").audio_frames(audio, rate)
        return {"frames": frames, "sample_rate": audio.get("sample_rate"), "channels": audio.get("channels")}, dict(rate)
    info = fact.get("media_info") or {}
    if not info.get("frames") or not info.get("has_audio") or fact.get("source_rate") is None:
        error = studio_core.ProjectError("no_sound", f"ops[{index}]: {fact['ref']} has no sound")
        error.op_index = index
        raise error
    return {"frames": info["frames"], "sample_rate": None, "channels": None}, fact["source_rate"]


def _timeline_rate_of(state: dict[str, Any] | None, op: dict[str, Any]) -> dict[str, int]:
    wanted = op.get("timeline", (state or {}).get("active"))
    for timeline in (state or {}).get("timelines") or ():
        if timeline.get("id") == wanted:
            return timeline["rate"]
    return {"num": 24, "den": 1}


_TIMELINE_PLACE_VERBS = ("bind_place", "add_alternative")


def _timeline_place_refusal(code: str, index: int, message: str) -> Exception:
    error = studio_core.ProjectError(code, f"ops[{index}]: {message}")
    error.op_index = index
    return error


def _timeline_place_check(op: dict[str, Any], index: int, current: dict[str, Any], resolver: Any, lookups: dict[str, Any]) -> dict[str, Any]:
    """What joins a clip's own alternatives (bind_place: the clip's original, add_alternative: the ref) or
    plays on them (swap_take on a place) is resolved here inside this project, never taken from the caller: an
    unknown, unregistered, offline or another project's source refuses (source_offline), a sound file refuses
    (source_mismatch). For a place swap the media facts, kind and rate are the source's own; a caller's kind,
    media_info or source_rate that differs refuses (source_mismatch), one that agrees changes nothing. A ref that is
    no id at all (a path) and every argument error are left to the verb (unverified_ref, invalid_op), the same answer
    as the renderer twin; a place swap to a ref that is no id refuses here (unverified_ref), since a place stored by a
    whole-document write may list one. ``current`` is the cut as it stands at this op."""
    place = _timeline_module("ops_place")
    verb = op.get("op")
    timeline = next((t for t in current["timelines"] if t["id"] == op.get("timeline", current["active"])), None)
    item = next((i for track in (timeline or {}).get("tracks") or () for i in track.get("items") or ()
                 if i.get("type") == "clip" and i["id"] == op.get("clip")), None)
    if verb == "swap_take" and item is None:
        return op  # the verb answers not_found
    if verb == "swap_take" and not place.is_place(item["source"].get("slot")):
        return _timeline_legacy_swap(op, index, item, current, resolver, lookups)
    ref = (item or {}).get("source", {}).get("ref") if verb == "bind_place" else op.get("ref")
    if verb == "swap_take" and place.ref_kind(ref) is None:  # a place written whole (write, Undo) may list anything
        raise _timeline_place_refusal("unverified_ref", index, f"{str(ref)[:80]!r} is no take, picture or footage id")
    if item is None or place.ref_kind(ref) is None or (verb == "bind_place" and item["source"].get("kind") != place.ref_kind(ref)):
        return op
    fact = resolver.resolve_ref(ref, **lookups)
    if fact["status"] != "online":
        raise _timeline_place_refusal("source_offline", index, f"{ref} is offline ({fact['reason']})")
    if not isinstance(fact.get("media_info"), dict):
        raise _timeline_place_refusal("source_mismatch", index, f"{ref} has no picture")
    if verb != "swap_take":
        return op
    return _timeline_swap_facts(op, index, ref, {"kind": fact["kind"], "media_info": fact["media_info"], "source_rate": fact["source_rate"]})


def _timeline_swap_facts(op: dict[str, Any], index: int, ref: str, derived: dict[str, Any]) -> dict[str, Any]:
    """The swap with the source's own kind, media_info and source_rate; a caller's value that differs refuses."""
    given = op.get("media_info")
    if "media_info" in op and (not isinstance(given, dict) or any(k not in derived["media_info"] or derived["media_info"][k] != v
                                                                  for k, v in given.items())):
        raise _timeline_place_refusal("source_mismatch", index, f"media_info differs from the facts of {ref}")
    for key in ("kind", "source_rate"):
        if key in op and op[key] != derived[key]:
            raise _timeline_place_refusal("source_mismatch", index, f"{key} differs from the {key} of {ref}")
    op = {**op, "kind": derived["kind"], "media_info": copy.deepcopy(derived["media_info"])}
    if derived["source_rate"] is not None:
        op["source_rate"] = copy.deepcopy(derived["source_rate"])
    return op


def _timeline_legacy_swap(op: dict[str, Any], index: int, item: dict[str, Any], current: dict[str, Any], resolver: Any,
                          lookups: dict[str, Any]) -> dict[str, Any]:
    """A swap_take outside a place resolves its ref in this project too.
    * no id (a path, other text): unverified_ref;
    * online: the source's own facts are stored; a caller's kind / media_info / source_rate that differs refuses
      (source_mismatch), a sound file too (no picture);
    * offline: only the ref the clip plays, or one its legacy slot (the Video shot, a put_slot slot) lists that another
      clip of the cut plays, each with the facts the cut holds for it (a caller's that differ: source_mismatch); anything
      else is source_offline.
    Deliver's Locate relinks to newly registered footage, which is online, so its true facts pass."""
    place = _timeline_module("ops_place")
    ref = op.get("ref")
    if place.ref_kind(ref) is None:
        raise _timeline_place_refusal("unverified_ref", index, f"{str(ref)[:80]!r} is no take, picture or footage id")
    fact = resolver.resolve_ref(ref, **lookups)
    if fact["status"] == "online":
        if not isinstance(fact.get("media_info"), dict):
            raise _timeline_place_refusal("source_mismatch", index, f"{ref} has no picture")
        return _timeline_swap_facts(op, index, ref, {"kind": fact["kind"], "media_info": fact["media_info"], "source_rate": fact["source_rate"]})
    if ref == item["source"]["ref"]:  # the clip's own offline source keeps the facts the cut holds for it
        return _timeline_swap_facts(op, index, ref, {"kind": item["source"]["kind"], "media_info": item["media_info"], "source_rate": item["source_rate"]})
    slot = next((s for s in current["slots"] if s["id"] == item["source"].get("slot")), None)
    # An offline take the clip's legacy slot lists takes the facts a clip of the cut holds for it, never the
    # caller's; when no clip holds any, there is nothing to derive them from (source_offline).
    held = next((i for t in current["timelines"] for track in t["tracks"] for i in track.get("items") or ()
                 if i.get("type") == "clip" and i["source"]["ref"] == ref), None)
    if slot is None or ref not in slot["takes"] or held is None:
        raise _timeline_place_refusal("source_offline", index, f"{ref} is offline ({fact['reason']})")
    return _timeline_swap_facts(op, index, ref, {"kind": held["source"]["kind"], "media_info": held["media_info"], "source_rate": held["source_rate"]})


def _timeline_history_states(store: Any, directory: str, project_id: str) -> list[dict[str, Any]]:
    """The documents of the kept revisions (the history Undo and Redo write back)."""
    return [store.read_timeline_revision(directory, project_id=project_id, revision=row["revision"])["state"]
            for row in store.timeline_revisions(directory, project_id=project_id)["revisions"]]


def _timeline_clip_facts(state: dict[str, Any]) -> dict[tuple[str, str], list[Any]]:
    """(clip id, ref) -> the source facts a document holds for it: [kind, media_info, source_rate]."""
    out: dict[tuple[str, str], list[Any]] = {}
    for timeline in state["timelines"]:
        for track in timeline["tracks"]:
            for item in track.get("items") or ():
                if item.get("type") == "clip":
                    out.setdefault((item["id"], item["source"]["ref"]), []).append(
                        [item["source"]["kind"], item["media_info"], item["source_rate"]])
    return out


def _timeline_place_facts_check(store: Any, directory: str, project_id: str, before: dict[str, Any], state: dict[str, Any]) -> None:
    """A whole write (also Undo) stores media facts on a clip that plays a place only when the current cut
    or a kept revision holds them for that clip and ref, or they are the resolved source's own; else source_mismatch.
    An offline original keeps the facts the cut holds for it; Redo brings back what a revision held."""
    place = _timeline_module("ops_place")
    current = _timeline_clip_facts(before)
    history: list[dict[tuple[str, str], list[Any]]] | None = None
    lookups = None
    for key, written in _timeline_clip_facts(state).items():
        playing = [item for timeline in state["timelines"] for track in timeline["tracks"] for item in track.get("items") or ()
                   if item.get("type") == "clip" and (item["id"], item["source"]["ref"]) == key and place.is_place(item["source"].get("slot"))]
        if not playing:
            continue
        for facts in written:
            if facts in current.get(key, []):
                continue
            if history is None:
                history = [_timeline_clip_facts(old) for old in _timeline_history_states(store, directory, project_id)]
            if any(facts in held.get(key, []) for held in history):
                continue
            if lookups is None:
                lookups = _timeline_lookups(project_id)
                lookups.pop("music_file", None)
            fact = _timeline_module("resolver").resolve_ref(key[1], **lookups)
            info = fact.get("media_info") if fact["status"] == "online" else None
            same = (isinstance(info, dict) and facts[0] == fact["kind"]
                    and {k: facts[1].get(k) for k in ("frames", "width", "height", "has_audio")} == {k: info.get(k) for k in ("frames", "width", "height", "has_audio")}
                    and (fact["source_rate"] is None or facts[2] == fact["source_rate"]))
            if not same:
                raise studio_core.ProjectError("source_mismatch", f"{key[0]} holds media facts for {key[1][:80]} that are not the source's own")


def _timeline_place_history(store: Any, directory: str, project_id: str) -> dict[str, list[dict[str, Any]]]:
    """Every place a kept revision held, by id (the history Undo and Redo write back)."""
    place = _timeline_module("ops_place")
    seen: dict[str, list[dict[str, Any]]] = {}
    for state in _timeline_history_states(store, directory, project_id):
        for slot in state["slots"]:
            if place.is_place(slot["id"]) and slot not in seen.setdefault(slot["id"], []):
                seen[slot["id"]].append(slot)
    return seen


def _timeline_history_places(store: Any, directory: str, project_id: str) -> set[str]:
    """Every alternative a place held in a kept revision."""
    return {ref for slots in _timeline_place_history(store, directory, project_id).values() for slot in slots for ref in slot["takes"]}


def _timeline_reserved_places(store: Any, directory: str, project_id: str, state: dict[str, Any] | None) -> frozenset[str]:
    """Every place id this project's history used (kept revisions, place jobs, the current cut); a new
    or forked place never gets one of them, so no old job result can land in a place that only looks like its own."""
    place = _timeline_module("ops_place")
    mark = store.read_place_mark(directory, project_id=project_id)  # no history scan per verb
    ids = {f"place_{mark}"} if mark else set()
    ids.update(slot["id"] for slot in (state or {}).get("slots") or () if place.is_place(slot.get("id")))
    return frozenset(ids)


_TIMELINE_PLACE_MAKERS = frozenset({"bind_place", "add_alternative", "swap_take"})  # the verbs that may make or fork a place


def _timeline_write_check(store: Any, directory: str, project_id: str, before: dict[str, Any], state: Any) -> None:
    """What a whole write (the artist's edits, Undo, Hermes) may store. The structure first (places
    keep their rules, schema.validate_state); then timing memory, which only a model caller with the capability
    writes: a clip's ``sync`` must be the one the current cut holds for that clip (timing_memory_off); then trust:
    an alternative no place held in the current cut or in a kept revision is resolved in this project like
    add_alternative (offline, unknown, unregistered, another project's: source_offline; no picture:
    source_mismatch). History stays trusted, also when a source went offline since; a legacy slot is not looked at."""
    _timeline_module("schema").validate_state(state)
    place = _timeline_module("ops_place")
    held = {item["id"]: item.get("sync") for timeline in before["timelines"] for track in timeline["tracks"]
            for item in track.get("items") or () if item.get("type") == "clip"}
    for timeline in state["timelines"]:
        for track in timeline["tracks"]:
            for item in track.get("items") or ():
                if item.get("type") == "clip" and "sync" in item and held.get(item["id"]) != item["sync"]:
                    raise studio_core.ProjectError("timing_memory_off", f"{item['id']} keeps timing memory the cut does not hold; timing memory is off")
    place.check_originals(before, state)  # a place that stays keeps its original takes[0]
    _timeline_place_facts_check(store, directory, project_id, before, state)  # a place clip's facts are the source's
    current_ids = {slot["id"] for slot in before["slots"] if place.is_place(slot["id"])}
    arriving = [slot for slot in state["slots"] if place.is_place(slot["id"]) and slot["id"] not in current_ids]
    if arriving:  # a former place comes back only exactly as a kept revision held it (Undo / Redo)
        history = _timeline_place_history(store, directory, project_id)
        jobs_places = {entry["binding"]["place"] for entry in store.read_place_jobs(directory, project_id=project_id)["jobs"]}
        for slot in arriving:
            if (slot["id"] in history or slot["id"] in jobs_places) and slot not in history.get(slot["id"], []):
                raise studio_core.ProjectError("place_reserved", f"{slot['id']} was another place in this project's history")
    known = {ref for slot in before["slots"] if place.is_place(slot["id"]) for ref in slot["takes"]}
    fresh = list(dict.fromkeys(ref for slot in state["slots"] if place.is_place(slot["id"]) for ref in slot["takes"] if ref not in known))
    if not fresh:
        return
    # The source is resolved first; the kept history is read only when a new ref does not resolve (Undo / Redo of an
    # alternative whose source went offline since), so an ordinary attach never scans the history.
    resolver = _timeline_module("resolver")
    lookups = _timeline_lookups(project_id)
    lookups.pop("music_file", None)
    history: set[str] | None = None
    for ref in fresh:
        fact = resolver.resolve_ref(ref, **lookups)
        if fact["status"] == "online" and isinstance(fact.get("media_info"), dict):
            continue
        if history is None:
            history = _timeline_history_places(store, directory, project_id)
        if ref in history:
            continue
        if fact["status"] != "online":
            raise studio_core.ProjectError("source_offline", f"{ref} is offline ({fact['reason']})")
        raise studio_core.ProjectError("source_mismatch", f"{ref} has no picture")


def _timeline_enrich(ops: list[dict[str, Any]], project_id: str, state: dict[str, Any] | None = None,
                     reserved: frozenset[str] = frozenset()) -> list[dict[str, Any]]:
    """A clip or swap without media_info gets it from the resolver; offline refuses. A place verb or a swap on a place
    is checked by _timeline_place_check against the cut as it stands at that op."""
    resolver = _timeline_module("resolver")
    lookups = _timeline_lookups(project_id)
    lookups.pop("music_file", None)
    out: list[dict[str, Any]] = []
    # The cut as it stands at an op is carried forward op by op (each op applied once), never
    # replayed from the start for every op; refusals keep their op_index.
    cursor: list[Any] = [state, 0]

    def at() -> dict[str, Any]:
        if cursor[1] < len(out):
            try:
                cursor[0] = _timeline_module("ops").apply_ops(cursor[0], out[cursor[1]:], reserved_places=reserved)[0]
            except ValueError as exc:
                exc.op_index = (getattr(exc, "op_index", None) or 0) + cursor[1]
                raise
            cursor[1] = len(out)
        return cursor[0]

    for index, op in enumerate(ops):
        op = copy.deepcopy(op)
        if state is not None and (op.get("op") in _TIMELINE_PLACE_VERBS or op.get("op") == "swap_take"):
            current = at()
            op = _timeline_place_check(op, index, current, resolver, lookups)
            if op.get("op") in _TIMELINE_PLACE_VERBS:
                out.append(op)
                continue
        if op.get("op") == "auto_duck" and "speech" not in op and state is not None:
            # The cut as it stands at this op (lane fs-duck, projects/timeline_duck_1.py).
            current = at()
            out.append(_timeline_duck_speech(op, index, project_id, current))
            continue
        if op.get("op") == "swap_music_source":
            core = _timeline_module("ops_core")
            current = at()
            try:
                core._args(op, ("clip", "ref"))
                _, item = core._music_source_target(current, op)
            except core.TimelineError as exc:
                exc.op_index = index
                raise
            ref = op["ref"]
            if not isinstance(ref, str) or not core._FILE_RE.fullmatch(ref):
                raise _timeline_place_refusal("no_sound", index, "Not a sound file")
            # Replacement files must be registered in this project, not taken from the shared analysis cache.
            fact = resolver.resolve_ref(ref, **{**lookups, "footage": _timeline_footage_lookup(project_id)})
            if fact["status"] != "online":
                raise _timeline_place_refusal("source_offline", index, "Sound file is offline")
            if not fact.get("audio"):
                raise _timeline_place_refusal("no_sound", index, "Not a sound file")
            op["media_info"], _ = _timeline_sound_info(fact, item["source_rate"], index)
            out.append(op)
            continue
        sound = op.get("clip") if op.get("op") == "place_audio" else None
        if isinstance(sound, dict) and "media_info" not in sound:
            ref = (sound.get("source") or {}).get("ref")
            fact = resolver.resolve_ref(ref, **lookups)
            if fact["status"] != "online":
                error = studio_core.ProjectError("source_offline", f"ops[{index}]: {ref} is offline ({fact['reason']})")
                error.op_index = index
                raise error
            info, source_rate = _timeline_sound_info(fact, _timeline_rate_of(state, op), index)
            sound["media_info"] = info
            sound.setdefault("source_rate", source_rate)
            if not sound.get("label") and isinstance(fact.get("footage"), dict):
                sound["label"] = fact["footage"].get("name", "")
            out.append(op)
            continue
        target = op.get("clip") if op.get("op") in {"append", "insert", "overwrite"} else op.get("take") if op.get("op") == "place_with_parent" else op if op.get("op") == "swap_take" else None
        if isinstance(target, dict) and "media_info" not in target and (target.get("source") or {}).get("kind") == "cut" and state is not None:
            # Lane w23-bins (CUT-180): a nested cut's facts come from the document as it stands at this op.
            current = at()
            outer = next((t for t in current["timelines"] if t["id"] == op.get("timeline", current["active"])), None)
            try:
                info, source_rate = _timeline_module("nest").media_info(current, target["source"].get("ref"), outer)
            except ValueError as exc:
                exc.op_index = index
                raise
            target["media_info"] = info
            target.setdefault("source_rate", source_rate)
            out.append(op)
            continue
        if isinstance(target, dict) and "media_info" not in target:
            ref = target.get("ref") if op.get("op") == "swap_take" else (target.get("source") or {}).get("ref")
            fact = resolver.resolve_ref(ref, **lookups)
            if fact["status"] != "online":
                error = studio_core.ProjectError("source_offline", f"ops[{index}]: {ref} is offline ({fact['reason']})")
                error.op_index = index
                raise error
            target["media_info"] = fact["media_info"]
            if fact["source_rate"] is not None and "source_rate" not in target:
                target["source_rate"] = fact["source_rate"]
            if op.get("op") == "swap_take":
                target.setdefault("kind", fact["kind"])
        out.append(op)
    return out


def _timeline_current(store: Any, directory: str, project_id: str) -> tuple[int, dict[str, Any]]:
    current = store.read_timeline(directory, project_id=project_id)
    if not current["exists"]:
        return 0, _timeline_module("schema").default_state()
    return current["revision"], current["state"]


def _timeline_shot_link(state: Any, store: Any, directory: str, project_id: str) -> Any:
    """Lane p7-cut item 3 (VID-099): take clips of the project's Video shot carry its slot
    (timeline/ops_shot.py). The shot's jobs are read only when a take clip lacks the link."""
    shot = _timeline_module("ops_shot")
    if not shot.wants_link(state):
        return state
    try:
        jobs = store.read_shoot_state(directory, project_id=project_id)["state"].get("jobs")
    except (studio_core.ProjectError, ValueError, OSError, KeyError, TypeError):
        return state
    return shot.link_takes(state, shot.shot_takes(jobs))


def _timeline_read_document(store: Any, directory: str, project_id: str) -> dict[str, Any]:
    """The stored cut as /projects/timeline/read answers it; check and export of the stored cut read through here too."""
    result = store.read_timeline(directory, project_id=project_id)
    if result["exists"]:
        result["state"] = _timeline_shot_link(result["state"], store, directory, project_id)
    return result


@project_router.post("/projects/timeline/read")
async def projects_timeline_read(request: TimelineReadRequest) -> dict[str, Any]:
    try:
        directory = _project_reference_directory(request.project_ref)
        project_id = request.project_ref.project_id
        store = _project_store_factory()
        result = await asyncio.to_thread(_timeline_read_document, store, directory, project_id)
        if request.detail == "summary":
            return _timeline_module("document").summary_of(result)
        if request.detail == "cuts":
            state = result["state"]
            return {"detail": "cuts", "exists": result["exists"], "revision": result["revision"],
                    "active": state["active"] if state else None,
                    "cuts": _timeline_module("nest").cuts_list(state) if state else []}
        if request.resolve and result["exists"]:
            result["sources"] = await asyncio.to_thread(_timeline_sources, result["state"], project_id)
        place_jobs = await asyncio.to_thread(_timeline_place_jobs_public, store, directory, project_id)  # read only
        if place_jobs is not None:
            result["place_jobs"] = place_jobs
        ducking = _timeline_ducking_state(result.get("state"), project_id) if result["exists"] else None
        if ducking is not None:  # lane p12-cutb: each music track's ducking switch + the last edit's notice
            result["ducking"] = ducking
        return result
    except (studio_core.ProjectError, ValueError) as exc:
        return _timeline_error(exc)


@project_router.post("/projects/timeline/write")
async def projects_timeline_write(request: TimelineWriteRequest) -> dict[str, Any]:
    try:
        directory = _project_reference_directory(request.project_ref)
        project_id = request.project_ref.project_id
        store = _project_store_factory()
        _revision, before = await asyncio.to_thread(_timeline_current, store, directory, project_id)
        if request.expected_revision != _revision:  # a stale write is answered first, whatever it holds
            raise studio_core.ProjectError("timeline_conflict", "timeline revision conflict")
        await asyncio.to_thread(_timeline_write_check, store, directory, project_id, before, request.state)
        by = _caller_by(request.by)  # lane w34-sec (finding 18): a Hermes call is Hermes' revision
        written = await asyncio.to_thread(
            store.write_timeline, directory, project_id=project_id, expected_revision=request.expected_revision,
            state=request.state, label=request.label, by=by, reason=request.reason,
        )
        film_events.timeline_changed(project_id, written["revision"], by)
        summary = _timeline_module("document").summarize(before, written["state"])
        return {"revision": written["revision"], "updated_at": written["updated_at"], **summary}
    except (studio_core.ProjectError, ValueError) as exc:
        return _timeline_error(exc)


@project_router.post("/projects/timeline/apply")
async def projects_timeline_apply(request: TimelineApplyRequest) -> dict[str, Any]:
    try:
        directory = _project_reference_directory(request.project_ref)
        project_id = request.project_ref.project_id
        store = _project_store_factory()
        document = _timeline_module("document")
        digest = document.ops_sha256(request.ops) if request.request_id is not None else None
        if request.request_id is not None and not request.dry_run:
            current = await asyncio.to_thread(store.read_timeline, directory, project_id=project_id, request_id=request.request_id)
            kept = current["request"]
            if kept is not None:
                if kept["ops_sha256"] != digest:
                    raise studio_core.ProjectError("request_id_reused", "this request_id already applied other ops")
                return {**kept["answer"], "replayed": True}
        revision, before = await asyncio.to_thread(_timeline_current, store, directory, project_id)
        if request.expected_revision != revision:
            raise studio_core.ProjectError("timeline_conflict", f"the timeline is at revision {revision}")
        _timeline_module("ops").check_shape(request.ops)
        source_only = all(isinstance(op, dict) and op.get("op") == "swap_music_source" for op in request.ops)
        if not source_only:
            before = await asyncio.to_thread(_timeline_shot_link, before, store, directory, project_id)
        reserved = (await asyncio.to_thread(_timeline_reserved_places, store, directory, project_id, before)
                    if any(isinstance(op, dict) and op.get("op") in _TIMELINE_PLACE_MAKERS for op in request.ops) else frozenset())
        ops = await asyncio.to_thread(_timeline_enrich, request.ops, project_id, before, reserved)
        after, results = _timeline_module("ops").apply_ops(before, ops, reserved_places=reserved)
        if not source_only:
            after = await asyncio.to_thread(_timeline_shot_link, after, store, directory, project_id)
        # Ducking follows changed dialogue timing, not a music clip's new sound file.
        ducking = None if source_only else await asyncio.to_thread(_timeline_reduck, before, after, ops, project_id)
        summary = _timeline_module("document").summarize(before, after)
        by = _caller_by(request.by)  # lane w34-sec (finding 18): a Hermes call is Hermes' revision, labelled so
        # Lane w39-words: a label the caller passes is kept as written; without one, the editor's phrases of the ops
        # (timeline/words.py: "Hermes: Fit to fill, Freeze frame, Detach sound +3"), whole phrases only.
        label = request.label or _timeline_module("words").label_for(ops, by)
        extra = {"ducking": ducking} if ducking is not None else {}
        if request.dry_run:
            return {"dry_run": True, "revision": revision, "label": label, "results": results, **summary, **extra}
        answer = {"dry_run": False, "revision": None, "label": label, "results": results, **summary, **extra}
        remember = {"request_id": request.request_id, "ops_sha256": digest, "answer": answer} if request.request_id is not None else None
        written = await asyncio.to_thread(
            store.write_timeline, directory, project_id=project_id, expected_revision=revision,
            state=after, label=label, by=by, reason=request.reason, request=remember,
        )
        if remember is not None:
            if "revision" not in written:  # the first try landed while this retry was on its way
                return {**written["request"]["answer"], "replayed": True}
            film_events.timeline_changed(project_id, written["revision"], by)
            return {**written["request"]["answer"], "replayed": False}
        film_events.timeline_changed(project_id, written["revision"], by)
        return {**answer, "revision": written["revision"]}
    except (studio_core.ProjectError, ValueError) as exc:
        return _timeline_error(exc)


@project_router.post("/projects/timeline/revisions")
async def projects_timeline_revisions(request: TimelineRevisionsRequest) -> dict[str, Any]:
    try:
        directory = _project_reference_directory(request.project_ref)
        store = _project_store_factory()
        if request.revision is not None:
            return await asyncio.to_thread(
                store.read_timeline_revision, directory, project_id=request.project_ref.project_id, revision=request.revision,
            )
        return await asyncio.to_thread(store.timeline_revisions, directory, project_id=request.project_ref.project_id)
    except (studio_core.ProjectError, ValueError) as exc:
        return _timeline_error(exc)


@project_router.post("/projects/timeline/refs")
async def projects_timeline_refs(request: TimelineRefsRequest) -> dict[str, Any]:
    try:
        directory = _project_reference_directory(request.project_ref)
        project_id = request.project_ref.project_id
        revision, state = await asyncio.to_thread(_timeline_current, _project_store_factory(), directory, project_id)
        refs = list(_timeline_module("document").refs_of(state).values())
        result: dict[str, Any] = {"revision": revision, "refs": refs}
        if request.resolve:
            result["sources"] = await asyncio.to_thread(_timeline_sources, state, project_id)
        return result
    except (studio_core.ProjectError, ValueError) as exc:
        return _timeline_error(exc)
