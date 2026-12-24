from __future__ import annotations


# --- Thumbnail cache (dashboard/thumb_cache): a take or a folder file shows a kept preview ---------------------------
#
# Before, each look at a take read the take in full: /media/feed/poster ran ffmpeg for one frame per request, and a
# picture take came to the page through /projects/image-producer/picture at full size (several MB as base64) to be
# shrunk there; the Media grid, the Video take list and the Image kept list did that for every take each time the page
# opened. POST /media/feed/thumb answers a small JPEG of one take of the scope's Media feed instead, made once and kept
# on disk (bounded, see dashboard/thumb_cache). The take is resolved with the owner checks of the take's own read route
# (a clip through _shoot_take, a picture through the scope's ledger and state view), so a take of another scope
# answers like an unknown one and no path leaves the backend. The page keeps its old read whenever this route has no
# preview (an older backend, a preview that could not be made).
#
# Nothing starts by itself: the page asks for every tile it shows, and a preview is made when it is first asked for.
# /media/feed stays a plain read (work it left running would outlive its caller). /media/thumb keeps folder pictures
# and clip posters in the same bounded folder; its clip posters were kept in media-posters without a bound before, and
# those files go once.
#
# A preview is kept only under the key of the content it was drawn from. A clip is drawn while the cache holds its file
# and finds it to be the keyed content before and after the drawing (thumb_cache.held_source); a picture take is drawn
# from bytes whose published file is the one its key names; a folder picture is drawn from the very bytes its key was
# made of. A source that changed meanwhile keeps nothing and is resolved again at the next ask.
#
# A preview that is not made within THUMB_REQUEST_WAIT_SECONDS answers 202 thumb_pending (retryable): its job still
# waits for a worker, and the page asks again instead of reading the take a second way. Only a failure answers
# 409 thumb_unavailable, and the page then reads the take its old way.

_thumb_cache_spec = importlib.util.spec_from_file_location(
    "film_suite_thumb_cache", Path(__file__).with_name("thumb_cache") / "__init__.py"
)
if _thumb_cache_spec is None or _thumb_cache_spec.loader is None:
    raise RuntimeError("The thumbnail cache is unavailable.")
_thumb_cache_module = importlib.util.module_from_spec(_thumb_cache_spec)
_thumb_cache_spec.loader.exec_module(_thumb_cache_module)

# How long one request waits for its own preview before it answers "pending" and the page asks again. Short enough
# that a request of a tile that went away (another project opened) stops counting as waiting soon, so its job yields
# to the work of the tiles now shown.
THUMB_REQUEST_WAIT_SECONDS = 10.0
# When the page asks again after "pending": at once after a full wait, later when the job could not even be queued.
THUMB_ASK_AGAIN_MS = 250
THUMB_ASK_LATER_MS = 1000
# The size the page asks for (FILM_SUITE_THUMB_PX).
THUMB_FEED_SIZE = 320
_THUMB_SOURCES_MAX = 20_000
# A scope's pictures are read from its ledger in one go at most this often (a later picture is read alone).
THUMB_LEARN_EVERY_SECONDS = 30.0


def _thumb_folder() -> Path:
    return Path(state_root(Path(_local_data.records_base()) / "hermes")) / "thumbs"


# A plugin reload runs this file again with the new cache code; the old cache's threads end after their queued jobs.
_thumb_cache_before_reload = globals().get("_THUMB_CACHE")
if _thumb_cache_before_reload is not None and hasattr(_thumb_cache_before_reload, "close"):
    _thumb_cache_before_reload.close()
_THUMB_CACHE = _thumb_cache_module.ThumbCache(_thumb_folder)
# Picture digest memo (one picture's read holds the Image root's lock). A clip's remembered path is only a
# retry hint for a moved take, never a source or permission: every clip request resolves its take afresh.
_THUMB_SOURCES: "collections.OrderedDict[tuple[str, str], str]" = collections.OrderedDict()
_THUMB_SOURCES_LOCK = _thread.allocate_lock()
# Per scope: one ledger read for all its pictures at a time, and when the last one ran.
_THUMB_LEARNING: dict[str, list[Any]] = {}


class MediaFeedThumbRequest(_ProjectRequest):
    schema_: Literal["studio.media-feed/1"] = Field(alias="schema")
    kind: Literal["media_feed_thumb"]
    owner_scope: str = Field(pattern=_OWNER_SCOPE_PATTERN, min_length=18, max_length=47)
    item_id: str = Field(pattern=r"^(?:imgjob_[0-9a-f]{32}|" + _take_ids_module.STUDIO_JOB_ID_BODY + r")$",
                         min_length=39, max_length=43)
    size: int = Field(default=THUMB_FEED_SIZE, ge=MEDIA_THUMB_MIN_SIZE, le=MEDIA_THUMB_MAX_SIZE)


class _ThumbRefused(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(code)
        self.status, self.code, self.message = status, code, message


def _thumb_unknown() -> _ThumbRefused:
    return _ThumbRefused(404, "media_not_found", "That item is not in this project.")


def _thumb_known(owner_scope: str, item_id: str) -> str | None:
    with _THUMB_SOURCES_LOCK:
        return _THUMB_SOURCES.get((owner_scope, item_id))


def _thumb_learn(owner_scope: str, item_id: str, source: str | None) -> None:
    with _THUMB_SOURCES_LOCK:
        if source is None:
            _THUMB_SOURCES.pop((owner_scope, item_id), None)
            return
        _THUMB_SOURCES[(owner_scope, item_id)] = source
        _THUMB_SOURCES.move_to_end((owner_scope, item_id))
        while len(_THUMB_SOURCES) > _THUMB_SOURCES_MAX:
            _THUMB_SOURCES.popitem(last=False)


def _thumb_picture_services(owner_scope: str) -> tuple[Any, Any, Any]:
    """The scope's Image ledger, state view and material reader, as /media/feed and the picture route open them."""
    with _IMAGE_FILM_ROOT_LOCK:
        root = _image_feed_root(owner_scope)
        handoff = _image_feed_handoff(root, owner_scope)
        _collector, reader = handoff.result_services()
        return handoff.producer_jobs(), handoff.image_states(), reader


def _thumb_picture_digest(jobs: Any, states: Any, item_id: str) -> str:
    """The sha256 the ledger recorded for a published picture this scope owns (the picture route's checks)."""
    try:
        job = jobs.get_job(item_id)
        states.require_owned(((job.get("request_snapshot") or {}).get("context_basis") or {}).get("context_id"))
    except Exception:  # noqa: BLE001 - unknown, or not this scope's: answered alike
        raise _thumb_unknown() from None
    if job.get("state") != "published":
        raise _ThumbRefused(409, "thumb_not_ready", "The picture is not ready yet.")
    digest = (job.get("artifact") or {}).get("artifact_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise _ThumbRefused(409, "thumb_unavailable", "No preview could be made for this item.")
    return digest


def _thumb_picture_jpeg(owner_scope: str, item_id: str, size: int, digest: str) -> bytes:
    jobs, states, reader = _thumb_picture_services(owner_scope)
    _thumb_picture_digest(jobs, states, item_id)
    data, artifact = reader.read_published_job(item_id)  # size and sha256 checked against the ledger
    if (artifact or {}).get("artifact_sha256") != digest:  # the ledger names another published file than the key
        raise _thumb_cache_module.SourceChanged("the picture is not the one the key names")
    return _render_thumbnail_uncached(io.BytesIO(data), size)


def _thumb_learn_pictures(owner_scope: str) -> None:
    """Remember every published picture the scope owns, with one ledger read (the newest 500, as /media/feed reads
    them): a grid asks for all its pictures at once, and one picture's read holds the Image root for each of them."""
    with _THUMB_SOURCES_LOCK:
        learning = _THUMB_LEARNING.setdefault(owner_scope, [_thread.allocate_lock(), float("-inf")])
    with learning[0]:
        if time.monotonic() - learning[1] < THUMB_LEARN_EVERY_SECONDS:
            return
        learning[1] = time.monotonic()
        jobs, states, _reader = _thumb_picture_services(owner_scope)
        for job in jobs.list_recent(limit=500):
            item_id = job.get("image_producer_job_id") if isinstance(job, dict) else None
            if not isinstance(item_id, str) or job.get("state") != "published" or _thumb_known(owner_scope, item_id):
                continue
            try:
                _thumb_learn(owner_scope, item_id, _thumb_picture_digest(jobs, states, item_id))
            except Exception:  # noqa: BLE001 - not this scope's, or no recorded sha256: its own request answers
                continue


def _thumb_take_source(owner_scope: str, item_id: str, size: int) -> tuple[str, Any, Any]:
    """Key and draw callback, plus a clip's source check. Verified media uses its digest; other clips use their
    bounded fingerprint. The content key is independent of the take's current authority and names no path."""
    suffix = owner_scope[len("film_owner:"):]
    project_id = None if suffix == "scratch" else suffix
    if item_id.startswith("imgjob_"):
        digest = _thumb_known(owner_scope, item_id)
        if digest is None:
            try:
                _thumb_learn_pictures(owner_scope)
            except Exception:  # noqa: BLE001 - the picture's own read below answers
                pass
            digest = _thumb_known(owner_scope, item_id)
        if digest is None:  # older than the newest 500, newer than the last read, or not this scope's
            jobs, states, _reader = _thumb_picture_services(owner_scope)
            digest = _thumb_picture_digest(jobs, states, item_id)
            _thumb_learn(owner_scope, item_id, digest)
        context = contextvars.copy_context()  # the preview thread must draw in this request's profile
        return (_thumb_cache_module.content_key("sha256:" + digest, f"picture:{size}"),
                lambda: context.copy().run(_thumb_picture_jpeg, owner_scope, item_id, size, digest), None)
    known = _thumb_known(owner_scope, item_id)
    proofs: dict[Path, tuple[str, tuple]] = {}

    def clip_digest(path: Path) -> str:
        digest, version = proofs[path] = _thumb_cache_module.clip_digest(path)
        return digest

    try:
        record = _shoot_take(item_id, project_id, clip_digest=clip_digest)
    except Exception:  # noqa: BLE001 - resolve before any access to a cached frame, even on failure
        # A remembered path is only a retry hint after successful resolution.
        raise _thumb_unknown() from None
    if getattr(record, "project_id", None) != project_id or record.studio_job_id != item_id:
        raise _thumb_unknown()
    if record.state != "ready" or not record.published_path:
        raise _ThumbRefused(409, "thumb_not_ready", "The clip has no finished file yet.")
    clip = Path(record.published_path)
    if known is not None and os.path.normcase(str(clip)) != os.path.normcase(known):
        raise _thumb_cache_module.SourceChanged("the take names another file now")
    proof = proofs.get(clip)
    identity = "sha256:" + proof[0] if proof else _thumb_cache_module.fingerprint(clip)

    def check(expected_path: Path | None = None) -> None:
        if expected_path is not None and clip != expected_path:
            raise _thumb_cache_module.SourceChanged("the take moved while its frame waited")
        try:
            same = (_thumb_cache_module.clip_version(clip) == proof[1] if proof else
                    _thumb_cache_module.fingerprint(clip) == identity)
        except OSError:
            same = False
        if not same:
            raise _thumb_cache_module.SourceChanged("the clip changed after resolution")

    if proof:
        check()
    _thumb_learn(owner_scope, item_id, str(clip))
    # The frame and width /media/feed/poster answers, so the kept preview and the page's old read look the same.
    key = _thumb_cache_module.content_key(identity, f"clip-poster:{size}")
    context = contextvars.copy_context()
    return key, lambda: context.copy().run(_thumb_clip_jpeg, owner_scope, item_id, size, clip, key), check


def _thumb_held_frame(clip: Path, identity: str, size: int) -> bytes:
    """The clip's poster frame, drawn while its file is held and is the content ``identity`` names."""
    with _thumb_cache_module.held_source(clip, identity):
        return _video_poster_jpeg(str(clip), size)


def _thumb_clip_jpeg(owner_scope: str, item_id: str, size: int, clip: Path, key: str) -> bytes:
    """Recheck a queued draw and never keep bytes of a different version under its key."""
    try:
        current_key, _, check = _thumb_take_source(owner_scope, item_id, size)
    except (_ThumbRefused, OSError):
        raise _thumb_cache_module.SourceChanged("the take is no longer available") from None
    if key != current_key:
        raise _thumb_cache_module.SourceChanged("the take changed while its frame waited")
    # The render path belongs to this job; even equal bytes from a new path do not let it read the old path.
    check(clip)
    fingerprint = _thumb_cache_module.fingerprint(clip)
    check()
    body = _thumb_held_frame(clip, fingerprint, size)
    check()
    return body


def _thumb_pending(ask_again_ms: int) -> JSONResponse:
    return JSONResponse(status_code=202, content={
        "error": {"code": "thumb_pending", "message": "The preview is still being made.", "retryable": True},
        "retry_after_ms": ask_again_ms})


@project_router.post("/media/feed/thumb")
async def media_feed_thumb(request: MediaFeedThumbRequest):
    """One small JPEG of a finished take of this scope's Media feed, kept on disk once made. A take of another
    scope answers like an unknown one; its path never leaves this function."""
    try:
        key, render, check = await asyncio.to_thread(_thumb_take_source, request.owner_scope, request.item_id, request.size)
    except _ThumbRefused as refused:
        return _media_feed_error(refused.status, refused.code, refused.message)
    except _thumb_cache_module.SourceChanged:
        _thumb_learn(request.owner_scope, request.item_id, None)
        return _thumb_pending(THUMB_ASK_AGAIN_MS)
    except Exception:  # noqa: BLE001 - the ledger or the file could not be read: the page reads the take its old way
        return _media_feed_error(409, "thumb_unavailable", "No preview could be made for this item.")
    body = await asyncio.to_thread(_THUMB_CACHE.lookup, key)
    waited = body is None and not _THUMB_CACHE.failed_recently(key)
    if waited:
        # Waited for on the loop, not on a worker thread: a grid of misses never holds the threads other routes use.
        # shield: a request that gives up leaves the job queued; it counts as waited for until the request leaves.
        job = _THUMB_CACHE.submit(key, render)
        try:
            body = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(job)), THUMB_REQUEST_WAIT_SECONDS)
        except asyncio.TimeoutError:  # still waiting for a worker: the page asks again, the job stays queued
            return _thumb_pending(THUMB_ASK_AGAIN_MS)
        except _thumb_cache_module.SourceChanged:  # the take's file changed under the job: resolve it again
            _thumb_learn(request.owner_scope, request.item_id, None)
            return _thumb_pending(THUMB_ASK_AGAIN_MS)
        except _thumb_cache_module.Pending:  # dropped, or no room in the backlog: asked again a little later
            return _thumb_pending(THUMB_ASK_LATER_MS)
        except Exception:  # noqa: BLE001 - the job failed: the page reads the take its old way
            body = None
        finally:
            _THUMB_CACHE.leave(key, job)
    if body is None:
        return _media_feed_error(409, "thumb_unavailable", "No preview could be made for this item.")
    if check is not None:
        try:
            if waited:  # A shared job is a source of bytes, not its original request's authorization.
                current_key, _, check = await asyncio.to_thread(
                    _thumb_take_source, request.owner_scope, request.item_id, request.size)
                if current_key != key:
                    raise _thumb_cache_module.SourceChanged("the take changed while its frame waited")
            await asyncio.to_thread(check)
        except _ThumbRefused as refused:
            return _media_feed_error(refused.status, refused.code, refused.message)
        except _thumb_cache_module.SourceChanged:
            _thumb_learn(request.owner_scope, request.item_id, None)
            return _thumb_pending(THUMB_ASK_AGAIN_MS)
        except Exception:  # noqa: BLE001 - resolve and verify before sending bytes
            return _media_feed_error(409, "thumb_unavailable", "No preview could be made for this item.")
    return {"schema": _MEDIA_FEED_SCHEMA, "mime_type": "image/jpeg", "data_base64": base64.b64encode(body).decode("ascii")}


# /media/thumb (folder grid, Start covers): the same kept previews for folder pictures and clip posters.
_render_thumbnail_uncached = _render_thumbnail
_THUMB_OLD_POSTERS = {"cleared": False}


def _render_thumbnail(path: Any, size: int) -> bytes:  # noqa: F811 - read by media_thumb through the facade
    """A folder picture's preview through the thumbnail cache, drawn in media_thumb's own worker thread as before when
    it is not kept. A larger still (Cut's viewer, a reframe bake) is drawn as before and not kept."""
    if size > MEDIA_THUMB_MAX_SIZE or not isinstance(path, (str, os.PathLike)):
        return _render_thumbnail_uncached(path, size)
    source = Path(path)
    # Drawn from the file the cache holds and found to be the keyed content (not from the path, which may name another
    # file by then); a file that changed meanwhile is keyed and drawn again once.
    for info in (source.stat(), None):
        identity = _thumb_cache_module.fingerprint(source, info)
        key = _thumb_cache_module.content_key(identity, f"picture:{size}")
        try:
            body = _THUMB_CACHE.make_here(key, lambda: _thumb_held_picture(source, identity, size))
        except _thumb_cache_module.SourceChanged:
            continue
        if body is None:
            break
        return body
    raise RecipeError("thumbnail unavailable")


def _thumb_held_picture(source: Path, identity: str, size: int) -> bytes:
    with _thumb_cache_module.held_source(source, identity) as handle:
        return _render_thumbnail_uncached(handle, size)


def _media_poster_frame(path: Path, size: int) -> bytes:
    # A scanner that still holds the frame file must not turn a drawn frame into a failure.
    with tempfile.TemporaryDirectory(prefix="film-suite-poster-", ignore_cleanup_errors=True) as folder:
        return _media_poster_render(path, size, Path(folder) / "poster.jpg")


def _media_poster(path: Path, stat: os.stat_result, size: int) -> bytes:  # noqa: F811 - read by media_thumb
    """A folder clip's poster frame (10 % in) through the thumbnail cache, drawn in media_thumb's thread when not kept,
    while the file is held and is the content its key names; a file that changed meanwhile is keyed and drawn again
    once."""
    if not _THUMB_OLD_POSTERS["cleared"]:
        _THUMB_OLD_POSTERS["cleared"] = True
        _thumb_clear_old_posters()  # in this worker thread: one listing of a small folder, once per process
    for info in (stat, None):
        identity = _thumb_cache_module.fingerprint(path, info)
        key = _thumb_cache_module.content_key(identity, f"clip-poster-10pct:{size}")
        try:
            body = _THUMB_CACHE.make_here(key, lambda: _thumb_held_poster(path, identity, size))
        except _thumb_cache_module.SourceChanged:
            continue
        if body is None:
            break
        return body
    raise RecipeError("thumbnail unavailable")


def _thumb_held_poster(path: Path, identity: str, size: int) -> bytes:
    with _thumb_cache_module.held_source(path, identity):
        return _media_poster_frame(path, size)


def _thumb_clear_old_posters() -> None:
    """The poster files /media/thumb kept in media-posters (only files this plugin wrote: <2 hex>/<sha256>.jpg) go
    once per process; the thumbnail cache holds them now, within its bound."""
    try:
        folder = _media_poster_dir()
        shards = [entry for entry in os.scandir(folder) if entry.is_dir(follow_symlinks=False)
                  and re.fullmatch(r"[0-9a-f]{2}", entry.name)]
    except OSError:
        return
    for shard in shards:
        try:
            for entry in os.scandir(shard.path):
                if entry.is_file(follow_symlinks=False) and re.fullmatch(r"[0-9a-f]{64}\.jpg", entry.name):
                    Path(entry.path).unlink(missing_ok=True)
            os.rmdir(shard.path)
        except OSError:
            continue
    try:
        os.rmdir(folder)
    except OSError:
        pass
