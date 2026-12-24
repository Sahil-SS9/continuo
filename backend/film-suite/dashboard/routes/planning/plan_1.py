from __future__ import annotations

# --- Planning layer (lane w20-plan item 2): the shot record studio.shot-plan/1 ----------------------------------------
# One record per project (state/shot-plan.json), keyed by the script's shot id; the pure rules live in
# dashboard/planning/shot_plan.py (loaded by path, like dashboard/script). Read shows the old ShotMargin data (Media marks
# shot:<id>) and older cameras in the one shape; write takes per-shot patches against expected_revision (a stale
# write is refused with plan_conflict, never last-writer-wins).
# SCR-095: opening and reading write nothing. The read projects the legacy join and the camera
# migration IN MEMORY (``migrated`` counts what is not stored yet; the revision stays the one on disk); every explicit
# save of the shot record (this route's write and the Previz routes that save a camera) carries them in first, then
# applies its own change, all in the one new revision. The marks are read BEFORE the planning lock (the media marks take
# the project lock themselves), as the read always did. Hand and Hermes use the same two routes (continuo_shot_plan_read / _write).
# Lane w20-plan2 (architecture review finding 2): every planning file goes through planning/store.py (ProjectStore's
# cross-process project lock, pinned folder + manifest scope, bounded checked reads, atomic publish); never reset.
_PLANNING_PACKAGE_NAME = _lazy_module.own_name("film_suite_planning_core")


def _planning_module(name: str) -> Any:
    with _PACKAGE_LOAD_LOCK:
        if _PLANNING_PACKAGE_NAME not in sys.modules:
            directory = Path(__file__).with_name("planning")
            spec = importlib.util.spec_from_file_location(_PLANNING_PACKAGE_NAME, directory / "__init__.py", submodule_search_locations=[str(directory)])
            if spec is None or spec.loader is None:
                raise studio_core.ProjectError("planning_unavailable", "planning core is unavailable")
            package = importlib.util.module_from_spec(spec)
            sys.modules[_PLANNING_PACKAGE_NAME] = package
            try:
                spec.loader.exec_module(package)
            except BaseException:
                sys.modules.pop(_PLANNING_PACKAGE_NAME, None)
                raise
        return importlib.import_module(f"{_PLANNING_PACKAGE_NAME}.{name}")


class ShotPlanReadRequest(_ProjectRequest):
    project_ref: ProjectReference


class ShotPlanWriteRequest(_ProjectRequest):
    project_ref: ProjectReference
    expected_revision: int = Field(ge=0)
    changes: list[dict[str, Any]] = Field(default_factory=list, max_length=500)
    board: dict[str, Any] | None = None


def _planning_project(reference: ProjectReference) -> str:
    return _project_reference_directory(reference)


def _planning_open(reference: ProjectReference, directory: str) -> Any:
    """One locked transaction over the project's planning files (planning/store.py)."""
    return _planning_module("store").PlanningStore(_project_store_factory()).open(directory, reference.project_id)


def _shot_plan_marked(project_id: str) -> dict[str, list[str]]:
    """Media marks shot:<id> of the project's scope: the pictures the old shot margin showed."""
    marked: dict[str, list[str]] = {}
    for item_id, mark in _media_marks_read(f"film_owner:{project_id}")["items"].items():
        for tag in mark.get("tags") or ():
            if isinstance(tag, str) and _SHOT_TAG_RE.fullmatch(tag):
                marked.setdefault(tag[len("shot:"):], []).append(item_id)
    return marked


def _shot_plan_marks(project_id: str) -> dict[str, list[str]] | None:
    """The Media shot marks to carry, read before any planning lock. ``{}`` when the project has none (no marks file,
    or no shot tag); None when they could not be read (a damaged marks file, a failing read): then nobody knows which
    legacy pictures the record still has to take in, so a save may not change pictures."""
    try:
        return _shot_plan_marked(project_id)
    except Exception:  # noqa: BLE001 - every failure is "unknown"; the caller decides (a read stays tolerant)
        return None


_PICTURE_CHANGE_KEYS = ("pictures", "pictures_ops")


def _shot_plan_marks_refusal(revision: int) -> dict[str, Any]:
    """Never acknowledge a picture change that could silently come undone. While the Media
    marks cannot be read, a legacy picture the read did not show could join again later and bring back what was taken
    off (or a replaced list could lose it), so the save is refused before anything is written."""
    return {"ok": False, "reason_code": "shot_marks_unavailable", "retryable": True, "revision": revision,
            "message": "The Media shot marks could not be read, so this picture change could come undone later; nothing "
                       "was saved."}  # the fact only: retryable already says a later retry may help (no-instruction gate)


_MARKS_WARNING = {"code": "shot_marks_unavailable",
                  "message": "The Media shot marks could not be read, so pictures marked for a shot in Media may be missing "
                             "here."}


def _shot_plan_partial(marked: dict[str, list[str]] | None) -> dict[str, Any]:
    """A tolerant answer built without the marks is partial, not empty. Only a failed
    marks read (None) adds the optional warning; a project without marks ({}) answers without one."""
    return {"warning": dict(_MARKS_WARNING)} if marked is None else {}


def _shot_plan_carry(plan: Any, document: dict[str, Any], marked: dict[str, list[str]]) -> int:
    """SCR-095: join the legacy marks and migrate old cameras in ``document`` (memory only); how many are not stored."""
    return plan.join_marks(document, marked) + (1 if plan.migrate(document) else 0)


def _shot_plan_read(request: ShotPlanReadRequest) -> dict[str, Any]:
    plan = _planning_module("shot_plan")
    directory = _planning_project(request.project_ref)
    marked = _shot_plan_marks(request.project_ref.project_id)
    with _planning_open(request.project_ref, directory) as tx:
        document = tx.load("shot-plan.json")
    # SCR-095: projected, never saved here; the revision is the stored one, so a write against it stays valid.
    # Tolerant: marks that cannot be read show nothing extra this time.
    migrated = _shot_plan_carry(plan, document, marked or {})
    return {"ok": True, "reason_code": None, "message": None, "migrated": migrated, **plan.public(document), **_shot_plan_partial(marked)}


def _shot_plan_write(request: ShotPlanWriteRequest) -> dict[str, Any]:
    plan = _planning_module("shot_plan")
    directory = _planning_project(request.project_ref)
    marked = _shot_plan_marks(request.project_ref.project_id)
    # SCR-095: a change that names elements resolves them against what the Elements read shows (stored + projected);
    # the sources are read before the lock, as the Elements read does. Other changes never read them.
    names_elements = any(isinstance(c, dict) and ("elements" in c or "elements_ops" in c) for c in request.changes)
    sources = _elements_seed_sources(request.project_ref, directory) if names_elements else None
    with _planning_open(request.project_ref, directory) as tx:
        document = tx.load("shot-plan.json")
        revision = int(document.get("revision") or 0)
        if request.expected_revision != revision:
            return {"ok": False, "reason_code": "plan_conflict", "message": "The plan changed meanwhile.", "revision": revision}
        if marked is None and any(isinstance(c, dict) and any(k in c for k in _PICTURE_CHANGE_KEYS) for c in request.changes):
            return _shot_plan_marks_refusal(revision)  # after the conflict check: a stale save still answers plan_conflict
        _shot_plan_carry(plan, document, marked or {})  # SCR-095: what the read showed is stored first, then the change
        # Lane w20-plan2 contract 1: shot elements resolve to the catalogue's ids and existing versions.
        catalogue = tx.load("elements.json")
        stored_ids = _elements_stored_ids(catalogue)
        if sources is None:
            _planning_module("elements").migrate(catalogue)
        else:
            _planning_module("elements").seed(catalogue, *sources)
        touched = plan.apply(document, request.changes, request.board, _film_caller(), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), plan.resolver(catalogue))
        document["revision"] = revision + 1
        # SCR-095: a shot that now names an element only the read projected stores that projection with it (both files
        # or neither), so every id a shot holds exists in elements.json; otherwise elements.json is not written.
        projected = _elements_stored_ids(catalogue) - stored_ids
        named = {row.get("id") for rec in (document.get("shots") or {}).values() for row in rec.get("elements") or ()}
        if sources is not None and named & projected:
            catalogue["revision"] = int(catalogue.get("revision") or 0) + 1
            tx.commit({"shot-plan.json": document, "elements.json": catalogue})
        else:
            tx.save("shot-plan.json", document)
    return {"ok": True, "reason_code": None, "message": None, "touched": touched, **plan.public(document), **_shot_plan_partial(marked)}


def _planning_answer(work: Any) -> dict[str, Any]:
    plan = _planning_module("shot_plan")
    try:
        return work()
    except plan.PlanRefusal as exc:
        return {"ok": False, "reason_code": exc.reason_code, "message": exc.message}
    except _planning_module("store").PlanningStoreRefusal as exc:
        return {"ok": False, "reason_code": exc.reason_code, "message": exc.message}
    except studio_core.ProjectError as exc:
        return {"ok": False, **_project_error_response(exc)}


@project_router.post("/projects/shot-plan/read")
async def projects_shot_plan_read(request: ShotPlanReadRequest) -> dict[str, Any]:
    """The project's shot record: shots {id: {details, camera, pictures, elements}}, board_order, vocabulary, revision."""
    return await asyncio.to_thread(_planning_answer, lambda: _shot_plan_read(request))


@project_router.post("/projects/shot-plan/write")
async def projects_shot_plan_write(request: ShotPlanWriteRequest) -> dict[str, Any]:
    """Per-shot patches (details keys, null removes; pictures/elements/camera replace) and one scene's board order."""
    answer = await asyncio.to_thread(_planning_answer, lambda: _shot_plan_write(request))
    if answer.get("ok"):
        try:
            film_events.media_changed("film_owner:" + request.project_ref.project_id)
        except Exception:  # noqa: BLE001 - an event never fails a route
            pass
    return answer


# --- Planning layer (lane w20-plan item 6): elements with versions studio.elements/1 ----------------------------------
# state/elements.json. Read seeds from the script (characters, places) and the Media names (references.json, read only;
# Media keeps writing it unchanged); write upserts by key against expected_revision (elements_conflict). Same routes for
# the hand (portraits in the Script inspector) and Hermes (continuo_elements_read / _write).
class ElementsReadRequest(_ProjectRequest):
    project_ref: ProjectReference


class ElementsWriteRequest(_ProjectRequest):
    project_ref: ProjectReference
    expected_revision: int = Field(ge=0)
    changes: list[dict[str, Any]] = Field(default_factory=list, max_length=200)
    remove: list[str] = Field(default_factory=list, max_length=200)


def _elements_seed_sources(reference: ProjectReference, directory: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    derived = None
    try:
        result = _script_store().read(directory, project_id=reference.project_id)
        if result["exists"]:
            derived = _script_view(result["state"], "derived")["derived"]
    except Exception:  # noqa: BLE001 - an unreadable script seeds nothing this time
        derived = None
    try:
        references = _references_public(_references_document(directory))["references"]
    except Exception:  # noqa: BLE001 - unreadable Media names seed nothing this time
        references = []
    return derived, references


def _elements_stored_ids(document: dict[str, Any]) -> set[str]:
    """The element ids the stored document holds (before any projection)."""
    return {e["id"] for e in document.get("elements") or [] if isinstance(e.get("id"), str)}


def _elements_read(request: ElementsReadRequest) -> dict[str, Any]:
    """SCR-095 (reads never write, Elements included): the script's parts, older element shapes
    and Media reference pictures are projected in memory; ``seeded`` counts what is not stored yet and the revision is the
    stored one. The next explicit save that stores elements.json carries them, once (_elements_write, a shot plan write
    naming a projected element, the Previz block)."""
    els = _planning_module("elements")
    directory = _planning_project(request.project_ref)
    derived, references = _elements_seed_sources(request.project_ref, directory)
    with _planning_open(request.project_ref, directory) as tx:
        document = tx.load("elements.json")
    seeded = els.seed(document, derived, references)  # memory only; ids derived, so the same on the next read and save
    return {"ok": True, "reason_code": None, "message": None, "seeded": seeded, **els.public(document)}


def _elements_write(request: ElementsWriteRequest) -> dict[str, Any]:
    els = _planning_module("elements")
    directory = _planning_project(request.project_ref)
    derived, references = _elements_seed_sources(request.project_ref, directory)  # before the lock, as the read
    with _planning_open(request.project_ref, directory) as tx:
        document = tx.load("elements.json")
        revision = int(document.get("revision") or 0)
        if request.expected_revision != revision:
            return {"ok": False, "reason_code": "elements_conflict", "message": "The elements changed meanwhile.", "revision": revision}
        els.seed(document, derived, references)  # SCR-095: what the read showed is stored first, then the change
        # Lane w20-plan2 contract 1: versions and elements shots still reference are not removable.
        shots = tx.load("shot-plan.json")
        in_use = _planning_module("shot_plan").elements_in_use(shots)
        users = _elements_users(document, shots, tx.load("previz.json"), derived)
        touched = els.apply(document, request.changes, request.remove, _film_caller(), datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), in_use, users)
        document["revision"] = revision + 1
        tx.save("elements.json", document)
    return {"ok": True, "reason_code": None, "message": None, "touched": touched, **els.public(document)}


def _elements_users(document: dict[str, Any], shots: dict[str, Any], pv: dict[str, Any], derived: dict[str, Any] | None) -> dict[str, Any]:
    """Who uses each element, named as the page shows them: shots {shot, number, version} and
    Previz figures {scene, number (the scene's), figure, name, version}. A figure's element and version are in use
    like a shot's (a figure without a version shows the element's first one)."""
    numbers = (derived or {}).get("numbers") or {}
    shot_numbers = {s.get("id"): s.get("number") for s in (derived or {}).get("shots") or []}
    first = {e["id"]: e["versions"][0]["id"] for e in document["elements"] if e.get("id") and e.get("versions")}
    users: dict[str, Any] = {}
    for sid, record in sorted((shots.get("shots") or {}).items()):
        for row in record.get("elements") or ():
            if isinstance(row.get("id"), str):
                number = shot_numbers.get(sid)
                users.setdefault(row["id"], {"shots": [], "figures": []})["shots"].append(
                    {"shot": sid, "number": str(number) if number not in (None, "") else None, "version": row.get("version")})
    for scene, doc in sorted((pv.get("scenes") or {}).items()):
        for figure in doc.get("figures") or ():
            element = figure.get("element")
            version = figure.get("version") or first.get(element)
            if element and version:
                number = numbers.get(scene)
                users.setdefault(element, {"shots": [], "figures": []})["figures"].append(
                    {"scene": scene, "number": str(number) if number not in (None, "") else None, "figure": figure.get("id"), "name": figure.get("name") or "", "version": version})
    return users


def _elements_answer(work: Any) -> dict[str, Any]:
    els = _planning_module("elements")
    try:
        return work()
    except els.ElementsRefusal as exc:
        return {"ok": False, "reason_code": exc.reason_code, "message": exc.message, **(exc.detail or {})}
    except _planning_module("store").PlanningStoreRefusal as exc:
        return {"ok": False, "reason_code": exc.reason_code, "message": exc.message}
    except studio_core.ProjectError as exc:
        return {"ok": False, **_project_error_response(exc)}


@project_router.post("/projects/elements/read")
async def projects_elements_read(request: ElementsReadRequest) -> dict[str, Any]:
    """Elements (character, place, prop) with their versions and pictures; script and Media names seed them."""
    return await asyncio.to_thread(_elements_answer, lambda: _elements_read(request))


@project_router.post("/projects/elements/write")
async def projects_elements_write(request: ElementsWriteRequest) -> dict[str, Any]:
    """Upsert elements by key (name, kind, versions with pictures) and remove keys, against expected_revision."""
    answer = await asyncio.to_thread(_elements_answer, lambda: _elements_write(request))
    if answer.get("ok"):
        try:
            film_events.media_changed("film_owner:" + request.project_ref.project_id)
        except Exception:  # noqa: BLE001 - an event never fails a route
            pass
    return answer
