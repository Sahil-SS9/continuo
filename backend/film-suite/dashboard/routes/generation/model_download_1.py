from __future__ import annotations


# --- Model downloads from the Image model picker ------------------------------------------------------------------------
# A model the picker cannot offer for want of files can have them loaded from the picker, one file or all of them.
# ComfyUI on this computer: Continuo fetches each file itself (generation/model_fetch.py), from its pinned Hugging Face
# address in workflows/model-sources.json only, into a folder this ComfyUI reads (one of ours it names for that kind in
# GET /internal/folder_paths, compared by text, and that is there already; only subfolders below it are created; a
# folder the engine names is never read unless it is a local path), resumed after an
# interruption, put in place only with the size and sha256 on record and never over a file that is there.
# What the engine has comes from its own lists (GET /experiment/models/<folder> with sizes, else GET /models/<folder>).
# The page sends a family id and file keys, never an address; a download starts only from a request of the page (a
# person's click), an agent call is refused. One file loads at a time, on one background thread; the downloads are kept
# in one private file per Continuo (keyed by engine address), so a reload of the page finds them again.

_DL_SCHEMA = "studio.model-download/1"
_DL_STATE_SCHEMA = "studio.model-downloads/1"
_DL_ID = r"^[a-z0-9][a-z0-9_.\-]{0,79}$"
_DL_KEY = r"^[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+){1,3}$"
_DL_LOCK = _thread.allocate_lock()  # the state file and the one download line
_DL_SAVE_EVERY_BYTES = 64 << 20  # a running file's count is written down this often (the page reads it live)
# A file of workflows/model-sources.json goes only into a model folder, as a model file: its folder one of the kinds the
# catalog knows or ComfyUI's checkpoints (the music workflows' files), its name 1 to 3 parts of letters, digits and
# "._+-" (no "..", no trailing dot or space, no device name such as CON or NUL) ending in one of the catalog's model
# suffixes. checks/model-sources.cjs holds the data file to the same rule.
_DL_FOLDERS = frozenset(_model_catalog_module.FOLDER_KINDS) | {"checkpoints"}
_DL_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,159}")
_DL_DEVICES = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(10)), *(f"LPT{n}" for n in range(10))})
_dl_fetch = _load_h3_conditioning_module("model_fetch.py", "film_suite_model_fetch")
import threading as _dl_threading  # noqa: E402 - the download line's thread and stop flag
_DL_LINE: dict[str, Any] = {"thread": None, "waiting": [], "current": None, "job": None, "stop": None, "done": {}, "checking": {},
                            "unsaved": {}}


def _model_download_state_path() -> Path:
    base = _local_data.records_base()
    return Path(state_root(Path(base) / "hermes")) / "model-downloads.json"


def _dl_read() -> dict[str, Any]:
    try:
        data = json.loads(_win_io.read_text(_model_download_state_path(), encoding="utf-8"))
    except Exception:  # noqa: BLE001 - no file yet, or unreadable: no downloads on record
        return {}
    engines = data.get("engines") if isinstance(data, dict) and data.get("schema") == _DL_STATE_SCHEMA else None
    return engines if isinstance(engines, dict) else {}


def _dl_write(engines: dict[str, Any]) -> None:
    path = _model_download_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"schema": _DL_STATE_SCHEMA, "engines": engines}), encoding="utf-8")
    _win_io.replace(tmp, path)


def _dl_set(engine_key: str, key: str, entry: dict[str, Any] | None) -> None:
    """Write one file's download (None drops it). The caller holds _DL_LOCK."""
    engines = _dl_read()
    tasks = engines.setdefault(engine_key, {})
    if entry is None:
        tasks.pop(key, None)
    else:
        tasks[key] = entry
    if not tasks:
        engines.pop(engine_key, None)
    _dl_write(engines)


def _dl_put(engine_key: str, key: str, entry: dict[str, Any] | None) -> None:
    """Write one file's download; a state file that cannot be written keeps the entry in memory instead, so neither the
    download nor the line depends on it. The caller holds _DL_LOCK."""
    try:
        _dl_set(engine_key, key, entry)
        _DL_LINE["unsaved"].pop((engine_key, key), None)
    except Exception:  # noqa: BLE001 - the page reads the entry from memory until a later write succeeds
        _DL_LINE["unsaved"][(engine_key, key)] = entry


def _dl_tasks(engine_key: str) -> dict[str, Any]:
    """The downloads on record for this engine, with the live count of the running file. A file on record as waiting
    or running that the line no longer carries (Hermes stopped meanwhile) reads as stopped, with what is on disk."""
    with _DL_LOCK:
        tasks = _dl_read().get(engine_key)
        tasks = {k: dict(v) for k, v in tasks.items() if isinstance(v, dict)} if isinstance(tasks, dict) else {}
        for (eng, key), entry in list(_DL_LINE["unsaved"].items()):
            if eng == engine_key:
                if entry is None:
                    tasks.pop(key, None)
                else:
                    tasks[key] = dict(entry)
        carried = {key for eng, key, _job in _DL_LINE["waiting"] if eng == engine_key}
        current = _DL_LINE["current"]
        if current and current[0] == engine_key:
            carried.add(current[1])
            task = tasks.get(current[1])
            if task is not None and task.get("state") == "running":
                task["done_bytes"] = _DL_LINE["done"].get(current[1], task.get("done_bytes", 0))
                if current[1] in _DL_LINE["checking"]:  # a kept part is read back for its sha256: the bytes read so far
                    task["checking_bytes"] = _DL_LINE["checking"][current[1]]
        for key, task in tasks.items():
            if task.get("state") in ("waiting", "running") and key not in carried:
                part = _dl_fetch.part_path(_dl_fetch.long_path(task["dest"])) if isinstance(task.get("dest"), str) else None
                kept = part.stat().st_size if part is not None and part.is_file() else 0
                task.update(state="stopped", done_bytes=kept, code="interrupted", reason="Hermes stopped while the file was loading")
                _dl_put(engine_key, key, task)
    return {key: {k: v for k, v in task.items() if k != "dest"} for key, task in tasks.items()}


def _dl_family_plan(sources: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Per image family, what its wired variants need: a model-sources workflow (all its files) or, for a variant run by
    a render spec (no workflow of its own), its catalog roles: (folder, names), any one name satisfies a role."""
    catalog = _model_catalog_module.load_catalog()
    workflows = sources["workflows"]
    plan: dict[str, list[dict[str, Any]]] = {}
    for family in catalog["families"]:
        if family.get("kind") != "image":
            continue
        needs: list[dict[str, Any]] = []
        for variant in family["variants"]:
            target = ((variant.get("workflow") or {}).get("descriptor") or {}).get("target_id")
            if target in workflows:
                needs.append({"workflow": target})
            elif variant.get("suite_targets"):
                for spec in variant["files"].values():
                    if spec.get("required"):
                        needs.append({"folder": spec["folder"], "names": list(spec["names"]), "targets": list(variant["suite_targets"])})
        if needs:
            plan[family["id"]] = needs
    return plan


def _dl_keys_by_file(sources: dict[str, Any]) -> dict[tuple[str, str], str]:
    return {(entry["folder"], entry["name"]): key for key, entry in sources["models"].items()}


def _dl_family_keys(sources: dict[str, Any], needs: list[dict[str, Any]]) -> set[str]:
    by_file = _dl_keys_by_file(sources)
    keys = {key for need in needs if "workflow" in need for key in sources["workflows"][need["workflow"]]["models"]}
    keys |= {by_file[(need["folder"], name)] for need in needs if "folder" in need for name in need["names"] if (need["folder"], name) in by_file}
    return keys


async def _dl_listing(client: Any, folders: set[str]) -> dict[str, dict[str, int | None]]:
    """name -> size (None when the engine lists names only) per folder, as the engine sees it. Raises when it is gone."""
    out: dict[str, dict[str, int | None]] = {}
    for folder in sorted(folders):
        try:
            rows = await client.model_files(folder)
            out[folder] = {str(row["name"]).replace("\\", "/"): (row.get("size") if isinstance(row.get("size"), int) else None)
                           for row in rows if isinstance(row, dict) and isinstance(row.get("name"), str)}
            continue
        except _comfy_client_module.ComfyClientError as exc:
            if exc.http_status != 404:
                raise
        try:
            names = await client.models(folder)
        except _comfy_client_module.ComfyClientError as exc:
            if exc.http_status != 404:
                raise
            names = []  # the engine has no such folder kind
        out[folder] = {str(name).replace("\\", "/"): None for name in names if isinstance(name, str)} if isinstance(names, list) else {}
    return out


def _dl_place(label: str | None) -> str | None:
    if not label:
        return None
    host = label.rsplit(":", 1)[0].strip("[]")
    return "this computer" if _comfy_endpoint_module.is_loopback_host(host) else host


async def _dl_engine_folders(client: Any) -> dict[str, list[str]] | None:
    """The folders the engine reads model files from, per folder kind (GET /internal/folder_paths, read-only), or None
    when it does not name them."""
    try:
        answer = await client.folder_paths()
    except _comfy_client_module.ComfyClientError:
        return None
    if not isinstance(answer, dict):
        return None
    return {kind: [path for path in paths if isinstance(path, str)] for kind, paths in answer.items()
            if isinstance(kind, str) and isinstance(paths, list)}


class _DlRefused(ValueError):
    """A file Continuo does not put into this engine's folders, with the fact."""

    def __init__(self, code: str, text: str) -> None:
        super().__init__(text)
        self.code, self.text = code, text


def _dl_key(text: str, paths: Any = os.path) -> str:
    """A folder path as text to compare: normpath, then normcase (on Windows case and / against \\). Reads nothing."""
    return paths.normcase(paths.normpath(text))


def _dl_local(text: Any, paths: Any = os.path) -> bool:
    """Whether a folder the engine names is a local path by its text alone: on Windows a drive path (X:\\...), never
    \\\\..., //..., \\\\?\\... nor a path without its drive; elsewhere an absolute path that does not start with //. Reads
    nothing."""
    if not isinstance(text, str) or not text or "\0" in text:
        return False
    key = paths.normpath(text)
    if paths.sep == "\\":
        return re.match(r"[A-Za-z]:\\", key) is not None
    return key.startswith("/") and not key.startswith("//")


def _dl_our_names(root: Path) -> set[str]:
    """The names of one folder of ours as text (_dl_key): as set, resolved (links, junctions, the share behind a
    mapped drive: os.path.realpath) and, on Windows, resolved in its 8.3 form. Only this folder of ours is read."""
    try:
        forms = [os.path.abspath(root), os.path.realpath(root)]
    except (OSError, ValueError):
        return set()
    if os.name == "nt":
        try:
            buffer = ctypes.create_unicode_buffer(32768)
            size = _KERNEL32.GetShortPathNameW(forms[1], buffer, len(buffer))
            if 0 < size < len(buffer):
                forms.append(buffer.value)
        except Exception:  # noqa: BLE001 - no 8.3 form: the other names stay
            pass
    return {_dl_key(form) for form in forms}


def _dl_same_folder(ours: set[str], theirs: str) -> bool:
    """Whether a folder the engine names (a string, _dl_engine_folders) is a folder of ours (its names, _dl_our_names),
    by its text alone. The engine's path is never handed to the system (no stat, isdir, samefile or realpath): a network
    path there makes Windows open a session to its host with the person's logon, and the engine's answer decides that
    host."""
    return _dl_key(theirs) in ours


def _dl_plain(entry: dict[str, Any]) -> tuple[str, list[str]]:
    """(folder, name parts) of a file that is a plain model file in a model folder (see _DL_FOLDERS); else ValueError."""
    folder, name = entry.get("folder"), entry.get("name")
    if folder not in _DL_FOLDERS or not isinstance(name, str):
        raise ValueError("model folder")
    parts = name.split("/")
    if not 1 <= len(parts) <= 3 or any(not _DL_SEGMENT.fullmatch(part) or part.endswith(".") or part.split(".")[0].upper() in _DL_DEVICES
                                       for part in parts):
        raise ValueError("model file name")
    if Path(parts[-1]).suffix.lower() not in _model_catalog_module.MODEL_SUFFIXES:
        raise ValueError("model file suffix")
    return folder, parts


def _dl_target(entry: dict[str, Any], engine_folders: dict[str, list[str]] | None, address: str) -> tuple[Path, Path]:
    """(the folder of the file's kind that this ComfyUI reads, the file's path in it, subfolder included). Only a folder
    of ours, there already, that the engine names for that kind (compared by text, _dl_same_folder): Continuo creates
    subfolders below it, never the folder itself nor the models folder. Raises _DlRefused with the fact."""
    folder, parts = _dl_plain(entry)
    roots = _model_folder_roots(_models_root(), folder)
    if engine_folders is None:
        raise _DlRefused("folders_unknown", "This ComfyUI does not name the folders it reads model files from")
    theirs = engine_folders.get(folder) or []
    for root in roots:
        ours = _dl_our_names(root)
        if any(_dl_same_folder(ours, path) for path in theirs) and _dl_fetch.long_path(root).is_dir():
            return root, root.joinpath(*parts)
    main = roots[0]
    if not _dl_fetch.long_path(main.parent).is_dir():
        raise _DlRefused("not_read", f"There is no models folder {main.parent} on this computer")
    if not _dl_fetch.long_path(main).is_dir():
        raise _DlRefused("not_read", f"There is no {main.name} folder in {main.parent}")
    if not theirs:
        raise _DlRefused("not_read", f"ComfyUI at {address} names no folder for {folder}")
    # Only a local path of the engine's is looked at on disk or named back (one that is there, if any).
    local = [path for path in theirs if _dl_local(path)]
    if not local:
        raise _DlRefused("not_read", f"ComfyUI at {address} reads {folder} from a folder that is not a local path, not from {main}")
    named = next((path for path in local if os.path.isdir(path)), local[0])
    # Quoted as _dl_local read it (normpath: text only): C:\..\x\..\\host\share is the folder C:\host\share, not a share.
    raise _DlRefused("not_read", f"ComfyUI at {address} reads {folder} from {os.path.normpath(named)}, not from {main}")


def _dl_why(entry: dict[str, Any], on: str | None, engine_folders: dict[str, list[str]] | None, address: str) -> tuple[str, str] | None:
    """Why Continuo cannot load this file into the engine, or None."""
    if not entry.get("url") or not _dl_fetch.pinned(str(entry["url"])):
        return "no_source", "No pinned download address is on record for this file"
    if entry.get("gated"):
        return "gated", "Gated at Hugging Face: the file needs a sign-in and an accepted licence there"
    if not isinstance(entry.get("bytes"), int) or not _dl_fetch.SHA256.fullmatch(str(entry.get("sha256") or "")):
        return "no_check", "No size and sha256 are on record, so the file could not be checked"
    if on != "this computer":
        return "elsewhere", f"ComfyUI runs on {on}; Continuo loads model files only for a ComfyUI on this computer"
    try:
        _base, dest = _dl_target(entry, engine_folders, address)
    except _DlRefused as exc:
        return exc.code, exc.text
    except ValueError as exc:
        if getattr(exc, "comfy_folder_setting", False):
            return "folder_invalid", str(exc)
        return "name", "The folder and name on record are not a model file in a model folder"
    if _dl_fetch.long_path(dest).is_file():
        return "here_unlisted", f"It is on this computer in {dest.parent}; the engine does not list it"
    return None


def _dl_forget_lists(origin: str | None, label: str | None) -> None:
    """A file arrived on the engine at ``origin``: every list kept from that address is read anew at once (the model-file
    and LoRA caches and the availability lists together, image/model_files_1.py), and so are that engine's readiness
    answers. Lists kept from another address stay: the address changed while the file loaded, they are another engine's."""
    _image_engine_lists_drop(origin)
    try:
        _image_readiness_module().forget(label)
    except Exception:  # noqa: BLE001 - an older readiness module keeps its 15 s cache
        pass


def _dl_one(engine_key: str, key: str, job: dict[str, Any], stop: Any) -> None:
    """Load one file of the line and record how it ended."""
    task = {**job["task"], "state": "running", "updated": time.time()}
    with _DL_LOCK:
        _dl_put(engine_key, key, task)
    saved = [0]

    def checking(count: int) -> None:
        _DL_LINE["checking"][key] = count

    def progress(count: int) -> None:
        _DL_LINE["checking"].pop(key, None)
        _DL_LINE["done"][key] = count
        if count - saved[0] >= _DL_SAVE_EVERY_BYTES:
            saved[0] = count
            with _DL_LOCK:
                _dl_put(engine_key, key, {**task, "done_bytes": count, "updated": time.time()})

    dest = _dl_fetch.long_path(job["dest"])
    result: dict[str, Any]
    try:
        clean = _dl_fetch.fetch(job["url"], dest, job["bytes"], job["sha256"], base=Path(job["base"]), stop=stop, progress=progress,
                                checking=checking)
        result = {"state": "done", "done_bytes": job["bytes"], "checked": "sha256"}
        if not clean:  # the file is in place; a file stayed under the part's name (held open by another program, or another writer's)
            result["leftover"] = dest.name + _dl_fetch.PART_SUFFIX
    except _dl_fetch.Stopped:
        part = _dl_fetch.part_path(dest)
        result = {"state": "stopped", "done_bytes": part.stat().st_size if part.is_file() else 0}
    except _dl_fetch.FetchError as exc:
        part = _dl_fetch.part_path(dest)
        kept = part.stat().st_size if exc.part_kept and part.is_file() else 0
        result = {"state": "failed", "code": exc.code, "reason": exc.text, "done_bytes": kept}
    except Exception:  # noqa: BLE001 - finite and path-free on the page
        result = {"state": "failed", "code": "failed", "reason": "The download failed", "done_bytes": 0}
    with _DL_LOCK:
        _dl_put(engine_key, key, {**task, **result, "updated": time.time()})
    if result["state"] == "done":
        _dl_forget_lists(job.get("origin"), engine_key)


def _dl_line() -> None:
    """The download line: one file after the other, until none waits. Whatever happens to one file, the line goes on,
    and the thread always gives up its place, so the next Download starts a new one."""
    me = _dl_threading.current_thread()
    try:
        while True:
            with _DL_LOCK:
                if not _DL_LINE["waiting"]:
                    _DL_LINE.update(thread=None, current=None, job=None, stop=None)
                    _DL_LINE["done"].clear()
                    return
                engine_key, key, job = _DL_LINE["waiting"].pop(0)
                stop = _dl_threading.Event()
                _DL_LINE.update(current=(engine_key, key), job=job, stop=stop)
                _DL_LINE["done"][key] = 0
            try:
                _dl_one(engine_key, key, job, stop)
            except Exception:  # noqa: BLE001 - the next file is not held up by this one
                pass
            finally:
                with _DL_LOCK:
                    _DL_LINE.update(current=None, job=None, stop=None)
                    _DL_LINE["checking"].pop(key, None)
    finally:
        with _DL_LOCK:
            if _DL_LINE["thread"] is me:
                _DL_LINE.update(thread=None, current=None, job=None, stop=None)


def _dl_space_short(jobs: list[dict[str, Any]]) -> str | None:
    """The fact when files to load need more than their disk has free: per disk, what is still to come of each file
    (its size on record less its part on disk) together, beside the space a download keeps free; or None."""
    need: dict[int, list[Any]] = {}
    for job in jobs:
        base = _dl_fetch.long_path(job["base"])
        part = _dl_fetch.part_path(_dl_fetch.long_path(job["dest"]))
        have = part.stat().st_size if part.is_file() else 0
        slot = need.setdefault(os.stat(base).st_dev, [job["base"], 0])
        slot[1] += max(int(job["bytes"]) - have, 0)
    for folder, count in need.values():
        free = _dl_fetch.shutil.disk_usage(_dl_fetch.long_path(folder)).free
        if free < count + _dl_fetch.SPARE_BYTES:
            return (f"The disk of {folder} has {_dl_fetch.amount(free)} free; these files need {_dl_fetch.amount(count)}, and "
                    f"{_dl_fetch.amount(_dl_fetch.SPARE_BYTES)} stay free beside them")
    return None


async def _dl_nodes_missing(client: Any, plan: dict[str, list[dict[str, Any]]]) -> dict[str, list[str] | None]:
    """Per family, the node classes the engine lacks for its wired targets (the readiness answer the picker uses)."""
    targets: dict[str, set[str]] = {}
    for family_id, needs in plan.items():
        targets[family_id] = {need["workflow"] for need in needs if "workflow" in need} | {t for need in needs for t in need.get("targets", ())}
    wanted = sorted(set().union(*targets.values())) if targets else []
    try:
        answers = await _image_readiness_module().catalog_readiness(wanted, client=client)
    except Exception:  # noqa: BLE001 - unchecked, never a claim
        return {family_id: None for family_id in plan}
    out: dict[str, list[str] | None] = {}
    for family_id, ids in targets.items():
        rows = [answers.get(t) for t in sorted(ids)]
        if any(not isinstance(row, dict) or row.get("state") in ("unreachable", "unknown_target") for row in rows):
            out[family_id] = None
            continue
        out[family_id] = sorted({name for row in rows for name in row.get("missing_classes") or ()})
    return out


async def _dl_answer(*, plan_wanted: bool, started: list[str] | None = None) -> Any:
    """The one answer of every route: engine, downloads; with plan_wanted, per family what is missing and why."""
    sources = _model_sources()
    try:
        engine_key = _comfy_endpoint_module.comfy_label()
    except ValueError:
        engine = _comfy_endpoint_module.engine_state()
        return {"schema": _DL_SCHEMA, "engine": {**engine, "on": None}, "tasks": {}, **({"families": {}, "files": {}} if plan_wanted else {})}
    on = _dl_place(engine_key)
    out: dict[str, Any] = {"schema": _DL_SCHEMA, "engine": {"reachable": True, "address": engine_key, "on": on},
                           "check": "sha256" if on == "this computer" else None, "tasks": _dl_tasks(engine_key)}
    if started is not None:
        out["started"] = started
    if not plan_wanted:
        return out
    client = _comfy_client_module.ComfyUIClient()
    plan = _dl_family_plan(sources)
    by_file = _dl_keys_by_file(sources)
    folders = {sources["models"][key]["folder"] for needs in plan.values() for need in needs if "workflow" in need
               for key in sources["workflows"][need["workflow"]]["models"]}
    folders |= {need["folder"] for needs in plan.values() for need in needs if "folder" in need}
    try:
        listing = await _dl_listing(client, folders)
    except _comfy_client_module.ComfyClientError:
        state = _comfy_endpoint_module.engine_state(answered=False)
        out["engine"] = {**out["engine"], "reachable": False, "reason": state.get("reason")}
        out.update(families={}, files={})
        return out
    engine_folders = await _dl_engine_folders(client) if on == "this computer" else None
    files: dict[str, Any] = {}
    families: dict[str, Any] = {}

    def look(key: str) -> str | None:
        entry = sources["models"][key]
        if entry.get("optional") is True:
            return None
        size = listing.get(entry["folder"], {}).get(entry["name"], "absent")
        if size != "absent" and (size is None or size == entry.get("bytes")):
            return None
        if key not in files:
            state = "different" if size != "absent" else "missing"
            if state == "different":
                counts = (size, entry.get("bytes") or 0)
                sizes = [_dl_fetch.amount(count) for count in counts]
                # Two sizes that read the same once rounded, or lie within a thousandth of each other (999999 bytes and
                # 1 MB read "1000 KB" and "1 MB"): the bytes, so the sentence never names one size twice.
                if sizes[0] == sizes[1] or abs(counts[0] - counts[1]) * 1000 < max(counts):
                    sizes = [f"{count} bytes" for count in counts]
                why = ("different", f"The engine has another file of this name ({sizes[0]}, {sizes[1]} on record)")
            else:
                why = _dl_why(entry, on, engine_folders, engine_key)
            row = {"name": entry["name"], "folder": entry["folder"], "bytes": entry.get("bytes"), "license": entry.get("license"),
                   "gated": bool(entry.get("gated")), "state": state, "can": why is None,
                   "why": None if why is None else {"code": why[0], "text": why[1]},
                   **({"url": entry["url"]} if why is not None and entry.get("url") else {})}
            if why is None:
                _base, dest = _dl_target(entry, engine_folders, engine_key)
                row["into"] = str(dest.parent)  # the dialog names the folder the file goes into
                part = _dl_fetch.part_path(_dl_fetch.long_path(dest))
                if part.is_file():
                    row["part_bytes"] = part.stat().st_size
            files[key] = row
        return key

    # A file loaded earlier that the engine lists no longer (moved or deleted since) is not loaded any more: its record
    # goes, so it can be loaded again.
    with _DL_LOCK:
        for key, task in list(out["tasks"].items()):
            entry = sources["models"].get(key)
            if task.get("state") == "done" and entry and entry["name"] not in listing.get(entry["folder"], {entry["name"]: None}):
                _dl_put(engine_key, key, None)
                out["tasks"].pop(key)

    for family_id, needs in plan.items():
        missing: list[str] = []
        unsourced: list[str] = []
        for need in needs:
            if "workflow" in need:
                keys = [look(key) for key in sources["workflows"][need["workflow"]]["models"]]
            else:
                names = listing.get(need["folder"], {})
                if any(name in names for name in need["names"]):
                    continue
                known = [by_file[(need["folder"], name)] for name in need["names"] if (need["folder"], name) in by_file]
                if not known:
                    unsourced.append(f"{need['folder']}/{need['names'][0]}")
                    continue
                keys = [look(known[0])]
            missing.extend(key for key in keys if key and key not in missing)
        if missing or unsourced:
            families[family_id] = {"missing": missing, **({"unsourced": unsourced} if unsourced else {})}
    nodes = await _dl_nodes_missing(client, {fid: plan[fid] for fid in families})
    for family_id, names in nodes.items():
        families[family_id]["nodes_missing"] = names
    out.update(families=families, files=files)
    return out


class ModelDownloadValidationRoute(APIRoute):
    """A bad body is a finite error that names no value."""

    def get_route_handler(self):
        original_route_handler = super().get_route_handler()

        async def finite_handler(request):
            try:
                return await original_route_handler(request)
            except RequestValidationError:
                return JSONResponse(status_code=422, content={"error": {"code": "invalid_request", "message":
                    "The request holds more than a family id and the keys of its files (folder/name)"}})

        return finite_handler


model_download_router = APIRouter(route_class=ModelDownloadValidationRoute)


def _dl_keys_valid(value: list[str]) -> list[str]:
    if len(set(value)) != len(value) or any(len(key) > 300 or not re.fullmatch(_DL_KEY, key) for key in value):
        raise ValueError("files")
    return value


class ModelDownloadStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    family: str = Field(min_length=1, max_length=80, pattern=_DL_ID)
    files: list[str] = Field(min_length=1, max_length=32)

    @field_validator("files")
    @classmethod
    def _keys(cls, value: list[str]) -> list[str]:
        return _dl_keys_valid(value)


class ModelDownloadStopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    files: list[str] = Field(min_length=1, max_length=32)

    @field_validator("files")
    @classmethod
    def _keys(cls, value: list[str]) -> list[str]:
        return _dl_keys_valid(value)


def _dl_error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


@model_download_router.get("/models/download")
async def models_download(request: Request) -> Any:
    """Running and finished downloads; with plan=1 also per image family the files the engine lacks, each with size,
    licence, gated and whether Continuo can load it (else why). Reads the engine's lists; never starts work."""
    try:
        return await _dl_answer(plan_wanted=request.query_params.get("plan") == "1")
    except Exception:  # noqa: BLE001 - finite, path-free plugin boundary
        return _dl_error(503, "model_download_unavailable", "The download state is unavailable")


@model_download_router.post("/models/download/start")
async def models_download_start(request: ModelDownloadStartRequest) -> Any:
    """Load the named files of one family (a click on the page; never an agent call). Answers at once with the
    downloads (``started`` names the files put on the line now); the page follows them with GET /models/download."""
    if _film_caller() == "hermes":
        return _dl_error(403, "person_only", "A download starts only from a click on the page")
    try:
        sources = _model_sources()
        plan = _dl_family_plan(sources)
    except Exception:  # noqa: BLE001
        return _dl_error(503, "model_download_unavailable", "The model source list is unavailable")
    if request.family not in plan:
        return _dl_error(404, "unknown_family", "That model family has no files on record")
    if any(key not in _dl_family_keys(sources, plan[request.family]) for key in request.files):
        return _dl_error(422, "file_not_in_family", "A named file is not a file of that model family")
    try:
        engine_key = _comfy_endpoint_module.comfy_label()
        origin = _comfy_endpoint_module.comfy_origin()
    except ValueError:
        return _dl_error(409, "engine_address_invalid", _comfy_endpoint_module.invalid_reason())
    on = _dl_place(engine_key)
    if on != "this computer":
        return _dl_error(409, "elsewhere", f"ComfyUI runs on {on}; Continuo loads model files only for a ComfyUI on this computer")
    client = _comfy_client_module.ComfyUIClient()
    try:
        listing = await _dl_listing(client, {sources["models"][key]["folder"] for key in request.files})
    except _comfy_client_module.ComfyClientError:
        return _dl_error(503, "engine_unreachable", _comfy_endpoint_module.engine_state(answered=False).get("reason") or "The engine does not answer")
    engine_folders = await _dl_engine_folders(client)
    started: list[str] = []
    jobs: list[tuple[str, dict[str, Any]]] = []
    with _DL_LOCK:
        carried = {key for eng, key, _job in _DL_LINE["waiting"] if eng == engine_key}
        if _DL_LINE["current"] and _DL_LINE["current"][0] == engine_key:
            carried.add(_DL_LINE["current"][1])
        for key in request.files:
            entry = sources["models"][key]
            if key in carried:
                continue  # a second click: the first one's download goes on
            if entry["name"] in listing.get(entry["folder"], {}):
                continue  # on the engine already (a different file of that name is never replaced)
            if _dl_why(entry, on, engine_folders, engine_key) is not None:
                continue  # by hand; also a file loaded a moment ago that the engine's list has not caught up with
            base, dest = _dl_target(entry, engine_folders, engine_key)
            task = {"state": "waiting", "bytes": entry["bytes"], "done_bytes": 0, "family": request.family, "how": "here",
                    "started": time.time(), "updated": time.time(), "dest": str(dest)}
            jobs.append((key, {"task": task, "url": entry["url"], "dest": task["dest"], "base": str(base), "bytes": entry["bytes"],
                               "sha256": entry["sha256"], "origin": origin}))
        # The whole set must fit, with the files already on the line: a disk too small loads none of them.
        try:
            short = _dl_space_short([job for _key, job in jobs] + [job for _eng, _key, job in _DL_LINE["waiting"]]
                                    + ([_DL_LINE["job"]] if _DL_LINE["job"] else []))
        except OSError:
            short = None  # unread here; each file's own check before its first byte still holds
        if short:
            return _dl_error(507, "disk_space", short)
        for key, job in jobs:
            _dl_put(engine_key, key, job["task"])
            _DL_LINE["waiting"].append((engine_key, key, job))
            started.append(key)
        if started and _DL_LINE["thread"] is None:
            thread = _dl_threading.Thread(target=_profile_context().run, args=(_dl_line,), name="film-suite-model-download", daemon=True)
            _DL_LINE["thread"] = thread
            thread.start()
    return await _dl_answer(plan_wanted=False, started=started)


@model_download_router.post("/models/download/stop")
async def models_download_stop(request: ModelDownloadStopRequest) -> Any:
    """Stop the named downloads: a waiting file leaves the line, the running one stops after its current block. What
    has arrived stays beside the destination, so the next Download goes on from there."""
    try:
        engine_key = _comfy_endpoint_module.comfy_label()
    except ValueError:
        return _dl_error(409, "engine_address_invalid", _comfy_endpoint_module.invalid_reason())
    with _DL_LOCK:
        tasks = _dl_read().get(engine_key) or {}
        for key in request.files:
            if _DL_LINE["current"] == (engine_key, key) and _DL_LINE["stop"] is not None:
                _DL_LINE["stop"].set()
                continue
            waiting = [item for item in _DL_LINE["waiting"] if item[0] == engine_key and item[1] == key]
            for item in waiting:
                _DL_LINE["waiting"].remove(item)
                if isinstance(tasks.get(key), dict):
                    _dl_put(engine_key, key, {**tasks[key], "state": "stopped", "updated": time.time()})
    return await _dl_answer(plan_wanted=False)


router.include_router(model_download_router)
