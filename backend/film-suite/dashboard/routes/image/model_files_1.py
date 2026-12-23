from __future__ import annotations


# --- WP6 M2: model files per Krea 2 file role ------------------------------
# The lists come from the running engine's /object_info loader inputs (GET
# only, cached briefly).  A file outside the catalog may be submitted only when
# its bare name is an exact member of this live list; the render-spec contract
# then checks it is a regular file in one of the role's model folders.
_IMAGE_MODEL_LOADERS = {"diffusion_model": ("UNETLoader", "unet_name"),
                        "text_encoder": ("CLIPLoader", "clip_name"),
                        "vae": ("VAELoader", "vae_name")}
_IMAGE_MODEL_FILES_TTL_SECONDS = 30.0
_IMAGE_MODEL_FILES_CACHE: dict[str, Any] = {"until": 0.0, "lists": None}
# The address every engine list kept in this process was read from: the model-file cache above, the LoRA cache
# (loras_1.py) and the availability lists (model_availability). One mark for all three, so they change together.
_IMAGE_ENGINE_LISTS_FROM: dict[str, Any] = {"origin": None}


def _image_engine_lists_drop(origin: str | None) -> None:
    """Every list kept from ``origin`` is dropped: both caches and the availability lists together, never the
    availability lists alone (a cache would then answer for up to 30 s without recording them again, and its files would
    count as missing). Lists kept from another address stay: they are another engine's."""
    if _IMAGE_ENGINE_LISTS_FROM["origin"] == origin:
        _IMAGE_MODEL_FILES_CACHE.update(until=0.0, lists=None)
        _IMAGE_LORA_CACHE.update(until=0.0, names=None)
        _image_model_availability().forget_live()


def _image_engine_lists_from(origin: str | None) -> None:
    """Before anything read from ``origin`` is kept or answered, every list kept from another address is dropped: both
    caches and the availability lists together, once. ``None``: nothing is kept (the engine on this computer, whose
    address is not asked for)."""
    if _IMAGE_ENGINE_LISTS_FROM["origin"] != origin:
        _image_engine_lists_drop(_IMAGE_ENGINE_LISTS_FROM["origin"])
        _IMAGE_ENGINE_LISTS_FROM["origin"] = origin


def _image_engine_lists_kept(origin: str) -> bool:
    """True when lists just read from ``origin`` may be kept: the address did not change while they were read (an
    answer of the old address that arrives after a switch is never kept for the new one)."""
    try:
        return _IMAGE_ENGINE_LISTS_FROM["origin"] == origin and _comfy_endpoint_module.comfy_origin() == origin
    except ValueError:
        return False


def _image_engine_lists_local() -> None:
    """The engine runs on this computer and is not asked (opening Image must not wait for a local port): lists kept
    from another address are dropped without asking it, so the folders here answer at once."""
    kept = _IMAGE_ENGINE_LISTS_FROM["origin"]
    if kept is None:
        return
    try:
        configured = _comfy_endpoint_module.configured_origin()
    except ValueError:
        configured = None
    if (kept != configured) if configured else not _comfy_endpoint_module.is_loopback_host(urlparse(kept).hostname):
        _image_engine_lists_from(None)


class ImageModelFilesRequest(_ProjectRequest):
    schema_: Literal["studio.image-producer-operation/1"] = Field(alias="schema")
    kind: Literal["image_producer_model_files"]
    refresh: bool = False


def _image_loader_options(body: Any, class_name: str, field: str) -> list[str]:
    info = body.get(class_name) if isinstance(body, dict) else None
    spec = (((info or {}).get("input") or {}).get("required") or {}).get(field) if isinstance(info, dict) else None
    values: Any = []
    if isinstance(spec, list) and spec:
        if isinstance(spec[0], list):
            values = spec[0]
        elif len(spec) > 1 and isinstance(spec[1], dict):
            values = spec[1].get("options") or []
    return [value for value in values if isinstance(value, str)][:4096]


async def _image_live_model_files(refresh: bool = False) -> dict[str, list[str]]:
    """Loader options per role; raises the client's error when unreachable. Kept for the address they were read from
    (``_image_engine_lists_from``)."""
    now = time.monotonic()
    origin = _comfy_endpoint_module.comfy_origin()
    _image_engine_lists_from(origin)
    cached = _IMAGE_MODEL_FILES_CACHE["lists"]
    if not refresh and cached is not None and now < _IMAGE_MODEL_FILES_CACHE["until"]:
        return cached
    client = _comfy_client_module.ComfyUIClient()
    lists: dict[str, list[str]] = {}
    try:
        for role, (class_name, field) in _IMAGE_MODEL_LOADERS.items():
            lists[role] = _image_loader_options(await client.object_info(class_name), class_name, field)
    except Exception:
        # w24-models: an engine that does not answer is read anew (a restart); a failure of an address that is no
        # longer in use leaves the lists of the one that is.
        _image_engine_lists_drop(origin)
        raise
    if not _image_engine_lists_kept(origin):
        return lists
    _IMAGE_MODEL_FILES_CACHE.update(until=now + _IMAGE_MODEL_FILES_TTL_SECONDS, lists=lists)
    availability = _image_model_availability()
    availability.record_live({availability.folder_of(role): names for role, names in lists.items()},
                             ttl=_IMAGE_MODEL_FILES_TTL_SECONDS)
    return lists


async def _image_engine_model_lists() -> None:
    """Read the engine's model lists (kept briefly) before answering which files are installed: a ComfyUI on another
    computer keeps its model folders there. An engine that does not answer leaves this computer's folders to answer.
    An engine on this computer is not asked: its folders are here, and opening Image must not wait for a local port
    that refuses or does not answer."""
    if not _image_engine_elsewhere():
        _image_engine_lists_local()
        return
    try:
        await _image_live_model_files()
    except Exception:  # noqa: BLE001 - engine not answering: the folders answer (the read dropped its own lists)
        return


def _image_model_availability() -> Any:
    """w24-models: the one answer to "can ComfyUI load this file" (live list, else its folders)."""
    from importlib import import_module
    return import_module(_image_contract_module().__package__ + ".model_availability")


async def _image_model_missing(spec: Any) -> JSONResponse | None:
    """w24-models item 4: a recipe naming a file ComfyUI cannot load is refused at submit, named.

    The engine's lists are read first (cached briefly), so a file on another drive through
    extra_model_paths counts; an engine that does not answer leaves the folder fallback.
    """
    from importlib import import_module
    spec_module = import_module(_image_contract_module().__package__ + ".krea2_render_spec")
    missing: list[dict[str, Any]] = []
    for refresh in (False, True):  # a missing file is re-read once: a model installed a moment ago counts
        for read in (_image_live_model_files, _image_live_loras):
            try:
                await read(refresh)
            except Exception:  # noqa: BLE001 - engine down: folders answer (the read dropped its own lists)
                continue
        try:
            missing = await asyncio.to_thread(spec_module.missing_files, spec)
        except ValueError:
            return None  # malformed: the contract's own refusal follows
        if not missing:
            return None
    first = missing[0]
    return JSONResponse(status_code=422, content={"error": {
        "code": "model_file_missing", "message": f"Model file missing: {first['name']} ({first['folder']})",
        "missing": missing}})


def _image_non_image_files(catalog, manifests):
    """Use declared file roles and target types, never the spelling of a model name."""
    uses = {}

    def record(data, kind):
        if isinstance(data, dict):
            folder = data.get("folder")
            if isinstance(folder, str):
                for name in (*data.get("names", []), data.get("name"), data.get("filename")):
                    if isinstance(name, str):
                        uses.setdefault(name, set()).add((folder, kind))
            data = list(data.values())
        if isinstance(data, list):
            for value in data:
                record(value, kind)

    for family in catalog["families"]:
        for variant in family["variants"]:
            record(variant["files"], family["kind"])
    for manifest in manifests:
        kind, schema = manifest.get("kind"), manifest.get("schema")
        if kind is None and schema == "studio.comfy-workflow/1" and (manifest.get("output") or {}).get("mime") == "video/mp4":
            kind = "video"
        if kind is None and schema in {"studio.audio-stems-workflow/1", "studio.audio-effects-workflow/1"}:
            kind = "audio"
        record(manifest, kind)
    return frozenset((folder, name) for name, refs in uses.items()
                     if all(kind in {"audio", "music", "voice", "video"} for _, kind in refs) for folder, _ in refs)


try:
    _file_manifests = [json.loads(path.read_bytes()) for path in _comfy_workflow_root().glob("*/manifest.json")]
    _upscale_manifest = importlib.import_module(_GENERATION_PACKAGE_NAME + ".image_upscale").MANIFEST
    if not _file_manifests:
        raise ValueError("Target manifests unavailable")
    _file_manifests.append({"kind": "image", "models": [
        {"folder": folder, "name": _upscale_manifest[key]} for key, folder in
        (("model", "diffusion_models"), ("vae", "vae"))]})
    _IMAGE_NON_IMAGE_FILES = _image_non_image_files(_model_catalog_module.catalog_view(), _file_manifests)
except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError):
    _IMAGE_NON_IMAGE_FILES = frozenset()  # Without complete evidence, show the file.


def _image_model_files_rows(spec_module: Any, lists: dict[str, list[str]]) -> dict[str, list[dict[str, Any]]]:
    choices = spec_module.v2_file_choices()
    rows: dict[str, list[dict[str, Any]]] = {}
    for role, names in lists.items():
        known = {item["name"]: item["variant"] for item in choices.get(role, [])}
        rows[role] = [
            {"name": name, "known": name in known, **({"variant": known[name]} if name in known else {})}
            for name in sorted(set(names), key=str.lower)
            if name in known or (spec_module.custom_file_folder(role, name) is not None and not any(
                (folder, name) in _IMAGE_NON_IMAGE_FILES for folder in spec_module.V2_ROLE_FOLDERS[role]))
        ]
    return rows


def _image_model_files_local(spec_module: Any) -> dict[str, list[dict[str, Any]]]:
    """Per role, the model files in the role's ComfyUI folders (engine down), tagged like the live rows."""
    availability = _image_model_availability()
    root = Path(spec_module.MODEL_ROOT)
    lists: dict[str, list[str]] = {}
    for role in _IMAGE_MODEL_LOADERS:
        names: list[str] = []
        for folder in availability.local_roots(availability.folder_of(role), root):
            try:
                names += [entry.name for entry in Path(folder).iterdir() if entry.is_file() and not entry.is_symlink()]
            except OSError:
                continue
        lists[role] = names[:4096]
    return _image_model_files_rows(spec_module, lists)


@project_router.post("/projects/image-producer/model-files")
async def image_producer_model_files(request: ImageModelFilesRequest) -> Any:
    """Krea 2 model picker rows for the diffusion model, text encoder and VAE loaders."""
    from importlib import import_module
    spec_module = import_module(_image_contract_module().__package__ + ".krea2_render_spec")
    try:
        lists = await _image_live_model_files(request.refresh)
    except Exception:  # noqa: BLE001 - engine not answering is a state, not an error
        # w24-models item 2: the engine is down, so the files come from the folders ComfyUI lists them from
        # (models/ + extra_model_paths.yaml) as ``local``; ``roles`` stays the engine's own (none).
        local = await asyncio.to_thread(_image_model_files_local, spec_module)
        return {"schema": "studio.image-model-files/1", "state": "unreachable", "roles": None, "local": local}
    rows = await asyncio.to_thread(_image_model_files_rows, spec_module, lists)
    return {"schema": "studio.image-model-files/1", "state": "ready", "roles": rows}


async def _image_model_files_admit(spec: Any) -> JSONResponse | None:
    """A v2 spec naming a non-catalog file needs that name in the live list."""
    if not isinstance(spec, dict) or spec.get("schema") != "studio.krea2-render-spec/2" or not isinstance(spec.get("files"), dict):
        return None
    from importlib import import_module
    choices = import_module(_image_contract_module().__package__ + ".krea2_render_spec").v2_file_choices()
    custom = {role: name for role, name in spec["files"].items()
              if role in _IMAGE_MODEL_LOADERS and name not in {item["name"] for item in choices.get(role, [])}}
    if not custom:
        return None
    try:
        lists = await _image_live_model_files()
    except Exception:  # noqa: BLE001
        return _edit_engine_unreachable()
    for role, name in custom.items():
        if type(name) is not str or name not in lists.get(role, []):
            return _edit_error(422, "model_file_unknown", f"The image engine does not list the {role} file {name}")  # w45-s4 item 6
    return None


# w45-s4 item 4: a Krea 2 submit (producer_1 image_producer_submit) asks the one readiness answer for its own spec after
# the file checks; the engine answering and unable to take this graph refuses 503 image_target_not_ready with the facts
# (as workflow-submit does). An engine that does not answer leaves the submit as before (the coordinator reports it).
_image_model_missing_before_w45 = _image_model_missing


async def _image_model_missing(spec: Any, sampling: dict | None = None) -> JSONResponse | None:  # noqa: F811 - append-only extension
    refused = await _image_model_missing_before_w45(spec)
    if refused is not None or not isinstance(spec, dict):
        return refused
    try:
        answer = await _image_readiness_module().image_target_readiness(
            _image_readiness_module().KREA2_TARGET, client=_comfy_client_module.ComfyUIClient(), request={"render_spec": spec, **({"sampling": sampling} if sampling else {})})
    except ValueError:
        return None  # malformed: the contract's own refusal follows
    if answer.get("state") == "unreachable" and sampling:
        return _edit_engine_unreachable()
    if answer.get("state") in ("unreachable", "ready_static"):
        return None
    return _image_not_ready(answer)
