"""Wire-order graph hashes from the unchanged compilers (not canonical sorted JSON)."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

from tests.backend.helpers import repository_root
from tests.backend.test_h3_controls import FRAMES, REFS, _load, _media, _scalars
from tests.backend.test_krea2_create_adapter import _load_package, _PACKAGE_NAME
from tests.backend.test_krea2_render_spec_v2 import BASIS, POLICY


def wire(graph):
    return sha256(json.dumps(graph, ensure_ascii=False).encode("utf-8")).hexdigest()


def modules():
    _load_package()
    return [import_module(f"{_PACKAGE_NAME}.{name}") for name in (
        "image_workflow_contract", "image_contract", "krea2_create_adapter", "krea2_render_spec")]


def catalog_request(contract, target, **overrides):
    descriptor = contract.entries()[target][1]["descriptor"]
    prompt = '{"caption":"Écharpe rouge"}' if target == "ideogram4-create-v1" else "Écharpe rouge"
    return {"target_id": target, "schema": descriptor["request_schema"], "prompt": prompt, "references": [],
            "controls": {**{c["id"]: c["default"] for c in descriptor["controls"]}, **overrides}}


def test_image_graph_bytes_without_sampling(monkeypatch):
    contract, image, krea, spec = modules()
    monkeypatch.setattr(contract.model_catalog, "model_file_bytes", lambda *_: None)
    graphs = {}
    for target, (_, entry) in contract.entries().items():
        if entry["descriptor"]["capabilities"]["edit"]:
            continue
        request = catalog_request(contract, target)
        graphs[target] = contract.run.compile_request(contract.compiler(target), request)
        if target == "minimax-h3-image-create-v1":
            large = catalog_request(contract, target, megapixels=20.0)
            graphs[target + ":large"] = contract.run.compile_request(contract.compiler(target), large)
    adapter = krea.Krea2CreateAdapter(object())
    for profile in ("turbo", "raw"):
        v1 = {**spec.default_spec(42, 1024, 1024), "profile": profile}
        v2 = spec.default_spec_v2(42, 1024, 1024, profile)
        for render in (v1, v2):
            graphs[f"krea2:{profile}:{render['schema'][-1]}"] = adapter.compile_render_spec(render, "Écharpe rouge", check_files=False)
    plain = image.build_snapshot("Écharpe rouge", 42, 1024, 1024, BASIS, POLICY)
    graphs["krea2:implicit"] = adapter.compile_graph(plain)
    actual = {name: wire(graph) for name, graph in graphs.items()}
    assert actual == GOLDEN["image"]


def test_video_graph_bytes_around_shared_sampling():
    video = _load("sampling_golden_video", "h3_conditioning.py")
    controls = video._h3_controls()
    sigmas = [1, .9, .8, .6, .3, .1, 0]
    passes = [{"steps": 3, "sampler": "er_sde", "noise": True, "s_noise": .75},
              {"steps": 3, "sampler": "lcm", "noise": False, "s_noise": 1., "s_noise_end": .9}]
    cases = {"legacy": {}, "passes": {"recipe": "custom", "passes": passes}, "curve": {"sigmas": sigmas},
             "both": {"recipe": "custom", "passes": passes, "sigmas": sigmas},
             "sandwich": {"recipe": "sandwich", "sigmas": [1, .95, *sigmas[1:]], "steps": 7}, "shark": {"engine": "shark", "sigmas": sigmas}}
    graphs = {}
    for target in (FRAMES, REFS):
        profile = video.load_h3_profile(target, repository_root() / "workflows")
        ref = {} if target == FRAMES else {"reference_images": ["C:/synthetic/ref.png"]}
        for case, options in cases.items():
            if target == REFS and case != "legacy" and case not in {"passes", "curve", "both"}:
                continue
            args = _scalars(**{"steps": 6, **ref, **options})
            media = _media(video, {k: v for k, v in args.items() if k not in controls.CONTROL_KEYS}, target)
            graph = video.compile_h3_conditioning_request(graph=profile.graph, manifest=profile.manifest, args=args, media=media)["graph"]
            graphs[f"{target}:{case}"] = wire(graph)
    assert graphs == GOLDEN["video"]


GOLDEN = json.loads(Path(__file__).with_name("fixtures").joinpath("sampling-graph-golden.json").read_text(encoding="utf-8"))
