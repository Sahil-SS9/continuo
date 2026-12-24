"""w41-qwen2 item 3: an absent Qwen system prompt is the published behaviour, stated as a fact, never "missing".

Without the official text for the chosen rewriter (absent, or another text under its name) the enhancer runs as after
w41 round one: no system prompt, thinking off, 8192 tokens, presence 0; the guard and the rewritten_prompt parse stay
(compile proofs: test_w41_qwen_enhancer.py::test_without_its_text_the_enhancer_runs_as_published). The submit answer
carries the fact under ``warnings`` (the area-edit route's form, "code: fact"). Readiness, workflow-health and the
public catalog do not change with the texts: neither target becomes unavailable or "missing" because of them.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest import mock

import pytest

from tests.backend.qwen_pe_stand_in import STAND_IN, sha256, stand_in_bytes
from tests.backend.test_image_catalog_workflow import with_scene, workflow_body
from tests.backend.test_no_instruction_texts import IMPERATIVE, CLAUSE, FIRST, TRY_AGAIN
from tests.backend.helpers import own_name, repository_root

T2I = "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.system_prompt.txt"
I2I = "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.system_prompt.txt"


class Machine:
    """FILM_SUITE_COMFY_ROOT at an empty folder of our own; the stand-in hashes are the adapter's pin."""

    def __init__(self, root: Path):
        self.folder = root / "ComfyUI" / "models" / "text_encoders"
        self.folder.mkdir(parents=True)
        module = import_module(own_name("film_suite_generation") + ".qwen_image_workflow_adapter")
        env = {k: v for k, v in os.environ.items() if k != "FILM_SUITE_COMFY_MODELS"}
        env["FILM_SUITE_COMFY_ROOT"] = str(root / "ComfyUI")
        self.patches = [mock.patch.dict(os.environ, env, clear=True),
                        mock.patch.object(module, "SYSTEM_PROMPT_SHA256", {t: sha256(s) for t, s in STAND_IN.items()})]

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self.patches):
            p.stop()

    def put(self, name, data):
        (self.folder / name).write_bytes(data)


@pytest.fixture()
def generation_package():
    """The generation package under the backend's own name, loaded for one test: the core tier has no plugin API that
    registers it. A copy another file left there is put back afterwards."""
    name = own_name("film_suite_generation")

    def take_out():
        return {key: sys.modules.pop(key) for key in list(sys.modules) if key == name or key.startswith(name + ".")}

    folder = repository_root() / "backend" / "film-suite" / "dashboard" / "generation"
    spec = spec_from_file_location(name, folder / "__init__.py", submodule_search_locations=[str(folder)])
    before = take_out()
    sys.modules[name] = module_from_spec(spec)
    try:
        spec.loader.exec_module(sys.modules[name])
        yield name
    finally:
        take_out()
        sys.modules.update(before)


def _is_fact(text):
    for clause in CLAUSE.split(text.split(": ", 1)[1]):
        clause = clause.strip()
        assert not IMPERATIVE.match(clause) and not FIRST.search(clause) and not TRY_AGAIN.search(clause), clause


def test_submit_states_the_fact_and_still_runs(tmp_path):
    async def run(scene):
        with Machine(tmp_path):
            body = workflow_body()
            body["controls"]["prompt_enhancer"] = True
            answer = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
            assert answer.status_code == 200, answer.text
            data = answer.json()
            assert data["state"] == "queued", data
            assert data["warnings"] == [f"enhancer_system_prompt_absent: {T2I} is not in text_encoders or holds another "
                                        "text; the rewrite runs without Qwen's system prompt and without thinking (8192 tokens)"]
            _is_fact(data["warnings"][0])
            graph = scene.engine.submits[-1]["graph"]
            assert graph["513"]["inputs"]["switch"] is False and graph["504"]["inputs"]["thinking"] is False
            assert graph["504"]["inputs"]["max_length"] == 8192 and graph["505"]["inputs"]["on_true"] == ["912", 0]
    asyncio.run(with_scene(run))


def test_submit_with_the_text_present_has_no_warning(tmp_path):
    async def run(scene):
        with Machine(tmp_path) as machine:
            machine.put(T2I, stand_in_bytes("t2i"))
            body = workflow_body()
            body["controls"]["prompt_enhancer"] = True
            answer = await scene.http.post("/projects/image-producer/workflow-submit", json=body)
            assert answer.status_code == 200, answer.text
            assert "warnings" not in answer.json()
            graph = scene.engine.submits[-1]["graph"]
            assert graph["501"]["inputs"]["value"] == STAND_IN["t2i"] and graph["504"]["inputs"]["thinking"] is True
            off = workflow_body()
            off["operation_id"] = "imgop_" + "b" * 32
            answer = await scene.http.post("/projects/image-producer/workflow-submit", json=off)
            assert answer.status_code == 200 and "warnings" not in answer.json()  # enhancer off: nothing to say
    asyncio.run(with_scene(run))


def test_readiness_does_not_depend_on_the_texts(tmp_path):
    """workflow-health with the enhancer on answers the same without, with another and with the official text."""
    async def run(scene):
        with Machine(tmp_path) as machine:
            answers = []
            for step in ("absent", "other", "present"):
                if step == "other":
                    machine.put(T2I, b"another text")
                    machine.put(I2I, b"another text")
                if step == "present":
                    machine.put(T2I, stand_in_bytes("t2i"))
                    machine.put(I2I, stand_in_bytes("edit"))
                for operation in ("create", "edit"):  # the route adds the edit target itself (workflow_1.py:90-91)
                    body = workflow_body(operation)
                    body.pop("owner_scope")
                    body.pop("operation_id")
                    body["controls"]["prompt_enhancer"] = True
                    answer = await scene.http.post("/projects/image-producer/workflow-health", json=body)
                    assert answer.status_code == 200, answer.text
                    answers.append((operation, answer.json()))
            for operation, health in answers:
                assert health["state"] == "ready_static" and health["missing_files"] == [], (operation, health)
                assert not any("system_prompt" in name for name in health["missing_files"])
            assert answers[0:2] == answers[2:4] == answers[4:6]
    asyncio.run(with_scene(run))


def test_the_catalog_names_no_text_and_offers_the_targets_alike(tmp_path, generation_package):
    catalog = import_module(generation_package + ".model_catalog")
    raw = (Path(catalog.__file__).with_name("model_catalog.v1.json")).read_text(encoding="utf-8")
    assert "system_prompt" not in raw  # no catalog file entry, so the picker never counts the texts
    with Machine(tmp_path) as machine:
        view = json.dumps(catalog.catalog_view(), sort_keys=True)
        found = catalog.discover_model_files(catalog.model_roots())
        machine.put(T2I, stand_in_bytes("t2i"))
        machine.put(I2I, stand_in_bytes("edit"))
        assert json.dumps(catalog.catalog_view(), sort_keys=True) == view
        assert catalog.discover_model_files(catalog.model_roots()) == found  # .txt is not a model file to the scan
        assert not re.search(r"system_prompt", json.dumps(found))
