"""lane w5-backend item 5: model sources. GET /models/missing (agent tool continuo_models_missing) answers, per
workflow, the model files absent on this machine or carrying another hash, with url, GB, licence and gated;
checks/model-sources.cjs holds every workflow's named models to a sourced entry."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.backend.helpers import node_executable
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, repository_root


def _post_get(api, path: str, params: dict | None = None) -> httpx.Response:
    app = FastAPI()
    app.include_router(api.router)

    async def call() -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            return await client.get(path, params=params)

    return asyncio.run(call())


class ModelsMissingRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.models = root / "models"
        (self.models / "vae").mkdir(parents=True)
        (self.models / "loras").mkdir(parents=True)
        good, bad = b"good weights", b"other weights"
        (self.models / "vae" / "here.safetensors").write_bytes(good)
        (self.models / "loras" / "changed.safetensors").write_bytes(bad)
        sources = {
            "schema": "studio.model-sources/1",
            "models": {
                "vae/here.safetensors": {"name": "here.safetensors", "folder": "vae", "bytes": len(good), "sha256": hashlib.sha256(good).hexdigest(),
                                          "url": "https://huggingface.co/o/r/resolve/" + "a" * 40 + "/here.safetensors", "license": "apache-2.0", "gated": False},
                "loras/changed.safetensors": {"name": "changed.safetensors", "folder": "loras", "bytes": len(bad), "sha256": "0" * 64,
                                               "url": "https://huggingface.co/o/r/resolve/" + "b" * 40 + "/changed.safetensors", "license": "other", "gated": True},
                "diffusion_models/away.safetensors": {"name": "away.safetensors", "folder": "diffusion_models", "bytes": 2_500_000_000, "sha256": "1" * 64,
                                                      "url": None, "reason": "not published on Hugging Face", "license": None, "gated": False},
            },
            "workflows": {
                "wf-a-v1": {"models": ["vae/here.safetensors", "loras/changed.safetensors", "diffusion_models/away.safetensors"],
                            "node_packages": [{"repo": "https://github.com/o/nodes", "commit": "c" * 40}]},
                "wf-b-v1": {"models": ["vae/here.safetensors"], "node_packages": []},
            },
        }
        self.sources = root / "model-sources.json"
        self.sources.write_text(json.dumps(sources), encoding="utf-8")
        for patch in (mock.patch.object(self.api, "_MODEL_SOURCES_PATH", self.sources),
                      mock.patch.object(self.api, "_model_hash_cache_path", return_value=root / "hashes.json"),
                      mock.patch.dict("os.environ", {"FILM_SUITE_COMFY_MODELS": str(self.models)})):
            patch.start()
            self.addCleanup(patch.stop)

    def test_lists_absent_and_wrong_hash_files_per_workflow_read_only(self) -> None:
        before = sorted((p.name, p.stat().st_mtime_ns) for p in self.models.rglob("*") if p.is_file())
        one = _post_get(self.api, "/models/missing", {"workflow": "wf-a-v1"})
        self.assertEqual(one.status_code, 200, one.text)
        rows = one.json()["workflows"]["wf-a-v1"]["missing"]
        self.assertEqual([(r["name"], r["state"]) for r in rows], [("changed.safetensors", "wrong_hash"), ("away.safetensors", "absent")])
        self.assertEqual(rows[1]["gb"], 2.5)
        self.assertEqual((rows[1]["url"], rows[1]["reason"]), (None, "not published on Hugging Face"))
        self.assertEqual((rows[0]["license"], rows[0]["gated"]), ("other", True))
        self.assertTrue(rows[0]["url"].startswith("https://huggingface.co/o/r/resolve/"))
        self.assertEqual(one.json()["workflows"]["wf-a-v1"]["node_packages"][0]["commit"], "c" * 40)
        every = _post_get(self.api, "/models/missing").json()["workflows"]
        self.assertEqual(sorted(every), ["wf-a-v1", "wf-b-v1"])
        self.assertEqual(every["wf-b-v1"]["missing"], [])
        self.assertNotIn(self.tmp.name.replace("\\", "/"), json.dumps(every).replace("\\\\", "/"))
        after = sorted((p.name, p.stat().st_mtime_ns) for p in self.models.rglob("*") if p.is_file())
        self.assertEqual(before, after)

    def test_unknown_or_malformed_workflow_is_refused(self) -> None:
        self.assertEqual(_post_get(self.api, "/models/missing", {"workflow": "nope-v1"}).status_code, 404)
        self.assertEqual(_post_get(self.api, "/models/missing", {"workflow": "../x"}).status_code, 422)

    def test_agent_tool_answers_what_the_route_answers(self) -> None:
        spec = importlib.util.spec_from_file_location("w5_models_agent_tools", repository_root() / "backend" / "film-suite" / "agent_tools.py")
        tools = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tools)
        self.assertIn("continuo_models_missing", tools.schemas_for(self.api))
        agent = json.loads(asyncio.run(tools.handlers_for(self.api)["continuo_models_missing"]({"workflow": "wf-a-v1"})))
        self.assertTrue(agent["ok"], agent)
        self.assertEqual(agent["data"], _post_get(self.api, "/models/missing", {"workflow": "wf-a-v1"}).json())


class ModelSourcesCheckTests(unittest.TestCase):
    def test_every_named_model_of_every_workflow_has_a_sourced_entry(self) -> None:
        node = node_executable()  # w41-host item 2: tests/backend/helpers.py
        out = subprocess.run([node, str(repository_root() / "checks" / "model-sources.cjs"), str(repository_root())], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout[-3000:] + out.stderr[-1000:])
        self.assertIn("all passed", out.stdout)

    def test_a_folder_or_name_outside_a_model_folder_fails_the_check(self) -> None:
        node = node_executable()
        url = "https://huggingface.co/o/r/resolve/" + "a" * 40 + "/f.safetensors"
        good = {"url": url, "bytes": 1, "sha256": "b" * 64, "license": "apache-2.0", "gated": False}
        bad = [("../custom_nodes", "evil.py"), ("C:/Windows", "x.safetensors"), ("custom_nodes", "x.safetensors"),
               ("upscale_models", "x.safetensors"), ("loras", "evil.py"), ("loras", "x.safetensors."), ("loras", "x.safetensors "),
               ("loras", "CON"), ("loras", "con.safetensors"), ("loras", "krea2./x.safetensors"), ("loras", "../x.safetensors"),
               ("loras", "a/b/c/x.safetensors"), ("loras", ".x.safetensors")]
        plain = [("loras", "krea2/x.sft"), ("diffusion_models", "x.gguf"), ("checkpoints", "x.safetensors"),
                 ("text_encoders", "prompt.txt")]
        models = {f"bad{i}": {**good, "folder": folder, "name": name} for i, (folder, name) in enumerate(bad)}
        models.update({f"plain{i}": {**good, "folder": folder, "name": name} for i, (folder, name) in enumerate(plain)})
        models["plain3"].update(url=None, bytes=None, sha256=None, reason="a text file read from the repository")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "workflows").mkdir()
            (Path(tmp) / "workflows" / "model-sources.json").write_text(json.dumps({"models": models, "workflows": {}}), encoding="utf-8")
            out = subprocess.run([node, str(repository_root() / "checks" / "model-sources.cjs"), tmp], capture_output=True, text=True)
        self.assertEqual(out.returncode, 1, out.stdout)
        failed = {line.split(":")[1].strip().split(" ")[1] for line in out.stdout.splitlines() if line.startswith("FAIL: model ")}
        self.assertEqual(failed, set(f"bad{i}" for i in range(len(bad))), out.stdout)

    def test_the_shared_file_name_cases_get_the_answer_of_the_download_in_vector_mode(self) -> None:
        # tests/fixtures/model-file-names.json: "plain" is the answer of the download's _dl_plain
        # (tests/backend/test_model_download.py runs the same cases there). A case whose answer is turned around fails,
        # so the mode compares and does not only read the file.
        node = node_executable()
        check = str(repository_root() / "checks" / "model-sources.cjs")
        cases = repository_root() / "tests" / "fixtures" / "model-file-names.json"
        doc = json.loads(cases.read_text(encoding="utf-8"))
        out = subprocess.run([node, check, "--vectors", str(cases)], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout[-3000:] + out.stderr[-1000:])
        self.assertIn(f"{len(doc['cases'])} cases; all passed", out.stdout)
        for flipped in (next(i for i, c in enumerate(doc["cases"]) if c["plain"]), next(i for i, c in enumerate(doc["cases"]) if not c["plain"])):
            with self.subTest(case=doc["cases"][flipped]["case"]), tempfile.TemporaryDirectory() as tmp:
                wrong = copy.deepcopy(doc)
                wrong["cases"][flipped]["plain"] = not wrong["cases"][flipped]["plain"]
                (Path(tmp) / "cases.json").write_text(json.dumps(wrong), encoding="utf-8")
                out = subprocess.run([node, check, "--vectors", str(Path(tmp) / "cases.json")], capture_output=True, text=True)
                self.assertEqual(out.returncode, 1, out.stdout)
                fails = [line for line in out.stdout.splitlines() if line.startswith("FAIL: ")]
                self.assertEqual(len(fails), 1, out.stdout)
                self.assertIn(json.dumps(doc["cases"][flipped]["case"]), fails[0])

    def test_real_sources_file_pins_urls_and_never_main(self) -> None:
        sources = json.loads((repository_root() / "workflows" / "model-sources.json").read_text(encoding="utf-8"))
        for key, entry in sources["models"].items():
            if entry.get("url"):
                self.assertNotIn("/resolve/main/", entry["url"], key)
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            else:
                self.assertTrue(entry.get("reason"), key)


if __name__ == "__main__":
    unittest.main()
