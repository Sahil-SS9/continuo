"""Image with ComfyUI on another computer: the engine's own lists say which model files and LoRAs are installed.

The ComfyUI address may name another computer (``FILM_SUITE_COMFY_URL`` or the ``comfy_url`` setting). Its model
folders are then not on this computer, so a file the engine lists must count as installed even though no folder
here holds it. This computer's folders still answer when the engine does not.

Every test runs through the real routes with the engine faked (``/object_info`` only, never a real ComfyUI), the
address set to documentation addresses (192.0.2.10 and .11, nothing is sent there) and an empty models folder on this
computer.
"""
from __future__ import annotations

import asyncio
import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi import FastAPI

from tests.backend.helpers import load_repository_plugin_api, own_name

SCHEMA = "studio.image-producer-operation/1"
KREA2_FILES = {"diffusion_model": ("diffusion_models", ["krea2_turbo_int8_convrot.safetensors", "krea2_raw_int8_convrot.safetensors"]),
               "text_encoder": ("text_encoders", ["qwen3vl_4b_fp8_scaled.safetensors"]),
               "vae": ("vae", ["qwen_image_vae.safetensors"])}
ENGINE_LORAS = ["styles/ink_wash_v2.safetensors", "fast_8step.safetensors"]
ELSEWHERE = "http://192.0.2.10:8188"


class EngineOnAnotherComputerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = load_repository_plugin_api()
        cls.spec = importlib.import_module(own_name("film_suite_generation") + ".krea2_render_spec")

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.models = self.tmp / "ComfyUI" / "models"  # this computer's models folder: empty
        self.models.mkdir(parents=True)
        availability = self.spec._availability
        availability.forget_live()  # a fresh process: no engine list read yet
        self.addCleanup(availability.forget_live)
        self.api._IMAGE_MODEL_FILES_CACHE.update(until=0.0, lists=None)
        self.addCleanup(self.api._IMAGE_MODEL_FILES_CACHE.update, until=0.0, lists=None)
        self.api._IMAGE_LORA_CACHE.update(until=0.0, names=None)
        self.addCleanup(self.api._IMAGE_LORA_CACHE.update, until=0.0, names=None)
        self.api._IMAGE_LORA_LIBRARIES.clear()
        self.addCleanup(self.api._IMAGE_LORA_LIBRARIES.clear)
        self.engine = {"UNETLoader": ("unet_name", list(KREA2_FILES["diffusion_model"][1])),
                       "CLIPLoader": ("clip_name", list(KREA2_FILES["text_encoder"][1])),
                       "VAELoader": ("vae_name", list(KREA2_FILES["vae"][1])),
                       "LoraLoader": ("lora_name", list(ENGINE_LORAS)),
                       "LoraLoaderModelOnly": ("lora_name", list(ENGINE_LORAS))}
        self.asked: list[str] = []
        self.engines: dict[str, dict] = {}  # another engine per address; the rest is self.engine
        self.gate = None  # (address, asyncio.Event): that engine answers once the event is set
        test = self

        async def object_info(client_self, class_type):
            test.asked.append(class_type)
            origin = client_self.origin
            if test.gate is not None and test.gate[0] == origin:
                await test.gate[1].wait()
            engine = test.engines.get(origin, test.engine)
            entry = None if engine is None else engine.get(class_type)
            if entry is None:  # the engine, or this one request, does not answer
                raise OSError("the engine does not answer")
            field, names = entry
            return {class_type: {"input": {"required": {field: [list(names)]}}}}

        address = mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": ELSEWHERE})
        address.start(); self.addCleanup(address.stop)
        home = self.tmp / "hermes-home"
        for target, name, value in ((self.api, "_active_hermes_home", mock.Mock(return_value=home)),
                                    (self.spec, "MODEL_ROOT", self.models),
                                    (self.api._comfy_client_module.ComfyUIClient, "object_info", object_info)):
            patch = mock.patch.object(target, name, value)
            patch.start(); self.addCleanup(patch.stop)
        self.app = FastAPI()
        self.app.include_router(self.api.router)

    def post(self, path: str, body: dict):
        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=60) as c:
                return await c.post(path, json=body)
        return asyncio.run(call())

    def installed(self) -> dict[str, bool]:
        response = self.post("/projects/image-producer/catalog", {"schema": SCHEMA, "kind": "image_producer_catalog"})
        self.assertEqual(response.status_code, 200, response.text)
        files = response.json()["render_spec_v2"]["files"]
        return {item["name"]: item["installed"] for items in files.values() for item in items}

    def put_here(self) -> None:
        for folder, names in KREA2_FILES.values():
            (self.models / folder).mkdir(parents=True, exist_ok=True)
            for name in names:
                (self.models / folder / name).write_bytes(b"placeholder")

    # --- model files -------------------------------------------------------------------------------------------
    def test_the_files_the_engine_lists_are_installed_with_no_model_folder_here(self) -> None:
        """The Image page reads the catalog first; the Model files list offered every engine file as missing."""
        installed = self.installed()
        self.assertEqual(installed, {name: True for _folder, names in KREA2_FILES.values() for name in names})

    def test_the_engines_list_decides_over_a_folder_here(self) -> None:
        """The engine answers and does not list the Raw model: a copy on this computer does not make it installed."""
        self.put_here()
        self.engine["UNETLoader"] = ("unet_name", ["krea2_turbo_int8_convrot.safetensors"])
        installed = self.installed()
        self.assertFalse(installed["krea2_raw_int8_convrot.safetensors"])
        self.assertTrue(installed["krea2_turbo_int8_convrot.safetensors"])

    def test_this_computers_folders_answer_when_the_engine_does_not(self) -> None:
        """Guard: an engine that does not answer leaves the folder answer as before."""
        self.put_here()
        self.engine = None
        installed = self.installed()
        self.assertEqual(installed, {name: True for _folder, names in KREA2_FILES.values() for name in names})

    # --- LoRAs -------------------------------------------------------------------------------------------------
    def test_every_lora_the_engine_lists_is_offered_as_installed(self) -> None:
        response = self.post("/projects/image-producer/loras", {"schema": SCHEMA, "kind": "image_producer_loras"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["state"], "ready")
        rows = {row["name"]: row for row in body["loras"]}
        self.assertEqual(sorted(rows), sorted(ENGINE_LORAS))
        for row in rows.values():
            self.assertTrue(row["installed"], row)
            self.assertFalse(row["has_preview"], row)  # no file here: no preview picture, no local metadata
        self.assertEqual(rows["styles/ink_wash_v2.safetensors"]["folder"], "styles")

    def test_a_lora_only_on_the_engine_opens_without_local_details(self) -> None:
        """Its detail opens (name, no picture); the Civitai lookup needs the file's bytes here and says so."""
        name = "styles/ink_wash_v2.safetensors"
        library = self.api._lora_library_module.LoraLibrary
        with mock.patch.object(library, "fetch_civitai", side_effect=AssertionError("Civitai asked without a file")):
            shown = self.post("/projects/image-producer/lora-info", {"schema": SCHEMA, "kind": "image_producer_lora_info", "name": name})
            fetched = self.post("/projects/image-producer/lora-info", {"schema": SCHEMA, "kind": "image_producer_lora_info", "name": name, "fetch": True})
        self.assertEqual(shown.status_code, 200, shown.text)
        detail = shown.json()
        self.assertEqual((detail["name"], detail["installed"], detail["thumb"], detail["examples"]), (name, True, None, []))
        self.assertNotIn("fetch_error", detail)
        self.assertEqual(fetched.status_code, 200, fetched.text)
        self.assertEqual(fetched.json()["fetch_error"]["code"], "lora_not_local")

    def test_with_the_engine_on_this_computer_a_listed_lora_without_a_file_stays_unoffered(self) -> None:
        """Guard: the rule for an engine on this computer is unchanged (a listed name without a file is not offered)."""
        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": "http://127.0.0.1:8188"}):
            body = self.post("/projects/image-producer/loras", {"schema": SCHEMA, "kind": "image_producer_loras"}).json()
            info = self.post("/projects/image-producer/lora-info", {"schema": SCHEMA, "kind": "image_producer_lora_info",
                                                                  "name": ENGINE_LORAS[0]})
        self.assertEqual(body["loras"], [])
        self.assertEqual((info.status_code, info.json()["error"]["code"]), (404, "lora_not_installed"))

    def test_with_the_engine_on_this_computer_opening_image_asks_no_engine(self) -> None:
        """Opening Image keeps its timing on this computer: the catalog sends no engine request, so a local ComfyUI that
        is switched off (a refused port waits for the connect limit on Windows) or does not answer holds nothing.
        The folders answer "installed" as before."""
        self.put_here()
        for address in ("http://127.0.0.1:8188", None):
            with self.subTest(address=address), mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": address or ""}):
                if address is None:
                    del os.environ["FILM_SUITE_COMFY_URL"]  # no address set: the local engine is found by probing
                self.asked.clear()
                installed = self.installed()
                self.assertEqual(self.asked, [])
                self.assertEqual(installed, {name: True for _folder, names in KREA2_FILES.values() for name in names})

    def test_a_listed_name_that_is_no_lora_name_gets_no_tile(self) -> None:
        """The engine on another computer lists names this computer would refuse to open (lora-info answers 404
        lora_unknown for them): they are not offered as installed tiles."""
        odd = ["../outside.safetensors", "C:\\loras\\drive.safetensors", "/absolute.safetensors",
               "x" * 241 + ".safetensors"]
        self.engine["LoraLoader"] = ("lora_name", [*ENGINE_LORAS, *odd])
        self.engine["LoraLoaderModelOnly"] = ("lora_name", [*ENGINE_LORAS, *odd])
        body = self.post("/projects/image-producer/loras", {"schema": SCHEMA, "kind": "image_producer_loras"}).json()
        self.assertEqual(body["state"], "ready")
        self.assertEqual(sorted(row["name"] for row in body["loras"]), sorted(ENGINE_LORAS))

    def test_the_lists_belong_to_the_address_they_were_read_from(self) -> None:
        """The engine's lists are kept briefly per address: the same address answers from them, another address is read
        anew, so the first engine's files and LoRAs are not shown as installed for the second."""
        loras = {"schema": SCHEMA, "kind": "image_producer_loras"}
        first = self.post("/projects/image-producer/loras", loras).json()
        self.assertEqual(sorted(row["name"] for row in first["loras"]), sorted(ENGINE_LORAS))
        self.assertTrue(all(self.installed().values()))
        other_engine = {**self.engine, "UNETLoader": ("unet_name", ["krea2_raw_int8_convrot.safetensors"]),
                        "LoraLoader": ("lora_name", ["other_engine.safetensors"]),
                        "LoraLoaderModelOnly": ("lora_name", ["other_engine.safetensors"])}
        self.engine = other_engine
        asked = len(self.asked)
        same = self.post("/projects/image-producer/loras", loras).json()  # the same address: kept lists, no request
        self.assertEqual((len(self.asked), sorted(row["name"] for row in same["loras"])), (asked, sorted(ENGINE_LORAS)))
        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": "http://192.0.2.11:8188"}):
            switched = self.post("/projects/image-producer/loras", loras).json()
            installed = self.installed()
        self.assertEqual([row["name"] for row in switched["loras"]], ["other_engine.safetensors"])
        self.assertTrue(installed["krea2_raw_int8_convrot.safetensors"])
        self.assertFalse(installed["krea2_turbo_int8_convrot.safetensors"])

    # --- one address for every kept list ------------------------------------------------------------------------
    # The model-file and LoRA caches and the availability lists come from one address together.
    OTHER = "http://192.0.2.11:8188"
    OTHER_ENGINE = {"UNETLoader": ("unet_name", ["krea2_raw_int8_convrot.safetensors"]),
                    "CLIPLoader": ("clip_name", list(KREA2_FILES["text_encoder"][1])),
                    "VAELoader": ("vae_name", list(KREA2_FILES["vae"][1])),
                    "LoraLoader": ("lora_name", ["other_engine.safetensors"]),
                    "LoraLoaderModelOnly": ("lora_name", ["other_engine.safetensors"])}

    def loras(self) -> list[str]:
        body = self.post("/projects/image-producer/loras", {"schema": SCHEMA, "kind": "image_producer_loras"}).json()
        return sorted(row["name"] for row in body["loras"])

    def test_after_a_switch_reading_the_loras_keeps_the_new_engines_files(self) -> None:
        """Both lists read from one engine, then another address: the catalog reads the new engine's files, and reading
        its LoRAs afterwards keeps them; the next catalog still has them installed."""
        self.engines[self.OTHER] = self.OTHER_ENGINE
        self.assertEqual(self.loras(), sorted(ENGINE_LORAS))
        self.assertTrue(all(self.installed().values()))
        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": self.OTHER}):
            first = self.installed()
            self.assertEqual(self.loras(), ["other_engine.safetensors"])
            again = self.installed()
        for answer in (first, again):
            self.assertEqual((answer["krea2_raw_int8_convrot.safetensors"], answer["krea2_turbo_int8_convrot.safetensors"],
                              answer["qwen3vl_4b_fp8_scaled.safetensors"]), (True, False, True), answer)

    def test_from_another_computer_to_this_one_the_folders_answer_at_once(self) -> None:
        """The lists of an engine on another computer are dropped when the address goes back to this computer (or is
        removed), without asking the local engine: this computer's folders answer, not the other engine's list."""
        self.put_here()
        (self.models / "diffusion_models" / "krea2_raw_int8_convrot.safetensors").unlink()  # here: Turbo, no Raw
        self.engine["UNETLoader"] = ("unet_name", ["krea2_raw_int8_convrot.safetensors"])  # there: Raw, no Turbo
        for address in ("http://127.0.0.1:8188", None):
            with self.subTest(address=address):
                elsewhere = self.installed()
                self.assertEqual((elsewhere["krea2_raw_int8_convrot.safetensors"], elsewhere["krea2_turbo_int8_convrot.safetensors"]),
                                 (True, False))
                with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": address or ""}):
                    if address is None:
                        del os.environ["FILM_SUITE_COMFY_URL"]
                    asked = len(self.asked)
                    here = self.installed()
                    self.assertEqual(len(self.asked), asked)
                self.assertEqual((here["krea2_raw_int8_convrot.safetensors"], here["krea2_turbo_int8_convrot.safetensors"]),
                                 (False, True))

    def test_an_answer_from_the_old_address_that_arrives_after_a_switch_is_not_kept(self) -> None:
        """The address changes while a list is still being read from the old one: that late answer is not kept for the
        new address."""
        self.put_here()
        self.engine["UNETLoader"] = ("unet_name", ["krea2_raw_int8_convrot.safetensors"])  # the old engine: no Turbo

        async def scene() -> tuple[dict, dict]:
            release = asyncio.Event()
            self.gate = (ELSEWHERE, release)
            body = {"schema": SCHEMA, "kind": "image_producer_catalog"}
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=60) as c:
                late = asyncio.create_task(c.post("/projects/image-producer/catalog", json=body))
                while not self.asked:
                    await asyncio.sleep(0.01)
                os.environ["FILM_SUITE_COMFY_URL"] = "http://127.0.0.1:8188"
                during = await c.post("/projects/image-producer/catalog", json=body)
                release.set()
                await late
                after = await c.post("/projects/image-producer/catalog", json=body)
            files = lambda r: {i["name"]: i["installed"] for items in r.json()["render_spec_v2"]["files"].values() for i in items}
            return files(during), files(after)

        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": ELSEWHERE}):
            during, after = asyncio.run(scene())
        for answer in (during, after):
            self.assertEqual((answer["krea2_raw_int8_convrot.safetensors"], answer["krea2_turbo_int8_convrot.safetensors"]),
                             (True, True), answer)

    # --- an engine that does not answer --------------------------------------------------------------------------
    # Every list kept from the engine that did not answer is dropped together: never the availability lists alone (the
    # caches would answer for up to 30 s without restoring them), and never another engine's lists.
    CATALOG = {"schema": SCHEMA, "kind": "image_producer_catalog"}

    def failure_after_switch(self, path: str, body: dict) -> tuple[dict, dict, list[str]]:
        """A request to the first engine is held open; the address moves to the second engine and its lists are read
        (the catalog); then the held request fails. Returns that catalog, the next one and what the next one asked."""
        self.engines[self.OTHER] = self.OTHER_ENGINE
        files = lambda r: {i["name"]: i["installed"] for items in r.json()["render_spec_v2"]["files"].values() for i in items}

        async def scene() -> tuple[dict, dict, list[str]]:
            release = asyncio.Event()
            self.gate = (ELSEWHERE, release)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://t", timeout=60) as c:
                held = asyncio.create_task(c.post(path, json=body))
                while not self.asked:
                    await asyncio.sleep(0.01)
                os.environ["FILM_SUITE_COMFY_URL"] = self.OTHER
                read = await c.post("/projects/image-producer/catalog", json=self.CATALOG)
                self.engines[ELSEWHERE] = None
                release.set()
                await held
                asked = len(self.asked)
                after = await c.post("/projects/image-producer/catalog", json=self.CATALOG)
            return files(read), files(after), self.asked[asked:]

        with mock.patch.dict(os.environ, {"FILM_SUITE_COMFY_URL": ELSEWHERE}):
            return asyncio.run(scene())

    def assert_second_engines_files(self, answer: dict) -> None:
        self.assertEqual((answer["krea2_raw_int8_convrot.safetensors"], answer["krea2_turbo_int8_convrot.safetensors"],
                          answer["qwen3vl_4b_fp8_scaled.safetensors"]), (True, False, True), answer)

    def test_the_old_engines_model_files_failing_after_a_switch_keep_the_new_engines_files(self) -> None:
        """The held request reads the first engine's model files (the catalog): its failure leaves the second engine's
        lists as read, so the next catalog still has that engine's files installed and asks nothing again."""
        read, after, asked = self.failure_after_switch("/projects/image-producer/catalog", self.CATALOG)
        self.assert_second_engines_files(read)
        self.assert_second_engines_files(after)
        self.assertEqual(asked, [])

    def test_the_old_engines_loras_failing_after_a_switch_keep_the_new_engines_files(self) -> None:
        """The held request reads the first engine's LoRAs: its failure leaves the second engine's lists as read."""
        read, after, asked = self.failure_after_switch("/projects/image-producer/loras", {"schema": SCHEMA, "kind": "image_producer_loras"})
        self.assert_second_engines_files(read)
        self.assert_second_engines_files(after)
        self.assertEqual(asked, [])

    def test_an_engine_that_does_not_answer_the_loras_has_its_model_files_read_anew(self) -> None:
        """No switch: the engine answered its model files, then does not answer the LoRA list. Its kept model-file list
        is dropped with the availability lists, so the next catalog asks the engine again (here it answers) instead of
        answering from this computer's empty folders while the kept list still names the engine's files."""
        self.assertTrue(all(self.installed().values()))
        self.assertEqual(self.loras(), sorted(ENGINE_LORAS))
        self.engine["LoraLoader"] = None
        failed = self.post("/projects/image-producer/loras", {"schema": SCHEMA, "kind": "image_producer_loras", "refresh": True})
        self.assertEqual(failed.json()["state"], "unreachable")
        asked = len(self.asked)
        installed = self.installed()
        self.assertIn("UNETLoader", self.asked[asked:])
        self.assertEqual(installed, {name: True for _folder, names in KREA2_FILES.values() for name in names})

    def test_a_lora_neither_listed_nor_here_is_still_unknown(self) -> None:
        """Guard: the engine's list admits a name; anything else stays refused as before."""
        refused = self.post("/projects/image-producer/lora-info", {"schema": SCHEMA, "kind": "image_producer_lora_info",
                                                                     "name": "other/not_listed.safetensors"})
        self.assertEqual(refused.status_code, 404, refused.text)
        self.assertEqual(refused.json()["error"]["code"], "lora_unknown")


if __name__ == "__main__":
    unittest.main()
