"""The next ComfyUI version's recording is reproducible, and a
class served by another Python module is named.

scripts/object-info-capture.py is run against a loopback stand-in (127.0.0.1, an ephemeral port) that serves raw
answers ComfyUI 0.48.0 sent to the builder's own GET-only capture (tests/backend/fixtures/h3/raw-0.48.0-sample, sha256
in its SHA256SUMS), not answers built from the fixture: it sends GET requests only, writes those bytes unchanged outside
the repository, and its ``fixture`` step turns them into exactly the recorded entries of object_info_pinned_0.48.0.json.
It talks to the one local origin it is given and refuses a redirect. A changed python_module of a class the graph uses
is an accepted, named fact (python_module_changed); the schema is judged as before.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from tests.backend.test_r4_schema_rule import FIX48, ROOT, V048, _Route, load

SCRIPT = ROOT / "scripts" / "object-info-capture.py"


def _script():
    spec = importlib.util.spec_from_file_location("object_info_capture_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RAW_SAMPLE = ROOT / "tests" / "backend" / "fixtures" / "h3" / "raw-0.48.0-sample"


class _StandIn:
    """A loopback stand-in for one ComfyUI (127.0.0.1, an ephemeral port): it serves ``answers`` (path -> (status,
    headers, bytes)) to GET and logs every request it receives, any method."""

    def __init__(self, answers):
        import http.server
        import threading
        seen = self.seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            timeout = 30  # a connection that sends nothing ends instead of holding the test

            def _any(self):
                seen.append((self.command, self.path))
                status, headers, body = answers(self.path) if self.command == "GET" else (405, {}, b"")
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = _any

            def log_message(self, *args):
                pass
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads, self.server.block_on_close = True, False  # closing never waits on a handler
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)
        return False


def _raw_sample():
    """Raw /object_info/<class> answers of the builder's GET-only capture of ComfyUI 0.48.0 (evidence raw-0.48.0, sha256
    in SHA256SUMS): bytes as ComfyUI sent them, independent of object_info_pinned_0.48.0.json."""
    sums = {}
    for line in (RAW_SAMPLE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        sums[name] = digest
    answers = {}
    for name, digest in sums.items():
        body = (RAW_SAMPLE / name).read_bytes()
        assert hashlib.sha256(body).hexdigest() == digest, name
        answers[name] = body
    return answers


class CaptureScriptTests(unittest.TestCase):
    def test_capture_over_loopback_reads_only_get_and_the_fixture_step_rebuilds_the_recording(self):
        """The capture talks to a real loopback stand-in serving ComfyUI's own raw bytes (not built from the
        fixture); the raw files are those bytes, and the fixture step turns them into exactly the recorded entries."""
        script = _script()
        sample = _raw_sample()
        classes = {name[len("object_info/"):-len(".json")] for name in sample if name.startswith("object_info/")}
        self.assertGreaterEqual(len(classes), 8)
        stats = json.dumps({"system": {"comfyui_version": "0.48.0"}}).encode("utf-8")

        def answers(path):
            if path.startswith("/object_info/"):
                return 200, {"Content-Type": "application/json"}, sample.get(f"object_info/{path[len('/object_info/'):]}.json", b"{}")
            if path == "/object_info":
                return 200, {}, b"{" + b",".join(sample[f"object_info/{n}.json"].strip()[1:-1] for n in sorted(classes)) + b"}"
            return 200, {}, {"/system_stats": stats, "/queue": sample["queue.json"], "/history": sample["history.json"]}[path]
        with tempfile.TemporaryDirectory() as folder, _StandIn(answers) as engine:
            raw, out = Path(folder) / "raw", Path(folder) / "out"
            out.mkdir()
            self.assertEqual(script.capture(engine.base, raw), 0)
            self.assertTrue(engine.seen and {method for method, _path in engine.seen} == {"GET"}, engine.seen)
            self.assertEqual([path for _m, path in engine.seen][:3], ["/system_stats", "/queue", "/history"])
            self.assertEqual([path for _m, path in engine.seen][-2:], ["/queue", "/history"])
            requests = json.loads((raw / "requests.json").read_text(encoding="utf-8"))
            self.assertEqual([r["path"] for r in requests], [path for _m, path in engine.seen])
            for name in classes:
                body = (raw / "object_info" / f"{name}.json").read_bytes()
                self.assertEqual(body, sample[f"object_info/{name}.json"], name)
                self.assertIn({"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()},
                              [{"bytes": r["bytes"], "sha256": r["sha256"]} for r in requests if r["path"] == f"/object_info/{name}"])
            self.assertEqual((raw / "queue-after.json").read_bytes(), sample["queue.json"])
            self.assertEqual((raw / "history-after.json").read_bytes(), sample["history.json"])
            script.fixture(raw, "0.48.0", out)
            built = (out / "object_info_pinned_0.48.0.json").read_bytes()
        recorded = load(FIX48)
        expected = {name: recorded[name] for name in classes}
        self.assertEqual(built.replace(b"\r\n", b"\n"),
                         (json.dumps(expected, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))

    def test_capture_refuses_a_redirect_and_talks_to_the_one_origin_only(self):
        """A 3xx is refused with a sentence; the place it points to is never asked."""
        script = _script()
        with _StandIn(lambda path: (200, {}, b"{}")) as elsewhere:
            for status in (301, 302, 303, 307, 308):
                with self.subTest(status=status), tempfile.TemporaryDirectory() as folder, \
                        _StandIn(lambda path, s=status: (s, {"Location": elsewhere.base + path}, b"")) as engine:
                    with self.assertRaises(SystemExit) as refused:
                        script.capture(engine.base, Path(folder) / "raw")
                    self.assertIn("redirect", str(refused.exception))
                    self.assertTrue(str(refused.exception).endswith("."), refused.exception)
                    self.assertEqual(engine.seen, [("GET", "/system_stats")])
            self.assertEqual(elsewhere.seen, [])

    def test_capture_stops_at_an_answer_that_is_not_ok(self):
        script = _script()
        for status in (404, 500):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as folder, \
                    _StandIn(lambda path, s=status: (s, {}, b"{}")) as engine:
                with self.assertRaises(SystemExit) as refused:
                    script.capture(engine.base, Path(folder) / "raw")
                self.assertIn(f"status {status}", str(refused.exception))
                self.assertEqual(engine.seen, [("GET", "/system_stats")])
                self.assertFalse((Path(folder) / "raw" / "system_stats.json").exists())

    def test_capture_accepts_only_one_plain_local_origin(self):
        script = _script()
        for base in ("http://192.0.2.1:8188", "http://127.0.0.1:8188@192.0.2.1", "http://user@127.0.0.1:8188",
                     "https://127.0.0.1:8188", "http://127.0.0.1", "http://127.0.0.1:8188/api", "http://127.0.0.1:8188?x=1",
                     "http://127.0.0.1.example:8188", "http://localhost.example:8188"):
            with self.subTest(base=base), tempfile.TemporaryDirectory() as folder:
                with self.assertRaises(SystemExit):
                    script.capture(base, Path(folder) / "raw")
        with self.assertRaises(SystemExit):
            script.capture("http://127.0.0.1:8188", ROOT / "tests" / "raw")

    def test_the_class_list_reads_declared_class_lists_and_built_nodes_from_the_compile_code(self):
        """Both readers on their own: a module that only declares a *_CLASSES list, one that only builds a node."""
        from unittest import mock
        script = _script()
        generation = ROOT / "backend" / "film-suite" / "dashboard" / "generation"
        with tempfile.TemporaryDirectory() as folder:
            for name in ("h3_controls.py", "sampling_controls.py"):  # the controls read their shared rules beside them
                (Path(folder) / name).write_bytes((generation / name).read_bytes())
            (Path(folder) / "listed_adapter.py").write_text('REQUIRED_CLASSES = ("ZZOnlyListed", "ZZAlsoListed")\n', encoding="utf-8")
            (Path(folder) / "built_adapter.py").write_text(
                'def compile(g):\n    g["9"] = {"class_type": "ZZOnlyBuilt", "inputs": {}}\n', encoding="utf-8")
            with mock.patch.object(script, "GENERATION", Path(folder)):
                listed = set(script.classes())
        self.assertLessEqual({"ZZOnlyListed", "ZZAlsoListed", "ZZOnlyBuilt"}, listed)

    def test_the_class_list_is_every_class_a_compile_sends_and_nothing_else(self):
        """No control option or other word is asked as a class; every class the pinned graphs, the H3 controls
        and the image-edit adapters (their compile, the latent mask included) send is."""
        import re
        from tests.backend.test_image_edit import Modules
        from tests.backend.test_p10_img_strength import BASIS, _edit
        from tests.backend.test_p13_img_latent_mask import KLEIN2, KLEIN3, QWEN
        script = _script()
        listed = set(script.classes())
        self.assertFalse({"comfy_kitchen", "off", "steps", "sla", "native", "auto", "port"} & listed)
        self.assertTrue(all(re.match(r"^[A-Za-z][A-Za-z0-9_]*$", name) for name in listed), sorted(listed))
        self.assertLessEqual(set(load(FIX48)), listed, "every class of the 0.48.0 recording is asked again")
        api = Modules.load()
        spec = importlib.util.spec_from_file_location("r4_capture_h3_controls", ROOT / "backend" / "film-suite" / "dashboard"
                                                      / "generation" / "h3_controls.py")
        controls = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(controls)
        needed = {need[0] for needs in [*controls.NEEDS.values(), controls.SPLIT_NEEDS] for need in needs}
        needed |= {cls for cls, _inputs in controls.NOISE_NODES.values()}
        self.assertLessEqual(needed, listed, sorted(needed - listed))
        c = api._edit_contract_module()
        for target in sorted(c.EDIT_TARGETS):  # each adapter refuses a compiled node outside its REQUIRED_CLASSES
            module, _adapter_type = api._edit_family_adapter(target)
            self.assertLessEqual(set(module.REQUIRED_CLASSES), listed, (target, sorted(set(module.REQUIRED_CLASSES) - listed)))
        for target in (QWEN, KLEIN3, KLEIN2):  # the latent-mask families: their real compile, with and without the mask
            _module, adapter_type = api._edit_family_adapter(target)
            for latent in (None, dict(c.LEGACY_LATENT_MASK_SPECS["replace"][0])):
                edit = _edit(c, operation="replace", prompt="a small red wooden fishing boat", **({"latent_mask": latent} if latent else {}))
                graph = adapter_type(None).compile_graph(c.build_edit_snapshot(edit, target, *BASIS, 111))
                sent = {node["class_type"] for node in graph.values()}
                self.assertLessEqual(sent, listed, (target, sorted(sent - listed)))
                if latent:
                    self.assertLessEqual({"DifferentialDiffusion", "SetLatentNoiseMask"}, sent, target)


class PythonModuleTests(_Route):
    def test_a_class_from_another_python_module_is_named(self):
        info = load(FIX48)
        was = info["KSamplerSelect"].get("python_module")
        info["KSamplerSelect"]["python_module"] = "custom_nodes.some-pack"
        answer = self.health("minimax-h3-t2v", info, V048)
        self.assertEqual(answer["state"], "ready_static", answer)
        self.assertIn({"node": "KSamplerSelect", "change": "python_module_changed", "verdict": "accepted",
                       "fact": f"KSamplerSelect comes from another Python module in this ComfyUI (now custom_nodes.some-pack, "
                               f"was {was}); its schema is judged as above."}, answer["schema_differences"])

    def test_the_048_recording_names_no_module_change_it_does_not_have(self):
        answer = self.health("minimax-h3-t2v", load(FIX48), V048)
        self.assertNotIn("python_module_changed", [n["change"] for n in answer["schema_differences"]])
