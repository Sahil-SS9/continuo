"""The model helper (tools/model-helper/continuo_model_helper.py): its rule for file names, loopback only, pairing and keys,
sessions and signatures, the binding to an engine and a models folder, the order of a start's checks, the ceiling as a
booking, a start whose answer was lost, and a pairing revoked while it loads.

Every test runs the helper as the serve command starts it, in this process on a free port of 127.0.0.1, and talks to it
over HTTP as Continuo does (tests/backend/model_helper_harness.py). Hugging Face is a stand-in; nothing leaves this computer.
The transfers themselves (resume, concurrent writers, uncertain ownership, cleanup, same length other content) are in
tests/backend/test_model_helper_transfers.py.
"""
from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import random
import re
import shlex
import socket
import stat
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.backend.model_helper_harness import (ENGINE, GATED, HELPER_PATH, LORA, REAL_SOURCES, REPO, TEXT, VAE, Client, HelperCase,
                                                load_helper, nonce, snapshot)

UNKNOWN = {"file": "loras/none.safetensors", "sha256": "0" * 64, "bytes": 1}
CASES = json.loads((REPO / "tests" / "fixtures" / "model-file-names.json").read_text(encoding="utf-8"))["cases"]
# What the helper offers of the source list, read from the list itself: a file added to the list needs no change here.
OFFERED = {key for key, entry in REAL_SOURCES["models"].items()
           if entry.get("url") and entry.get("gated") is False and key.endswith(".safetensors")}


class ModelHelperNameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.H = load_helper()
        cls.fetch = cls.H.load_fetch()

    def test_each_shared_file_name_case_gets_the_helpers_answer_and_names(self) -> None:
        # tests/fixtures/model-file-names.json: "helper" is "plain" and a .safetensors suffix; the destination is below
        # the models folder, and the part and lock names are model_fetch's, so a Continuo on the ComfyUI computer and the
        # helper take the same lock for a file.
        for case in CASES:
            with self.subTest(case["case"]):
                self.assertEqual(self.H.name_refusal(case["folder"], case["name"]) is None, case["helper"])
                if case["helper"]:
                    entry = {"folder": case["folder"], "name": case["name"]}
                    helper = self.H.Helper.__new__(self.H.Helper)
                    helper.fetch, helper.models = self.fetch, Path("/m")
                    base, dest = helper.where(entry)
                    self.assertEqual(dest.relative_to(Path("/m")).parts, tuple(case["dest"]))
                    self.assertEqual(base, Path("/m", case["folder"]))
                    self.assertEqual((self.fetch.part_path(dest).name, self.fetch.lock_path(dest).name), (case["part"], case["lock"]))

    def test_the_helpers_folders_are_the_catalogs_kinds_and_checkpoints(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("model_helper_catalog", REPO / "backend" / "film-suite" / "dashboard" / "generation" / "model_catalog.py")
        catalog = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(catalog)
        self.assertEqual(self.H.FOLDERS, frozenset(catalog.FOLDER_KINDS) | {"checkpoints"})
        self.assertIn(".safetensors", catalog.MODEL_SUFFIXES)

    def test_it_offers_the_pinned_ungated_safetensors_files_of_the_source_list_and_says_why_not_the_rest(self) -> None:
        reasons = {key: self.H.offer_refusal(self.fetch, key, entry) for key, entry in REAL_SOURCES["models"].items()}
        self.assertEqual({key for key, reason in reasons.items() if reason is None}, OFFERED)
        self.assertLessEqual({LORA, TEXT, VAE}, OFFERED)
        self.assertEqual(reasons[GATED], "gated")
        self.assertEqual({reasons[key] for key, entry in REAL_SOURCES["models"].items() if not entry.get("url")}, {"no_source"})
        entry = dict(REAL_SOURCES["models"][LORA])
        self.assertEqual(self.H.offer_refusal(self.fetch, "loras/other.safetensors", entry), "name")  # key is not folder/name
        self.assertEqual(self.H.offer_refusal(self.fetch, LORA, {**entry, "url": entry["url"].replace("/resolve/", "/blob/")}), "no_source")
        self.assertEqual(self.H.offer_refusal(self.fetch, LORA, {**entry, "gated": None}), "gated")
        self.assertEqual(self.H.offer_refusal(self.fetch, LORA, {**entry, "bytes": None}), "no_check")
        name = "krea2/x.ckpt"
        self.assertEqual(self.H.offer_refusal(self.fetch, f"loras/{name}", {**entry, "name": name}), "suffix")

    def test_the_catalog_hash_ignores_line_endings_and_key_order(self) -> None:
        # The source list as a Windows checkout with core.autocrlf=true holds it (CRLF), read by the helper's own loader.
        import tempfile
        lf = (REPO / "workflows" / "model-sources.json").read_bytes().replace(b"\r\n", b"\n")
        with tempfile.TemporaryDirectory() as tmp:
            crlf = Path(tmp) / "model-sources.json"
            crlf.write_bytes(lf.replace(b"\n", b"\r\n"))
            read = self.H.load_catalog(crlf)["models"]
        models = REAL_SOURCES["models"]
        self.assertEqual(self.H.catalog_sha256(models), self.H.catalog_sha256(read))
        self.assertEqual(self.H.catalog_sha256(models), self.H.catalog_sha256(dict(reversed(list(models.items())))))
        self.assertNotEqual(self.H.catalog_sha256(models), self.H.catalog_sha256({**models, LORA: {**models[LORA], "bytes": 1}}))

    def test_a_pairing_key_is_read_without_dashes_case_or_look_alike_letters(self) -> None:
        self.assertEqual(self.H.normalize_key("7qk4-m2zd-9txa-hv3p-w6rn-b8yc"), "7QK4M2ZD9TXAHV3PW6RNB8YC")
        self.assertEqual(self.H.normalize_key("I0LO" + "A" * 20), "1010" + "A" * 20)
        for wrong in ("7QK4", "U" * 24, "7QK4-M2ZD-9TXA-HV3P-W6RN-B8YC-X"):
            self.assertIsNone(self.H.normalize_key(wrong))


    def test_a_helper_id_that_another_pair_or_serve_is_writing_is_waited_for(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "helper.json"
            os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))  # made by another process, not written yet
            writer = threading.Timer(0.2, lambda: path.write_text('{"helper": "0123abcd"}', encoding="utf-8"))
            writer.start()
            self.assertEqual(self.H.helper_id(Path(tmp)), "0123abcd")
            writer.join()

    @unittest.skipIf(os.name == "nt", "POSIX file modes and locks")
    def test_a_state_folder_that_is_there_keeps_its_mode_and_a_lock_that_fails_says_why(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            there = Path(tmp) / "there"
            there.mkdir()
            os.chmod(there, 0o755)
            self.H.made_state(there)
            self.assertEqual(stat.S_IMODE(os.stat(there).st_mode), 0o755)
            made = self.H.made_state(Path(tmp) / "new" / "state")
            self.assertEqual(stat.S_IMODE(os.stat(made).st_mode), 0o700)
            held = self.H.hold(made / "serve.lock", 0)
            self.assertIsNone(self.H.hold(made / "serve.lock", 0))  # held by another: no lock, no error
            os.close(held)
            with mock.patch.object(self.H.fcntl, "flock", side_effect=OSError(errno.ENOLCK, "No locks available")), \
                    self.assertRaises(SystemExit) as caught:
                self.H.hold(made / "serve.lock", 0)
            self.assertIn("cannot be locked here (No locks available)", str(caught.exception))

    @unittest.skipIf(os.name == "nt" or sys.platform == "darwin", "the XDG state folder is the one of Linux and the like")
    def test_a_relative_xdg_state_home_is_ignored(self) -> None:
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": "relative/state"}):
            self.assertEqual(self.H.state_folder(None), Path.home() / ".local" / "state" / "continuo-model-helper")
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": "/srv/state"}):
            self.assertEqual(self.H.state_folder(None), Path("/srv/state/continuo-model-helper"))


class ModelHelperServeTests(HelperCase):
    def test_it_listens_on_loopback_only_and_has_no_option_for_another_address(self) -> None:
        helper = self.serve()
        server = next(entry[0] for entry in self.running if entry[1] is helper)
        self.assertEqual(server.server_address[0], "127.0.0.1")
        for option in ("--listen", "--host", "--bind", "--address"):
            with self.subTest(option), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.H.main(["serve", "--models", str(self.models), "--state", str(self.state), option, "0.0.0.0:8190"])
        banner = self.console[0]
        self.assertIn(f"listens  127.0.0.1:{self.port} (loopback only", banner)
        self.assertIn(f"Continuo model helper {helper.id}", banner)
        self.assertIn(f"catalog  {helper.catalog['sha256'][:8]}, {len(OFFERED)} of {len(REAL_SOURCES['models'])} files offered", banner)
        self.assertIn("limit    100 000 000 000 bytes written in this run", banner)
        self.assertRegex(banner, r"up to \d+ connections at a time, each request within 10 s")
        with mock.patch.object(self.H, "serve") as serve:
            self.H.main(["serve", "--models", str(self.models)])
        self.assertEqual((serve.call_args[0][0].port, serve.call_args[0][0].max_bytes), (8190, 100_000_000_000))
        self.assertEqual([self.H.size(text) for text in ("100GB", "500 mb", "2000000000", "1TB")],
                         [100_000_000_000, 500_000_000, 2_000_000_000, 10 ** 12])
        for wrong in ("100GiB", "-1", "1e9", ""):
            with self.subTest(wrong), self.assertRaises(Exception):
                self.H.size(wrong)

    def test_one_state_folder_has_one_serve_at_a_time_and_a_models_folder_without_comfyuis_folders_is_refused(self) -> None:
        self.serve()
        with self.assertRaises(SystemExit) as caught:
            self.serve()
        self.assertIn("Another serve runs on the state folder", str(caught.exception))
        empty = self.tmp / "empty"
        empty.mkdir()
        with self.assertRaises(SystemExit) as caught:
            self.serve(models=empty)
        self.assertIn("holds none of ComfyUI's model folders", str(caught.exception))

    def test_a_port_it_cannot_listen_on_is_named_in_one_sentence_with_the_option_for_another(self) -> None:
        run = lambda port: subprocess.run([sys.executable, str(HELPER_PATH), "serve", "--models", str(self.models), "--state",  # noqa: E731
                                           str(self.state), "--port", str(port)], capture_output=True, text=True, timeout=60)
        with socket.create_server(("127.0.0.1", 0)) as other:  # another program has it
            taken = other.getsockname()[1]
            for port, why in ((taken, "is taken"), (70000, "cannot be used (bind(): port must be 0-65535.)")):
                with self.subTest(port=port):
                    ended = run(port)
                    self.assertEqual((ended.returncode, ended.stdout), (1, ""))
                    self.assertEqual(ended.stderr, f"Port {port} of 127.0.0.1 {why}; name another one with --port\n")
        for fault in (errno.EACCES, errno.EADDRNOTAVAIL):  # no right to it, or no such address: whatever else the system says
            with self.subTest(errno.errorcode[fault]), mock.patch("socketserver.TCPServer.server_bind", side_effect=OSError(fault, "Said so")):
                with self.assertRaises(SystemExit) as caught:
                    self.serve()
                self.assertEqual(str(caught.exception), "Port 0 of 127.0.0.1 cannot be used (Said so); name another one with --port")
        self.serve()  # each of them left the state folder's lock free

    def test_serve_looks_up_no_name_for_its_own_address(self) -> None:
        # Python's HTTPServer asks the system for the name of the address it listens on. That can take many seconds on a
        # Mac, and serve would say nothing until then.
        with mock.patch("socket.getfqdn", side_effect=AssertionError("serve looked up a name")):
            self.serve()

    def test_a_path_or_name_the_outputs_encoding_does_not_have_is_shown_by_its_code_and_ends_nothing(self) -> None:
        # The output in a file has the code page on Windows, and a print of another character raises there. On Linux a name
        # that is no UTF-8 does the same. The commands run as the person runs them, one after the other on one state folder.
        cases = [("cp1252", "\u0141ukasz", b"\\u0141ukasz")]
        if sys.platform == "linux":
            cases.append(("utf-8", os.fsdecode(b"name-\xff"), b"name-\\udcff"))
        for encoding, name, shown in cases:
            with self.subTest(encoding):
                folder = self.tmp / name
                models, state, log = folder / "models", folder / "state", folder / "serve.log"
                part = self.fetch.part_path(models / LORA)
                part.parent.mkdir(parents=True)
                part.write_bytes(b"x" * 1000)
                key = self.H.pair(state, "workstation", self.fetch, say=self.console.append)
                command, env = [sys.executable, str(HELPER_PATH)], {**os.environ, "PYTHONIOENCODING": encoding}
                with open(log, "wb") as out:
                    process = subprocess.Popen([*command, "serve", "--models", str(models), "--state", str(state), "--port", "0"],
                                               stdout=out, stderr=subprocess.STDOUT, env=env)
                try:
                    try:
                        self.wait_until(lambda: re.search(rb"Ctrl\+C ends it|Error", log.read_bytes()))
                    except AssertionError as exc:
                        raise AssertionError(f"serve said {log.read_bytes()!r}, exit code {process.poll()}") from exc
                    self.assertNotIn(b"Error", log.read_bytes())
                    self.port = int(re.search(rb"listens  127\.0\.0\.1:([0-9]+)", log.read_bytes())[1])
                    self.client(key=key)
                    self.wait_until(lambda: b"workstation POST /v1/session - 200" in log.read_bytes())
                finally:
                    process.kill()
                    process.wait(20)
                self.assertRegex(log.read_bytes(), rb"models   .*" + re.escape(shown))
                self.assertRegex(log.read_bytes(), rb"workstation is bound to engine .*" + re.escape(shown))
                for args, code, said in ((["clients", "--state", str(state)], 0, b"bound to engine"),
                                         (["parts", "--models", str(models)], 0, b"1 000 of "),
                                         (["revoke", name, "--state", str(state)], 1, b"No pairing is named " + shown),
                                         (["serve", "--models", str(folder), "--state", str(state)], 1, b"holds none of ComfyUI's model folders")):
                    with self.subTest(args[0]):
                        ended = subprocess.run([*command, *args], capture_output=True, env=env, timeout=60)
                        printed = ended.stdout + ended.stderr
                        self.assertEqual(ended.returncode, code, printed)
                        self.assertIn(shown, printed)
                        self.assertIn(said, printed)
                        self.assertNotIn(b"Traceback", printed)
        for output in (None, io.StringIO()):  # pythonw has no output, and one that a caller put there may have no encoding
            with self.subTest(output=output), mock.patch.object(sys, "stdout", output):
                self.assertEqual(self.H.main(["clients", "--state", str(self.state)]), 0)

    def test_parts_lists_the_parts_with_their_size_and_removes_nothing(self) -> None:
        part = self.fetch.part_path(self.dest(TEXT))
        part.write_bytes(b"x" * 1000)
        lines: list = []
        with mock.patch.object(self.H, "load_catalog", return_value=self.sources), mock.patch.object(self.H, "load_fetch", return_value=self.fetch):
            self.H.parts(self.models, say=lines.append)
        self.assertEqual(lines[-1], "1 part(s)")
        self.assertTrue(lines[0].startswith(f"{TEXT}  1 000 of 300 000 bytes  "), lines)
        self.assertEqual(part.read_bytes(), b"x" * 1000)

    def test_pair_commands_at_one_moment_keep_every_pairing(self) -> None:
        names = [f"client-{n}" for n in range(8)]
        threads = [threading.Thread(target=self.pair, args=(name,)) for name in names]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        pairings = self.H.pairings_of(self.H.read_doc(self.state / "pairings.json"))
        self.assertEqual(sorted(entry["name"] for entry in pairings.values()), names)

    def test_pair_shows_the_key_once_and_keeps_it_only_in_the_state_folder_for_this_account(self) -> None:
        key = self.pair()
        shown = "-".join(key[i:i + 4] for i in range(0, 24, 4))
        self.assertEqual("\n".join(self.console).count(shown), 1)
        self.assertEqual(self.H.normalize_key(shown), key)
        found = [path.name for path in self.state.iterdir() if key.encode() in path.read_bytes()]
        self.assertEqual(found, ["pairings.json"])
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(os.stat(self.state).st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(os.stat(self.state / "pairings.json").st_mode), 0o600)
        again = self.pair()  # the same name again: a new pairing, the old key is gone
        self.assertNotEqual(again, key)
        self.assertNotIn(key.encode(), (self.state / "pairings.json").read_bytes())

    @unittest.skipIf(os.name == "nt", "POSIX owners and file modes")
    def test_a_state_folder_another_account_owns_or_can_write_to_is_refused_with_the_folder_and_the_fix(self) -> None:
        self.state = self.tmp.resolve() / "state folder"  # the space: the fix is a command to paste
        self.pair()
        actions = {"pair": lambda: self.pair("laptop"), "serve": self.serve,
                   "revoke": lambda: self.H.revoke(self.state, "workstation", self.fetch, say=self.console.append)}
        for mode in (0o775, 0o757, 0o1777):  # the sticky bit keeps names from being replaced, not from being made
            os.chmod(self.state, mode)
            before = snapshot(self.state)
            for name, action in actions.items():
                with self.subTest(name, mode=oct(mode)):
                    with self.assertRaises(SystemExit) as caught:
                        action()
                    said = str(caught.exception)
                    self.assertIn(f"The state folder {self.state} can be written to by group or others (mode {mode:o})", said)
                    self.assertIn(f"Run chmod go-w {shlex.quote(str(self.state))}, or name another folder with --state", said)
                    self.assertEqual(snapshot(self.state), before)
                    self.assertEqual(stat.S_IMODE(os.stat(self.state).st_mode), mode)  # the person's to change, not the helper's
        with mock.patch.object(os, "geteuid", return_value=os.geteuid() + 1):  # run by an account the folder does not belong to
            os.chmod(self.state, 0o700)
            for name, action in actions.items():
                with self.subTest(name, owner="another"):
                    with self.assertRaises(SystemExit) as caught:
                        action()
                    said = str(caught.exception)
                    self.assertIn(f"The state folder {self.state} belongs to another account (uid {os.stat(self.state).st_uid})", said)
                    self.assertIn("Name a folder of your own with --state", said)
                    self.assertNotIn("chmod", said)
                    self.assertEqual(snapshot(self.state), before)
        # The command the message names is enough, and a link to a folder of one's own is that folder.
        os.chmod(self.state, 0o777)
        with self.assertRaises(SystemExit) as caught:
            self.serve()
        subprocess.run(shlex.split(re.search(r"Run (chmod .+), or name", str(caught.exception))[1]), check=True, timeout=60)
        link = self.tmp / "link"
        link.symlink_to(self.state)
        for folder in (self.state, link):
            self.assertEqual(self.H.made_state(folder), folder)
        self.serve()

    @unittest.skipIf(os.name == "nt", "POSIX owners and file modes")
    def test_a_pairing_file_another_account_owns_or_can_write_to_is_not_used(self) -> None:
        # One put there while the state folder was open to others is still there after the folder's mode is mended.
        helper = self.serve(look=False)
        key = self.pair()
        client, path = self.client(key=key), self.state / "pairings.json"
        written = path.read_bytes()
        with mock.patch.object(os, "geteuid", return_value=os.geteuid() + 1):
            self.assertEqual(client.call("POST", "/v1/check", {"files": [self.item(VAE)]})[:3], (401, {"code": "no_session"}, False))
            self.assertEqual(client.session()[:2], (401, {"code": "not_paired"}))
        uid = os.stat(path).st_uid
        self.assertIn(f"the pairing file belongs to another account (uid {uid}) and is not used (remove it and pair again): "
                      "every session ended", "\n".join(self.console))
        self.assertEqual(client.session()[0], 200)
        for mode in (0o620, 0o602):
            with self.subTest(oct(mode)):
                os.chmod(path, mode)
                helper.look()
                self.assertEqual(client.session()[:2], (401, {"code": "not_paired"}))
                why = f"{path} can be written to by group or others (mode {mode:o}) and is not used (remove it and pair again)"
                lines: list = []
                self.assertFalse(self.H.clients(self.state, say=lines.append))
                self.assertEqual(lines, [why])
                for action in (lambda: self.pair("laptop"), lambda: self.H.revoke(self.state, "workstation", self.fetch, say=lines.append)):
                    with self.assertRaises(SystemExit) as caught:
                        action()
                    self.assertEqual(str(caught.exception), f"{why}; nothing was changed")
                self.assertEqual(path.read_bytes(), written)
        self.stop_serve(helper)
        os.chmod(path, 0o600)
        os.chmod(self.state / "bindings.json", 0o666)
        with self.assertRaises(SystemExit) as caught:
            self.serve()
        self.assertIn("bindings.json can be written to by group or others (mode 666) and is not used (remove it); serve", str(caught.exception))
        path.unlink()  # what the message says is enough
        (self.state / "bindings.json").unlink()
        self.serve()
        self.client()

    @unittest.skipIf(os.name == "nt", "POSIX owners, file modes, links and pipes")
    def test_a_name_in_the_state_folder_that_is_no_file_of_this_account_is_named_and_not_used(self) -> None:
        # A link leads to a file of this account whose content can be another's, a pipe holds its reader, a lock file of
        # another account can be held by it for good. A second name of a file is as a link.
        self.state = self.tmp.resolve() / "state"  # serve names it so, also where the temp folder is behind a link
        self.pair()
        pairings, planted = self.state / "pairings.json", self.tmp / "saved by this account.json"
        os.replace(pairings, planted)
        run = lambda *args: subprocess.run([sys.executable, str(HELPER_PATH), *args, "--state", str(self.state)],  # noqa: E731
                                           capture_output=True, text=True, timeout=30)
        why = "pairings.json is no plain file of one name and is not used (remove it and pair again)"
        for kind in ("link", "second name", "pipe"):
            if kind == "link":
                pairings.symlink_to(planted)
            elif kind == "second name":
                os.link(planted, pairings)
            else:
                os.mkfifo(pairings, 0o600)
                held = os.open(pairings, os.O_RDWR | os.O_NONBLOCK)
                self.addCleanup(os.close, held)
                os.write(held, planted.read_bytes())
            # No subtests: a command that waits for the pipe ends the test here, before serve would wait in this process.
            for args in (("clients",), ("revoke", "workstation"), ("pair", "--name", "laptop")):
                done = run(*args)
                self.assertEqual((kind, args[0], done.returncode), (kind, args[0], 1), done.stdout)
                self.assertIn(why, done.stdout + done.stderr)
            helper = self.serve()
            self.assertEqual(helper.pairings, None)
            self.assertIn("the pairing file is no plain file of one name and is not used", self.console[-2])
            self.stop_serve(helper)
            pairings.unlink()
        os.replace(planted, pairings)
        for name, action, again in (("pairings.lock", self.pair, ""), ("serve.lock", self.serve, ""), ("helper.json", self.pair, " and pair again")):
            with self.subTest(name):
                path = self.state / name
                os.chmod(path, 0o666)
                with self.assertRaises(SystemExit) as caught:
                    action()
                self.assertEqual(str(caught.exception), f"{path} can be written to by group or others (mode 666) and is not used (remove it{again})")
                path.unlink()
                action()

    def test_no_key_session_key_or_signature_reaches_the_console_and_each_request_has_one_line(self) -> None:
        sent_before = Client.sent
        self.serve()
        key = self.pair()
        client = self.client(key=key)
        wrong = Client(self.port, "workstation", "A" * 24)
        self.assertEqual(wrong.session()[0], 401)
        with self.opened():
            status, out, _signed = client.start(self.item(LORA))
            client.wait(out["job"])
        client.check(self.item(VAE))
        client.call("POST", "/v1/check", {"files": [{"file": "x", "sha256": "0" * 64, "bytes": 1, "more": 1}]})
        text = "\n".join(line for line in self.console if not line.startswith("Pairing key"))
        for secret in (key, "-".join(key[i:i + 4] for i in range(0, 24, 4)), client.skey.hex()):
            self.assertNotIn(secret, text)
        self.assertNotRegex(text, r"[0-9a-f]{64}")  # no signature, no session key in hex, no sha256 of a body
        lines = [line for line in self.console if " /v1/" in line]
        self.assertEqual(len(lines), Client.sent - sent_before)
        self.assertRegex(lines[-1], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ workstation POST /v1/check - bad_request$")
        self.assertIn(f"workstation POST /v1/downloads {LORA} 202", text)
        self.assertIn(f"workstation has the source list 00000000, this helper {self.running[0][1].catalog['sha256'][:8]}", text)
        self.assertIn("workstation POST /v1/session - not_paired", text)  # a name of the allowed form, never raw input

    def test_a_session_needs_the_key_a_fresh_challenge_of_this_helper_and_exactly_its_fields(self) -> None:
        self.serve()
        key = self.pair()
        client = Client(self.port, "workstation", key)
        challenge = client.hello()
        self.assertEqual(client.session(challenge=challenge)[0], 200)
        self.assertEqual(client.session(challenge=challenge)[1], {"code": "challenge_expired"})  # each counts once
        raw, when, tag = client.hello().split(".")
        self.assertEqual(client.session(challenge=f"{raw}.{when}.{'0' * 16}")[1], {"code": "challenge_expired"})
        old = client.hello()
        with mock.patch.object(self.running[0][1], "clock", lambda: time.time() + 61):
            self.assertEqual(client.session(challenge=old)[1], {"code": "challenge_expired"})
        self.assertEqual(client.session(key=b"B" * 24)[:2], (401, {"code": "not_paired"}))
        self.assertEqual(Client(self.port, "nobody", key).session()[:2], (401, {"code": "not_paired"}))  # the same answer
        body = json.dumps({"client": "workstation", "challenge": client.hello(), "client_nonce": nonce(), "catalog_sha256": "0" * 64,
                           "engine": ENGINE}).encode()
        status, out, _headers = client.send("POST", "/v1/session", body)  # no signature header at all
        self.assertEqual((status, json.loads(out)), (401, {"code": "not_paired"}))
        self.assertEqual(client.session(more="x")[:2], (400, {"code": "bad_request"}))
        self.assertEqual(client.session(engine="file:///etc")[:2], (400, {"code": "bad_request"}))
        status, out, signed = client.session()
        self.assertEqual((status, signed, out["helper"], out["next_seq"]), (200, True, self.running[0][1].id, 1))
        self.assertEqual((out["catalog"]["files"], out["catalog"]["offered"]), (len(REAL_SOURCES["models"]), len(OFFERED)))

    def test_more_than_five_wrong_sessions_in_a_minute_get_429_but_a_correctly_signed_one_never_does(self) -> None:
        helper = self.serve()
        client = Client(self.port, "workstation", self.pair())
        codes = [client.session(key=b"C" * 24)[0] for _ in range(8)]
        self.assertEqual(codes, [401] * 5 + [429] * 3)
        self.assertEqual(len(helper.wrong), self.H.WRONG_MAX + 1)  # however many come, only the last ones are kept
        self.assertEqual(client.session()[:1], (200,))
        with mock.patch.object(helper, "clock", lambda: time.time() + 61):  # a minute later the count starts again
            self.assertEqual(client.session(key=b"C" * 24)[0], 401)

    def test_a_pairing_is_bound_to_the_engine_of_its_first_session_and_the_models_folder_of_this_serve(self) -> None:
        helper = self.serve()
        key = self.pair()
        self.client(key=key)
        self.assertIn(f"workstation is bound to engine {ENGINE}, models {helper.models}", "\n".join(self.console))
        bound = json.loads((self.state / "bindings.json").read_text(encoding="utf-8"))
        self.assertEqual(list(bound.values()), [{"engine": ENGINE, "models": str(helper.models)}])
        other = Client(self.port, "workstation", key, engine="http://192.0.2.11:8188")
        first, second = other.session(), other.session()
        self.assertEqual([(r[0], r[1]["code"], r[2]) for r in (first, second)], [(409, "engine_changed", True)] * 2)
        self.assertNotEqual(first[1]["client_nonce"], second[1]["client_nonce"])  # each answer is bound to its request
        self.stop_serve(helper)
        second = self.tmp / "models2"
        (second / "loras").mkdir(parents=True)
        self.serve(models=second)
        status, out, signed = Client(self.port, "workstation", key).session()
        self.assertEqual((status, out["code"], signed), (409, "engine_changed", True))
        fresh = self.pair()  # pairing again binds anew
        self.assertEqual(Client(self.port, "workstation", fresh, engine="http://192.0.2.11:8188").session()[:1], (200,))

    def test_sessions_of_one_pairing_live_side_by_side_up_to_eight_each_with_its_seq(self) -> None:
        helper = self.serve()
        key = self.pair()
        first, second = self.client(key=key), self.client(key=key)
        self.assertEqual(first.call("POST", "/v1/check", {"files": [self.item(VAE)]})[0], 200)
        self.assertEqual(second.call("POST", "/v1/check", {"files": [self.item(VAE)]})[0], 200)
        self.assertEqual((first.seq, second.seq), (2, 2))
        self.assertEqual(Client(self.port, "workstation", key).session(replaces=first.sid)[:1], (200,))
        self.assertEqual(first.call("POST", "/v1/check", {"files": [self.item(VAE)]})[:3], (401, {"code": "no_session"}, False))
        more = [self.client(key=key) for _ in range(7)]  # with second and the replacing one: nine, so the oldest ends
        self.assertEqual(second.call("POST", "/v1/check", {"files": [self.item(VAE)]})[0], 401)
        self.assertEqual(more[0].call("POST", "/v1/check", {"files": [self.item(VAE)]})[0], 200)
        self.assertEqual(sum(1 for s in helper.sessions.values() if s["client"] == "workstation"), 8)
        with mock.patch.object(helper, "clock", lambda: time.time() + 901):
            self.assertEqual(more[1].call("POST", "/v1/check", {"files": [self.item(VAE)]})[0], 401)
        laptop = self.client("laptop")  # "replaces" ends a session of its own pairing only
        self.assertEqual(Client(self.port, "workstation", key).session(replaces=laptop.sid)[:1], (200,))
        self.assertEqual(laptop.call("POST", "/v1/check", {"files": [self.item(VAE)]})[0], 200)

    def test_a_call_with_another_seq_session_or_signature_is_refused_unsigned_and_moves_nothing(self) -> None:
        self.serve()
        client = self.client()
        body = {"files": [self.item(VAE)]}
        self.assertEqual(client.call("POST", "/v1/check", body, seq=5)[:3], (401, {"code": "no_session"}, False))
        client.seq = 1
        self.assertEqual(client.call("POST", "/v1/check", body, sid="s_" + "A" * 22)[:3], (401, {"code": "no_session"}, False))
        client.seq = 1
        good = client.skey
        client.skey = b"x" * 32
        self.assertEqual(client.call("POST", "/v1/check", body)[0], 401)
        client.skey, client.seq = good, 1
        self.assertEqual(client.call("POST", "/v1/check", body)[:1], (200,))
        self.assertEqual(client.call("POST", "/v1/check", body, seq=1)[0], 401)  # a call held back and sent again
        status, out, _headers = client.send("POST", "/v1/check", json.dumps(body).encode(), {"X-CMH-Session": client.sid, "X-CMH-Seq": "2"})
        self.assertEqual((status, json.loads(out)), (401, {"code": "no_session"}))  # no signature header at all
        self.assertEqual(client.call("POST", "/v1/check", body, seq=2)[:1], (200,))  # and its seq was not used
        self.assertEqual(client.send("POST", "/v1/elsewhere")[:1], (404,))
        self.assertEqual(client.send("POST", "/v1/check", b"x" * 5000)[:1], (413,))


class ModelHelperStartTests(HelperCase):
    def test_check_answers_each_file_in_its_order(self) -> None:
        helper = self.serve()
        mine, theirs = self.client(), self.client("laptop")
        (self.models / "vae" / "qwen_image_vae.safetensors").write_bytes(b"x" * 52)
        self.fetch.part_path(self.dest(TEXT)).write_bytes(self.data[TEXT][:1000])
        ckpt = "checkpoints/Foundation-1.2-Keybeds.safetensors"
        out = mine.check(UNKNOWN, self.item(LORA, bytes=1), self.item(GATED), self.item(VAE), self.item(TEXT),
                         {"file": ckpt, "sha256": REAL_SOURCES["models"][ckpt]["sha256"], "bytes": REAL_SOURCES["models"][ckpt]["bytes"]})
        self.assertEqual(out["files"]["loras/none.safetensors"], {"code": "unknown_file"})
        self.assertEqual(out["files"][LORA], {"code": "catalog_mismatch", "sha256": self.item(LORA)["sha256"], "bytes": 300_000})
        self.assertEqual(out["files"][GATED], {"code": "not_offered", "reason": "gated"})
        self.assertEqual(out["files"][VAE], {"state": "present", "bytes": 52, "expected_bytes": 300_000})
        self.assertEqual(out["files"][TEXT], {"state": "partial", "part_bytes": 1000})
        self.assertEqual(out["files"][ckpt], {"state": "can", "part_bytes": 0})
        self.assertFalse(out["busy"])
        self.hub.hold_after = 65536
        with self.opened():
            status, started, _signed = mine.start(self.item(LORA))
            self.assertTrue(self.hub.held.wait(10))
            self.assertEqual(mine.check(self.item(LORA)), {"files": {LORA: {"state": "running", "job": started["job"]}}, "busy": True})
            self.assertEqual(theirs.check(self.item(LORA)), {"files": {LORA: {"state": "busy"}}, "busy": True})
            self.hub.release.set()
            mine.wait(started["job"])
        (self.models / "diffusion_models").rmdir()
        dm = next(k for k, e in REAL_SOURCES["models"].items() if e["folder"] == "diffusion_models" and self.H.offer_refusal(self.fetch, k, e) is None)
        out = mine.check({"file": dm, "sha256": REAL_SOURCES["models"][dm]["sha256"], "bytes": REAL_SOURCES["models"][dm]["bytes"]})
        self.assertEqual(out["files"][dm], {"code": "no_folder"})
        self.assertEqual(helper.ledger.reserved, 0)

    def test_a_start_is_refused_in_the_order_of_its_steps_and_touches_nothing(self) -> None:
        helper = self.serve(max_bytes=500_000)
        client = self.client()
        before = snapshot(self.models)
        self.assertEqual(client.start(UNKNOWN)[:2], (404, {"code": "unknown_file", "recovered": False,
                                                                                       "start_id": client.last_start_id}))
        self.assertEqual(client.start(self.item(LORA, sha256="f" * 64))[1]["code"], "catalog_mismatch")
        self.assertEqual(client.start(self.item(GATED, bytes=1))[1]["code"], "catalog_mismatch")  # before not_offered
        for extra in ({"url": "https://example.invalid/x"}, {"path": "/x"}, {"folder": "loras"}):
            self.assertEqual(client.call("POST", "/v1/downloads", {**self.item(LORA), "start_id": nonce(), **extra})[:2],
                             (400, {"code": "bad_request"}))
        self.assertEqual(client.start(self.item(GATED))[1], {"code": "not_offered", "reason": "gated", "recovered": False,
                                                             "start_id": client.last_start_id})
        with mock.patch.object(helper.fetch.shutil, "disk_usage", return_value=mock.Mock(free=helper.fetch.SPARE_BYTES + 299_999)):
            status, out, signed = client.start(self.item(LORA))
        self.assertEqual((status, out["code"], out["need_bytes"], signed), (507, "disk_space", helper.fetch.SPARE_BYTES + 300_000, True))
        self.assertEqual(snapshot(self.models), before)
        self.hub.hold_after = 65536
        theirs = self.client("laptop")
        with self.opened():
            status, started, _signed = client.start(self.item(LORA))
            self.assertEqual(status, 202)
            self.assertTrue(self.hub.held.wait(10))
            self.assertEqual(client.start(self.item(VAE))[1], {"code": "busy", "job": started["job"], "recovered": False,
                                                               "start_id": client.last_start_id})
            self.assertEqual(theirs.start(self.item(VAE))[1], {"code": "busy", "recovered": False, "start_id": theirs.last_start_id})
            self.assertEqual(theirs.start(self.item(LORA))[1]["code"], "busy")
            text_file = self.dest(TEXT)
            text_file.write_bytes(b"there")
            self.assertEqual(theirs.start(self.item(TEXT))[1]["code"], "exists")  # step 6 before step 7
            text_file.unlink()
            self.hub.release.set()
            self.assertEqual(client.wait(started["job"])["state"], "done")
            status, out, _signed = client.start(self.item(VAE))  # 300 000 written + 300 000 > 500 000
        self.assertEqual((status, out), (409, {"code": "limit", "max_bytes": 500_000, "written_bytes": 300_000, "reserved_bytes": 0,
                                               "need_bytes": 300_000, "recovered": False, "start_id": client.last_start_id}))
        self.assertEqual(client.start(self.item(LORA))[1], {"code": "exists", "bytes": 300_000, "expected_bytes": 300_000, "recovered": False,
                                                            "start_id": client.last_start_id})
        self.assertEqual(len(self.hub.requests), 1)

    def test_a_file_of_another_size_under_the_name_is_left_alone_and_both_sizes_are_named(self) -> None:
        self.serve()
        client = self.client()
        there = self.dest(LORA)
        there.parent.mkdir(parents=True)
        there.write_bytes(b"x" * 52)
        self.assertEqual(client.check(self.item(LORA))["files"][LORA], {"state": "present", "bytes": 52, "expected_bytes": 300_000})
        status, out, _signed = client.start(self.item(LORA))
        self.assertEqual((status, out["code"], out["bytes"], out["expected_bytes"]), (409, "exists", 52, 300_000))
        self.assertEqual((there.read_bytes(), self.hub.requests), (b"x" * 52, []))

    @unittest.skipIf(os.name == "nt", "symbolic links need a privilege on Windows")
    def test_a_link_below_the_folder_of_its_kind_or_under_the_part_or_lock_name_is_refused_before_any_byte(self) -> None:
        self.serve()
        client = self.client()
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        os.symlink(elsewhere, self.models / "loras" / "krea2", target_is_directory=True)
        before = snapshot(self.models)
        self.assertEqual(client.check(self.item(LORA))["files"][LORA], {"code": "link"})
        self.assertEqual(client.start(self.item(LORA))[1]["code"], "link")
        os.unlink(self.models / "loras" / "krea2")
        for name in (self.fetch.part_path(self.dest(TEXT)), self.fetch.lock_path(self.dest(TEXT))):
            with self.subTest(name.name):
                os.symlink(elsewhere / "target", name)
                self.assertEqual(client.start(self.item(TEXT))[1]["code"], "link")
                os.unlink(name)
        self.assertEqual((os.listdir(elsewhere), self.hub.requests), ([], []))
        self.assertEqual({k: v for k, v in snapshot(self.models).items() if k != "loras/krea2"}, {k: v for k, v in before.items() if k != "loras/krea2"})

    @unittest.skipIf(os.name == "nt", "symbolic links need a privilege on Windows")
    def test_a_folder_of_a_kind_that_is_a_link_the_operator_set_up_is_used(self) -> None:
        elsewhere = self.tmp / "big-disk" / "loras"
        elsewhere.mkdir(parents=True)
        (self.models / "loras").rmdir()
        os.symlink(elsewhere, self.models / "loras", target_is_directory=True)
        self.serve()
        client = self.client()
        with self.opened():
            status, out, _signed = client.start(self.item(LORA))
            self.assertEqual(client.wait(out["job"])["state"], "done")
        self.assertEqual((elsewhere / "krea2" / "krea2_general_edit_v2.safetensors").read_bytes(), self.data[LORA])

    def test_a_part_that_is_a_second_name_of_the_file_in_place_reads_as_that_file(self) -> None:
        # The file got its final name by a hard link and the part's name could not be removed (fetch() returned False), or
        # the process ended between the two: part and final name are one file. That is the file in place, not a link.
        self.serve()
        client = self.client()
        dest = self.dest(LORA)
        dest.parent.mkdir(parents=True)
        dest.write_bytes(self.data[LORA])
        os.link(dest, self.fetch.part_path(dest))
        self.assertEqual(client.check(self.item(LORA))["files"][LORA], {"state": "present", "bytes": 300_000, "expected_bytes": 300_000})
        self.assertEqual(client.start(self.item(LORA))[1]["code"], "exists")

    def test_a_start_that_gets_no_thread_leaves_nothing_booked_or_busy(self) -> None:
        helper = self.serve()
        client = self.client()
        real_start, refused = threading.Thread.start, []

        def start(thread: threading.Thread) -> None:
            if thread.name.startswith("continuo-model-helper-j_") and not refused:
                refused.append(thread.name)
                raise RuntimeError("can't start new thread")
            real_start(thread)

        with self.opened(), mock.patch.object(threading.Thread, "start", start):
            status, out, signed = client.start(self.item(LORA))
            self.assertEqual((status, out["code"], signed), (503, "no_thread", True))
            self.assertEqual((helper.ledger.reserved, helper.active, helper.jobs), (0, [], {}))
            status, out, _signed = client.start(self.item(LORA))
            self.assertEqual(client.wait(out["job"])["state"], "done")

    def test_bookings_from_many_threads_never_pass_the_ceiling(self) -> None:
        ledger = self.H.Ledger(1_000_000, self.fetch)
        seen: list = []
        real_book, real_wrote = ledger.book, ledger.wrote

        def worker(seed: int) -> None:
            rng = random.Random(seed)
            for _ in range(200):
                job = self.H.Job("p", "c", "s", "k", {"bytes": 1, "sha256": "0" * 64})
                need = rng.randint(1, 400_000)
                if real_book(job, need) is None:
                    with contextlib.suppress(self.fetch.FetchError):
                        for _block in range(rng.randint(0, 5)):
                            real_wrote(job, rng.randint(1, need // 3 + 1))
                    ledger.release(job)
                with ledger.lock:
                    seen.append(ledger.written + ledger.reserved)

        real_refusal = ledger.refusal

        def slow_refusal(need: int):  # noqa: ANN202 - a wide window between the look and the booking
            out = real_refusal(need)
            time.sleep(0.0005)
            return out

        ledger.refusal = slow_refusal
        threads = [threading.Thread(target=worker, args=(seed,)) for seed in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertLessEqual(max(max(seen), ledger.peak), 1_000_000)
        self.assertEqual(ledger.reserved, 0)
        self.assertGreater(ledger.written, 0)
        job = self.H.Job("p", "c", "s", "k", {"bytes": 1, "sha256": "0" * 64})
        self.assertIsNotNone(ledger.book(job, 1_000_000))  # the ceiling minus what was written does not hold a whole file
        small = self.H.Ledger(10, self.fetch)
        self.assertIsNone(small.book(job, 10))
        with self.assertRaises(self.fetch.FetchError):
            small.wrote(job, 11)  # never written past the booking
        self.assertEqual((small.written, small.reserved), (0, 10))

    def test_the_ceiling_counts_every_byte_written_including_a_retry_and_a_restart_from_zero(self) -> None:
        # The example of the sketch at a small scale: a line lost after 196 608 bytes, the retry answered with 200 and
        # written whole, then a second file, then a third that no longer fits.
        small = self.serve_file(VAE, 200_000)
        third = self.serve_file(TEXT, 100_000)
        helper = self.serve(max_bytes=700_000)
        client, other = self.client(), self.client("laptop")
        with self.opened():
            self.hub.cut_after = 196_608
            status, out, _signed = client.start(self.item(LORA))
            self.assertEqual(status, 202)
            self.assertEqual(client.wait(out["job"])["code"], "connection")
            self.assertEqual((helper.ledger.written, helper.ledger.reserved), (196_608, 0))
            self.hub.ignore_range = True
            status, out, _signed = client.start(self.item(LORA))
            self.assertEqual(status, 202)
            self.assertEqual(client.wait(out["job"])["state"], "done")
            self.assertEqual((helper.ledger.written, helper.ledger.reserved), (496_608, 0))
            self.hub.hold_after = 65536
            status, out, _signed = client.start(self.item(VAE))
            self.assertTrue(self.hub.held.wait(10))
            self.assertEqual(other.start(self.item(TEXT))[1]["code"], "busy")
            self.hub.release.set()
            client.wait(out["job"])
            with mock.patch.object(helper.fetch.shutil, "disk_usage", return_value=mock.Mock(free=0)):  # step 8 before step 9
                status, out, _signed = other.start(self.item(TEXT))
        self.assertEqual((status, out["code"], out["written_bytes"], out["reserved_bytes"], out["need_bytes"]),
                         (409, "limit", 696_608, 0, 100_000))
        self.assertEqual((self.dest(VAE).read_bytes(), len(third)), (small, 100_000))


class ModelHelperRecoveryTests(HelperCase):
    def test_a_start_whose_answer_was_lost_is_found_again_by_its_start_id_with_one_transfer(self) -> None:
        helper = self.serve()
        key = self.pair()
        client = self.client(key=key)
        start_id = nonce()
        self.hub.hold_after = 65536
        with self.opened():
            status, first, _signed = client.start(self.item(LORA), start_id)
            self.assertEqual((status, first["recovered"]), (202, False))
            self.assertTrue(self.hub.held.wait(10))
            again = Client(self.port, "workstation", key)
            self.assertEqual(again.session(replaces=client.sid)[0], 200)
            self.assertEqual(client.start(self.item(LORA), start_id)[:2], (401, {"code": "no_session"}))  # the held-up one
            status, found, signed = again.start(self.item(LORA), start_id)
            self.assertEqual((status, signed, found["job"], found["recovered"], found["state"]), (200, True, first["job"], True, "running"))
            self.assertEqual(found["done_bytes"], 65536)
            self.assertEqual(helper.ledger.reserved + helper.ledger.written, 300_000)  # booked once
            self.assertEqual(again.start(self.item(VAE), start_id)[1], {"code": "start_id_reused", "start_id": start_id})
            answers: list = []
            threads = [threading.Thread(target=lambda c=c: answers.append(c.start(self.item(LORA), start_id)[:2]))
                       for c in (self.client(key=key), self.client(key=key))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(sorted(a[0] for a in answers), [200, 200])
            self.assertEqual({a[1]["job"] for a in answers}, {first["job"]})
            self.hub.release.set()
            self.assertEqual(again.wait(first["job"])["state"], "done")
            status, ended, _signed = again.start(self.item(LORA), start_id)
        self.assertEqual((status, ended["state"], ended["recovered"], ended["checked"]), (200, "done", True, "sha256"))
        self.assertEqual(len(self.hub.requests), 1)
        self.assertEqual(self.dest(LORA).read_bytes(), self.data[LORA])
        # Two requests with one new start_id at the same moment (the first held up, the second its repetition): the
        # lookup and the making of a job are under one lock, so whichever comes first, there is one job.
        start_id, answers = nonce(), []
        self.hub.hold_after = 65536
        self.hub.held.clear()
        with self.opened():
            pair_of = [self.client(key=key), self.client(key=key)]
            threads = [threading.Thread(target=lambda c=c: answers.append(c.start(self.item(VAE), start_id)[:2])) for c in pair_of]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(sorted(a[0] for a in answers), [200, 202])
            self.assertEqual(len({a[1]["job"] for a in answers}), 1)
            self.hub.release.set()
            pair_of[0].wait(answers[0][1]["job"])
        self.assertEqual(len(self.hub.requests), 2)

    def test_another_pairing_sees_busy_without_the_job_and_cannot_read_or_stop_it(self) -> None:
        self.serve()
        mine, theirs = self.client(), self.client("laptop")
        self.hub.hold_after = 65536
        with self.opened():
            status, started, _signed = mine.start(self.item(LORA))
            self.assertTrue(self.hub.held.wait(10))
            self.assertEqual(theirs.check(self.item(LORA))["files"][LORA], {"state": "busy"})
            self.assertEqual(theirs.start(self.item(LORA))[1], {"code": "busy", "recovered": False, "start_id": theirs.last_start_id})
            unknown = theirs.status("j_" + "A" * 22)
            self.assertEqual(theirs.status(started["job"])[:3], (404, {"code": "unknown_job"}, True))
            self.assertEqual(unknown[:2], (404, {"code": "unknown_job"}))
            self.assertEqual(theirs.stop(started["job"])[:2], (404, {"code": "unknown_job"}))
            self.assertEqual(mine.status(started["job"])[1]["state"], "running")
            self.hub.release.set()
            self.assertEqual(mine.wait(started["job"])["state"], "done")
        self.assertEqual(theirs.check(self.item(LORA))["files"][LORA], {"state": "present", "bytes": 300_000, "expected_bytes": 300_000})

    def test_after_a_restart_or_once_its_record_is_gone_a_start_id_is_a_new_start_and_never_replaces_the_file(self) -> None:
        helper = self.serve()
        key = self.pair()
        client = self.client(key=key)
        start_id = nonce()
        ids = {VAE: nonce(), TEXT: nonce()}
        with self.opened(), mock.patch.object(self.H, "JOBS_KEPT", 2):
            status, first, _signed = client.start(self.item(LORA), start_id)
            self.assertEqual(client.wait(first["job"])["state"], "done")
            # Found again in the same run: the job and its end, recovered.
            self.assertEqual(client.start(self.item(LORA), start_id)[1]["recovered"], True)
            for other in (VAE, TEXT):  # two newer finished jobs: the first one's record goes
                client.wait(client.start(self.item(other), ids[other])[1]["job"])
            before = snapshot(self.models)
            status, out, _signed = client.start(self.item(LORA), start_id)
            self.assertEqual((status, out["code"], out["recovered"], out["start_id"]), (409, "exists", False, start_id))
            self.assertEqual(client.status(first["job"])[:2], (404, {"code": "unknown_job"}))
            self.stop_serve(helper)
            self.serve()
            client = Client(self.port, "workstation", key)
            self.assertEqual(client.session()[0], 200)
            status, out, _signed = client.start(self.item(VAE), ids[VAE])  # confirmed in the run before: unknown now
            self.assertEqual((status, out["code"], out["recovered"], out["start_id"]), (409, "exists", False, ids[VAE]))
        self.assertEqual(snapshot(self.models), before)
        self.assertEqual(len(self.hub.requests), 3)


class ModelHelperRevokeTests(HelperCase):
    def test_a_revoked_pairing_ends_its_sessions_and_its_transfer_and_the_part_stays_for_the_next_one(self) -> None:
        helper = self.serve()
        key = self.pair()
        client, other = self.client(key=key), self.client("laptop")
        self.hub.hold_after = 131072
        with self.opened():
            status, started, _signed = client.start(self.item(LORA))
            self.assertTrue(self.hub.held.wait(10))
            job = helper.active[0]
            self.assertTrue(self.H.revoke(self.state, "workstation", self.fetch, say=self.console.append))
            self.wait_until(lambda: helper.active and helper.active[0].stop.is_set(), 5)  # within a look of the file
            self.assertEqual(client.status(started["job"])[:3], (401, {"code": "no_session"}, False))
            self.assertEqual(Client(self.port, "workstation", key).session()[:2], (401, {"code": "not_paired"}))
            self.assertEqual(other.start(self.item(LORA))[1]["code"], "busy")  # until the writer has stopped
            self.assertEqual(other.check(self.item(LORA))["files"][LORA], {"state": "busy"})
            self.assertEqual(helper.ledger.reserved, 300_000 - job.written)  # kept while the writer has not stopped
            self.hub.release.set()  # the block it waits for still comes and is written; the stop holds before the next
            self.wait_until(lambda: not helper.active)
            written = job.written
            self.assertEqual((helper.ledger.reserved, helper.ledger.written, written), (0, written, 131072 + 65536))
            part = self.fetch.part_path(self.dest(LORA))
            self.assertEqual(part.stat().st_size, written)
            self.assertIn(f"workstation {LORA} revoked: the transfer stops at its next block", "\n".join(self.console))
            self.assertIn(f"workstation {LORA} revoked (written in this run: {written:,}".replace(",", " "), "\n".join(self.console))
            self.assertEqual(other.status(started["job"])[:2], (404, {"code": "unknown_job"}))
            status, out, _signed = other.start(self.item(LORA))
            self.assertEqual(other.wait(out["job"])["state"], "done")
        self.assertEqual(self.hub.requests[-1]["range"], f"bytes={written}-")
        self.assertEqual(self.dest(LORA).read_bytes(), self.data[LORA])

    def test_a_start_and_every_other_call_read_the_pairing_file_again(self) -> None:
        helper = self.serve(look=False)  # no look once a second: only the calls' own reading can see the revoke
        client, other = self.client(), self.client("laptop")
        self.H.revoke(self.state, "workstation", self.fetch, say=self.console.append)
        with self.opened():
            self.assertEqual(client.start(self.item(LORA))[:3], (401, {"code": "no_session"}, False))
        self.assertEqual(self.hub.requests, [])
        self.H.revoke(self.state, "laptop", self.fetch, say=self.console.append)
        self.assertEqual(other.call("POST", "/v1/check", {"files": [self.item(VAE)]})[:3], (401, {"code": "no_session"}, False))
        self.assertEqual(helper.sessions, {})
        # Revoked after the call's own reading and before the start's lock: step 2 reads the file again under that lock.
        third = self.client("third")
        real_start = helper.start

        def revoked_then_start(session: dict, doc: dict):  # noqa: ANN202
            self.H.revoke(self.state, "third", self.fetch, say=self.console.append)
            return real_start(session, doc)

        with self.opened(), mock.patch.object(helper, "start", revoked_then_start):
            self.assertEqual(third.start(self.item(LORA))[:3], (401, {"code": "no_session"}, False))
        self.assertEqual(self.hub.requests, [])

    def test_a_stop_after_the_second_reading_still_puts_the_checked_file_in_place(self) -> None:
        helper = self.serve(look=False)
        client = self.client()
        real_publish = self.fetch._publish

        def revoked_then_publish(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            self.H.revoke(self.state, "workstation", self.fetch, say=self.console.append)
            helper.look()
            return real_publish(*args, **kwargs)

        with self.opened(), mock.patch.object(self.fetch, "_publish", revoked_then_publish):
            status, started, _signed = client.start(self.item(LORA))
            self.wait_until(lambda: not helper.active)
        self.assertEqual(self.dest(LORA).read_bytes(), self.data[LORA])
        self.assertIn(f"workstation {LORA} done", "\n".join(self.console))

    def test_a_pairing_file_that_cannot_be_read_ends_every_session_until_it_can_be_read(self) -> None:
        helper = self.serve(look=False)
        key = self.pair()
        client = self.client(key=key)
        path = self.state / "pairings.json"
        good = path.read_bytes()
        path.write_bytes(b"{not json")
        helper.look()
        self.assertEqual(client.call("POST", "/v1/check", {"files": [self.item(VAE)]})[0], 401)
        self.assertEqual(Client(self.port, "workstation", key).session()[0], 401)
        self.assertIn("the pairing file cannot be read", "\n".join(self.console))
        path.write_bytes(good)
        helper.look()
        self.assertEqual(Client(self.port, "workstation", key).session()[0], 200)

    def test_a_pairing_file_that_cannot_be_read_stops_the_transfer_and_its_part_stays(self) -> None:
        # The session is gone, so nobody could stop the transfer from Continuo any more: serve stops it, as for a revoke.
        helper = self.serve(look=False)
        key = self.pair()
        client = self.client(key=key)
        path, kept = self.state / "pairings.json", self.tmp / "pairings.kept"
        faults = ["content", "no right to read it", *(["a link to itself", "a pipe", "no folder"] if os.name != "nt" else [])]
        for fault in faults:
            with self.subTest(fault), self.opened():
                self.hub.hold_after = 131072
                self.hub.held.clear()
                self.hub.release.clear()
                status, started, _signed = client.start(self.item(LORA))
                self.assertEqual(status, 202, started)
                self.assertTrue(self.hub.held.wait(10))
                job = helper.active[0]
                with mock.patch.object(self.H, "open", side_effect=OSError(errno.EMFILE, "Too many open files"), create=True):
                    self.assertFalse(helper.look())
                self.assertFalse(job.stop.is_set())  # a fault that passes stops nothing
                os.replace(path, kept)
                broken = contextlib.nullcontext()
                if fault == "content":
                    os.close(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600))
                    path.write_bytes(b"{not json")
                elif fault == "a link to itself":
                    path.symlink_to(path.name)
                elif fault == "a pipe":
                    os.mkfifo(path, 0o600)
                elif fault == "no folder":
                    self.state.rename(self.tmp / "state.kept")
                    self.state.write_bytes(b"")
                else:
                    broken = mock.patch.object(self.H, "open", side_effect=PermissionError(errno.EACCES, "Permission denied"), create=True)
                with broken:
                    looks = threading.Thread(target=lambda: (helper.look(), helper.look()), daemon=True)
                    looks.start()
                    looks.join(20)
                    if looks.is_alive():  # it waits for a writer of the pipe, and holds the helper's lock
                        writer = os.open(path, os.O_RDWR)
                        os.replace(kept, path)
                        os.close(writer)
                        self.fail("the look waits for the pairing file")
                self.assertTrue(job.stop.is_set())
                self.assertEqual(client.status(started["job"])[:3], (401, {"code": "no_session"}, False))
                self.assertEqual(helper.ledger.reserved, 300_000 - job.written)  # kept while the writer has not stopped
                self.hub.release.set()
                self.wait_until(lambda: not helper.active)
                self.assertEqual(helper.ledger.reserved, 0)
                part = self.fetch.part_path(self.dest(LORA))
                self.assertEqual(part.stat().st_size, job.done_bytes)
                self.assertLess(job.done_bytes, 300_000)
                self.assertFalse(self.dest(LORA).exists())
                # The pairing was not revoked: once the file can be read again, its client finds the job, and how it ended.
                if fault == "no folder":
                    self.state.unlink()
                    (self.tmp / "state.kept").rename(self.state)
                os.replace(kept, path)
                self.assertEqual(client.session()[0], 200)
                status, out, _signed = client.status(started["job"])
                self.assertEqual((status, out["state"], out["done_bytes"]), (200, "stopped", job.done_bytes))
                self.hub.hold_after = None
                status, out, _signed = client.start(self.item(LORA))
                self.assertEqual((status, client.wait(out["job"])["state"]), (202, "done"))
                self.assertEqual(self.hub.requests[-1]["range"], f"bytes={job.done_bytes}-")
                self.assertEqual(self.dest(LORA).read_bytes(), self.data[LORA])
                self.dest(LORA).unlink()
        lines = [line for line in self.console if f"workstation {LORA}: the transfer stops at its next block" in line]
        self.assertEqual(len(lines), len(faults))  # once for each transfer, not once for each look
        self.assertNotIn(f"{LORA} revoked", "\n".join(self.console))


class ModelHelperCommandTests(unittest.TestCase):
    @staticmethod
    def H_normalized(shown: str) -> str:  # noqa: N802
        return shown.replace("-", "")

    def test_the_commands_pair_list_and_revoke_without_printing_a_key_twice(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            run = lambda *args: subprocess.run([sys.executable, str(HELPER_PATH), *args, "--state", tmp], capture_output=True, text=True, timeout=60)  # noqa: E731
            paired = run("pair", "--name", "workstation")
            self.assertEqual(paired.returncode, 0, paired.stderr)
            shown = paired.stdout.splitlines()[1].strip()
            listed = run("clients")
            self.assertIn("workstation  p_", listed.stdout)
            for key in (shown, self.H_normalized(shown)):
                self.assertNotIn(key, listed.stdout + listed.stderr)
            self.assertEqual(run("revoke", "workstation").returncode, 0)
            self.assertEqual(run("revoke", "workstation").returncode, 1)
            self.assertEqual(run("clients").stdout, "")
            self.assertNotEqual(run("pair", "--name", "Not A Name").returncode, 0)


if __name__ == "__main__":
    unittest.main()
