"""The model helper's transfers, each class through the helper's own calls and each once with hard links and once with
os.link failing (then the checked part gets its name by a move that never replaces): a transfer stopped, dropped or
killed with its process goes on from its part; two writers of one file never run at once; a name whose owner is uncertain
ends the transfer with a code and stays byte for byte; no name the helper did not make is gone or changed after a
failure; bytes changed at the same length are never put in place.

generation/model_fetch.py has the same classes for fetch() itself (tests/backend/test_model_download.py ModelFetchTests);
here they go through serve, a session and a start, as a paired Continuo sends them (tests/backend/model_helper_harness.py).
"""
from __future__ import annotations

import errno
import json
import os
import signal
import threading
import unittest
from unittest import mock

from tests.backend.model_helper_harness import LORA, TEXT, VAE, Client, HelperCase, HubServer, made_up, nonce, snapshot


class ModelHelperTransferTests(HelperCase):
    def setUp(self) -> None:
        super().setUp()
        # Files of other writers that every failure test requires unchanged afterwards.
        (self.models / "loras" / "krea2").mkdir()
        (self.models / "loras" / "krea2" / "theirs.safetensors").write_bytes(b"another writer's lora")
        (self.models / "vae" / "theirs.bin").write_bytes(b"another writer's file")

    def fresh(self) -> None:
        """Between the two ways: the files under test and their parts go, the other writers' files stay."""
        for key in (LORA, VAE, TEXT):
            for path in (self.dest(key), self.fetch.part_path(self.dest(key)), self.fetch.lock_path(self.dest(key))):
                if os.path.lexists(path):
                    os.unlink(path)
        self.hub.requests.clear()
        self.hub.hold_after, self.hub.cut_after, self.hub.ignore_range = None, None, False
        self.hub.held.clear()
        self.hub.release.clear()

    def made(self, *keys: str) -> tuple:
        """The names a transfer of these files may leave: the file and its part (a lock goes with its transfer)."""
        names = []
        for key in keys:
            dest = self.dest(key).relative_to(self.models).as_posix()
            names += [dest, dest + self.fetch.PART_SUFFIX]
        return tuple(names)

    def test_a_stopped_or_dropped_transfer_goes_on_from_its_part_and_the_whole_file_is_checked(self) -> None:
        helper = self.serve()
        client = self.client()
        for hard_links in (True, False):
            with self.way(hard_links), self.opened():
                self.fresh()
                before = snapshot(self.models)
                self.hub.hold_after = 65536
                status, started, _signed = client.start(self.item(LORA))
                self.assertTrue(self.hub.held.wait(10))
                with mock.patch.object(self.H, "STOP_WAIT_S", 0.2):
                    status, out, signed = client.stop(started["job"])
                self.assertEqual((status, out["state"], signed), (200, "stopping", True))  # the block it waits for still comes
                job = helper.active[0]
                self.assertEqual(helper.ledger.reserved, 300_000 - job.written)  # booked until the writer has stopped
                self.hub.release.set()
                self.assertEqual(client.wait(started["job"])["state"], "stopped")
                part = self.fetch.part_path(self.dest(LORA))
                # A stop answers the end once the transfer has stopped within the wait.
                self.hub.hold_after, release = 65536, threading.Timer(0.3, self.hub.release.set)
                self.hub.held.clear()
                self.hub.release.clear()
                status, text_job, _signed = client.start(self.item(TEXT))
                self.assertTrue(self.hub.held.wait(10))
                release.start()
                self.assertEqual(client.stop(text_job["job"])[1]["state"], "stopped")
                kept = part.stat().st_size
                self.assertEqual(kept, 131072)
                self.hub.cut_after = 65536  # the next body breaks off after one more block
                status, out, _signed = client.start(self.item(VAE))
                self.assertEqual(client.wait(out["job"])["code"], "connection")
                self.assert_kept(before, snapshot(self.models), self.made(LORA, VAE, TEXT))
                for key, done in ((LORA, kept), (VAE, 65536)):
                    status, out, _signed = client.start(self.item(key))
                    ended = client.wait(out["job"])
                    # What "Verified by the helper" rests on: a signed done with the file, its size and its sha256.
                    self.assertEqual({k: ended[k] for k in ("state", "file", "bytes", "sha256", "checked")},
                                     {"state": "done", **self.item(key), "checked": "sha256"})
                    self.assertEqual(self.hub.requests[-1]["range"], f"bytes={done}-")
                    self.assertEqual(self.dest(key).read_bytes(), self.data[key])
                self.assert_kept(before, snapshot(self.models), self.made(LORA, VAE, TEXT))
                self.assertFalse(self.fetch.part_path(self.dest(VAE)).exists())

    def test_a_helper_killed_in_the_middle_goes_on_from_its_part_when_it_is_started_again(self) -> None:
        stand_in = HubServer()
        self.addCleanup(stand_in.close)
        for key in (LORA,):
            stand_in.content[self.sources["models"][key]["url"].split("huggingface.co", 1)[1]] = self.data[key]
        sources = self.tmp / "sources.json"
        sources.write_text(json.dumps(self.sources), encoding="utf-8")
        key = self.pair()
        for hard_links in (True, False):
            with self.subTest(hard_links=hard_links):
                self.fresh()
                before = snapshot(self.models)
                stand_in.requests.clear()
                stand_in.hold_after, start_id = 196_608, nonce()
                stand_in.held.clear()
                helper = self.launched(stand_in, sources, hard_links)
                client = Client(self.port, "workstation", key)
                self.assertEqual(client.session()[0], 200)
                status, out, _signed = client.start(self.item(LORA), start_id)
                self.assertEqual(status, 202)
                self.assertTrue(stand_in.held.wait(20))
                part = self.fetch.part_path(self.dest(LORA))
                self.wait_until(lambda: part.exists() and part.stat().st_size >= 65536)
                helper.kill()
                self.ended(helper)
                kept = part.stat().st_size
                self.assertFalse(self.dest(LORA).exists())
                stand_in.hold_after = None
                helper = self.launched(stand_in, sources, hard_links)
                client = Client(self.port, "workstation", key)
                self.assertEqual(client.session()[0], 200)
                status, out, _signed = client.start(self.item(LORA), start_id)  # unknown after the restart: a new start
                self.assertEqual((status, out["recovered"]), (202, False))
                self.assertEqual(client.wait(out["job"])["state"], "done")
                helper.terminate()
                self.ended(helper)
                self.assertEqual([r["range"] for r in stand_in.requests], [None, f"bytes={kept}-"])
                self.assertEqual(self.dest(LORA).read_bytes(), self.data[LORA])
                self.assert_kept(before, snapshot(self.models), self.made(LORA) + (self.fetch.lock_path(self.dest(LORA)).relative_to(self.models).as_posix(),))

    @unittest.skipIf(os.name == "nt", "Ctrl+C reaches a console's process group there, not one process")
    def test_ctrl_c_ends_the_transfer_the_part_stays_and_the_lock_is_free(self) -> None:
        stand_in, sources, key = self.stand_in()
        for hard_links in (True, False):
            with self.subTest(hard_links=hard_links):
                self.fresh()
                before = snapshot(self.models)
                stand_in.hold_after = 131072
                stand_in.held.clear()
                stand_in.release.clear()
                helper = self.launched(stand_in, sources, hard_links)
                client = Client(self.port, "workstation", key)
                self.assertEqual(client.session()[0], 200)
                status, started, _signed = client.start(self.item(LORA))
                self.assertEqual(status, 202)
                self.assertTrue(stand_in.held.wait(20))
                # Every byte before the hold has gone to the part (its file buffer may still hold them; the stop writes
                # them out), whatever the size of that buffer.
                self.wait_until(lambda: client.status(started["job"])[1]["done_bytes"] == 131072)
                helper.send_signal(signal.SIGINT)
                stand_in.release.set()  # the block it waits for comes; the stop holds before the next one
                self.assertEqual(helper.wait(30), 0)
                self.ended(helper)
                self.assertIn("Ending: every transfer stops", "".join(helper.lines))
                self.assertIn(f"workstation {LORA} stopped", "".join(helper.lines))
                self.assertFalse(self.dest(LORA).exists())
                self.assertGreaterEqual(self.fetch.part_path(self.dest(LORA)).stat().st_size, 131072)
                lock = self.fetch._claim(self.fetch.lock_path(self.dest(LORA)))  # free: the system dropped it with the process
                self.fetch._release(lock, self.fetch.lock_path(self.dest(LORA)))
                self.assert_kept(before, snapshot(self.models), self.made(LORA))

    @unittest.skipIf(os.name == "nt", "Ctrl+C reaches a console's process group there, not one process")
    def test_ctrl_c_with_hard_links_frees_the_lock_of_the_file_and_the_state_folder(self) -> None:
        # Ctrl+C on the default way, with hard links; afterwards the state folder's serve.lock is free as well.
        stand_in, sources, key = self.stand_in()
        before = snapshot(self.models)
        stand_in.hold_after = 131072
        helper = self.launched(stand_in, sources, True)
        client = Client(self.port, "workstation", key)
        self.assertEqual(client.session()[0], 200)
        status, started, _signed = client.start(self.item(LORA))
        self.assertEqual(status, 202)
        self.assertTrue(stand_in.held.wait(20))
        self.wait_until(lambda: client.status(started["job"])[1]["done_bytes"] == 131072)
        helper.send_signal(signal.SIGINT)
        stand_in.release.set()  # the block it waits for comes; the stop holds before the next one
        self.assertEqual(helper.wait(30), 0)
        self.ended(helper)
        self.assertIn("Ending: every transfer stops", "".join(helper.lines))
        self.assertIn(f"workstation {LORA} stopped", "".join(helper.lines))
        self.assertFalse(self.dest(LORA).exists())
        self.assertGreaterEqual(self.fetch.part_path(self.dest(LORA)).stat().st_size, 131072)
        lock = self.fetch._claim(self.fetch.lock_path(self.dest(LORA)))  # free: the system dropped it with the process
        self.fetch._release(lock, self.fetch.lock_path(self.dest(LORA)))
        held = self.H.hold(self.state / "serve.lock", 0)  # a new serve could start on the state folder
        self.assertIsNotNone(held)
        os.close(held)
        self.assert_kept(before, snapshot(self.models), self.made(LORA))

    def test_a_revoke_reaches_a_running_serve_without_a_call(self) -> None:
        # serve itself reads the pairing file once a second: with no call coming, a revoke still stops the transfer.
        stand_in, sources, key = self.stand_in()
        for hard_links in (True, False):
            with self.subTest(hard_links=hard_links):
                self.fresh()
                before = snapshot(self.models)
                stand_in.hold_after = 131072
                stand_in.held.clear()
                stand_in.release.clear()
                helper = self.launched(stand_in, sources, hard_links)
                try:
                    client = Client(self.port, "workstation", key)
                    self.assertEqual(client.session()[0], 200)
                    self.assertEqual(client.start(self.item(LORA))[0], 202)
                    self.assertTrue(stand_in.held.wait(20))
                    self.H.revoke(self.state, "workstation", self.fetch, say=self.console.append)
                    self.wait_until(lambda: f"workstation {LORA} revoked: the transfer stops" in "".join(helper.lines), 10)
                    stand_in.release.set()
                    self.wait_until(lambda: f"workstation {LORA} revoked (written" in "".join(helper.lines), 20)
                finally:
                    helper.terminate()
                    self.ended(helper)
                self.assertFalse(self.dest(LORA).exists())
                self.assert_kept(before, snapshot(self.models), self.made(LORA))
                key = self.pair()  # paired anew for the other way

    def test_two_starts_of_one_file_at_one_moment_give_one_transfer(self) -> None:
        self.serve()
        clients = [self.client(), self.client("laptop")]
        for hard_links in (True, False):
            with self.way(hard_links), self.opened():
                self.fresh()
                self.hub.hold_after = 65536
                go, answers = threading.Barrier(2), []

                def start(client: Client) -> None:
                    go.wait(5)
                    answers.append(client.start(self.item(LORA))[:2])

                threads = [threading.Thread(target=start, args=(client,)) for client in clients]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(20)
                self.assertEqual(sorted(answer[0] for answer in answers), [202, 409])
                self.assertEqual(next(answer[1]["code"] for answer in answers if answer[0] == 409), "busy")
                self.hub.release.set()
                job = next(answer[1]["job"] for answer in answers if answer[0] == 202)
                owner = next(client for client in clients if client.status(job)[0] == 200)
                self.assertEqual(owner.wait(job)["state"], "done")
                self.assertEqual(len(self.hub.requests), 1)
                self.assertEqual(self.dest(LORA).read_bytes(), self.data[LORA])

    def test_a_local_download_and_the_helper_take_the_same_lock_for_a_file(self) -> None:
        # A Continuo on the ComfyUI computer loads with its own model_fetch (loaded on its own, as the route does): the lock
        # on <name>.continuo-lock keeps it and the helper apart, either way round.
        helper = self.serve()
        client = self.client()
        local = self.H.load_fetch()
        entry = self.sources["models"][LORA]

        def local_fetch() -> bool:
            return local.fetch(entry["url"], self.dest(LORA), entry["bytes"], entry["sha256"], base=self.models / "loras", open_url=self.hub.open)

        for hard_links in (True, False):
            with self.way(hard_links), self.opened():
                self.fresh()
                before = snapshot(self.models)
                self.hub.hold_after = 65536
                status, started, _signed = client.start(self.item(LORA))
                self.assertTrue(self.hub.held.wait(10))
                with self.assertRaises(local.FetchError) as caught:
                    local_fetch()
                self.assertEqual(caught.exception.code, "busy")
                self.hub.release.set()
                self.assertEqual(client.wait(started["job"])["state"], "done")
                self.assertEqual(len(self.hub.requests), 1)
                self.fresh()
                self.hub.hold_after = 65536
                ended: dict = {}
                thread = threading.Thread(target=lambda: ended.update(clean=local_fetch()))
                thread.start()
                self.assertTrue(self.hub.held.wait(10))
                status, out, _signed = client.start(self.item(LORA))
                self.assertEqual(status, 202)
                self.assertEqual(client.wait(out["job"])["code"], "busy")
                self.assertEqual((helper.ledger.reserved, helper.ledger.written), (0, 300_000 if hard_links else 600_000))  # busy wrote nothing
                self.hub.release.set()
                thread.join(20)
                self.assertEqual(ended, {"clean": True})
                self.assertEqual(len(self.hub.requests), 1)
                self.assert_kept(before, snapshot(self.models), self.made(LORA))

    def test_a_name_whose_owner_is_uncertain_ends_the_transfer_with_a_code_and_stays_byte_for_byte(self) -> None:
        self.serve()
        client = self.client()
        theirs = made_up("theirs", 4096)
        for hard_links in (True, False):
            with self.way(hard_links), self.opened():
                self.fresh()
                before = snapshot(self.models)
                # A file under the final name during the transfer: "exists", and it keeps every byte.
                self.hub.hold_after = 65536
                status, started, _signed = client.start(self.item(LORA))
                self.assertTrue(self.hub.held.wait(10))
                self.dest(LORA).write_bytes(theirs)
                self.assertEqual(client.check(self.item(LORA))["files"][LORA], {"state": "running", "job": started["job"]})
                self.hub.release.set()
                self.assertEqual(client.wait(started["job"])["code"], "exists")
                self.assertEqual(self.dest(LORA).read_bytes(), theirs)
                self.assertEqual(self.fetch.part_path(self.dest(LORA)).read_bytes(), self.data[LORA])  # the checked part stays
                # A file moved onto the part name before the final name: "changed", and what is under both names stays.
                real = self.fetch._move_without_replacing if not hard_links else os.link
                part = self.fetch.part_path(self.dest(VAE))

                def put_theirs_first(src, dst, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
                    if os.path.basename(str(src)) == part.name:
                        other = self.tmp / "theirs.bin"
                        other.write_bytes(theirs)
                        os.replace(other, part)
                    return real(src, dst, *args, **kwargs)

                target = (self.fetch, "_move_without_replacing") if not hard_links else (self.fetch.os, "link")
                with mock.patch.object(*target, put_theirs_first):
                    status, out, _signed = client.start(self.item(VAE))
                    self.assertEqual(client.wait(out["job"])["code"], "changed")
                self.assertEqual(self.dest(VAE).read_bytes(), theirs)
                if hard_links:  # moved onto the final name, the other writer's file is no longer under the part name
                    self.assertEqual(part.read_bytes(), theirs)
                self.assert_kept(before, snapshot(self.models), self.made(LORA, VAE))
                if os.name == "nt":
                    continue  # symbolic links need a privilege there
                # A link under the part or lock name that appears after the start's own look: "link", nothing written
                # through it, and the link stays.
                for which in ("part", "lock"):
                    name = (self.fetch.part_path if which == "part" else self.fetch.lock_path)(self.dest(TEXT))
                    target_file = self.tmp / f"elsewhere-{which}"
                    target_file.write_bytes(b"not a model")
                    real_claim = self.fetch._claim

                    def link_first(path, name=name, target_file=target_file):  # noqa: ANN001, ANN202
                        if not os.path.lexists(name):
                            os.symlink(target_file, name)
                        return real_claim(path)

                    with mock.patch.object(self.fetch, "_claim", link_first):
                        status, out, _signed = client.start(self.item(TEXT))
                        self.assertEqual(status, 202)
                        self.assertEqual(client.wait(out["job"])["code"], "link")
                    self.assertEqual((os.readlink(name), target_file.read_bytes()), (str(target_file), b"not a model"))
                    os.unlink(name)
                self.assertEqual([r for r in self.hub.requests if r["url"] == self.sources["models"][TEXT]["url"]], [])
        # No answer names a path on this computer; the console has the full text.
        for path in (str(self.tmp), json.dumps(str(self.tmp))[1:-1]):
            self.assertEqual([body for body in client.answers if path.encode() in body], [])

    def test_another_writer_between_the_check_and_the_final_name_keeps_every_byte(self) -> None:
        # The start found no file under the final name; another writer puts one there at the very moment the checked
        # part gets its name (the hard link, or the move that never replaces). It is never replaced: "exists".
        self.serve()
        client = self.client()
        theirs = made_up("theirs", 4096)
        for hard_links in (True, False):
            with self.way(hard_links), self.opened():
                self.fresh()
                before = snapshot(self.models)
                dest = self.dest(LORA)
                real = os.link if hard_links else self.fetch._move_without_replacing

                def theirs_first(src, dst, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
                    if os.path.basename(str(dst)) == dest.name:
                        other = self.tmp / "theirs.bin"
                        other.write_bytes(theirs)
                        os.replace(other, dest)
                    return real(src, dst, *args, **kwargs)

                target = (self.fetch.os, "link") if hard_links else (self.fetch, "_move_without_replacing")
                with mock.patch.object(*target, theirs_first):
                    self.assertEqual(client.check(self.item(LORA))["files"][LORA]["state"], "can")
                    status, out, _signed = client.start(self.item(LORA))
                    self.assertEqual(client.wait(out["job"])["code"], "exists")
                self.assertEqual(dest.read_bytes(), theirs)
                self.assertEqual(self.fetch.part_path(dest).read_bytes(), self.data[LORA])
                self.assert_kept(before, snapshot(self.models), self.made(LORA))

    @unittest.skipIf(os.name == "nt", "Windows moves with a rename, which never replaces, on every file system")
    def test_a_folder_with_no_way_to_place_a_file_without_replacing_is_found_before_any_byte_and_the_part_stays(self) -> None:
        # No hard links and no move that never replaces (fetch()'s check before the first request): the job ends with
        # no_safe_move, nothing is asked of Hugging Face, the part from before is unchanged (also one larger than the file
        # on record, which a load that goes on removes) and nothing is replaced.
        self.serve()
        client = self.client()
        part = self.fetch.part_path(self.dest(LORA))
        for kept in (self.data[LORA][:65536], self.data[LORA] + b"x" * 10):
            with self.subTest(part_from_before=len(kept)):
                part.write_bytes(kept)
                before = snapshot(self.models)
                with self.opened(), mock.patch.object(self.fetch.os, "link", side_effect=OSError(errno.EPERM, "Operation not permitted")), \
                        mock.patch.object(self.fetch, "_c_library_move", return_value=None):
                    status, out, _signed = client.start(self.item(LORA))
                    self.assertEqual(status, 202)
                    self.assertEqual(client.wait(out["job"])["code"], "no_safe_move")
                self.assertEqual((self.hub.requests, snapshot(self.models)), ([], before))

    def test_bytes_changed_at_the_same_length_are_never_put_in_place(self) -> None:
        self.serve()
        client = self.client()
        real_fsync = os.fsync
        for hard_links in (True, False):
            with self.way(hard_links), self.opened():
                self.fresh()
                before = snapshot(self.models)
                # A kept part changed at the same length before a resume: "sha256", the part goes, the next start is from zero.
                part = self.fetch.part_path(self.dest(LORA))
                changed = bytearray(self.data[LORA][:100_000])
                changed[5000] ^= 0xFF
                part.parent.mkdir(parents=True, exist_ok=True)
                part.write_bytes(bytes(changed))
                status, out, _signed = client.start(self.item(LORA))
                self.assertEqual(client.wait(out["job"])["code"], "sha256")
                self.assertEqual(self.hub.requests[-1]["range"], "bytes=100000-")
                self.assertFalse(part.exists())
                status, out, _signed = client.start(self.item(LORA))
                self.assertEqual(client.wait(out["job"])["state"], "done")
                self.assertEqual((self.hub.requests[-1]["range"], self.dest(LORA).read_bytes()), (None, self.data[LORA]))
                # The same, while another writer puts a file of its own under the part name: that file stays. (Windows
                # does not let another program take the name of a file that is open.)
                if os.name != "nt":
                    part = self.fetch.part_path(self.dest(TEXT))
                    part.write_bytes(bytes(changed[:50_000]))
                    self.hub.hold_after = 65536
                    status, out, _signed = client.start(self.item(TEXT))
                    self.assertTrue(self.hub.held.wait(10))
                    other = self.tmp / "theirs-part.bin"
                    other.write_bytes(b"another writer's part")
                    os.replace(other, part)
                    self.hub.release.set()
                    self.assertEqual(client.wait(out["job"])["code"], "sha256")
                    self.assertEqual(part.read_bytes(), b"another writer's part")
                    part.unlink()
                # Bytes changed at the same length after the last block: found by the second reading, no final name.
                vae = self.fetch.part_path(self.dest(VAE))

                def rewrite(fd: int) -> None:
                    real_fsync(fd)
                    if vae.exists():
                        with open(vae, "r+b") as handle:
                            handle.seek(1000)
                            handle.write(bytes(255 - b for b in self.data[VAE][1000:1100]))

                with mock.patch.object(self.fetch.os, "fsync", rewrite):
                    status, out, _signed = client.start(self.item(VAE))
                    self.assertEqual(client.wait(out["job"])["code"], "sha256")
                self.assertFalse(os.path.lexists(self.dest(VAE)))
                self.assertFalse(vae.exists())
                self.assert_kept(before, snapshot(self.models), self.made(LORA, TEXT, VAE))


if __name__ == "__main__":
    unittest.main()
