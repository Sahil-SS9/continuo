"""The model helper under the load of a local program that has no pairing (both ends of a tunnel are loopback ports that
any program on either computer can open): connections that send their request slowly or never whole, requests the helper
does not take, and a pairing file that the system cannot read for a moment.

serve keeps at most CONNECTIONS_MAX connections, each with a thread; at the cap a new connection ends the oldest one that
is still sending its request. A request's head and body must come within REQUEST_S, however slowly, and hold at most
REQUEST_MAX bytes. A paired client and a running transfer go on, no core turns at full speed, and no session ends.

Most tests run serve in this process (tests/backend/model_helper_harness.py) with a small cap and time; one runs it as a
process of its own with a low limit of open files, as a Linux desktop has.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import re
import selectors
import socket
import socketserver
import sys
import threading
import time
import unittest
from unittest import mock

from tests.backend.model_helper_harness import ENGINE, LORA, TEXT, VAE, Client, HelperCase, nonce


def handlers() -> int:
    """Threads that serve a connection (socketserver names them after their target)."""
    return sum("process_request_thread" in thread.name for thread in threading.enumerate())


def sent(port: int, data: bytes, wait: float = 5.0, done: bool = False) -> tuple[bytes, bool]:
    """What the helper answers to ``data`` on a connection of its own (``done``: then the client sends no more), and whether
    it ended the connection within ``wait``."""
    with socket.create_connection(("127.0.0.1", port), timeout=wait) as sock:
        out = b""
        try:
            sock.sendall(data)
            if done:
                sock.shutdown(socket.SHUT_WR)
            while chunk := sock.recv(65536):
                out += chunk
        except TimeoutError:
            return out, False
        except OSError:  # it ended the connection while bytes were still coming
            pass
        return out, True


class Slow(threading.Thread):
    """A local program with no key: ``count`` connections (fewer when the helper takes no more) that each send the start of
    a request and then one byte every ``every`` seconds, never a whole request. ``ended`` holds, per connection, the seconds
    from its start until the helper ended it."""

    def __init__(self, port: int, count: int, every: float = 0.2) -> None:
        super().__init__(daemon=True)
        self.socks, self.opened, self.ended, self.every, self.halt = [], {}, {}, every, threading.Event()
        for _ in range(count):
            try:
                sock = socket.create_connection(("127.0.0.1", port), timeout=2)
            except OSError:
                break
            sock.sendall(b"POST /v1/check HTTP/1.0\r\nX-A: ")
            self.socks.append(sock)
            self.opened[sock] = time.monotonic()
            time.sleep(0.005)  # paced, so the queue of the listening socket takes each
        self.start()

    def run(self) -> None:
        with selectors.DefaultSelector() as selector:
            for sock in self.socks:
                selector.register(sock, selectors.EVENT_READ)
            byte_at = time.monotonic() + self.every
            while not self.halt.is_set() and len(self.ended) < len(self.socks):
                for key, _events in selector.select(0.05):
                    try:
                        gone = not key.fileobj.recv(65536)
                    except OSError:
                        gone = True
                    if gone:
                        self.ended[key.fileobj] = time.monotonic() - self.opened[key.fileobj]
                        selector.unregister(key.fileobj)
                if time.monotonic() >= byte_at:
                    byte_at += self.every
                    for sock in self.socks:
                        if sock not in self.ended:
                            with contextlib.suppress(OSError):
                                sock.send(b"a")

    def close(self) -> None:
        self.halt.set()
        self.join(10)
        for sock in self.socks:
            sock.close()


class ModelHelperLoadTests(HelperCase):
    def test_slow_connections_take_at_most_the_cap_each_ends_in_time_and_a_paired_client_and_a_transfer_go_on(self) -> None:
        helper = self.serve()
        client = self.client()
        for key, wakes in ((LORA, True), (VAE, False)):
            with self.subTest(an_end_wakes_its_reader=wakes), contextlib.ExitStack() as stack:
                if not wakes:  # as on a system where shutting a connection down does not wake the thread that reads it
                    stack.enter_context(mock.patch.object(socket.socket, "shutdown", lambda *_args: None))
                stack.enter_context(mock.patch.object(self.H, "CONNECTIONS_MAX", 8))
                stack.enter_context(mock.patch.object(self.H, "REQUEST_S", 1.5))
                stack.enter_context(self.opened())
                self.hub.held.clear()
                self.hub.release.clear()
                self.hub.hold_after = 65536
                status, started, _signed = client.start(self.item(key))
                self.assertTrue(self.hub.held.wait(10))
                before = handlers()
                slow = Slow(self.port, 24)
                self.addCleanup(slow.close)
                time.sleep(0.6)
                self.assertLessEqual(handlers() - before, 8)
                for _ in range(3):  # each call takes the place of the oldest slow connection; it is answered and signed
                    self.assertEqual(client.check(self.item(TEXT))["files"][TEXT]["state"], "can")
                self.hub.release.set()
                self.assertEqual(client.wait(started["job"])["state"], "done")
                slow.join(5)  # the trickle never extends a request's time: every slow connection has been ended
                self.assertEqual(len(slow.ended), 24)
                self.assertLess(max(slow.ended.values()), 1.5 + 1.0)
                self.assertEqual(self.dest(key).read_bytes(), self.data[key])
                self.wait_until(lambda before=before: handlers() == before, 5)
        self.assertEqual([line for line in self.console if "a request ended" in line], [])  # no line of their own
        self.assertEqual(helper.ledger.reserved, 0)

    def test_a_request_being_answered_is_never_ended_for_the_cap(self) -> None:
        # A stop waits for its transfer; meanwhile new connections reach the cap. They end slow ones, never the stop call.
        helper = self.serve()
        client = self.client()
        with mock.patch.object(self.H, "CONNECTIONS_MAX", 4), mock.patch.object(self.H, "STOP_WAIT_S", 1.5), self.opened():
            self.hub.hold_after = 65536
            status, started, _signed = client.start(self.item(LORA))
            self.assertTrue(self.hub.held.wait(10))
            stopped: dict = {}
            thread = threading.Thread(target=lambda: stopped.update(answer=client.stop(started["job"])))
            thread.start()
            self.wait_until(lambda: helper.active[0].stop.is_set(), 5)  # the stop call is being answered: it waits
            slow = Slow(self.port, 12)
            self.addCleanup(slow.close)
            thread.join(10)
            self.hub.release.set()
            self.assertEqual(client.wait(started["job"])["state"], "stopped")
        status, out, signed = stopped["answer"]
        self.assertEqual((status, out["state"], signed), (200, "stopping", True))

    @unittest.skipUnless(sys.platform.startswith("linux"), "/proc, and a limit of open files as on a Linux desktop")
    def test_more_connections_than_files_it_may_open_neither_lock_a_paired_client_out_nor_turn_a_core(self) -> None:
        stand_in, sources, key = self.stand_in()
        stand_in.hold_after = 131072
        helper = self.launched(stand_in, sources, True, open_files=64)
        try:
            client = Client(self.port, "workstation", key)
            self.assertEqual(client.session()[0], 200)
            status, started, _signed = client.start(self.item(LORA))
            self.assertEqual(status, 202)
            self.assertTrue(stand_in.held.wait(20))
            slow = Slow(self.port, 100)  # more connections than the process may have open files
            self.addCleanup(slow.close)
            time.sleep(1.0)
            tick, busy = os.sysconf("SC_CLK_TCK"), self.cpu(helper.pid)
            time.sleep(1.0)
            self.assertLess((self.cpu(helper.pid) - busy) / tick, 0.5)  # seconds of CPU in one second: no core at full speed
            cap = int(re.search(r"up to (\d+) connections at a time", "".join(helper.lines))[1])
            self.assertEqual(cap, 64 // 4)  # a quarter of the files it may open
            self.assertLessEqual(self.threads(helper.pid), cap + 6)
            self.assertEqual(client.check(self.item(VAE))["files"][VAE]["state"], "can")  # the old session goes on
            self.assertEqual(Client(self.port, "workstation", key).session()[0], 200)  # and a new one starts
            stand_in.release.set()
            self.assertEqual(client.wait(started["job"])["state"], "done")
        finally:
            helper.terminate()
            self.ended(helper)
        self.assertEqual([line for line in helper.lines if "cannot be read" in line], [])
        self.assertEqual(self.dest(LORA).read_bytes(), self.data[LORA])

    @staticmethod
    def cpu(pid: int) -> int:  # user and system time of a process in clock ticks
        fields = open(f"/proc/{pid}/stat", encoding="ascii").read().rsplit(")", 1)[1].split()
        return int(fields[11]) + int(fields[12])

    @staticmethod
    def threads(pid: int) -> int:
        return int(next(row.split()[1] for row in open(f"/proc/{pid}/status", encoding="ascii") if row.startswith("Threads:")))

    def test_connections_ended_for_the_cap_count_until_their_thread_is_gone(self) -> None:
        # Where shutting a connection down wakes nothing and its reader looks only rarely, a connection ended for the cap
        # still holds a thread and a handle for a while: serve then takes no more than twice its cap.
        self.serve()
        before = handlers()
        with mock.patch.object(socket.socket, "shutdown", lambda *_args: None), mock.patch.object(self.H, "CONNECTIONS_MAX", 4), \
                mock.patch.object(self.H, "READ_POLL_S", 5.0):
            slow = Slow(self.port, 12, every=60)  # silent after the start of its request
            self.addCleanup(slow.close)
            time.sleep(0.5)
            self.assertLessEqual(handlers() - before, 2 * 4)
            self.assertGreaterEqual(len(slow.ended), 12 - 2 * 4)  # the rest were closed at once, with no thread

    def test_a_connection_it_cannot_take_waits_without_turning_a_core(self) -> None:
        # No file handle free for the next connection (EMFILE at accept): the listening socket stays readable, so serve
        # waits a moment before it tries again instead of trying thousands of times a second. A connection that failed
        # on its own (ECONNABORTED) is no reason to wait.
        self.serve()
        for code, most, least in ((errno.EMFILE, 30, 0), (errno.ECONNABORTED, None, 100)):
            tries = []

            def refused(_server, code=code) -> None:  # noqa: ANN001
                tries.append(time.monotonic())
                raise OSError(code, os.strerror(code))

            with self.subTest(errno.errorcode[code]), mock.patch.object(socketserver.TCPServer, "get_request", refused):
                waiting = socket.create_connection(("127.0.0.1", self.port))
                time.sleep(1.0)
                waiting.close()
                self.assertGreaterEqual(len(tries), least)
                if most is not None:
                    self.assertLess(len(tries), most)

    def test_a_pairing_file_the_system_cannot_read_for_a_moment_ends_no_session(self) -> None:
        helper = self.serve(look=False)
        key = self.pair()
        client = self.client(key=key)
        real_open = open
        for code in (errno.EMFILE, errno.ENFILE, errno.EIO):
            with self.subTest(errno.errorcode[code]):

                def failing(path, *args, code=code, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
                    if os.path.basename(str(path)) == "pairings.json":
                        raise OSError(code, os.strerror(code))
                    return real_open(path, *args, **kwargs)

                with mock.patch.object(self.H, "open", failing, create=True):
                    self.assertFalse(helper.look())
                    self.assertEqual(client.call("POST", "/v1/check", {"files": [self.item(VAE)]})[:3], (503, {"code": "try_again"}, False))
                    self.assertEqual(Client(self.port, "workstation", key).session()[:2], (503, {"code": "try_again"}))
                    # A session this run did not make is refused before the pairing file is read.
                    guess = client.call("POST", "/v1/check", {"files": [self.item(VAE)]}, sid="s_" + "A" * 22)
                    self.assertEqual(guess[:2], (401, {"code": "no_session"}))
                    client.seq -= 1
                client.seq -= 1  # the refused call used no seq
                self.assertEqual(client.call("POST", "/v1/check", {"files": [self.item(VAE)]})[:3:2], (200, True))
        self.assertEqual(len(helper.sessions), 1)
        self.assertEqual(sum("cannot be read for the moment" in line for line in self.console), 3)  # once each time, not per call
        # A start whose own reading under the lock fails so: signed, its seq used, nothing started.
        with self.opened(), mock.patch.object(helper, "look", side_effect=[True, False]):
            status, out, signed = client.start(self.item(LORA))
        self.assertEqual((status, out, signed), (503, {"code": "try_again", "recovered": False, "start_id": client.last_start_id}, True))
        self.assertEqual((helper.active, self.hub.requests), ([], []))
        # No right to read it, or a content that cannot be read: every session ends, as the sketch has it.
        with mock.patch.object(self.H, "open", side_effect=PermissionError(errno.EACCES, "Permission denied"), create=True):
            helper.look()
        self.assertEqual(client.call("POST", "/v1/check", {"files": [self.item(VAE)]})[:3], (401, {"code": "no_session"}, False))
        self.assertEqual(helper.sessions, {})

    def test_odd_requests_get_a_fixed_answer_or_end_with_none(self) -> None:
        self.serve()
        key = self.pair()
        with mock.patch.object(self.H, "REQUEST_S", 1.0):
            body = json.dumps({"client": "workstation", "challenge": Client(self.port, "workstation", key).hello(),
                               "client_nonce": nonce(), "catalog_sha256": "0" * 64, "engine": ENGINE}).encode()
            head = b"POST /v1/session HTTP/1.0\r\nContent-Length: %d\r\nX-CMH-Signature: \xe9\r\n\r\n" % len(body)
            self.assertEqual(self.answered(sent(self.port, head + body)), (401, {"code": "not_paired"}))  # a byte that is no ASCII
            self.assertEqual(self.answered(sent(self.port, b"POST /v1/check HTTP/1.0\r\nContent-Length: abc\r\n\r\n")),
                             (400, {"code": "bad_request"}))
            self.assertEqual(self.answered(sent(self.port, b"POST /v1/check HTTP/1.0\r\nContent-Length: 99999\r\n\r\n")),
                             (413, {"code": "too_large"}))
            # More bytes than a request has, or a body shorter than its length: the connection ends with no answer.
            self.assertEqual(sent(self.port, b"POST /v1/check HTTP/1.0\r\nX-A: " + b"a" * 20000 + b"\r\n\r\n"), (b"", True))
            began = time.monotonic()
            self.assertEqual(sent(self.port, b"POST /v1/check HTTP/1.0\r\nContent-Length: 100\r\n\r\n0123456789"), (b"", True))
            self.assertLess(time.monotonic() - began, 1.0 + 1.0)
            self.assertEqual(sent(self.port, b"POST /v1/check HTTP/1.0\r\nContent-Length: 100\r\n\r\n{}", done=True), (b"", True))
        lines = [line.split(" ", 1)[1] for line in self.console if " POST " in line]
        self.assertEqual(lines, ["workstation POST /v1/session - not_paired", "- POST ? - bad_request", "- POST ? - too_large"])
        self.assertEqual([line for line in self.console if "a request ended" in line], [])

    @staticmethod
    def answered(result: tuple[bytes, bool]) -> tuple[int, dict]:
        out, _ended = result
        head, _blank, body = out.partition(b"\r\n\r\n")
        return int(head.split()[1]), json.loads(body)

    def test_a_held_console_keeps_at_most_console_max_lines_waiting(self) -> None:
        printed, held = [], threading.Event()

        def held_print(text: str, flush: bool = False) -> None:
            held.wait(10)
            printed.append(text)

        with mock.patch.object(self.H, "CONSOLE_MAX", 5), mock.patch.object(self.H, "print", held_print, create=True):
            say, end = self.H.console()
            for number in range(50):
                say(f"line {number}")
            held.set()
            end()
        self.assertEqual(printed[0], "line 0")
        self.assertLessEqual(len(printed), 1 + 5)  # the line being printed and five waiting; the rest are dropped


if __name__ == "__main__":
    unittest.main()
