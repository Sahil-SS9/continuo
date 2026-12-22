#!/usr/bin/env python3
"""Continuo's model helper: loads files of Continuo's source list into the ComfyUI models folder of this computer, for a
paired Continuo on another computer that reaches it through a tunnel (README.md beside this file). Continuo names a file by
its key in workflows/model-sources.json; address, folder, name, size and sha256 come only from the helper's own copy, and
generation/model_fetch.py of this checkout loads it. Loopback only; no key, session key or signature is printed. Stdlib only.
"""
from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import errno
import hashlib
import hmac
import http.server
import importlib.util
import io
import json
import os
import queue
import re
import secrets
import shlex
import shutil
import socket
import socketserver
import stat
import sys
import threading
import time
from pathlib import Path, PurePosixPath

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt

ROOT = Path(__file__).resolve().parents[2]
FETCH_PATH = ROOT / "backend" / "film-suite" / "dashboard" / "generation" / "model_fetch.py"
SOURCES_PATH = ROOT / "workflows" / "model-sources.json"
PROTOCOL = "continuo-model-helper/1"
DEFAULT_PORT = 8190
DEFAULT_MAX_BYTES = 100_000_000_000
BODY_MAX = 4096
CHALLENGE_S = 60
SESSION_IDLE_S = 900
SESSIONS_PER_PAIRING = 8
JOBS_KEPT = 100  # finished jobs a pairing can still read or find by start_id, per run of serve
WRONG_MAX = 5  # wrong session attempts within a minute before further wrong ones get 429
LOOK_S = 1.0  # how often serve reads the pairing file
STOP_WAIT_S = 5.0  # how long a stop call waits for the transfer to end before it answers "stopping"
CONNECTIONS_MAX = 512  # connections at one time (and at most a quarter of the open files); see Server
READ_POLL_S = 0.25  # how often a reader looks whether its connection was ended for the cap
REQUEST_S = 10.0  # a request's head and body arrive within this, however slowly they come
REQUEST_MAX = 16384  # bytes of a request's head and body
CONSOLE_MAX = 10_000  # console lines that wait while the console is held (a selection on Windows); later ones are dropped
BINARY = getattr(os, "O_BINARY", 0)
PLAIN = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)  # a link is not followed, a pipe not waited for
# What an open answers that does not pass by itself: no right to read it, or no plain file under the name.
LASTING = frozenset({errno.EACCES, errno.EPERM, errno.EISDIR, errno.ELOOP, errno.EMLINK, errno.ENOTDIR, errno.ENXIO, errno.EOPNOTSUPP})
# A plain model file in a model folder, the rule of _dl_plain (routes/generation/model_download_1.py) and
# checks/model-sources.cjs, kept alike by tests/fixtures/model-file-names.json: a folder of generation/model_catalog.py's
# FOLDER_KINDS or checkpoints, 1 to 3 name parts. Only .safetensors of these: no file type that can carry code is offered.
FOLDERS = frozenset({"diffusion_models", "text_encoders", "vae", "loras", "model_patches", "latent_upscale_models",
                     "frame_interpolation", "omnivoice", "audio_encoders", "checkpoints"})
SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,159}")
DEVICES = frozenset({"CON", "PRN", "AUX", "NUL", *(f"COM{n}" for n in range(10)), *(f"LPT{n}" for n in range(10))})
CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
NAME = re.compile(r"[a-z0-9-]{1,32}")
TOKEN = re.compile(r"[A-Za-z0-9_-]{22}")
HEX64 = re.compile(r"[0-9a-f]{64}")
CHALLENGE = re.compile(r"([A-Za-z0-9_-]{22})\.([0-9]{1,12})\.([0-9a-f]{16})")
SESSION_ID = re.compile(r"s_[A-Za-z0-9_-]{22}")
PAIRING_ID = re.compile(r"p_[A-Za-z0-9_-]{22}")
SEQ = re.compile(r"[1-9][0-9]{0,11}")
ENGINE = re.compile(r"https?://(?:\[[0-9A-Fa-f:.]{2,45}\]|[A-Za-z0-9.-]{1,253})(?::[0-9]{1,5})?")
JOB_PATH = re.compile(r"/v1/downloads/(j_[A-Za-z0-9_-]{22})(/stop)?")
SIZE = re.compile(r"([0-9]{1,15})\s*(KB|MB|GB|TB)?", re.IGNORECASE)


def load_fetch(path: Path = FETCH_PATH):  # noqa: ANN201 - generation/model_fetch.py of this checkout, on its own
    spec = importlib.util.spec_from_file_location("continuo_model_helper_fetch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_catalog(path: Path = SOURCES_PATH) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("models"), dict):
        raise SystemExit(f"{path} holds no models")
    return doc


def token(prefix: str = "") -> str:  # 128 random bits as 22 base64url characters
    return prefix + base64.urlsafe_b64encode(os.urandom(16)).rstrip(b"=").decode("ascii")


def mac(key: bytes, text: bytes) -> str:
    return hmac.new(key, text, hashlib.sha256).hexdigest()


def signed(given: object, key: bytes, text: bytes) -> bool:  # a signature header as it came, any bytes: compared, never raised on
    return hmac.compare_digest(str(given).encode("utf-8", "replace"), mac(key, text).encode("ascii"))


def name_refusal(folder: object, name: object) -> str | None:
    """None when ``folder``/``name`` is a file the helper offers by its name; else "name" or "suffix"."""
    if folder not in FOLDERS or not isinstance(name, str):
        return "name"
    parts = name.split("/")
    if not 1 <= len(parts) <= 3 or any(not SEGMENT.fullmatch(part) or part.endswith(".") or part.split(".")[0].upper() in DEVICES
                                       for part in parts):
        return "name"
    return None if PurePosixPath(parts[-1]).suffix.lower() == ".safetensors" else "suffix"


def offer_refusal(fetch, key: str, entry: dict) -> str | None:  # noqa: ANN001 - model_fetch
    """Why an entry is not offered, or None: pinned address, not gated, size and sha256, key = folder/name, a name offered."""
    if not fetch.pinned(entry.get("url")):
        return "no_source"
    if entry.get("gated") is not False:
        return "gated"
    if type(entry.get("bytes")) is not int or entry["bytes"] <= 0 or not HEX64.fullmatch(str(entry.get("sha256") or "")):
        return "no_check"
    if key != f"{entry.get('folder')}/{entry.get('name')}":
        return "name"
    return name_refusal(entry.get("folder"), entry.get("name"))


def catalog_sha256(models: dict) -> str:
    """sha256 of the models as JSON with sorted keys and no spaces: alike on every checkout, whatever its line endings."""
    return hashlib.sha256(json.dumps(models, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def normalize_key(text: object) -> str | None:
    """A pairing key as typed (dashes, spaces and case ignored; I and L read as 1, O as 0), or None."""
    key = re.sub(r"[\s-]", "", str(text)).upper().translate(str.maketrans("ILO", "110"))
    return key if len(key) == 24 and all(c in CROCKFORD for c in key) else None


def amount(count: int) -> str:
    return f"{count:,}".replace(",", " ")


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def state_folder(given: str | None) -> Path:
    """``--state``, else in the profile, never the checkout: %LOCALAPPDATA%, Application Support, or the XDG state folder."""
    if given:
        return Path(given).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        xdg = os.environ.get("XDG_STATE_HOME", "")
        base = Path(xdg) if os.path.isabs(xdg) else Path.home() / ".local" / "state"  # a relative one is ignored, as XDG says
    return base / "continuo-model-helper"


def others(found: os.stat_result) -> str | None:
    """Why another account can write to the file or folder ``found`` tells of, or None: it is that account's, or its mode lets
    group or others write (on Linux the mode shows an access list too, on macOS not). None on Windows: Python tells neither."""
    if os.name == "nt":
        return None
    if found.st_uid != os.geteuid():
        return f"belongs to another account (uid {found.st_uid})"
    if found.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return f"can be written to by group or others (mode {stat.S_IMODE(found.st_mode):o})"
    return None


def made_state(folder: Path) -> Path:
    """The state folder; one it makes has mode 700 (Windows: inherited permissions). One that is there keeps its mode, and is
    refused when another account could put a pairing of its own in it. Its files are made with mode 600."""
    try:
        folder.mkdir(parents=True, mode=0o700)
        if os.name != "nt":
            os.chmod(folder, 0o700)
    except FileExistsError:  # there already (also made by another pair at this moment)
        pass
    found = os.stat(folder)
    why = others(found)
    if why:
        mine = found.st_uid == os.geteuid()
        fix = f"Run chmod go-w {shlex.quote(str(folder))}, or name another folder" if mine else "Name a folder of your own"
        raise SystemExit(f"The state folder {folder} {why}, so someone else could put a pairing of their own in it. {fix} with --state")
    return folder


def hold(path: Path, wait_s: float) -> int | None:
    """An exclusive OS lock on ``path`` (the system drops it when the process ends), waiting up to ``wait_s``."""
    if why := taken(path):  # another account that owns the file could hold it for good
        raise SystemExit(f"{path} {why}")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | BINARY, 0o600)
    deadline = time.monotonic() + wait_s
    while True:
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return fd
        except OSError as exc:
            other = fcntl is not None and exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK)  # not held: failed
            if other or time.monotonic() >= deadline:
                os.close(fd)
                if other:
                    raise SystemExit(f"{path} cannot be locked here ({exc.strerror})") from exc
                return None
            time.sleep(0.05)


def read_doc(path: Path, passing: bool = False) -> dict | None:
    """A JSON object from ``path`` (open, read, close); {} when there is no such file; None when it cannot be read: its
    content, no right to read it, no plain file of one name (a link, a pipe), or another account could have written it (one
    put there while the state folder was open to others stays when the folder's mode is mended). With ``passing``, any other
    fault of the system (no free file handle, ...) is raised."""
    for attempt in range(5):
        try:
            with open(path, "rb", opener=lambda name, flags: os.open(name, flags | PLAIN)) as handle:
                found = os.fstat(handle.fileno())
                if not plain(found) or others(found):
                    return None
                doc = json.loads(handle.read().decode("utf-8"))
            return doc if isinstance(doc, dict) else None
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            if os.name == "nt" and isinstance(exc, PermissionError):  # a file that is being replaced refuses an open for a moment
                time.sleep(0.05 * (attempt + 1))
            elif passing and isinstance(exc, OSError) and exc.errno not in LASTING:
                raise
            else:
                return None
    return None


def plain(found: os.stat_result) -> bool:  # a second name may lead to a file of this account with another's content, as a link may
    return stat.S_ISREG(found.st_mode) and (os.name == "nt" or found.st_nlink <= 1)


def taken(path: Path) -> str | None:
    """Why the file ``path`` of the state folder is not used, for a message, or None: see plain() and others()."""
    if os.name == "nt":
        return None
    with contextlib.suppress(OSError):
        found = os.lstat(path)
        why = others(found) if plain(found) else "is no plain file of one name"
        if why:
            return f"{why} and is not used (remove it{' and pair again' if path.name in ('helper.json', 'pairings.json') else ''})"
    return None


def unread(path: Path) -> str:  # why read_doc gave None for it
    return taken(path) or "cannot be read"


def write_whole(path: Path, doc: dict, fetch) -> None:  # noqa: ANN001 - model_fetch
    """Replace ``path`` whole (mode 600): a reader sees the old file or the new one; on Windows retried while serve reads."""
    temporary = path.with_name(f".{path.name}.{token()}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | BINARY, 0o600)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(json.dumps(doc, indent=1, sort_keys=True).encode("utf-8"))
            out.flush()
            os.fsync(out.fileno())
        fetch._when_free(lambda: os.replace(temporary, path))
    except BaseException:
        if os.path.lexists(temporary):
            os.unlink(temporary)
        raise


def helper_id(state: Path) -> str:
    """The id of this state folder's helper, made once; Continuo shows it so the person can compare it with pair's."""
    path = state / "helper.json"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | BINARY, 0o600)
    except FileExistsError:
        for _attempt in range(40):  # another pair or serve may be writing it at this moment
            found = str((read_doc(path) or {}).get("helper", ""))
            if re.fullmatch(r"[0-9a-f]{8}", found):
                return found
            time.sleep(0.05)
        raise SystemExit(f"{path} " + (taken(path) or "holds no helper id; remove it to make a new one (every client is then "
                                                     "paired again)")) from None
    with os.fdopen(fd, "wb") as out:
        out.write(json.dumps({"helper": (made := secrets.token_hex(4))}).encode("utf-8"))
    return made


def pairings_of(doc: dict | None) -> dict[str, dict] | None:
    """{pairing id: {"name", "key"}} of the pairing file's content, or None when it is not one."""
    found = (doc or {}).get("pairings", {}) if doc is not None else None
    if not isinstance(found, dict) or not all(
            PAIRING_ID.fullmatch(str(pid)) and isinstance(entry, dict) and NAME.fullmatch(str(entry.get("name", "")))
            and normalize_key(entry.get("key", "")) == entry.get("key") for pid, entry in found.items()):
        return None
    return {pid: {"name": entry["name"], "key": entry["key"]} for pid, entry in found.items()}


def change_pairings(state: Path, fetch, name: str, key: str | None = None) -> int:  # noqa: ANN001
    """Under pairings.lock: drop the pairings named ``name``, add one with ``key``, replace the file whole; the count dropped."""
    made_state(state)
    lock = hold(state / "pairings.lock", 10.0)
    if lock is None:
        raise SystemExit("Another pair or revoke is changing the pairings; try again")
    try:
        pairings = pairings_of(read_doc(state / "pairings.json"))
        if pairings is None:
            raise SystemExit(f"{state / 'pairings.json'} {unread(state / 'pairings.json')}; nothing was changed")
        kept = {pid: entry for pid, entry in pairings.items() if entry["name"] != name}
        if key is not None:
            kept[token("p_")] = {"name": name, "key": key}
        write_whole(state / "pairings.json", {"schema": "continuo-model-helper.pairings/1", "pairings": kept}, fetch)
        return len(pairings) - len(kept) + (key is not None)
    finally:
        os.close(lock)


def pair(state: Path, name: str, fetch, say=print) -> str:  # noqa: ANN001
    """A new pairing for ``name`` with a new id and key; one of that name before is gone, and its sessions end."""
    if not NAME.fullmatch(name):
        raise SystemExit("A client name is 1 to 32 of a-z, 0-9 and -")
    ident = helper_id(made_state(state))
    key = "".join(secrets.choice(CROCKFORD) for _ in range(24))  # 120 random bits
    change_pairings(state, fetch, name, key)
    say(f'Pairing key for "{name}" (shown once, valid until revoked):\n  {"-".join(key[i:i + 4] for i in range(0, 24, 4))}\n'
        f"Helper id: {ident}")
    return key


def revoke(state: Path, name: str, fetch, say=print) -> bool:  # noqa: ANN001
    gone = change_pairings(state, fetch, name)
    say(f"{name} is revoked; a serve on this state folder ends its sessions within a second, and a transfer of it stops at "
        f"its next block (on a stalled connection after at most about 60 s)" if gone else f"No pairing is named {name}")
    return bool(gone)


class Job:
    def __init__(self, pairing: str, client: str, start_id: str, key: str, entry: dict) -> None:
        self.id, self.pairing, self.client, self.start_id, self.key, self.entry = token("j_"), pairing, client, start_id, key, entry
        self.bytes, self.sha256 = entry["bytes"], entry["sha256"]
        self.state, self.code, self.done_bytes, self.checking_bytes, self.reserved, self.written = "running", None, 0, 0, 0, 0
        self.stop, self.ended, self.revoked = threading.Event(), threading.Event(), False

    def doc(self, **extra) -> dict:
        ends = {"failed": {"code": self.code}, "done": {"checked": "sha256", "sha256": self.sha256}}.get(self.state, {})
        checking = {"checking_bytes": self.checking_bytes} if self.state == "running" and self.checking_bytes else {}
        return {"job": self.id, "start_id": self.start_id, "file": self.key, "state": self.state, "bytes": self.bytes,
                "done_bytes": self.done_bytes, **checking, **ends, **extra}


class Ledger:
    """The ceiling of one run, ``written + reserved <= ceiling`` at every step: a start books the whole file (a resume may start
    over from zero; one fetch() writes at most its size), each block moves from booking to written, the rest goes at the end."""

    def __init__(self, ceiling: int, fetch) -> None:  # noqa: ANN001
        self.ceiling, self.fetch, self.written, self.reserved, self.peak = ceiling, fetch, 0, 0, 0
        self.lock = threading.Lock()

    def refusal(self, need: int) -> dict | None:
        if self.written + self.reserved + need <= self.ceiling:
            return None
        return {"code": "limit", "max_bytes": self.ceiling, "written_bytes": self.written, "reserved_bytes": self.reserved, "need_bytes": need}

    def book(self, job: Job, need: int) -> dict | None:
        with self.lock:
            refused = self.refusal(need)
            if refused is None:
                job.reserved += need
                self.reserved += need
                self.peak = max(self.peak, self.written + self.reserved)
            return refused

    def wrote(self, job: Job, count: int) -> None:
        with self.lock:
            if count > job.reserved:  # never written past its booking: the block is not written, the part stays
                raise self.fetch.FetchError("limit", "This transfer reached the bytes it booked", part_kept=True)
            job.reserved -= count
            self.reserved -= count
            job.written += count
            self.written += count

    def release(self, job: Job) -> None:
        with self.lock:
            self.reserved -= job.reserved
            job.reserved = 0


class Helper:
    """The calls of one run of serve, without HTTP: handle() takes a method, path, headers and body."""

    def __init__(self, fetch, catalog: dict, models: Path, state: Path, max_bytes: int, say=print, clock=time.time) -> None:  # noqa: ANN001
        self.fetch, self.models, self.state, self.say, self.clock = fetch, Path(os.path.realpath(models)), state, say, clock
        self.entries: dict = catalog["models"]
        offered = sum(1 for key, entry in self.entries.items() if isinstance(entry, dict) and offer_refusal(fetch, key, entry) is None)
        self.catalog = {"schema": catalog.get("schema"), "sha256": catalog_sha256(self.entries), "files": len(self.entries), "offered": offered}
        self.id, self.ledger, self.lock, self.secret = helper_id(state), Ledger(max_bytes, fetch), threading.RLock(), os.urandom(32)
        # Challenges used (until when), the times of the last wrong sessions (all the 429 rule needs), sessions, pairings.
        self.used, self.wrong, self.sessions, self.pairings = {}, collections.deque(maxlen=WRONG_MAX + 1), {}, {}
        self.jobs, self.started, self.kept = {}, {}, collections.defaultdict(collections.deque)  # by id, (pairing, start_id)
        self.active: list[Job] = []  # transfers whose fetch() has not returned, revoked ones too
        self.bindings, self.passing = read_doc(state / "bindings.json"), False
        if self.bindings is None:
            raise SystemExit(f"{state / 'bindings.json'} {unread(state / 'bindings.json')}; serve does not start")
        self.look()

    def look(self) -> bool:
        """Read the pairing file and act on what it says now: on every call, once a second, and under the lock of a start.
        False when the system cannot read it for the moment (no free file handle and the like): nothing changes then."""
        with self.lock:
            try:
                found = pairings_of(read_doc(self.state / "pairings.json", passing=True))
            except OSError as exc:  # a passing fault of the system, not of the file: no session ends, calls wait for it
                if not self.passing:
                    self.say(f"{stamp()} the pairing file cannot be read for the moment ({errno.errorcode.get(exc.errno, 'OSError')}): "
                             "sessions stay, calls get 503 try_again until it can be read")
                self.passing = True
                return False
            self.passing = False
            if found is None:
                if self.pairings is not None:
                    self.say(f"{stamp()} the pairing file {unread(self.state / 'pairings.json')}: every session ended, "
                             "every transfer stops, nothing starts until it can be read")
                self.sessions.clear()
                for job in self.active:  # no session is left to stop it with; its record stays, as its pairing may be there again
                    if not job.stop.is_set():
                        job.stop.set()
                        self.say(f"{stamp()} {job.client} {job.key}: the transfer stops at its next block")
            else:
                for pid in {s["pairing"] for s in self.sessions.values()} | {j.pairing for j in [*self.jobs.values(), *self.active]}:
                    if pid not in found:
                        self.revoked(pid)
            self.pairings, now = found, self.clock()
            for sid in [sid for sid, s in self.sessions.items() if now - s["used"] > SESSION_IDLE_S]:
                del self.sessions[sid]
            for challenge in [c for c, until in self.used.items() if until < now]:
                del self.used[challenge]
            return True

    def revoked(self, pid: str) -> None:
        """A pairing gone from the file: its sessions end, its transfer stops, its job records go."""
        for sid in [sid for sid, s in self.sessions.items() if s["pairing"] == pid]:
            del self.sessions[sid]
        for job in self.active:
            if job.pairing == pid and not job.revoked:
                job.revoked = True
                job.stop.set()
                self.say(f"{stamp()} {job.client} {job.key} revoked: the transfer stops at its next block")
        for jid in [jid for jid, job in self.jobs.items() if job.pairing == pid]:
            self.started.pop((pid, self.jobs.pop(jid).start_id), None)
        self.kept.pop(pid, None)

    def session(self, headers: dict, body: bytes) -> tuple[tuple, str]:
        doc = strict(body, {"client", "challenge", "client_nonce", "catalog_sha256", "engine"}, {"replaces"})
        if doc is None or not (NAME.fullmatch(str(doc["client"])) and TOKEN.fullmatch(str(doc["client_nonce"]))
                               and HEX64.fullmatch(str(doc["catalog_sha256"])) and isinstance(doc["engine"], str)
                               and len(doc["engine"]) <= 300 and ENGINE.fullmatch(doc["engine"])
                               and ("replaces" not in doc or SESSION_ID.fullmatch(str(doc["replaces"])))):
            return answer(400, {"code": "bad_request"}), "-"
        now, challenge, client = self.clock(), str(doc["challenge"]), doc["client"]
        parts = CHALLENGE.fullmatch(challenge)
        if not parts or not hmac.compare_digest(parts[3], mac(self.secret, f"{parts[1]}.{parts[2]}".encode())[:16]) \
                or not 0 <= now - int(parts[2]) <= CHALLENGE_S:
            return answer(401, {"code": "challenge_expired"}), client
        if not self.look():
            return answer(503, {"code": "try_again"}), client
        with self.lock:
            pid, entry = next(((pid, p) for pid, p in (self.pairings or {}).items() if p["name"] == client), (None, None))
            key = entry["key"].encode("ascii") if entry else b""
            if not entry or not signed(headers.get("x-cmh-signature"), key, b"POST /v1/session\n" + body):
                self.wrong.append(now)  # checked after the signature: a correctly signed session never meets this count
                many = len(self.wrong) > WRONG_MAX and now - self.wrong[0] <= 60
                return answer(429 if many else 401, {"code": "too_many" if many else "not_paired"}), client
            if challenge in self.used:
                return answer(401, {"code": "challenge_expired"}), client
            self.used[challenge] = int(parts[2]) + CHALLENGE_S + 1
            if doc["catalog_sha256"] != self.catalog["sha256"]:
                self.say(f"{stamp()} {client} has the source list {doc['catalog_sha256'][:8]}, this helper {self.catalog['sha256'][:8]}: "
                         "each file is decided by its own entry")
            bound, here = self.bindings.get(pid), {"engine": doc["engine"], "models": str(self.models)}
            if bound is None:
                bindings = {**{p: b for p, b in self.bindings.items() if p in (self.pairings or {})}, pid: here}
                write_whole(self.state / "bindings.json", bindings, self.fetch)  # written first, then it counts
                self.bindings = bindings
                self.say(f"{stamp()} {client} is bound to engine {doc['engine']}, models {self.models}")
            elif bound != here:
                self.say(f"{stamp()} {client} asked for engine {doc['engine']}, models {self.models}; it is bound to {bound}: pair it anew")
                return answer(409, {"code": "engine_changed", "client_nonce": doc["client_nonce"]}, key), client
            mine = [sid for sid, s in self.sessions.items() if s["pairing"] == pid]  # the oldest first: dicts keep their order
            if doc.get("replaces") in mine:
                mine.remove(doc["replaces"])
                del self.sessions[doc["replaces"]]
            for sid in mine[:max(0, len(mine) - SESSIONS_PER_PAIRING + 1)]:
                del self.sessions[sid]
            sid = token("s_")
            self.sessions[sid] = {"pairing": pid, "client": client, "seq": 1, "used": now,
                                  "key": hmac.new(key, f"session\n{challenge}\n{doc['client_nonce']}".encode(), hashlib.sha256).digest()}
            return answer(200, {"helper": self.id, "session": sid, "next_seq": 1, "expires_in": SESSION_IDLE_S,
                                "client_nonce": doc["client_nonce"], "catalog": self.catalog}, key), client

    def where(self, entry: dict) -> tuple[Path, Path]:  # the folder of the file's kind and the file, long form on Windows
        base = self.fetch.long_path(self.models / entry["folder"])
        return base, base.joinpath(*entry["name"].split("/"))

    def refusal(self, item: dict) -> tuple[int, dict] | None:
        """Steps 4 and 5 of a start, then the destination: no folder of that kind, or below it a link or junction where a
        subfolder would be, or a part or lock name that is no plain file of one name (not the helper's own transfer's)."""
        entry = self.entries.get(item["file"])  # the key as one whole string, never split, joined or used as a path
        if not isinstance(entry, dict):
            return 404, {"code": "unknown_file"}
        if entry.get("sha256") != item["sha256"] or entry.get("bytes") != item["bytes"]:
            return 409, {"code": "catalog_mismatch", "sha256": entry.get("sha256"), "bytes": entry.get("bytes")}
        reason = offer_refusal(self.fetch, item["file"], entry)
        if reason:
            return 409, {"code": "not_offered", "reason": reason}
        base, dest = self.where(entry)
        if not base.is_dir():
            return 409, {"code": "no_folder"}
        current = base
        for name in dest.relative_to(base).parts[:-1]:
            current = current / name
            try:
                found = os.lstat(current)
            except FileNotFoundError:
                break
            if stat.S_ISLNK(found.st_mode) or getattr(found, "st_reparse_tag", 0) & 0x20000000 or not stat.S_ISDIR(found.st_mode):
                return 409, {"code": "link"}
        # Its own transfer's part has a second name while it is placed; with a file under the final name nothing is written.
        mine = any(job.key == item["file"] for job in self.active) or os.path.lexists(dest)
        if not mine and None in (self.held(self.fetch.part_path(dest)), self.held(self.fetch.lock_path(dest))):
            return 409, {"code": "link"}
        return None

    @staticmethod
    def held(path: Path) -> int | None:  # a plain file of one name: its size; nothing there: 0; anything else: None
        try:
            found = os.lstat(path)
        except FileNotFoundError:
            return 0
        except OSError:
            return None
        return found.st_size if stat.S_ISREG(found.st_mode) and found.st_nlink <= 1 else None

    def present(self, entry: dict) -> dict | None:  # what is under the final name: its size (None: no plain file), the record's
        try:
            found = os.lstat(self.where(entry)[1])
        except FileNotFoundError:
            return None
        except OSError:  # something is there that cannot be looked at
            found = None
        return {"bytes": found.st_size if found and stat.S_ISREG(found.st_mode) else None, "expected_bytes": entry["bytes"]}

    def check(self, session: dict, doc: dict) -> tuple[int, dict]:
        out = {}
        for item in doc["files"]:
            refused, key = self.refusal(item), item["file"]
            job = next((j for j in self.active if j.key == key), None)
            if refused:
                out[key] = refused[1]
            elif job:
                out[key] = {"state": "running", "job": job.id} if job.pairing == session["pairing"] else {"state": "busy"}
            elif (there := self.present(self.entries[key])) is not None:
                out[key] = {"state": "present", **there}
            else:
                part = self.held(self.fetch.part_path(self.where(self.entries[key])[1])) or 0
                out[key] = {"state": "partial" if part else "can", "part_bytes": part}
        return 200, {"files": out, "busy": bool(self.active)}

    def start(self, session: dict, doc: dict) -> tuple[int, dict] | None:
        """Steps 2 to 10 of a start, under the lock (step 1, the session, is the caller's). None: the pairing is gone."""
        new, pid = {"start_id": doc["start_id"], "recovered": False}, session["pairing"]  # an unknown start_id is a new start
        if not self.look():
            return 503, {"code": "try_again", **new}
        if pid not in (self.pairings or {}):
            return None
        job = self.started.get((pid, doc["start_id"]))
        if job:  # a job confirmed in this run: its state, and nothing is checked, booked or started again
            if (job.key, job.sha256, job.bytes) != (doc["file"], doc["sha256"], doc["bytes"]):
                return 409, {"code": "start_id_reused", "start_id": doc["start_id"]}
            return 200, job.doc(recovered=True)
        refused = self.refusal(doc)
        if refused:
            return refused[0], {**refused[1], **new}
        entry = self.entries[doc["file"]]
        there = self.present(entry)
        if there is not None:
            return 409, {"code": "exists", **there, **new}
        if self.active:
            own = next((j.id for j in self.active if j.pairing == pid), None)  # another pairing is not told which job
            return 409, {"code": "busy", **({"job": own} if own else {}), **new}
        if limit := self.ledger.refusal(entry["bytes"]):
            return 409, {**limit, **new}
        base, dest = self.where(entry)
        part = self.held(self.fetch.part_path(dest)) or 0
        free = shutil.disk_usage(base).free - sum(j.bytes - j.done_bytes for j in self.active)
        need = entry["bytes"] - (part if part <= entry["bytes"] else 0) + self.fetch.SPARE_BYTES
        if free < need:
            return 507, {"code": "disk_space", "free_bytes": max(free, 0), "need_bytes": need, **new}
        job = Job(pid, session["client"], doc["start_id"], doc["file"], entry)
        if limit := self.ledger.book(job, entry["bytes"]):
            return 409, {**limit, **new}
        try:
            threading.Thread(target=self.run, args=(job,), name=f"continuo-model-helper-{job.id}", daemon=True).start()
        except RuntimeError:  # no thread to be had: nothing started, so nothing stays booked or busy
            self.ledger.release(job)
            return 503, {"code": "no_thread", **new}
        self.jobs[job.id], self.started[(pid, job.start_id)] = job, job
        self.active.append(job)
        return 202, job.doc(**new)

    def run(self, job: Job) -> None:
        text, clean, code = "", True, None
        try:
            base, dest = self.where(job.entry)
            clean = self.fetch.fetch(job.entry["url"], dest, job.bytes, job.sha256, base=base, stop=job.stop,
                                     progress=lambda count: setattr(job, "done_bytes", count),
                                     checking=lambda count: setattr(job, "checking_bytes", count),
                                     wrote=lambda count: self.ledger.wrote(job, count))
            state = "done"
        except self.fetch.Stopped:
            state = "stopped"
        except self.fetch.FetchError as exc:
            state, code, text = "failed", exc.code, exc.text
        except Exception as exc:  # noqa: BLE001 - the job ends, the console names it
            state, code, text = "failed", "internal", f"{type(exc).__name__}: {exc}"
        with self.lock:
            self.ledger.release(job)  # only now: the writer has stopped
            job.state, job.code, job.checking_bytes = state, code, 0
            self.active.remove(job)
            kept = self.kept[job.pairing] if not job.revoked else collections.deque()
            kept.append(job.id)
            while len(kept) > JOBS_KEPT:  # the oldest record goes, and its start_id is no longer known
                old = self.jobs.pop(kept.popleft(), None)
                if old is not None:
                    self.started.pop((old.pairing, old.start_id), None)
            job.ended.set()
        label = "revoked" if job.revoked and state != "done" else state
        self.say(f"{stamp()} {job.client} {job.key} {label}{' ' + code if code else ''}{': ' + text if text else ''}"
                 f"{'' if clean else '; a file under its part name stayed beside it'} "
                 f"(written in this run: {amount(self.ledger.written)} of {amount(self.ledger.ceiling)} bytes)")

    def handle(self, method: str, path: str, headers: dict, body: bytes) -> tuple[tuple, tuple]:
        """((status, body, headers), (client, call, file)) of one request; the second part is its console line."""
        call = f"{method} {path}" if re.fullmatch(r"[A-Za-z0-9/_-]{1,64}", path) else f"{method} ?"
        if (method, path) == ("GET", "/v1/hello"):
            raw, now = token(), str(int(self.clock()))
            return answer(200, {"protocol": PROTOCOL, "challenge": f"{raw}.{now}.{mac(self.secret, f'{raw}.{now}'.encode())[:16]}",
                                "expires_in": CHALLENGE_S}), ("-", call, "")
        if (method, path) == ("POST", "/v1/session"):
            out, client = self.session(headers, body)
            return out, (client, call, "")
        job_path = JOB_PATH.fullmatch(path)
        if (method, path) not in (("POST", "/v1/check"), ("POST", "/v1/downloads")) and not (
                job_path and method == ("POST" if job_path[2] else "GET")):
            return answer(404, {"code": "unknown_call"}), ("-", call, "")
        sid, seq, stopping, file = str(headers.get("x-cmh-session", "")), str(headers.get("x-cmh-seq", "")), None, ""
        if sid not in self.sessions:  # only a session this run made reads the pairing file
            return answer(401, {"code": "no_session"}), ("-", call, "")
        if not self.look():  # a revoke holds for the very next call; nothing is used, not even the seq
            return answer(503, {"code": "try_again"}), ("-", call, "")
        with self.lock:
            session = self.sessions.get(sid)
            if session and self.clock() - session["used"] > SESSION_IDLE_S:
                session = self.sessions.pop(sid) and None
            if not session or not SEQ.fullmatch(seq) or seq != str(session["seq"]) or not signed(
                    headers.get("x-cmh-signature"), session["key"], f"{method} {path}\n{seq}\n".encode() + body):
                return answer(401, {"code": "no_session"}), ("-", call, "")
            session["seq"], session["used"], client = session["seq"] + 1, self.clock(), session["client"]
            if path == "/v1/check":
                doc = strict(body, {"files"})
                good = doc is not None and isinstance(doc["files"], list) and 1 <= len(doc["files"]) <= 64 and all(map(item_ok, doc["files"]))
                status, out = self.check(session, doc) if good else (400, {"code": "bad_request"})
            elif path == "/v1/downloads":
                doc = strict(body, {"file", "sha256", "bytes", "start_id"})
                if doc is None or not item_ok(doc, start=True):
                    status, out = 400, {"code": "bad_request"}
                else:
                    file = doc["file"] if doc["file"] in self.entries else "(unknown)"
                    done = self.start(session, doc)
                    if done is None:
                        return answer(401, {"code": "no_session"}), (client, call, file)
                    status, out = done
            elif body not in (b"", b"{}"):
                status, out = 400, {"code": "bad_request"}
            else:
                job = self.jobs.get(job_path[1])
                job = job if job is not None and job.pairing == session["pairing"] else None  # others: as an unknown id
                status, out = (200, job.doc()) if job else (404, {"code": "unknown_job"})
                if job and job_path[2]:
                    job.stop.set()
                    stopping = job
        if stopping is not None:
            stopping.ended.wait(STOP_WAIT_S)
            with self.lock:
                out = stopping.doc() if stopping.ended.is_set() else {**stopping.doc(), "state": "stopping"}
        return answer(status, out, session["key"], seq), (client, call, file or str(out.get("file", "")))


def item_ok(item: object, start: bool = False) -> bool:
    keys = {"file", "sha256", "bytes", "start_id"} if start else {"file", "sha256", "bytes"}
    return (isinstance(item, dict) and set(item) == keys and isinstance(item["file"], str) and 0 < len(item["file"]) <= 300
            and isinstance(item["sha256"], str) and bool(HEX64.fullmatch(item["sha256"])) and type(item["bytes"]) is int
            and 0 < item["bytes"] < 1 << 53 and (not start or (isinstance(item["start_id"], str) and bool(TOKEN.fullmatch(item["start_id"])))))


def strict(body: bytes, required: set, optional: set = frozenset()) -> dict | None:  # exactly the named fields, or None
    try:
        doc = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        return None
    return doc if isinstance(doc, dict) and required <= doc.keys() <= required | set(optional) else None


def open_files() -> int:
    """The files this process may have open, first raised (within the system's hard limit) to what CONNECTIONS_MAX needs."""
    try:
        import resource
    except ImportError:  # Windows: a socket is a handle, with no such limit
        return 4 * CONNECTIONS_MAX
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = 4 * CONNECTIONS_MAX if hard == resource.RLIM_INFINITY else min(hard, 4 * CONNECTIONS_MAX)
    if soft != resource.RLIM_INFINITY and soft < want:
        with contextlib.suppress(OSError, ValueError):  # the system may refuse it (macOS beyond its own maximum)
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            soft = want
    return 4 * CONNECTIONS_MAX if soft == resource.RLIM_INFINITY else soft


def answer(status: int, doc: dict, key: bytes | None = None, seq: str | None = None) -> tuple:
    """(status, body, headers): signed with ``key`` over the status, the seq of a call and the body; unsigned without."""
    body = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["X-CMH-Signature"] = mac(key, f"{status}\n".encode() + (f"{seq}\n".encode() if seq else b"") + body)
    return status, body, headers


class Raw(io.RawIOBase):
    """A connection's input as http.server reads it: a request's head and body come within REQUEST_S, however slowly, and
    hold at most REQUEST_MAX bytes; else, or once the server has ended the connection for its cap (``kept`` is false), it
    ends with no answer (a TimeoutError, which http.server takes so)."""

    def __init__(self, sock: socket.socket, kept) -> None:  # noqa: ANN001 - kept(): whether the server still keeps it
        self.sock, self.kept, self.until, self.left = sock, kept, time.monotonic() + REQUEST_S, REQUEST_MAX

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:  # noqa: ANN001 - a writable buffer
        while True:
            wait = self.until - time.monotonic()
            if wait <= 0 or self.left <= 0 or not self.kept():
                raise TimeoutError("no whole request in time, or more bytes than a request has, or ended for the cap")
            self.sock.settimeout(min(wait, READ_POLL_S))  # an end for the cap is seen within this on every system
            try:
                count = self.sock.recv_into(buffer, min(len(buffer), self.left))
            except TimeoutError:
                continue
            self.left -= count
            return count


class Handler(http.server.BaseHTTPRequestHandler):
    server_version, sys_version, timeout = "continuo-model-helper", "", REQUEST_S

    def setup(self) -> None:
        super().setup()
        self.rfile.close()  # read through Raw instead
        conns = self.server.conns  # type: ignore[attr-defined]
        self.rfile = io.BufferedReader(Raw(self.connection, lambda: conns.get(self.connection) is True), 4096)

    def log_message(self, *_args) -> None:  # the helper prints its own line per request, without raw input
        pass

    def reply(self) -> None:
        server, length = self.server, self.headers.get("Content-Length", "0")
        body = self.rfile.read(int(length)) if re.fullmatch(r"[0-9]{1,9}", length) and int(length) <= BODY_MAX else None
        if (body is not None and len(body) < int(length)) or not server.answering(self.connection):  # type: ignore[attr-defined]
            return  # it ended, or was ended, before the request came whole: no answer, no line
        if body is None:  # a length that is no number (400), or more than a body may have (413)
            number = re.fullmatch(r"[0-9]+", length)
            (status, body, headers), line = answer(413 if number else 400, {"code": "too_large" if number else "bad_request"}), \
                ("-", f"{self.command} ?", "")
        else:
            (status, body, headers), line = server.helper.handle(  # type: ignore[attr-defined]
                self.command, self.path, {k.lower(): v for k, v in self.headers.items()}, body)
        server.helper.say(f"{stamp()} {line[0]} {line[1]} {line[2] or '-'} {json.loads(body).get('code') or status}")  # type: ignore[attr-defined]
        self.connection.settimeout(REQUEST_S)  # the answer is written in a time of its own
        self.send_response(status)
        for name, value in {**headers, "Content-Length": str(len(body))}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = reply  # noqa: N815 - http.server's names


class Server(http.server.ThreadingHTTPServer):
    """One thread per connection, at most ``cap()`` connections. At the cap a new connection ends the oldest one that is
    still sending its request (one being answered is never ended); one ended so counts until its thread is gone, up to
    twice the cap. When no connection can be ended, the new one is closed with no thread."""

    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # Windows: SO_REUSEADDR would let another program take the same port

    def __init__(self, helper: Helper, port: int) -> None:
        # conns: True while it sends its request, False while it is answered, None once ended for the cap.
        self.helper, self.slots, self.conns, self.ending, self.files = helper, threading.Lock(), {}, 0, open_files()
        super().__init__(("127.0.0.1", port), Handler)  # loopback only: Continuo comes through a tunnel the person sets up

    def cap(self) -> int:  # a quarter of the open files the process may have, at most CONNECTIONS_MAX
        return max(1, min(CONNECTIONS_MAX, self.files // 4))

    def server_bind(self) -> None:
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        # Not HTTPServer's own: it also asks the system for the name of 127.0.0.1, which nothing here reads and which can
        # take many seconds on a Mac before serve says anything.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def get_request(self):  # noqa: ANN201 - (socket, address)
        try:
            return super().get_request()
        except OSError as exc:  # no file handle or memory free: the connection still waits, so wait too rather than turn a core
            if exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOBUFS, errno.ENOMEM):
                time.sleep(0.1)
            raise

    def process_request(self, request, client_address) -> None:  # noqa: ANN001
        cap = self.cap()
        with self.slots:
            live = len(self.conns) - self.ending
            oldest = next((sock for sock, state in self.conns.items() if state is True), None) if live >= cap else None
            refused = len(self.conns) >= 2 * cap or (live >= cap and oldest is None)
            if not refused:
                if oldest is not None:
                    self.conns[oldest], self.ending = None, self.ending + 1
                self.conns[request] = True
        if refused:
            return request.close()  # no thread for it
        if oldest is not None:
            with contextlib.suppress(OSError):
                oldest.shutdown(socket.SHUT_RDWR)  # its thread reads the end (or looks within READ_POLL_S) and goes
        return super().process_request(request, client_address)

    def answering(self, sock: socket.socket) -> bool:
        """True once a request has come whole: from then on its connection is not ended for the cap."""
        with self.slots:
            if self.conns.get(sock) is not True:
                return False
            self.conns[sock] = False
            return True

    def shutdown_request(self, request) -> None:  # noqa: ANN001
        with self.slots:
            if self.conns.pop(request, False) is None:
                self.ending -= 1
        super().shutdown_request(request)

    def handle_error(self, request, client_address) -> None:  # noqa: ANN001 - a fixed line, never the request's text
        failed = sys.exc_info()[1]  # a connection's end, its time or its size is no fault of the helper's
        if self.conns.get(request) is False and not isinstance(failed, (ConnectionError, TimeoutError)):
            self.helper.say(f"{stamp()} a request ended with {type(failed).__name__}")


def start_serve(args: argparse.Namespace, say=print) -> tuple[Server, Helper, int]:
    """Check the models folder, take serve.lock and listen: (server, helper, the lock's handle)."""
    fetch, models = load_fetch(), Path(args.models).expanduser()
    if not any((models / folder).is_dir() for folder in FOLDERS):
        raise SystemExit(f"{models} holds none of ComfyUI's model folders ({', '.join(sorted(FOLDERS))}); serve does not start")
    state = made_state(state_folder(args.state))
    lock = hold(state / "serve.lock", 0)
    if lock is None:
        raise SystemExit(f"Another serve runs on the state folder {state}")
    try:
        helper = Helper(fetch, load_catalog(), models, state, args.max_bytes, say)
        try:
            server = Server(helper, args.port)
        except (OSError, OverflowError) as exc:  # another program has it, the system does not allow it, or it is no port number
            why = "is taken" if getattr(exc, "errno", None) == errno.EADDRINUSE else f"cannot be used ({getattr(exc, 'strerror', None) or exc})"
            raise SystemExit(f"Port {args.port} of 127.0.0.1 {why}; name another one with --port") from exc
    except BaseException:
        os.close(lock)
        raise
    host, port = server.server_address[:2]
    names = sorted(p["name"] + (f" (bound to engine {helper.bindings[pid]['engine']})" if pid in helper.bindings else "")
                   for pid, p in (helper.pairings or {}).items())
    say(f"Continuo model helper {helper.id}\n  models   {helper.models}\n  listens  {host}:{port} (loopback only: reach it "
        f"through a tunnel, for example ssh -N -L 127.0.0.1:18190:127.0.0.1:{port})\n  catalog  {helper.catalog['sha256'][:8]}, "
        f"{helper.catalog['offered']} of {helper.catalog['files']} files offered\n  limit    {amount(args.max_bytes)} bytes "
        f"written in this run; up to {server.cap()} connections at a time, each request within {REQUEST_S:g} s\n"
        f"  clients  {', '.join(names) or 'none yet (pair one with: pair --name <client>)'}\nCtrl+C ends it.")
    return server, helper, lock


def console() -> tuple:
    """(say, end) for serve: a thread of its own prints, so a paused console (a selection on Windows) holds no request or
    transfer; while it is held, at most CONSOLE_MAX lines wait and later ones are dropped."""
    notes: queue.Queue = queue.Queue(CONSOLE_MAX)  # deque(..., maxlen=0) below runs a loop and keeps nothing of it
    printer = threading.Thread(target=lambda: collections.deque((print(text, flush=True) for text in iter(notes.get, None)), maxlen=0),
                               daemon=True)
    printer.start()

    def say(text: str) -> None:
        with contextlib.suppress(queue.Full):
            notes.put_nowait(text)

    def end() -> None:
        with contextlib.suppress(queue.Full):
            notes.put(None, timeout=5)
        printer.join(5)
    return say, end


def serve(args: argparse.Namespace) -> None:
    say, end = console()
    server, helper, lock = start_serve(args, say=say)
    ended = threading.Event()  # the pairing file is read once a second
    threading.Thread(target=lambda: collections.deque((helper.look() for _ in iter(lambda: ended.wait(LOOK_S), True)), maxlen=0),
                     daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        helper.say("Ending: every transfer stops, and its part stays for the next start")
    finally:
        for job in list(helper.active):  # each transfer gets its stop and ends at its next block
            job.stop.set()
            job.ended.wait(STOP_WAIT_S)
        ended.set()
        server.server_close()
        os.close(lock)
        end()


def size(text: str) -> int:
    found = SIZE.fullmatch(text.strip())
    if not found:
        raise argparse.ArgumentTypeError("a size such as 100GB, 500MB or 2000000000")
    return int(found[1]) * {"": 1, "KB": 10 ** 3, "MB": 10 ** 6, "GB": 10 ** 9, "TB": 10 ** 12}[(found[2] or "").upper()]


def parts(models: Path, say=print) -> None:
    """The parts of the offered files in ``models``, with their size; nothing is removed."""
    fetch, found = load_fetch(), 0
    for key, entry in sorted(load_catalog()["models"].items()):
        if isinstance(entry, dict) and offer_refusal(fetch, key, entry) is None:
            part = fetch.part_path(fetch.long_path(Path(models).joinpath(entry["folder"], *entry["name"].split("/"))))
            held, total = Helper.held(part), amount(entry["bytes"])
            if held != 0:
                found += 1
                say(f"{key}  " + (f"{amount(held)} of {total} bytes" if held is not None else "not a plain file") + f"  {fetch.shown(part)}")
    say(f"{found} part(s)")


def clients(state: Path, say=print) -> bool:
    pairings, bindings = pairings_of(read_doc(state / "pairings.json")), read_doc(state / "bindings.json") or {}
    for pid, entry in sorted((pairings or {}).items(), key=lambda item: item[1]["name"]):
        bound = bindings.get(pid)
        say(f"{entry['name']}  {pid}" + (f"  bound to engine {bound.get('engine')}, models {bound.get('models')}" if isinstance(bound, dict) else ""))
    if pairings is None:
        say(f"{state / 'pairings.json'} {unread(state / 'pairings.json')}")
    return pairings is not None


def main(argv: list[str] | None = None) -> int:
    # A path or name may hold a character that the output's encoding lacks (a file on Windows has the code page). It is printed
    # as \u0141 then, where a strict print raises and ends the command or serve's printing thread. stderr does so by itself.
    with contextlib.suppress(AttributeError):  # there is no output (pythonw), or a caller put another one in its place
        sys.stdout.reconfigure(errors="backslashreplace")
    common = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    common.add_argument("--state", help="the helper's state folder (pairings and keys); default: a folder of your profile")
    parser = argparse.ArgumentParser(prog="continuo_model_helper.py", description=__doc__.split("\n\n")[0], allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, text: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=text, parents=[common], allow_abbrev=False)

    run = command("serve", "load files for paired clients until Ctrl+C")
    run.add_argument("--models", required=True, help="ComfyUI's models folder")
    run.add_argument("--port", type=int, default=DEFAULT_PORT, help="the port on 127.0.0.1 (default 8190)")
    run.add_argument("--max-bytes", type=size, default=DEFAULT_MAX_BYTES, help="bytes this run writes at most (default 100GB)")
    command("pair", "pair a client; shows its key once").add_argument("--name", required=True)
    command("revoke", "revoke a client's pairing").add_argument("name")
    command("clients", "list the pairings")
    command("parts", "list the parts left in the models folder").add_argument("--models", required=True)
    args = parser.parse_args(argv)
    state = state_folder(args.state)
    if args.command == "serve":
        serve(args)
    elif args.command == "pair":
        pair(state, args.name, load_fetch())
    elif args.command == "revoke":
        return 0 if revoke(state, args.name, load_fetch()) else 1
    elif args.command == "clients":
        return 0 if clients(state) else 1
    else:
        parts(Path(args.models))
    return 0


if __name__ == "__main__":
    sys.exit(main())
