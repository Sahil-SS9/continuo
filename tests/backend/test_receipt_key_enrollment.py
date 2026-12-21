from __future__ import annotations

import errno
import hashlib
import importlib.util
import inspect
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ENROLLMENT_PATH = (
    REPOSITORY_ROOT
    / "backend"
    / "film-suite"
    / "dashboard"
    / "studio_core"
    / "image_core"
    / "receipt_key_enrollment.py"
)


def _open_descriptor_count() -> int:
    """Open descriptors of this process: /proc/self/fd on Linux, /dev/fd where there is no /proc (macOS)."""
    return len(os.listdir("/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"))


def load_module():
    spec = importlib.util.spec_from_file_location(
        "receipt_key_enrollment_under_test", ENROLLMENT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def canonical(value: dict[str, object]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def layout(home: Path) -> tuple[Path, Path, Path]:
    data = home / "plugin-data" / "film-suite"
    receipt = home / "film-suite" / "receipt-key"
    data.mkdir(parents=True)
    receipt.mkdir(parents=True)
    for path in (home, home / "plugin-data", data, home / "film-suite", receipt):
        if os.name != "nt":
            path.chmod(0o700)
    return data, receipt, data / "path-identity.key"


def write_private(path: Path, raw: bytes, module=None) -> None:
    if module is not None and not path.exists():
        module.path_boundary.ensure_private_node(path, directory=False)
    path.write_bytes(raw)
    if os.name != "nt":
        path.chmod(0o600)


def pending_raw(module, creator: str = "boot_" + "a" * 32) -> bytes:
    return canonical({"creator_id": creator, "schema": module.PENDING_SCHEMA})


def record_raw(
    key: bytes,
    *,
    enrollment_id: str = "imgkey_" + "f" * 32,
    enrolled_at: str = "2026-09-08T10:00:00Z",
) -> bytes:
    return canonical(
        {
            "enrollment_id": enrollment_id,
            "enrollment_revision": 1,
            "enrolled_at": enrolled_at,
            "key_length": 32,
            "owner_scope": "profile",
            "receipt_key_fingerprint": hashlib.sha256(key).hexdigest(),
            "schema": "studio.receipt-key-enrollment/1",
        }
    )


def expect_error(module, home: Path, code: str) -> str:
    with pytest.raises(module.ReceiptKeyEnrollmentError) as caught:
        module.ReceiptKeyEnrollment.open(home)
    assert caught.value.code == code
    assert caught.value.reason_code == code
    return str(caught.value)


def child_code() -> str:
    return r'''
import importlib.util, json, os, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("receipt_key_enrollment_child", os.environ["ENROLLMENT_PATH"])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
role = os.environ.get("ROLE")
if role == "pending":
    module._fault_point = lambda name: os._exit(23) if name == "after-pending" else None
elif role == "after-key":
    module._fault_point = lambda name: os._exit(23) if name == "after-key" else None
try:
    result = module.ReceiptKeyEnrollment.open(Path(os.environ["PROFILE_HOME"]))
    print(json.dumps({"ok": True, "enrollment_id": result.evidence.enrollment_id, "fingerprint": result.evidence.receipt_key_fingerprint}), flush=True)
except BaseException as exc:
    print(json.dumps({"ok": False, "type": type(exc).__name__, "code": getattr(exc, "code", None), "text": str(exc)}), flush=True)
    raise
'''


def run_child(home: Path, role: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "ENROLLMENT_PATH": str(ENROLLMENT_PATH),
            "PROFILE_HOME": str(home),
            "ROLE": role,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return subprocess.run(
        [sys.executable, "-c", child_code()],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def bounded_child_open(home: Path, *, script: str = child_code(), timeout: float = 3.0) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(
        {
            "ENROLLMENT_PATH": str(ENROLLMENT_PATH),
            "PROFILE_HOME": str(home),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    try:
        return subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"public ReceiptKeyEnrollment.open exceeded {timeout}s: {exc}")


def child_open_script(*, replace_before_open: str | None = None) -> str:
    replacement = ""
    if replace_before_open is not None:
        replacement = f"\n{replace_before_open}\n"
    return f"""\nimport importlib.util, json, os, sys\nfrom pathlib import Path\nspec = importlib.util.spec_from_file_location(\"receipt_key_enrollment_bounded_child\", os.environ[\"ENROLLMENT_PATH\"])\nmodule = importlib.util.module_from_spec(spec)\nsys.modules[spec.name] = module\nspec.loader.exec_module(module){replacement}\ntry:\n    result = module.ReceiptKeyEnrollment.open(Path(os.environ[\"PROFILE_HOME\"]))\n    print(json.dumps({{\"ok\": True, \"enrollment_id\": result.evidence.enrollment_id}}), flush=True)\nexcept BaseException as exc:\n    print(json.dumps({{\"ok\": False, \"type\": type(exc).__name__, \"code\": getattr(exc, \"code\", None), \"text\": str(exc)}}), flush=True)\n    raise\n"""


def assert_bounded_error(child: subprocess.CompletedProcess[str], code: str) -> None:
    assert child.returncode != 0, child.stdout
    payload = json.loads(child.stdout.strip().splitlines()[-1])
    assert payload["ok"] is False
    assert payload["code"] == code
    assert payload["text"] == code


def make_posix_special(path: Path, kind: str):
    if kind == "fifo":
        os.mkfifo(path, 0o600)
        return None
    if kind == "socket":
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(path))
        return listener
    if kind == "device":
        try:
            os.mknod(path, stat.S_IFCHR | 0o600, os.makedev(1, 3))
        except OSError as exc:
            if exc.errno in (errno.EPERM, errno.EACCES, errno.EOPNOTSUPP, errno.ENOTSUP):
                pytest.skip(f"character device creation unavailable: errno={exc.errno}")
            raise
        return None
    raise AssertionError(kind)


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX special files")
@pytest.mark.parametrize(
    ("target", "expected_code"),
    [
        ("key", "image_key_unavailable"),
        ("record", "image_state_unavailable"),
        ("pending", "image_state_unavailable"),
    ],
)
def test_posix_allowlisted_fifo_is_bounded_and_preserves_state(target: str, expected_code: str):
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        if target == "key":
            _data, receipt, key_path = layout(home)
            module_key = None
            record_before = None
            pending_path = receipt / module.PENDING_FILENAME
        else:
            first = module.ReceiptKeyEnrollment.open(home)
            receipt = home / "film-suite" / "receipt-key"
            key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
            module_key = first.key
            record_path = receipt / module.ENROLLMENT_FILENAME
            record_before = record_path.read_bytes()
            pending_path = receipt / module.PENDING_FILENAME
            if target == "record":
                record_path.unlink()
            else:
                write_private(pending_path, pending_raw(module), module)
                pending_path.unlink()
        target_path = {
            "key": key_path,
            "record": receipt / module.ENROLLMENT_FILENAME,
            "pending": pending_path,
        }[target]
        if target == "key":
            assert not target_path.exists()
        os.mkfifo(target_path, 0o600)
        key_before = key_path.read_bytes() if module_key is not None else None
        child = bounded_child_open(home)
        assert_bounded_error(child, expected_code)
        output = child.stdout + child.stderr
        if module_key is not None:
            assert module_key.hex() not in output
            assert key_path.read_bytes() == key_before
        if record_before is not None and target != "record":
            assert record_path.read_bytes() == record_before
        assert stat.S_ISFIFO(os.lstat(target_path).st_mode)
        assert not (receipt / module.PENDING_FILENAME).is_dir()


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX special files")
@pytest.mark.parametrize(
    ("target", "kind", "expected_code"),
    [
        ("key", "socket", "image_key_unavailable"),
        ("key", "device", "image_key_unavailable"),
        ("record", "socket", "image_state_unavailable"),
        ("record", "device", "image_state_unavailable"),
        ("pending", "socket", "image_state_unavailable"),
        ("pending", "device", "image_state_unavailable"),
    ],
)
def test_posix_allowlisted_socket_or_device_is_bounded(
    target: str, kind: str, expected_code: str
):
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        if target == "key":
            _data, receipt, key_path = layout(home)
            first_key = None
            record_before = None
            pending_path = receipt / module.PENDING_FILENAME
        else:
            first = module.ReceiptKeyEnrollment.open(home)
            receipt = home / "film-suite" / "receipt-key"
            record_path = receipt / module.ENROLLMENT_FILENAME
            key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
            first_key = first.key
            record_before = record_path.read_bytes()
            pending_path = receipt / module.PENDING_FILENAME
            if target == "record":
                record_path.unlink()
            else:
                write_private(pending_path, pending_raw(module), module)
                pending_path.unlink()
        target_path = {
            "key": key_path,
            "record": receipt / module.ENROLLMENT_FILENAME,
            "pending": pending_path,
        }[target]
        resource = make_posix_special(target_path, kind)
        try:
            child = bounded_child_open(home)
            assert_bounded_error(child, expected_code)
            output = child.stdout + child.stderr
            if first_key is not None:
                assert first_key.hex() not in output
                assert key_path.read_bytes() == first_key
            if record_before is not None and target != "record":
                assert (receipt / module.ENROLLMENT_FILENAME).read_bytes() == record_before
            mode = os.lstat(target_path).st_mode
            if kind == "socket":
                assert stat.S_ISSOCK(mode)
            else:
                assert stat.S_ISCHR(mode)
            assert not (receipt / module.PENDING_FILENAME).is_dir()
        finally:
            if resource is not None:
                resource.close()
            target_path.unlink(missing_ok=True)


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX descriptor flags")
def test_posix_regular_evidence_open_clears_nonblocking_before_return():
    import fcntl

    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        paths = module._paths(home)
        parent, identity = module.path_boundary._open_existing(paths.receipt_dir, directory=True)
        try:
            handle, child_identity = module._open_posix_regular_child(
                parent, paths.receipt_dir, module.ENROLLMENT_FILENAME
            )
            try:
                assert child_identity.is_directory is False
                assert fcntl.fcntl(int(handle.raw), fcntl.F_GETFD) & fcntl.FD_CLOEXEC
                assert not (fcntl.fcntl(int(handle.raw), fcntl.F_GETFL) & os.O_NONBLOCK)
            finally:
                handle.close()
        finally:
            parent.close()


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX capability flags")
@pytest.mark.parametrize(
    ("capability", "capability_state"),
    [
        ("O_CLOEXEC", "absent"),
        ("O_CLOEXEC", "zero"),
        ("O_NOFOLLOW", "absent"),
        ("O_NOFOLLOW", "zero"),
        ("O_NONBLOCK", "absent"),
        ("O_NONBLOCK", "zero"),
    ],
)
def test_posix_required_capability_fails_before_open_without_mutation(
    capability: str, capability_state: str, monkeypatch: pytest.MonkeyPatch
):
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        paths = module._paths(home)
        record_path = paths.receipt_dir / module.ENROLLMENT_FILENAME
        record_before = record_path.read_bytes()
        parent, _identity = module.path_boundary._open_existing(
            paths.receipt_dir, directory=True
        )
        try:
            fd_count_before = _open_descriptor_count()
            with monkeypatch.context() as capability_patch:
                if capability_state == "absent":
                    capability_patch.delattr(module.os, capability, raising=False)
                else:
                    capability_patch.setattr(module.os, capability, 0, raising=False)

                def forbidden_open(*_args, **_kwargs):
                    raise AssertionError(
                        f"os.open must not run without {capability}"
                    )

                capability_patch.setattr(module.os, "open", forbidden_open)
                with pytest.raises(module.ReceiptKeyEnrollmentError) as caught:
                    module._open_posix_regular_child(
                        parent,
                        paths.receipt_dir,
                        module.ENROLLMENT_FILENAME,
                    )
                assert caught.value.code == "image_state_unavailable"
                assert caught.value.reason_code == "image_state_unavailable"
                assert _open_descriptor_count() == fd_count_before
                assert record_path.read_bytes() == record_before
        finally:
            parent.close()


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX FIFO replacement")
@pytest.mark.parametrize(
    ("target", "expected_code"),
    [
        ("key", "image_key_unavailable"),
        ("record", "image_state_unavailable"),
        ("pending", "image_state_unavailable"),
    ],
)
def test_posix_regular_to_fifo_race_is_bounded_and_fail_closed(target: str, expected_code: str):
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        record_path = receipt / module.ENROLLMENT_FILENAME
        pending_path = receipt / module.PENDING_FILENAME
        if target == "pending":
            write_private(pending_path, pending_raw(module), module)
        target_path = {"key": key_path, "record": record_path, "pending": pending_path}[target]
        key_before = key_path.read_bytes()
        record_before = record_path.read_bytes()
        pending_before = pending_path.read_bytes() if pending_path.exists() else None
        replace_code = f'''
target = Path(os.environ["PROFILE_HOME"]) / {str(target_path.relative_to(home))!r}
replaced = False
def replace_before(path, name):
    global replaced
    if not replaced and Path(path) == target:
        target.unlink()
        os.mkfifo(target, 0o600)
        replaced = True
module._before_posix_child_open = replace_before
'''
        child = bounded_child_open(home, script=child_open_script(replace_before_open=replace_code))
        assert_bounded_error(child, expected_code)
        assert first.key.hex() not in child.stdout + child.stderr
        assert stat.S_ISFIFO(os.lstat(target_path).st_mode)
        if target != "key":
            assert key_path.read_bytes() == key_before
        if target != "record":
            assert record_path.read_bytes() == record_before
        if pending_before is None:
            assert not pending_path.exists()
        elif target != "pending":
            assert pending_path.read_bytes() == pending_before


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX descriptor cleanup")
@pytest.mark.parametrize("raised", [OSError, SystemExit, KeyboardInterrupt])
def test_posix_evidence_open_closes_fd_on_ordinary_and_process_control_failure(raised):
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        paths = module._paths(home)
        parent, _identity = module.path_boundary._open_existing(paths.receipt_dir, directory=True)
        real_identity = module.path_boundary._identity_from_handle
        before = _open_descriptor_count()

        def fail_identity(_handle, _fallback):
            raise raised("injected identity failure")

        module.path_boundary._identity_from_handle = fail_identity
        try:
            with pytest.raises(raised):
                module._open_posix_regular_child(
                    parent,
                    paths.receipt_dir,
                    module.ENROLLMENT_FILENAME,
                )
        finally:
            module.path_boundary._identity_from_handle = real_identity
            parent.close()
        assert _open_descriptor_count() == before - 1


@pytest.mark.skipif(os.name == "nt", reason="requires POSIX descriptor cleanup")
def test_posix_inspect_closes_parent_on_process_control_failure():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        paths = module._paths(home)
        before_count = _open_descriptor_count()

        def interrupt(_path: Path, _name: str) -> None:
            raise SystemExit("injected evidence-open interruption")

        module._before_posix_child_open = interrupt
        try:
            with pytest.raises(SystemExit):
                module._inspect(paths)
        finally:
            module._before_posix_child_open = lambda _path, _name: None
        after_count = _open_descriptor_count()
        try:
            assert after_count == before_count
        finally:
            for fd in range(3, 256):
                try:
                    target = os.readlink(f"/proc/self/fd/{fd}")
                except OSError:
                    continue
                if str(home) in target:
                    os.close(fd)


def test_first_bootstrap_publishes_immutable_enrollment_and_returns_key():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        result = module.ReceiptKeyEnrollment.open(home)
        receipt_dir = home / "film-suite" / "receipt-key"
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        record_path = receipt_dir / "enrollment-v1.json"
        assert len(result.key) == 32
        assert result.evidence.schema == "studio.receipt-key-enrollment/1"
        assert result.evidence.owner_scope == "profile"
        assert result.evidence.enrollment_id.startswith("imgkey_")
        assert len(result.evidence.enrollment_id) == 39
        assert result.evidence.receipt_key_fingerprint == hashlib.sha256(result.key).hexdigest()
        assert result.evidence.key_length == 32
        assert len(result.evidence.enrolled_at) == 20
        assert result.evidence.enrolled_at.endswith("Z")
        assert json.loads(record_path.read_text(encoding="utf-8"))["enrollment_id"] == result.evidence.enrollment_id
        assert key_path.read_bytes() == result.key
        assert not (receipt_dir / ".bootstrap-pending").exists()
        assert sorted(p.name for p in receipt_dir.iterdir()) == ["enrollment-v1.json"]


def test_first_bootstrap_keeps_receipt_closed_and_quarantines_posix_residue():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        result = module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        assert result.evidence.enrollment_id.startswith("imgkey_")
        assert sorted(path.name for path in receipt.iterdir()) == ["enrollment-v1.json"]
        if os.name == "nt":
            assert not (home / "film-suite" / "receipt-key-staging").exists()
            return
        staging = home / "film-suite" / "receipt-key-staging"
        residue_names = sorted(path.name for path in staging.iterdir())
        assert residue_names
        assert len(residue_names) <= module.MAX_STAGING_RESIDUES
        assert all(module._STAGING_RESIDUE_RE.fullmatch(name) for name in residue_names)
        assert not any(module._STAGING_STAGE_RE.fullmatch(name) for name in residue_names)
        assert all(path.is_file() and path.stat().st_size <= module.MAX_STAGING_RESIDUE_BYTES for path in staging.iterdir())


def test_pending_cleanup_crash_leaves_only_recoverable_staging_state():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        if os.name == "nt":
            result = module.ReceiptKeyEnrollment.open(home)
            receipt = home / "film-suite" / "receipt-key"
            assert result.evidence.enrollment_id.startswith("imgkey_")
            assert sorted(path.name for path in receipt.iterdir()) == ["enrollment-v1.json"]
            assert not (home / "film-suite" / "receipt-key-staging").exists()
            return

        crash_code = r'''
import importlib.util, os, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("receipt_key_enrollment_crash", os.environ["ENROLLMENT_PATH"])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
real_rename = module._posix_rename_between
def crash_after_move(source_parent, source_name, target_parent, target_name, flags):
    real_rename(source_parent, source_name, target_parent, target_name, flags)
    os._exit(23)
module._posix_rename_between = crash_after_move
module.ReceiptKeyEnrollment.open(Path(os.environ["PROFILE_HOME"]))
'''
        env = os.environ.copy()
        env.update(
            {
                "ENROLLMENT_PATH": str(ENROLLMENT_PATH),
                "PROFILE_HOME": str(home),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        crashed = subprocess.run(
            [sys.executable, "-c", crash_code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert crashed.returncode == 23, crashed.stderr
        receipt = home / "film-suite" / "receipt-key"
        staging = home / "film-suite" / "receipt-key-staging"
        assert (receipt / "enrollment-v1.json").exists()
        assert not (receipt / ".bootstrap-pending").exists()
        assert any(module._STAGING_STAGE_RE.fullmatch(path.name) for path in staging.iterdir())

        result = module.ReceiptKeyEnrollment.open(home)
        assert result.evidence.enrollment_id.startswith("imgkey_")
        assert sorted(path.name for path in receipt.iterdir()) == ["enrollment-v1.json"]
        remaining = sorted(path.name for path in staging.iterdir())
        assert remaining
        assert len(remaining) <= module.MAX_STAGING_RESIDUES
        assert all(module._STAGING_RESIDUE_RE.fullmatch(name) for name in remaining)


def test_staging_recovery_is_bounded_and_keeps_receipt_closed():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        if os.name == "nt":
            assert first.evidence.enrollment_id.startswith("imgkey_")
            assert not (home / "film-suite" / "receipt-key-staging").exists()
            return
        staging = home / "film-suite" / "receipt-key-staging"
        active = staging / (".enrollment-v1.json." + "a" * 32 + ".tmp")
        write_private(active, b"stale-stage")
        result = module.ReceiptKeyEnrollment.open(home)
        assert result == first
        assert sorted(path.name for path in receipt.iterdir()) == ["enrollment-v1.json"]
        names = sorted(path.name for path in staging.iterdir())
        assert len(names) <= module.MAX_STAGING_RESIDUES
        assert all(module._STAGING_RESIDUE_RE.fullmatch(name) for name in names)
        assert not active.exists()


def test_staging_replacement_race_preserves_replacement_and_owned_residue():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        if os.name == "nt":
            assert first.evidence.enrollment_id.startswith("imgkey_")
            assert not (home / "film-suite" / "receipt-key-staging").exists()
            return
        staging = home / "film-suite" / "receipt-key-staging"
        active = staging / (".bootstrap-pending." + "b" * 32 + ".tmp")
        owned_residue = staging / (".film-suite-tombstone-" + "c" * 32 + ".bin")
        replacement = b"replacement-stage"
        write_private(active, b"owned-stage")
        real_unlink = module.path_boundary.unlink_handle_bound
        raced = False

        def replace_before_exact_unlink(path, expected, **kwargs):
            nonlocal raced
            if path == active and not raced:
                active.rename(owned_residue)
                write_private(active, replacement)
                raced = True
            return real_unlink(path, expected, **kwargs)

        module.path_boundary.unlink_handle_bound = replace_before_exact_unlink
        try:
            expect_error(module, home, "image_state_unavailable")
        finally:
            module.path_boundary.unlink_handle_bound = real_unlink
        assert raced
        assert active.read_bytes() == replacement
        assert owned_residue.read_bytes() == b"owned-stage"
        assert (receipt / "enrollment-v1.json").read_bytes()
        assert sorted(path.name for path in receipt.iterdir()) == ["enrollment-v1.json"]


def test_staging_grammar_capacity_and_reparse_fail_closed():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        if os.name == "nt":
            assert first.evidence.enrollment_id.startswith("imgkey_")
            assert not (home / "film-suite" / "receipt-key-staging").exists()
            return
        staging = home / "film-suite" / "receipt-key-staging"
        record_before = (receipt / "enrollment-v1.json").read_bytes()
        malformed = staging / "not-a-receipt-stage"
        write_private(malformed, b"foreign")
        expect_error(module, home, "image_state_unavailable")
        assert malformed.read_bytes() == b"foreign"
        assert (receipt / "enrollment-v1.json").read_bytes() == record_before
        malformed.unlink()

        existing = [path for path in staging.iterdir()]
        for index in range(module.MAX_STAGING_RESIDUES - len(existing) + 1):
            residue = staging / (
                ".film-suite-tombstone-" + format(index + 0x100, "032x") + ".bin"
            )
            write_private(residue, b"r")
        expect_error(module, home, "image_state_unavailable")
        assert (receipt / "enrollment-v1.json").read_bytes() == record_before
        assert len(list(staging.iterdir())) > module.MAX_STAGING_RESIDUES
        for path in list(staging.iterdir()):
            if path.name.startswith(".film-suite-tombstone-") and path.stat().st_size == 1:
                path.unlink()

        symlink = staging / (".film-suite-tombstone-" + "d" * 32 + ".bin")
        foreign = home / "foreign-residue"
        write_private(foreign, b"foreign")
        symlink.symlink_to(foreign)
        try:
            expect_error(module, home, "image_state_unavailable")
        finally:
            symlink.unlink(missing_ok=True)
            foreign.unlink(missing_ok=True)
        assert (receipt / "enrollment-v1.json").read_bytes() == record_before



def test_two_process_first_bootstraps_converge_on_one_key_and_record():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        ready = home.parent / "ready"
        go = home.parent / "go"
        env = os.environ.copy()
        env.update(
            {
                "ENROLLMENT_PATH": str(ENROLLMENT_PATH),
                "PROFILE_HOME": str(home),
                "ROLE": "after-key",
                "READY": str(ready),
                "GO": str(go),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        hook_code = child_code().replace(
            'if role == "after-key":\n    module._fault_point = lambda name: os._exit(23) if name == "after-key" else None',
            'if role == "after-key":\n    def _hold(name):\n        if name == "after-key":\n            Path(os.environ["READY"]).write_text("ready", encoding="ascii")\n            while not Path(os.environ["GO"]).exists():\n                time.sleep(0.01)\n    module._fault_point = _hold',
        )
        first = subprocess.Popen(
            [sys.executable, "-c", hook_code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        deadline = time.monotonic() + 15
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready.exists(), "first owner did not reach post-key release window"
        second = run_child(home, "ordinary")
        assert second.returncode == 0, second.stderr
        second_result = json.loads(second.stdout.strip().splitlines()[-1])
        assert second_result["ok"] is True
        go.write_text("go", encoding="ascii")
        stdout, stderr = first.communicate(timeout=30)
        assert first.returncode == 0, stderr
        first_result = json.loads(stdout.strip().splitlines()[-1])
        assert first_result["ok"] is True
        assert first_result["enrollment_id"] == second_result["enrollment_id"]
        assert first_result["fingerprint"] == second_result["fingerprint"]
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        record_path = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        assert len(key_path.read_bytes()) == 32
        assert record_path.exists()
        assert sorted(p.name for p in record_path.parent.iterdir()) == ["enrollment-v1.json"]


def test_pending_before_key_refuses_without_mutation_then_retry_recovers():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        data, receipt, key_path = layout(home)
        marker = receipt / ".bootstrap-pending"
        raw = pending_raw(module)
        write_private(marker, raw, module)
        before = sorted((path.name, path.read_bytes()) for path in receipt.iterdir())
        expect_error(module, home, "image_key_unavailable")
        assert sorted((path.name, path.read_bytes()) for path in receipt.iterdir()) == before
        assert not key_path.exists()
        module.path_boundary.profile_identity_key(hermes_home=home)
        result = module.ReceiptKeyEnrollment.open(home)
        assert result.evidence.receipt_key_fingerprint == hashlib.sha256(result.key).hexdigest()
        assert marker.read_bytes() == raw  # this caller did not create the marker
        assert (receipt / "enrollment-v1.json").exists()


def test_crash_after_pending_leaves_fence_and_no_key_or_record():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        child = run_child(home, "pending")
        assert child.returncode == 23
        receipt = home / "film-suite" / "receipt-key"
        assert (receipt / ".bootstrap-pending").exists()
        assert not (home / "plugin-data" / "film-suite" / "path-identity.key").exists()
        assert not (receipt / "enrollment-v1.json").exists()
        expect_error(module, home, "image_key_unavailable")


def test_crash_after_key_publication_is_recovered_by_load_only_owner():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        child = run_child(home, "after-key")
        assert child.returncode == 23
        receipt = home / "film-suite" / "receipt-key"
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        marker = receipt / ".bootstrap-pending"
        assert key_path.read_bytes() and len(key_path.read_bytes()) == 32
        assert marker.exists()
        assert not (receipt / "enrollment-v1.json").exists()
        result = module.ReceiptKeyEnrollment.open(home)
        assert result.key == key_path.read_bytes()
        assert marker.exists()  # recovery owner cannot delete a foreign marker


def test_creator_helper_return_race_rejects_private_key_replacement():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        real_helper = module.path_boundary.profile_identity_key
        helper_returns = []
        replacement_key = b"r" * 32
        calls = 0
        replaced = False

        def helper(*, hermes_home=None):
            nonlocal calls
            calls += 1
            value = real_helper(hermes_home=hermes_home)
            helper_returns.append(value)
            return value

        def replace_after_key(name: str) -> None:
            nonlocal replaced
            if name != "after-key" or replaced:
                return
            key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
            replacement = key_path.with_name("replacement-key")
            write_private(replacement, replacement_key, module)
            replacement.replace(key_path)
            replaced = True

        module.path_boundary.profile_identity_key = helper
        module._fault_point = replace_after_key
        try:
            expect_error(module, home, "image_key_unavailable")
        finally:
            module.path_boundary.profile_identity_key = real_helper
        receipt = home / "film-suite" / "receipt-key"
        marker = receipt / ".bootstrap-pending"
        record = receipt / "enrollment-v1.json"
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        assert replaced
        assert calls == 1
        assert helper_returns and helper_returns[0] != replacement_key
        assert key_path.read_bytes() == replacement_key
        assert marker.exists()
        assert not record.exists()

        recovered = module.ReceiptKeyEnrollment.open(home)
        assert recovered.key == replacement_key
        assert calls == 1  # the failed creator never retries the helper
        assert record.exists()
        assert marker.exists()  # the recovery owner did not create this marker


def test_creator_helper_return_same_key_is_accepted():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        real_helper = module.path_boundary.profile_identity_key
        helper_returns = []

        def helper(*, hermes_home=None):
            value = real_helper(hermes_home=hermes_home)
            helper_returns.append(value)
            return value

        module.path_boundary.profile_identity_key = helper
        try:
            result = module.ReceiptKeyEnrollment.open(home)
        finally:
            module.path_boundary.profile_identity_key = real_helper
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        assert len(helper_returns) == 1
        assert helper_returns[0] == key_path.read_bytes() == result.key
        assert (home / "film-suite" / "receipt-key" / "enrollment-v1.json").exists()


def test_malformed_helper_return_refuses_without_record_or_pending_deletion():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        real_helper = module.path_boundary.profile_identity_key

        def malformed_helper(*, hermes_home=None):
            real_helper(hermes_home=hermes_home)
            return bytearray(b"m" * 32)

        module.path_boundary.profile_identity_key = malformed_helper
        try:
            expect_error(module, home, "image_key_unavailable")
        finally:
            module.path_boundary.profile_identity_key = real_helper
        receipt = home / "film-suite" / "receipt-key"
        assert (receipt / ".bootstrap-pending").exists()
        assert not (receipt / "enrollment-v1.json").exists()
        assert len((home / "plugin-data" / "film-suite" / "path-identity.key").read_bytes()) == 32



def test_after_key_system_exit_propagates_without_publication_or_pending_cleanup():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"

        def stop(name: str) -> None:
            if name == "after-key":
                raise SystemExit("test interruption")

        module._fault_point = stop
        with pytest.raises(SystemExit):
            module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        assert (receipt / ".bootstrap-pending").exists()
        assert not (receipt / "enrollment-v1.json").exists()
        assert len((home / "plugin-data" / "film-suite" / "path-identity.key").read_bytes()) == 32


def test_restart_is_load_only_and_preserves_exact_evidence_and_key():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        record_path = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        key_before = key_path.read_bytes()
        record_before = record_path.read_bytes()
        second = module.ReceiptKeyEnrollment.open(home)
        assert second == first
        assert key_path.read_bytes() == key_before
        assert record_path.read_bytes() == record_before


@pytest.mark.parametrize("mutation", ["missing", "replacement", "wrong_length", "wrong_type", "symlink"])
def test_existing_enrollment_never_regenerates_or_rewrites_invalid_key(mutation: str):
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        record_path = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        record_before = record_path.read_bytes()
        if mutation == "missing":
            key_path.unlink()
        elif mutation == "replacement":
            replacement = key_path.with_name("replacement-key")
            write_private(replacement, b"z" * 32, module)
            replacement.replace(key_path)
        elif mutation == "wrong_length":
            write_private(key_path, b"z" * 31)
        elif mutation == "wrong_type":
            key_path.unlink()
            key_path.mkdir()
        else:
            if os.name == "nt":
                pytest.skip("symlink creation is privilege-dependent on Windows")
            key_path.unlink()
            key_path.symlink_to(home / "foreign-key")
            write_private(home / "foreign-key", first.key)
        expect_error(module, home, "image_key_unavailable")
        assert record_path.read_bytes() == record_before
        if mutation != "missing":
            if mutation == "wrong_type":
                assert key_path.is_dir()
            else:
                assert key_path.exists() or key_path.is_symlink()


def test_malformed_noncanonical_tampered_and_replaced_enrollment_fail_closed():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        record_path = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        original = record_path.read_bytes()
        write_private(record_path, b"{not-json")
        expect_error(module, home, "image_state_unavailable")
        write_private(record_path, original)
        value = json.loads(original)
        value["receipt_key_fingerprint"] = "0" * 64
        write_private(record_path, canonical(value))
        expect_error(module, home, "image_state_unavailable")
        write_private(record_path, original)
        alternate = json.loads(original)
        alternate["enrollment_id"] = "imgkey_" + "e" * 32
        replacement = record_path.with_name("replacement-record")
        # Changed by w19-g2rel (IMG-104): the replacement is written private on Windows too (module=), so this step
        # proves the replaced-record rejection itself; before, on Windows the copy's missing private ACL answered first,
        # which is now named image_state_not_private (test_w19_g2rel_image_state.py).
        write_private(replacement, canonical(alternate), module)
        replacement.replace(record_path)
        expect_error(module, home, "image_state_unavailable")
        assert record_path.read_bytes() == canonical(alternate)
        assert first.evidence.enrollment_id != alternate["enrollment_id"]


def test_schema_valid_private_record_replacement_with_same_key_fingerprint_is_rejected_without_mutation():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        record_path = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
        alternate = json.loads(record_path.read_bytes())
        alternate["enrollment_id"] = "imgkey_" + "e" * 32
        replacement = record_path.with_name("replacement-record")
        replacement_raw = canonical(alternate)
        write_private(replacement, replacement_raw, module)
        replacement.replace(record_path)
        expect_error(module, home, "image_state_unavailable")
        assert record_path.read_bytes() == replacement_raw
        assert key_path.read_bytes() == first.key
        assert first.evidence.enrollment_id != alternate["enrollment_id"]


def test_windows_parent_handle_and_path_mismatch_never_reads_foreign_child():
    if os.name != "nt":
        pytest.skip("requires the Windows pathname-child primitive")
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        paths = module._paths(home)
        parent_a = paths.receipt_dir / "parent-a"
        parent_b = paths.receipt_dir / "parent-b"
        module.path_boundary.ensure_private_node(parent_a, directory=True)
        module.path_boundary.ensure_private_node(parent_b, directory=True)
        write_private(parent_b / "foreign", b"foreign", module)
        handle_a, identity_a = module.path_boundary._open_existing(parent_a, directory=True)
        try:
            with pytest.raises(module.ReceiptKeyEnrollmentError) as caught:
                module._read_child(
                    paths,
                    handle_a,
                    identity_a,
                    parent_b,
                    "foreign",
                    maximum=128,
                    missing_is_ok=False,
                )
            assert caught.value.code == "image_state_unavailable"
            assert (parent_b / "foreign").read_bytes() == b"foreign"
        finally:
            handle_a.close()


def test_windows_stage_rebind_at_path_resolution_leaves_no_foreign_stage_or_payload():
    if os.name != "nt":
        pytest.skip("requires the Windows staging boundary")
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        receipt = home / "film-suite" / "receipt-key"
        original_parent = receipt.with_name("receipt-parent-a")
        foreign_parent = receipt.with_name("receipt-parent-b")
        rebound = False
        real_open = module.os.open

        def rebind_once() -> None:
            nonlocal rebound
            if rebound:
                return
            module.path_boundary.ensure_private_node(foreign_parent, directory=True)
            receipt.rename(original_parent)
            foreign_parent.rename(receipt)
            rebound = True

        def scheduled_open(path, flags, mode=0o777, *, dir_fd=None):
            candidate = Path(os.fspath(path))
            if not rebound and dir_fd is None and candidate.parent == receipt:
                rebind_once()
            if dir_fd is None:
                return real_open(path, flags, mode)
            return real_open(path, flags, mode, dir_fd=dir_fd)

        module._before_stage_path_resolution = lambda _path: rebind_once()
        module.os.open = scheduled_open
        try:
            expect_error(module, home, "image_state_unavailable")
        finally:
            module.os.open = real_open
        assert rebound
        assert original_parent.exists() and receipt.exists()
        assert list(original_parent.iterdir()) == []
        assert list(receipt.iterdir()) == []


def _rebound_receipt_with_sentinel(module, home: Path):
    receipt = home / "film-suite" / "receipt-key"
    original_parent = receipt.with_name("receipt-parent-a")
    foreign_parent = receipt.with_name("receipt-parent-b")
    sentinel_name = "foreign-sentinel"
    rebound = False

    def rebind_once() -> None:
        nonlocal rebound
        if rebound:
            return
        module.path_boundary.ensure_private_node(foreign_parent, directory=True)
        write_private(foreign_parent / sentinel_name, b"sentinel", module)
        receipt.rename(original_parent)
        foreign_parent.rename(receipt)
        rebound = True

    module._before_stage_path_resolution = lambda _path: rebind_once()
    return receipt, original_parent, receipt / sentinel_name, lambda: rebound


def _assert_rebound_stage_cleanup(receipt: Path, original_parent: Path, sentinel: Path) -> None:
    assert original_parent.exists() and receipt.exists()
    assert list(original_parent.iterdir()) == []
    assert sentinel.read_bytes() == b"sentinel"
    assert sorted(path.name for path in receipt.iterdir()) == ["foreign-sentinel"]
    assert not any(path.name.startswith(".bootstrap-pending.") for path in receipt.iterdir())
    assert not any(path.name.startswith(".bootstrap-pending.") for path in original_parent.iterdir())


def test_windows_native_wrapper_failure_after_create_cleans_rebound_stage():
    if os.name != "nt":
        pytest.skip("requires the Windows native stage wrapper")
    import msvcrt

    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        receipt, original_parent, sentinel, was_rebound = _rebound_receipt_with_sentinel(module, home)
        real_open_osfhandle = msvcrt.open_osfhandle

        def fail_wrapper(_raw, _flags):
            raise OSError("injected CRT wrapper failure")

        msvcrt.open_osfhandle = fail_wrapper
        try:
            expect_error(module, home, "image_state_unavailable")
        finally:
            msvcrt.open_osfhandle = real_open_osfhandle
        assert was_rebound()
        _assert_rebound_stage_cleanup(receipt, original_parent, sentinel)


def test_windows_creator_identity_failure_after_create_cleans_rebound_stage():
    if os.name != "nt":
        pytest.skip("requires the Windows native stage")

    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        receipt, original_parent, sentinel, was_rebound = _rebound_receipt_with_sentinel(module, home)
        calls = 0

        def fail_identity(_fd, _fallback):
            nonlocal calls
            calls += 1
            raise OSError("injected creator identity failure")

        module._descriptor_identity = fail_identity
        expect_error(module, home, "image_state_unavailable")
        assert calls == 1
        assert was_rebound()
        _assert_rebound_stage_cleanup(receipt, original_parent, sentinel)


@pytest.mark.parametrize("seam", ["wrapper", "identity"])
@pytest.mark.parametrize("raised", [SystemExit, KeyboardInterrupt])
def test_windows_stage_process_control_failure_cleans_rebound_stage_and_propagates(seam, raised):
    if os.name != "nt":
        pytest.skip("requires the Windows native stage")
    import msvcrt

    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        receipt, original_parent, sentinel, was_rebound = _rebound_receipt_with_sentinel(module, home)
        real_open_osfhandle = msvcrt.open_osfhandle
        real_descriptor_identity = module._descriptor_identity

        def stop_wrapper(_raw, _flags):
            raise raised("test interruption")

        def stop_identity(_fd, _fallback):
            raise raised("test interruption")

        if seam == "wrapper":
            msvcrt.open_osfhandle = stop_wrapper
        else:
            module._descriptor_identity = stop_identity
        try:
            with pytest.raises(raised):
                module.ReceiptKeyEnrollment.open(home)
        finally:
            msvcrt.open_osfhandle = real_open_osfhandle
            module._descriptor_identity = real_descriptor_identity
        assert was_rebound()
        _assert_rebound_stage_cleanup(receipt, original_parent, sentinel)



def test_malformed_pending_with_valid_enrollment_fails_closed_without_mutation():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        first = module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        marker = receipt / module.PENDING_FILENAME
        malformed = b"{}"
        write_private(marker, malformed, module)
        record_path = receipt / module.ENROLLMENT_FILENAME
        record_before = record_path.read_bytes()
        expect_error(module, home, "image_state_unavailable")
        assert marker.read_bytes() == malformed
        assert record_path.read_bytes() == record_before
        assert first.evidence.enrollment_id == json.loads(record_before)["enrollment_id"]


def test_same_bytes_enrollment_replacement_after_final_byte_read_is_rejected():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        record_path = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        original = record_path.read_bytes()
        replaced = False

        def replace_after_final_read(path: Path, name: str) -> None:
            nonlocal replaced
            if name == module.ENROLLMENT_FILENAME and not replaced:
                replacement = path.with_name("same-bytes-final-read-replacement")
                write_private(replacement, original, module)
                replacement.replace(path)
                replaced = True

        module._after_final_read_point = replace_after_final_read
        expect_error(module, home, "image_state_unavailable")
        assert replaced
        assert record_path.read_bytes() == original


def test_same_bytes_enrollment_replacement_during_pinned_read_is_rejected():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        record_path = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        original = record_path.read_bytes()
        replaced = False

        def replace_on_read(path: Path, name: str) -> None:
            nonlocal replaced
            if name == module.ENROLLMENT_FILENAME and not replaced:
                replacement = path.with_name("same-bytes-replacement")
                write_private(replacement, original)
                replacement.replace(path)
                replaced = True

        module._readback_point = replace_on_read
        expect_error(module, home, "image_state_unavailable")
        assert replaced
        assert record_path.read_bytes() == original


def test_immutable_result_and_record_do_not_serialize_or_repr_the_secret():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        result = module.ReceiptKeyEnrollment.open(home)
        with pytest.raises((AttributeError, TypeError)):
            result.evidence.enrollment_id = "imgkey_" + "0" * 32
        with pytest.raises((AttributeError, TypeError)):
            result.key = b"x" * 32
        assert result.key.hex() not in repr(result)
        assert result.key not in (home / "film-suite" / "receipt-key" / "enrollment-v1.json").read_bytes()
        assert result.evidence.as_dict()["receipt_key_fingerprint"] == hashlib.sha256(result.key).hexdigest()


def test_exact_creator_pending_cleanup_and_foreign_pending_preservation():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        reached = threading.Event()
        proceed = threading.Event()
        outcome = []

        def hook(name: str) -> None:
            if name == "after-key":
                reached.set()
                assert proceed.wait(10)

        module._fault_point = hook

        def worker() -> None:
            try:
                outcome.append(module.ReceiptKeyEnrollment.open(home))
            except BaseException as exc:  # pragma: no cover - assertion below reports it
                outcome.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        assert reached.wait(10)
        marker = home / "film-suite" / "receipt-key" / ".bootstrap-pending"
        assert marker.exists()
        proceed.set()
        thread.join(15)
        assert len(outcome) == 1 and not isinstance(outcome[0], BaseException)
        assert not marker.exists()
        foreign = pending_raw(module, "boot_" + "b" * 32)
        write_private(marker, foreign, module)
        second = module.ReceiptKeyEnrollment.open(home)
        assert second == outcome[0]
        assert marker.read_bytes() == foreign


def test_clock_and_input_edges_normalize_without_raw_details_or_state_write():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module._utc_second = lambda: "not-a-utc-second"
        text = expect_error(module, home, "image_state_unavailable")
        assert str(home) not in text
        assert "not-a-utc-second" not in text
        assert not (home / "image-contexts").exists()
        module._utc_second = lambda: "2026-09-08T10:00:00Z"
        with pytest.raises((TypeError, ValueError)):
            module.ReceiptKeyEnrollment.open("bad\x00profile")


@pytest.mark.parametrize("raised", [SystemExit, KeyboardInterrupt])
def test_system_exit_and_keyboard_interrupt_propagate(raised):
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"

        def stop(name: str) -> None:
            if name == "after-pending":
                raise raised("test interruption")

        module._fault_point = stop
        with pytest.raises(raised):
            module.ReceiptKeyEnrollment.open(home)


def test_late_unexpected_receipt_child_after_initial_scan_is_rejected():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        inserted = False

        def insert_after_scan() -> None:
            nonlocal inserted
            write_private(receipt / "late-unexpected", b"foreign", module)
            inserted = True

        module._after_initial_scan_point = insert_after_scan
        expect_error(module, home, "image_state_unavailable")
        assert inserted
        assert (receipt / "late-unexpected").read_bytes() == b"foreign"


def test_bounded_closed_receipt_directory_and_json_fail_closed():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        receipt = home / "film-suite" / "receipt-key"
        write_private(receipt / "unexpected", b"x")
        expect_error(module, home, "image_state_unavailable")

    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        module.ReceiptKeyEnrollment.open(home)
        record = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        write_private(record, b"{" + b'"x":' + b'[' * 20 + b'0' + b']' * 20 + b"}")
        expect_error(module, home, "image_state_unavailable")


def test_wrong_type_receipt_root_and_key_permissions_are_rejected():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory) / "profile"
        (home / "film-suite").mkdir(parents=True)
        write_private(home / "film-suite" / "receipt-key", b"not-a-directory")
        expect_error(module, home, "image_state_unavailable")

    if os.name != "nt":
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory) / "profile"
            module.ReceiptKeyEnrollment.open(home)
            key_path = home / "plugin-data" / "film-suite" / "path-identity.key"
            key_path.chmod(0o644)
            expect_error(module, home, "image_state_not_private")


def test_public_entry_point_accepts_no_caller_authority_or_dependency():
    module = load_module()
    parameters = list(inspect.signature(module.ReceiptKeyEnrollment.open).parameters)
    assert parameters == ["hermes_home"]
    for forbidden in ("key", "authority", "registry", "dependency"):
        with pytest.raises(TypeError):
            module.ReceiptKeyEnrollment.open(Path(tempfile.gettempdir()), **{forbidden: object()})


def test_negative_control_unlocked_check_then_write_has_two_winners():
    observations = {"A": None, "B": None}
    pending = None
    for owner in observations:
        observations[owner] = pending is None
    winners = []
    for owner, saw_absent in observations.items():
        if saw_absent:
            pending = owner
            winners.append(owner)
    assert winners == ["A", "B"]


# --- Legacy key adoption -----------------------------------------------------
#
# A profile that used the plugin before enrollment existed carries a bare
# `path-identity.key` with no enrollment record.  Refusing it outright bricks
# every such profile: opening a project builds the image root, so the whole
# Shoot surface fails with `image_key_unavailable`.  Adopting it blindly is
# worse - a key planted by anyone would inherit authority.
#
# The distinction the code must make is what the key actually guards.


def _legacy_profile(directory: str) -> Path:
    """A pre-enrollment profile: a bare key, nothing enrolled, nothing signed.

    The key is written the way the old code wrote it - through the path
    boundary's own private-node publication - so it carries the private ACL a
    real legacy profile has.  A key without that ACL is refused earlier, for a
    different and correct reason, and would not exercise this path at all.
    """
    module = load_module()
    # The boundary the module under test really uses: it reuses an already loaded
    # ``*.path_boundary`` (another test module may have imported the package one), so
    # a lookup by its private fallback name finds nothing after such a module.
    boundary = module.path_boundary
    home = Path(directory) / "profile"
    data = home / "plugin-data" / "film-suite"
    data.mkdir(parents=True)
    for node in (home, home / "plugin-data", data):
        boundary.ensure_private_node(node, directory=True)
    key_path = data / "path-identity.key"
    key_path.write_bytes(b"L" * 32)
    boundary.ensure_private_node(key_path, directory=False)
    return home


def test_legacy_key_guarding_nothing_is_adopted_with_a_fresh_enrollment():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = _legacy_profile(directory)
        legacy_key = (home / "plugin-data" / "film-suite" / "path-identity.key").read_bytes()

        result = module.ReceiptKeyEnrollment.open(home)

        assert result.evidence.enrollment_id.startswith("imgkey_")
        assert result.evidence.owner_scope == "profile"
        assert len(result.key) == 32
        assert result.key != legacy_key, (
            "an unenrolled key must never be adopted as-is: it was not reserved by us, "
            "so a planted key would inherit authority"
        )
        assert result.evidence.receipt_key_fingerprint == hashlib.sha256(result.key).hexdigest()
        record = home / "film-suite" / "receipt-key" / "enrollment-v1.json"
        assert json.loads(record.read_text(encoding="utf-8"))["enrollment_id"] == result.evidence.enrollment_id


def test_legacy_key_guarding_real_state_is_refused_without_mutation():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = _legacy_profile(directory)
        # One published image context: the key now guards something.
        context = home / "film-suite" / "image-contexts" / ("imgctx_" + "a" * 32) / "state"
        context.mkdir(parents=True)
        (context / "state-v1.json").write_text('{"schema": "studio.image-state/2"}', encoding="utf-8")
        key_before = (home / "plugin-data" / "film-suite" / "path-identity.key").read_bytes()

        with pytest.raises(module.ReceiptKeyEnrollmentError) as caught:
            module.ReceiptKeyEnrollment.open(home)

        assert caught.value.code == "image_key_unavailable"
        assert (home / "plugin-data" / "film-suite" / "path-identity.key").read_bytes() == key_before, (
            "a refusal must not touch the key it refused"
        )
        assert not (home / "film-suite" / "receipt-key" / "enrollment-v1.json").exists(), (
            "a refusal must not leave a partial enrollment behind"
        )


def test_empty_receipt_directory_from_a_crashed_attempt_does_not_block_adoption():
    module = load_module()
    with tempfile.TemporaryDirectory() as directory:
        home = _legacy_profile(directory)
        # An abandoned enrollment attempt leaves the directory behind, empty.
        (home / "film-suite" / "receipt-key").mkdir(parents=True)

        result = module.ReceiptKeyEnrollment.open(home)

        assert result.evidence.enrollment_id.startswith("imgkey_")
        assert len(result.key) == 32
