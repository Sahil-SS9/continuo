"""Focused diagnosis only: no Chromium, product imports, or live fixtures."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[2]
BASH = os.environ.get("RECHECK_BASH") or shutil.which("bash")


def test_failed_section_first_with_shared_timezone_consumers():
    from scripts import recheck

    inventory = ["page-live:core", "page-live:MaskB", "page-live:P9Video", "checks/example.cjs"]
    assert recheck.select(inventory, ["page-live:MaskB"], ["checks/lib/fixed-zone.cjs"]) == [
        "page-live:MaskB", "page-live:core", "page-live:P9Video", "checks/example.cjs",
        "backend:tests/backend/test_gate_fixed_env.py",
        "backend:tests/backend/test_gate_cache.py",
    ]


def test_geometry_and_shared_layout_have_different_dependencies():
    from scripts import recheck

    inventory = ["page-live:core", "page-live:MaskB", "page-live:P9Video", "page-live:Layout",
                 "page-live:R1", "page-live:R2A", "page-live:R2B", "page-live:Relight", "page-live:Gen", "page-live:Comp"]
    assert recheck.select(inventory, [], ["checks/page-live/maskb.cjs"]) == ["page-live:MaskB"]
    assert recheck.select(inventory, ["page-live:MaskB"], ["desktop/film-suite/src/image/api/geometry-job.js"]) == [
        "page-live:MaskB", "page-live:Relight", "page-live:Gen", "page-live:Comp",
        "backend:tests/backend/test_image_geometry_jobs.py",
    ]
    assert recheck.select(inventory, ["page-live:P9Video"], ["checks/page-live/layout.cjs"]) == [
        "page-live:P9Video", "page-live:Layout", "page-live:R1", "page-live:R2A", "page-live:R2B", "page-live:core",
    ]
    with pytest.raises(ValueError, match="run the full uncached checks"):
        recheck.select(inventory, ["page-live:MaskB"], ["checks/lib/gate-inputs.json"])


def test_serial_report_names_deselected_items(tmp_path):
    ini = tmp_path / "pytest.ini"
    ini.write_text("[pytest]\n", encoding="utf-8")
    fixture = tmp_path / "test_sample.py"
    fixture.write_text("def test_used(): pass\ndef test_omitted(): pass\n", encoding="utf-8")
    report = tmp_path / "report.jsonl"
    result = subprocess.run([
        sys.executable, "-m", "pytest", "-c", str(ini), "--noconftest", "-p", "no:cacheprovider",
        "-p", "scripts.parallel_test_report", f"--parallel-report={report}",
        "--deselect=test_sample.py::test_omitted", str(fixture), "-q",
    ], cwd=REPO, env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""},
        capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    assert next((r["nodeids"] for r in rows if r["event"] == "deselected"), None) == [
        "test_sample.py::test_omitted",
    ]
    assert rows[-1]["exitstatus"] == 0


@pytest.mark.skipif(not BASH, reason="Bash is required for the UI gate")
def test_gate_inventory_requires_neither_node_nor_browser():
    result = subprocess.run([BASH, "checks/run-gate.sh", "--list"], cwd=REPO,
                            capture_output=True, text=True, timeout=20,
                            env={**os.environ, "NODE_EXE": "disabled-for-inventory"})
    assert result.returncode == 0, result.stdout + result.stderr
    jobs = result.stdout.splitlines()
    assert len(set(jobs)) == len(jobs)
    assert {"page-live:core", "page-live:MaskB", "page-live:P9Video", "page-live:R2A",
            "checks/source-size.cjs"} <= set(jobs)
    assert "page-live:Seed" not in jobs

    from scripts import recheck

    # Each of these sections exercises the shared /image/geometry-job route.
    geometry = ["page-live:MaskB", "page-live:Relight", "page-live:Gen", "page-live:Comp",
                "backend:tests/backend/test_image_geometry_jobs.py"]
    for paths in (["desktop/film-suite/src/image/api/geometry-job.js", "desktop/film-suite/plugin.js"],
                  ["backend/film-suite/dashboard/generation/image_geometry_jobs.py"]):
        assert recheck.select(jobs, ["page-live:MaskB"], paths) == geometry
        with pytest.raises(ValueError, match="unknown job page-live:Relight"):
            recheck.select([j for j in jobs if j != "page-live:Relight"], ["page-live:MaskB"], paths)


def ui_rows():
    return [
        {"event": "start", "job": "MaskB", "elapsed_ms": 0},
        {"event": "step", "section": "MaskB", "id": "MaskB/depth-eyedropper", "state": "pass",
         "reason": None, "observed": {"range": [0.151, 0.351]}, "elapsed_ms": 5},
        {"event": "step", "section": "Errors", "id": "Errors/page-errors", "state": "pass",
         "reason": None, "observed": [], "elapsed_ms": 6},
        {"event": "finish", "job": "MaskB", "steps": 2, "exit": 0, "elapsed_ms": 7},
    ]


@pytest.mark.parametrize("fault, message", [
    ("missing", "step count"), ("duplicate", "duplicate step"), ("extra", "unexpected section"),
    ("aborted", "missing finish"), ("wrong-job", "wrong job"), ("exit-only", "no MaskB steps"),
    ("lost-probe", "missing required step MaskB/depth-eyedropper"),
])
def test_ui_exit_zero_is_not_execution_evidence(fault, message):
    from scripts import recheck

    rows = ui_rows()
    assert recheck.verify_ui("page-live:MaskB", 0, rows) == []
    if fault == "missing":
        del rows[1]
    elif fault == "duplicate":
        rows.insert(1, rows[1].copy())
    elif fault == "extra":
        rows[1].update(section="P9Video", id="P9Video/separator")
    elif fault == "aborted":
        rows.pop()
    elif fault == "wrong-job":
        rows[0]["job"] = "P9Video"
    elif fault == "lost-probe":
        rows[1]["id"] = "MaskB/some-other-passing-step"
    else:
        del rows[1]
        rows[-1]["steps"] = 1
    with pytest.raises(ValueError, match=message):
        recheck.verify_ui("page-live:MaskB", 0, rows)


@pytest.mark.skipif(not BASH or not shutil.which("node"), reason="Bash and Node are required for the CLI fixture")
def test_cli_binds_red_log_and_replays_affected_job_fresh(tmp_path):
    repo = tmp_path / "fixture"
    repo.mkdir()
    for folder in ("checks/lib", "checks/page-live", "desktop/film-suite", "tools"):
        (repo / folder).mkdir(parents=True, exist_ok=True)
    for file in ("run-gate.sh", "lib/fixed-zone.cjs", "lib/net-guard.cjs", "lib/gate-cache.cjs"):
        (repo / "checks" / file).write_bytes((REPO / "checks" / file).read_bytes().replace(b"\r\n", b"\n"))
    (repo / "checks/lib/gate-inputs.json").write_bytes(b'{"repo":["checks"]}\n')
    (repo / "checks/standalone.cjs").write_bytes(b"console.log('neutral standalone')\n")
    (repo / "tests/backend").mkdir(parents=True)
    (repo / "scripts").mkdir()
    (repo / "tests/backend/test_image_geometry_jobs.py").write_bytes(b"def test_neutral(): pass\n")
    shutil.copyfile(REPO / "scripts/parallel_test_report.py", repo / "scripts/parallel_test_report.py")
    (repo / "tools/node-packages.cjs").write_text("console.log('.')\n", encoding="utf-8")
    (repo / "tools/build.cjs").write_bytes(b"console.log('neutral build check')\n")
    (repo / "desktop/film-suite/plugin.js").write_bytes(b"/* neutral bundle */\n")
    (repo / ".gitattributes").write_bytes(b"* text eol=lf\n")
    rows = json.dumps(ui_rows())
    harness = f"""// want('MaskB')
const rows = {rows}
const job = process.argv[4]
if (process.argv.slice(2).join(' ') !== `desktop/film-suite/plugin.js --only ${{job}}`) process.exit(2)
if (process.env.TZ !== 'Europe/Berlin' || process.env.CONTINUO_GATE_EVENTS !== '1') process.exit(2)
const ok = job === 'core' || require('./page-live/maskb.cjs')
for (const row of rows) {{
  if (row.job) row.job = job
  if (row.section === 'MaskB') {{ row.section = job; row.id = `${{job}}/depth-eyedropper` }}
}}
if (job === 'core') {{
  const extra = ['Vocabulary/coverage', 'C21/take-name', 'Empty/example']
  rows.splice(2, 0, ...extra.map(id => ({{event: 'step', section: id.split('/')[0], id,
    state: 'pass', reason: null, observed: null, elapsed_ms: 5}})))
  rows.at(-1).steps += extra.length
}}
if (!ok) {{
  Object.assign(rows[1], {{state: 'fail', reason: 'wrong range'}})
  rows.at(-1).exit = 1
}}
for (const row of rows) console.log('RECHECK ' + JSON.stringify(row))
process.exitCode = Number(!ok)
"""
    (repo / "checks/film-suite-page-live.cjs").write_bytes(harness.encode())
    fix = repo / "checks/page-live/maskb.cjs"
    fix.write_bytes(b"module.exports = false\n")

    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                                        *args], cwd=repo, text=True, timeout=20).strip()

    git("init", "-q")
    git("add", "--", ".gitattributes", "checks", "desktop", "tools", "scripts", "tests")
    git("commit", "-qm", "neutral fixture")
    base = git("rev-parse", "HEAD")
    evidence = tmp_path / "red"

    def cli(*args):
        # A call takes a few seconds. On hosted Windows machines the first one has stalled for an unknown reason, so
        # after 20 s the script writes where it waits, and a call that passes 30 s fails with that and the gate's files.
        traced = ("import faulthandler, runpy, sys; faulthandler.dump_traceback_later(20); sys.argv = sys.argv[1:]; "
                  "runpy.run_path(sys.argv[0], run_name='__main__')")
        try:
            return subprocess.run([sys.executable, "-c", traced, str(REPO / "scripts/recheck.py"), *map(str, args)],
                                  cwd=repo, capture_output=True, text=True, timeout=30,
                                  env={**os.environ, "RECHECK_BASH": BASH, "NODE_EXE": shutil.which("node")})
        except subprocess.TimeoutExpired as stalled:
            names = ("launcher.log", "build-check.log", "plan.tsv", "results.txt")
            files = [f"{path.relative_to(tmp_path)}:\n{path.read_text(encoding='utf-8', errors='replace')}"
                     for path in sorted(tmp_path.rglob("*")) if path.name in names]
            pytest.fail("\n".join([f"{args[0]} still ran after 30 s", str(stalled.stderr), *files]), pytrace=False)

    result = cli("record", "--target", base, "--out", evidence, "--scratch", tmp_path, "--ui-gate")
    assert result.returncode == 1, result.stdout + result.stderr
    failed = evidence / "run.json"
    prior = json.loads(failed.read_text(encoding="utf-8"))
    assert prior["selected"] == ["page-live:core", "page-live:MaskB", "checks/standalone.cjs"]
    assert prior["results"][1]["failed"] == ["MaskB/depth-eyedropper"]

    fix.write_bytes(b"module.exports = true\n")
    git("add", "--", "checks/page-live/maskb.cjs")
    git("commit", "-qm", "neutral fix")
    target = git("rev-parse", "HEAD")
    args = ("run", "--base", base, "--target", target, "--failed-run", failed, "--scratch", tmp_path)
    output = tmp_path / "green"
    result = cli(*args, "--out", output)
    assert result.returncode == 0, result.stdout + result.stderr
    fresh = json.loads((output / "run.json").read_text(encoding="utf-8"))
    assert fresh["selected"] == ["page-live:MaskB"]
    assert fresh["source"]["head"] == target
    assert fresh["run_id"] != prior["run_id"]
    assert fresh["results"][0]["failed"] == []

    backend = tmp_path / "backend"
    result = cli("record", "--target", target, "--out", backend, "--scratch", tmp_path,
                 "--id", "backend:tests/backend/test_image_geometry_jobs.py")
    assert result.returncode == 0, result.stdout + result.stderr
    raw = (backend / "job-001" / "pytest.jsonl").read_text(encoding="utf-8")
    assert [row["when"] for row in map(json.loads, raw.splitlines()) if row["event"] == "report"] == [
        "setup", "call", "teardown",
    ]

    log = evidence / "job-002" / "check.log"
    with log.open("ab") as fp:
        fp.write(b"tampered\n")
    result = cli(*args, "--out", tmp_path / "refused")
    assert result.returncode == 2 and "fingerprint" in result.stderr
    assert not (tmp_path / "refused").exists()
