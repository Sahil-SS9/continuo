#!/usr/bin/env bash
# Run backend test tiers exactly as CI does.
#
#   ci/run-tier.sh "<marker expression>" [test paths or pytest arguments]
#   ci/run-tier.sh "core or media"
#   ci/run-tier.sh "core" tests/backend/test_project_store.py
#   ci/run-tier.sh "hermes" --shard=2/3
#   ci/run-tier.sh "core" --reverse-files        (the files in reverse name order)
#
# Every folder the tests may write to (Hermes home, local records, temp) is created under CI_SCRATCH (default: the
# runner's temp folder), never in your own Hermes home. Tiers: tests/conftest.py. Known failures: tests/known-failures.txt.
set -euo pipefail
expr=${1:?usage: ci/run-tier.sh "<marker expression>" [pytest arguments]}
shift
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
scratch=${CI_SCRATCH:-${RUNNER_TEMP:-}}
if [ -z "$scratch" ]; then
  echo "Set CI_SCRATCH to an empty scratch folder." >&2
  exit 2
fi
python=${PYTHON:-python}
mkdir -p "$scratch/home" "$scratch/records" "$scratch/tmp"
export HERMES_HOME="$scratch/home" LOCALAPPDATA="$scratch/records"
export TMPDIR="$scratch/tmp" TMP="$scratch/tmp" TEMP="$scratch/tmp" HERMES_SCRATCH_DIR="$scratch/tmp"
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
cd "$repo"
# Without a path argument the whole backend suite is collected.
paths=(tests/backend)
for arg in "$@"; do case "$arg" in tests/*) paths=(); break ;; esac; done
# ${paths[@]+...}: macOS ships bash 3.2, where an empty array under `set -u` is an unbound variable.
exec "$python" -m pytest ${paths[@]+"${paths[@]}"} -q -p no:cacheprovider -m "$expr" -rfEs --junitxml="$scratch/junit.xml" "$@"
