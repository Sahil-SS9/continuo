#!/usr/bin/env bash
# Install ffmpeg on an Ubuntu runner, for every job that reads or writes media.
#
#   ci/install-ffmpeg.sh
#
# The download normally takes under a minute. A slow package mirror once used up the whole time of a job, so each
# download has a time limit, and after a try that failed the runner's first mirror is left out. Only the download is
# ever cut off, never the installation: apt keeps what it already has and goes on from there.
set -euo pipefail
if command -v ffmpeg >/dev/null; then
  ffmpeg -version | sed -n '1p'
  exit 0
fi
mirrors=${APT_MIRRORS:-/etc/apt/apt-mirrors.txt}
for limit in 120 120 240; do
  # timeout runs inside sudo: outside it could not end a process that belongs to root.
  if sudo timeout -k 10 "$limit" apt-get update &&
    sudo timeout -k 10 "$limit" apt-get install -y --no-install-recommends --download-only ffmpeg; then
    sudo apt-get install -y --no-install-recommends ffmpeg
    ffmpeg -version | sed -n '1p'
    exit 0
  fi
  echo "::warning::ffmpeg was not downloaded within ${limit} s"
  # Leave out the first mirror as long as another one is listed.
  if [ -f "$mirrors" ] && [ "$(grep -c '^http' "$mirrors")" -gt 1 ]; then
    sudo sed -i '0,/^http/{/^http/d}' "$mirrors"
  fi
done
echo "ffmpeg could not be downloaded" >&2
exit 1
