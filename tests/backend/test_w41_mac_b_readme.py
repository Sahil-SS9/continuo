"""w41-mac-b item 3 (PR #2 by @ShawnCRMer, 5caa4d8): the README's macOS section says only what is known.

Known: a contributor ran Continuo on macOS 26 on an M4 Pro (Sample film to Deliver, the engines, one image model through
ComfyUI) and 1.2.10 inside Hermes Desktop (issue #88: every page, playing the cut, typing and undo in Script). Not run
there: moving a clip by hand, video, the larger image models. No sentence may claim more; the thanks line names both pull
requests.
"""
from __future__ import annotations

import re

from tests.backend.helpers import repository_root

ROOT = repository_root()


def _template() -> str:
    return (ROOT / "catalog" / "README.template.md").read_text(encoding="utf-8")


def _section(text: str) -> str:
    body = text.split("\n### macOS\n", 1)[1]
    return body.split("\n### ", 1)[0].split("\n## ", 1)[0]


def test_platform_row_names_macos_as_run_by_a_contributor_and_links_the_section():
    row = next(line for line in _template().splitlines() if line.startswith("| Platform |"))
    assert "macOS (Apple Silicon)" in row and "[macOS](#macos)" in row
    assert "A contributor ran it on macOS 26.5 on an Apple M4 Pro" in row
    assert row.count("macOS") == 3  # No additional, possibly contradictory macOS status claim.
    assert "Tested on Windows 11" in row and "not yet tested" in row  # Linux stays as it was


def test_macos_section_states_what_ran_and_what_did_not():
    flat = " ".join(_section(_template()).split())
    for known in ("macOS 26", "M4 Pro", "Sample film", "Deliver", "one image model through ComfyUI",
                  "Inside Hermes Desktop, version 1.2.10 opened the Sample film"):
        assert known in flat, known
    for unrun in ("moving a clip by hand", "video", "larger image models"):
        assert re.search(r"[Nn]ot run[^.]*" + re.escape(unrun) + r"|" + re.escape(unrun) + r"[^.]*not (been )?run", flat), unrun
    for claim in ("Apple Silicon Macs run the whole suite", "fully supported", "tested on macOS"):
        assert claim.lower() not in flat.lower(), claim


def test_macos_section_names_the_places_the_locks_and_the_devices():
    flat = " ".join(_section(_template()).split())
    assert "~/Library/Application Support/hermes/film-suite/" in flat
    assert "scripts/engine-locks/ENGINE.macos.txt" in flat and "`--cpu-only` is ignored on macOS" in flat
    assert "`mps`" in flat and "Beat This!" in flat and "stays on the CPU" in flat
    assert "unified memory" in flat
    assert "`FILM_SUITE_BEAT_DEVICE`" in flat and "`FILM_SUITE_INPAINT_DEVICE`" in flat
    assert "brew install ffmpeg" in flat


def test_engine_location_line_and_thanks():
    text = _template()
    assert "On macOS the default engine location is `~/Library/Application Support/hermes/film-suite/engines/`" in text
    assert "on Linux it is `~/AppData/Local/hermes/film-suite/engines/`" in text
    assert "On Linux/macOS the default engine location is `~/AppData/Local" not in text
    assert "Thanks to @ShawnCRMer for reporting the missing installer (#1) and for the macOS port (#2)." in text


def test_the_comfyui_address_setting_still_comes_first():
    row = next(line for line in _template().splitlines() if line.startswith("| ComfyUI | For generation |"))
    assert row.index("Hermes Settings › Plugins › Continuo") < row.index("FILM_SUITE_COMFY_URL")
