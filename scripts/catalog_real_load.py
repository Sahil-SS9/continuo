#!/usr/bin/env python3
"""Load a built catalog tree the way a judge's Hermes does, and read its bundled skill (w21-pkg, BCK-209).

Reference: the review's real-context probe (codex2-submission.md finding 1) and Hermes' own loader path:
``hermes plugins install`` puts the tree at ``<HERMES_HOME>/plugins/<name>``, ``plugins.enabled`` opts it in,
``discover_plugins()`` imports it and calls ``register(ctx)`` with a REAL ``PluginContext`` (whose
``register_skill`` raises ``FileNotFoundError`` for a missing SKILL.md; ``hermes plugins validate`` stubs it out), and
``skill_view("film-suite:continuo")`` serves the skill through ``PluginManager.find_plugin_skill``.

Run in a child process with an isolated HERMES_HOME (the caller makes it); prints one ``REAL-LOAD {json}`` line:
``{"ok": bool, "plugin_error": str|None, "tools": int, "skills": [...], "skill_view": {...}}``.

Usage: python scripts/catalog_real_load.py TREE HERMES_ROOT
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

SKILL = "film-suite:continuo"


def main(argv: list[str]) -> int:
    tree, hermes = Path(argv[1]).resolve(), Path(argv[2]).resolve()
    home = Path(os.environ["HERMES_HOME"])
    if home.exists() and any(home.iterdir()):
        raise SystemExit(f"HERMES_HOME {home} must be empty: the load proves a fresh machine")
    name = "film-suite"
    shutil.copytree(tree, home / "plugins" / name)
    (home / "config.yaml").write_text(f"plugins:\n  enabled:\n    - {name}\n", encoding="utf-8")
    sys.path.insert(0, str(hermes))
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from tools.skills_tool import skill_view

    discover_plugins()
    manager = get_plugin_manager()
    loaded = next((p for p in manager._plugins.values() if p.manifest.name == name), None)
    result: dict = {
        "plugin_found": loaded is not None,
        "plugin_enabled": bool(loaded and loaded.enabled),
        "plugin_error": loaded.error if loaded else "plugin not discovered",
        "tools": len(loaded.tools_registered) if loaded else 0,
        "skills": manager.list_plugin_skills(name),
    }
    view = json.loads(skill_view(SKILL))
    result["skill_view"] = {"success": bool(view.get("success")), "name": view.get("name"),
                            "error": view.get("error"), "chars": len(view.get("content") or "")}
    # w39-skill: every bundled skill of the tree (skills/<name>/SKILL.md) is served, and its text is the file's text.
    bundled = sorted(p.parent.name for p in (home / "plugins" / name / "skills").glob("*/SKILL.md"))
    views = {}
    for bare in bundled:
        served = json.loads(skill_view(f"{name}:{bare}"))
        text = (home / "plugins" / name / "skills" / bare / "SKILL.md").read_text(encoding="utf-8")
        content = served.get("content") or ""
        norm = text.replace("\r\n", "\n").strip()
        views[bare] = {"success": bool(served.get("success")), "chars": len(content),
                       "matches_file": bool(norm) and norm in content.replace("\r\n", "\n")}
    result["bundled"] = bundled
    result["views"] = views
    # w41-skills: every supporting file under skills/<name>/references/ is served by Hermes' own
    # skill_view(<plugin>:<skill>, "references/<file>") with the file's text, and is listed in linked_files.
    references = {}
    for bare in bundled:
        folder = home / "plugins" / name / "skills" / bare
        listed = (json.loads(skill_view(f"{name}:{bare}")).get("linked_files") or {}).get("references") or []
        listed = [str(entry).replace("\\", "/") for entry in listed]  # Hermes lists str(Path): backslashes on Windows
        for path in sorted(p for p in (folder / "references").rglob("*") if p.is_file()):
            relative = path.relative_to(folder).as_posix()
            served = json.loads(skill_view(f"{name}:{bare}", relative))
            expected = path.read_bytes()
            references[f"{bare}/{relative}"] = {
                "success": bool(served.get("success")), "listed": relative in listed,
                "matches_file": bool(expected) and (served.get("content") or "").encode("utf-8") == expected}
    result["references"] = references
    result["ok"] = bool(result["plugin_enabled"] and not result["plugin_error"] and result["tools"] > 0
                        and "continuo" in result["skills"] and result["skill_view"]["success"]
                        and result["skill_view"]["chars"] > 200
                        and result["skills"] == bundled
                        and all(v["success"] and v["chars"] > 200 and v["matches_file"] for v in views.values())
                        and all(v["success"] and v["listed"] and v["matches_file"] for v in references.values()))
    print("REAL-LOAD " + json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
