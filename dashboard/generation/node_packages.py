"""The node package that brings a node class a pinned workflow needs (``node_packages`` in workflows/model-sources.json).

A ComfyUI without a class of a pinned workflow was answered with the class name alone, so the person did not learn
which package brings it or where it goes. Each ``node_packages`` entry names the package's repository, the commit the
workflow was made with and, in ``classes``, the classes it brings to that workflow (keys of the package's
NODE_CLASS_MAPPINGS at that commit). :func:`missing_node_reason` turns missing classes into the facts that follow the
sentence naming them: the package, its source and commit, and that ComfyUI loads node packages from the custom_nodes
folder on the computer it runs on, only when it starts. A node package is a program that runs with full rights on that
computer, so Continuo names it with its source and commit and never installs it.

Nothing is guessed: a class no package on record brings adds nothing, a class on record under two packages (or one
package at two commits) adds nothing, and a class of ComfyUI itself (a core node only a newer ComfyUI has) is never named
as a package. A list that cannot be read adds nothing either: no page's health depends on it. The sentence names at most
MAX_PACKAGES packages with at most MAX_CLASSES classes each and counts the rest; the sentence before it names every
missing class.

Standalone (stdlib only): image_readiness imports it; the standalone voice, music and audio modules load it by path.
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Iterable

_HERE = Path(__file__).resolve()
# The repository keeps the list at <root>/workflows/, the installed plugin at dashboard/workflows/.
SOURCES = next((root / "workflows" / "model-sources.json" for root in (_HERE.parents[4], _HERE.parents[1])
                if (root / "workflows" / "model-sources.json").is_file()), _HERE.parents[1] / "workflows" / "model-sources.json")
# ComfyUI's own repository, under its old owner (GitHub sends it on) and its new one: never named as a node package.
CORE_REPOSITORIES = ("https://github.com/comfyanonymous/ComfyUI", "https://github.com/Comfy-Org/ComfyUI")
# Only a plain repository address reaches the sentence: no path below it, no query, no space, no line break. The
# prefix is escaped by re.escape, so the host scan of the catalog check reads github.com here, as everywhere else.
_REPOSITORY = re.compile(re.escape("https://github.com/") + r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_COMMIT = re.compile(r"[0-9a-f]{40}")
MAX_PACKAGES = 2
MAX_CLASSES = 3
_CACHE: dict[str, Any] = {"key": None, "by_class": {}}
_LOCK = threading.Lock()


def _repository_key(repo: str) -> str:
    """The repository an address names, to compare addresses: any case, without a trailing "/" or ".git"."""
    key = repo.strip().rstrip("/").lower()
    return key[:-4] if key.endswith(".git") else key


_CORE = frozenset(_repository_key(repo) for repo in CORE_REPOSITORIES)


def packages_by_class(path: Path | None = None) -> dict[str, dict[str, str]]:
    """Class name -> {name, repo, commit} of the one package on record that brings it (read again when the list
    changes). Only a plain GitHub repository other than ComfyUI's own, at a full commit, with its classes named counts.
    A list that cannot be read in any way (missing, not JSON, nested too deep) names no package."""
    path = SOURCES if path is None else path
    try:
        stat = path.stat()
    except Exception:  # noqa: BLE001 - no list, no package; a health answer never depends on it
        return {}
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        if _CACHE["key"] == key:
            return _CACHE["by_class"]
    try:
        by_class = _read_packages(path)
    except Exception:  # noqa: BLE001 - also RecursionError (a list nested too deep): no package is named
        by_class = {}
    with _LOCK:
        _CACHE.update(key=key, by_class=by_class)
    return by_class


def _read_packages(path: Path) -> dict[str, dict[str, str]]:
    workflows = json.loads(path.read_text(encoding="utf-8-sig")).get("workflows")
    found: dict[str, dict[tuple[str, str], dict[str, str]]] = {}
    for workflow in workflows.values() if isinstance(workflows, dict) else ():
        packages = workflow.get("node_packages") if isinstance(workflow, dict) else None
        for package in packages if isinstance(packages, list) else ():
            if not isinstance(package, dict):
                continue
            repo, commit, classes = package.get("repo"), package.get("commit"), package.get("classes")
            if not (isinstance(repo, str) and _REPOSITORY.fullmatch(repo) and _repository_key(repo) not in _CORE
                    and isinstance(commit, str) and _COMMIT.fullmatch(commit) and isinstance(classes, list)):
                continue
            name = repo.rsplit("/", 1)[-1]
            entry = {"name": name[:-4] if name.lower().endswith(".git") else name, "repo": repo, "commit": commit}
            for class_name in classes:
                if isinstance(class_name, str):
                    found.setdefault(class_name, {}).setdefault((_repository_key(repo), commit), entry)
    # A class on record under two packages, or one package at two commits: which one brings it is not known.
    return {class_name: next(iter(entries.values())) for class_name, entries in found.items() if len(entries) == 1}


def missing_node_reason(missing: Iterable[str], path: Path | None = None) -> str:
    """The facts appended to a sentence that names missing node classes: ``: the node package P (repo, commit c)
    brings them; ComfyUI loads node packages …`` for the classes a package on record brings, else ``""``. At most
    MAX_PACKAGES packages are named, each with at most MAX_CLASSES of its classes; what is left is counted."""
    names = list(missing)
    by_class = packages_by_class(path)
    groups: dict[tuple[str, str], list[str]] = {}
    for name in names:
        if name in by_class:
            groups.setdefault((by_class[name]["repo"], by_class[name]["commit"]), []).append(name)
    if not groups:
        return ""
    parts = []
    for (repo, commit), brought in list(groups.items())[:MAX_PACKAGES]:
        if brought == names:
            what = "it" if len(brought) == 1 else "them"
        else:
            what = ", ".join(brought[:MAX_CLASSES]) + (f" and {len(brought) - MAX_CLASSES} more" if len(brought) > MAX_CLASSES else "")
        parts.append(f"the node package {by_class[brought[0]]['name']} ({repo}, commit {commit[:7]}) brings {what}")
    rest = list(groups.values())[MAX_PACKAGES:]
    if rest:
        count = sum(len(brought) for brought in rest)
        packages = "1 more node package brings" if len(rest) == 1 else f"{len(rest)} more node packages bring"
        parts.append(f"{packages} the other " + ("node" if count == 1 else f"{count} nodes"))
    return (f": {'; '.join(parts)}; ComfyUI loads node packages from the custom_nodes folder on the computer it runs on, "
            "only when it starts")
