"""Lane w39-env item 2: every child process of the plugin is started with the minimal environment.

Structural: an AST pass over ``backend/film-suite/**/*.py`` fails when a process is started without ``env=``, with the
backend's environment (``os.environ``, a copy, a dict built from it) or by a door that has no ``env`` at all
(``os.system``, ``os.popen``, ``os.startfile``, ``os.spawn*``, ``os.exec*``, ``subprocess.getoutput``).  ``env=`` must be
the answer of ``child_env`` / ``engine_env`` (dashboard/engine_process), given directly or through a local name that
is only ever assigned such an answer.  The detector is tested on planted source first.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "backend" / "film-suite"
HELPER = "dashboard/engine_process/__init__.py"
STARTERS = {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"}
NO_ENV_DOORS = {"getoutput", "getstatusoutput"}
ASYNC_STARTERS = {"create_subprocess_exec", "create_subprocess_shell"}
OS_DOORS = {"system", "popen", "startfile", "posix_spawn", "posix_spawnp", "fork", "forkpty"}
ENV_MAKERS = {"child_env", "_child_env", "engine_env"}


def _os_door(name: str) -> bool:
    return name in OS_DOORS or name.startswith("spawn") or (name.startswith("exec") and name != "execfile")


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id, *reversed(parts)])
    return None


class _Scan(ast.NodeVisitor):
    def __init__(self) -> None:
        # local name -> subprocess | asyncio | asyncio.subprocess | os.  The three names count without an import too:
        # the route area files (routes/**/_1.py) run in plugin_api's namespace and import nothing themselves.
        self.modules: dict[str, str] = {"subprocess": "subprocess", "asyncio": "asyncio", "os": "os"}
        self.direct: dict[str, str] = {}    # local name -> "subprocess.run" ...
        self.findings: list[tuple[int, str]] = []
        self.sites = 0
        self._scopes: list[ast.AST] = []
        self._callee_ids: set[int] = set()
        self._annotations: set[int] = set()

    # --- imports -------------------------------------------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name in {"subprocess", "asyncio", "os", "asyncio.subprocess"}:
                self.modules[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            local = alias.asname or alias.name
            if node.module == "subprocess" and alias.name in STARTERS:
                self.direct[local] = f"subprocess.{alias.name}"
            elif node.module in {"asyncio", "asyncio.subprocess"} and alias.name in ASYNC_STARTERS:
                self.direct[local] = f"asyncio.{alias.name}"
            elif node.module == "asyncio" and alias.name == "subprocess":
                self.modules[local] = "asyncio.subprocess"
            elif node.module == "os" and _os_door(alias.name):
                self.direct[local] = f"os.{alias.name}"

    # --- which starter a callee is -------------------------------------------------------------------------------
    def _starter(self, func: ast.AST) -> str | None:
        if isinstance(func, ast.Name):
            return self.direct.get(func.id)
        dotted = _dotted(func)
        if dotted is None or "." not in dotted:
            return None
        head, _, name = dotted.rpartition(".")
        module = self.modules.get(head.split(".")[0])
        if module is None:
            return None
        full = module + head[len(head.split(".")[0]):]
        if full == "subprocess" and name in STARTERS:
            return f"subprocess.{name}"
        if full in {"asyncio", "asyncio.subprocess"} and name in ASYNC_STARTERS:
            return f"asyncio.{name}"
        if full == "os" and _os_door(name):
            return f"os.{name}"
        return None

    # --- scopes ----------------------------------------------------------------------------------------------------
    def _scoped(self, node: ast.AST) -> None:
        self._scopes.append(node)
        self.generic_visit(node)
        self._scopes.pop()

    def _function(self, node: ast.AST) -> None:
        # Annotations are never evaluated here (every module has ``from __future__ import annotations``) and start nothing.
        arguments = node.args
        for argument in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg]:
            if argument is not None and argument.annotation is not None:
                self._annotations.update(id(n) for n in ast.walk(argument.annotation))
        if getattr(node, "returns", None) is not None:
            self._annotations.update(id(n) for n in ast.walk(node.returns))
        self._scoped(node)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _function

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._annotations.update(id(n) for n in ast.walk(node.annotation))
        self.generic_visit(node)

    def _assigned_values(self, name: str) -> list[ast.AST] | None:
        """Every value bound to ``name`` in the enclosing function (None: a binding this pass cannot read)."""
        scope = self._scopes[-1] if self._scopes else None
        if scope is None:
            return None
        values: list[ast.AST] = []
        arguments = scope.args
        if name in {a.arg for a in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg] if a}:
            return None
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                values.append(node.value)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name and node.value is not None:
                values.append(node.value)
            elif isinstance(node, (ast.AugAssign, ast.NamedExpr)) and isinstance(node.target, ast.Name) and node.target.id == name:
                return None
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.comprehension, ast.Global, ast.Nonlocal, ast.Tuple, ast.List)) and isinstance(getattr(node, "ctx", ast.Store()), ast.Store):
                if any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store) for n in ast.walk(node)) or name in getattr(node, "names", ()):
                    return None
        return values

    def _env_problem(self, value: ast.AST) -> str | None:
        if any(_dotted(n) in {"os.environ", "environ"} or (isinstance(n, ast.Attribute) and n.attr == "environ") for n in ast.walk(value)):
            return "env= is built from os.environ"
        if isinstance(value, ast.Call) and (_dotted(value.func) or "").rpartition(".")[2] in ENV_MAKERS:
            return None
        if isinstance(value, ast.Name):
            bound = self._assigned_values(value.id)
            if not bound:
                return f"env={value.id} is not the answer of child_env/engine_env in this function"
            for item in bound:
                problem = self._env_problem(item)
                if problem:
                    return f"env={value.id}: {problem}"
            return None
        return f"env={ast.unparse(value)} is not the answer of child_env/engine_env"

    # --- calls and loose references ---------------------------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        starter = self._starter(node.func)
        if starter is not None:
            self._callee_ids.add(id(node.func))
            self.sites += 1
            module, _, name = starter.partition(".")
            if module == "os" or name in NO_ENV_DOORS:
                self.findings.append((node.lineno, f"{starter} has no env= (inherits the backend's environment)"))
            else:
                env = [k.value for k in node.keywords if k.arg == "env"]
                if len(env) != 1:
                    self.findings.append((node.lineno, f"{starter} without env="))
                else:
                    problem = self._env_problem(env[0])
                    if problem:
                        self.findings.append((node.lineno, f"{starter}: {problem}"))
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            target, attribute = _dotted(node.args[0]), node.args[1]
            module = self.modules.get(target or "")
            if module in {"subprocess", "os", "asyncio"} and not (
                    isinstance(attribute, ast.Constant) and isinstance(attribute.value, str) and not (
                        attribute.value in STARTERS | ASYNC_STARTERS or (module == "os" and _os_door(attribute.value)))):
                self.findings.append((node.lineno, f"getattr({target}, ...) can name a process starter"))
        self.generic_visit(node)

    def _loose(self, node: ast.AST) -> None:
        if id(node) not in self._callee_ids and id(node) not in self._annotations and self._starter(node) is not None:
            self.findings.append((node.lineno, f"{self._starter(node)} is handed on as a value (its call cannot be checked)"))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._loose(node)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._loose(node)


def scan(source: str) -> tuple[list[tuple[int, str]], int]:
    """(findings, number of process starts) of one source text."""
    tree = ast.parse(source)
    scanner = _Scan()
    for node in ast.walk(tree):  # imports first, wherever they stand (a function-local ``import subprocess`` counts)
        if isinstance(node, ast.Import):
            scanner.visit_Import(node)
        elif isinstance(node, ast.ImportFrom):
            scanner.visit_ImportFrom(node)
    scanner.visit(tree)
    return sorted(scanner.findings), scanner.sites


def _package_sources() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)


# --- the detector, on planted source -------------------------------------------------------------------------------------

BAD = {
    "no env": "import subprocess\ndef f():\n    subprocess.run(['ffmpeg'])\n",
    "popen no env": "import subprocess\ndef f():\n    subprocess.Popen(['ffmpeg'], stdout=subprocess.PIPE)\n",
    "check_output": "import subprocess\ndef f():\n    return subprocess.check_output(['git', 'status'])\n",
    "check_call": "import subprocess\ndef f():\n    subprocess.check_call(['x'])\n",
    "call": "import subprocess\ndef f():\n    subprocess.call(['x'])\n",
    "whole environment": "import os, subprocess\ndef f():\n    subprocess.run(['x'], env=os.environ)\n",
    "copy": "import os, subprocess\ndef f():\n    subprocess.run(['x'], env=os.environ.copy())\n",
    "dict copy": "import os, subprocess\ndef f():\n    subprocess.run(['x'], env=dict(os.environ))\n",
    "spread": "import os, subprocess\ndef f():\n    subprocess.run(['x'], env={**os.environ, 'A': '1'})\n",
    "copy through a name": "import os, subprocess\ndef f():\n    env = dict(os.environ)\n    env['A'] = '1'\n    subprocess.run(['x'], env=env)\n",
    "filtered copy": "import os, subprocess\ndef f():\n    subprocess.run(['x'], env={k: v for k, v in os.environ.items() if k != 'A'})\n",
    "from environ import": "from os import environ\nimport subprocess\ndef f():\n    subprocess.run(['x'], env=dict(environ))\n",
    "child_env fed the environment": "import os, subprocess\ndef f():\n    subprocess.run(['x'], env=child_env(os.environ))\n",
    "env none": "import subprocess\ndef f():\n    subprocess.run(['x'], env=None)\n",
    "own dict": "import subprocess\ndef f():\n    subprocess.run(['x'], env={'PATH': '/bin'})\n",
    "name from a parameter": "import subprocess\ndef f(env):\n    subprocess.run(['x'], env=env)\n",
    "name bound twice": "import os, subprocess\ndef f(a):\n    env = child_env()\n    if a:\n        env = os.environ\n    subprocess.run(['x'], env=env)\n",
    "module level name": "import subprocess\nENV = child_env()\ndef f():\n    subprocess.run(['x'], env=ENV)\n",
    "splat only": "import subprocess\ndef f(**kw):\n    subprocess.run(['x'], **kw)\n",
    "alias": "import subprocess as sp\ndef f():\n    sp.run(['x'])\n",
    "from import": "from subprocess import run\ndef f():\n    run(['x'])\n",
    "from import as": "from subprocess import Popen as P\ndef f():\n    P(['x'])\n",
    "function-local import": "def f():\n    import subprocess\n    subprocess.run(['x'])\n",
    "asyncio exec": "import asyncio\nasync def f():\n    await asyncio.create_subprocess_exec('x')\n",
    "asyncio shell": "import asyncio\nasync def f():\n    await asyncio.create_subprocess_shell('x')\n",
    "asyncio from import": "from asyncio import create_subprocess_exec\nasync def f():\n    await create_subprocess_exec('x')\n",
    "asyncio.subprocess": "import asyncio\nasync def f():\n    await asyncio.subprocess.create_subprocess_exec('x')\n",
    "os.system": "import os\ndef f():\n    os.system('x')\n",
    "os.popen": "import os\ndef f():\n    os.popen('x')\n",
    "os.startfile": "import os\ndef f(p):\n    os.startfile(p)\n",
    "os.spawnv": "import os\ndef f():\n    os.spawnv(os.P_NOWAIT, 'x', ['x'])\n",
    "os.execv": "import os\ndef f():\n    os.execv('x', ['x'])\n",
    "getoutput": "import subprocess\ndef f():\n    subprocess.getoutput('x')\n",
    "handed on": "import subprocess\ndef f(g):\n    g(runner=subprocess.run)\n",
    "bound to a name": "import subprocess\nrun = subprocess.run\n",
    "no import in the file (route area)": "def f():\n    subprocess.run(['x'])\n",
    "annotated and started": "import subprocess\ndef f() -> subprocess.Popen:\n    return subprocess.Popen(['x'])\n",
    "getattr": "import subprocess\ndef f():\n    getattr(subprocess, 'run')(['x'])\n",
    "getattr computed": "import subprocess\ndef f(n):\n    getattr(subprocess, n)(['x'])\n",
}
GOOD = {
    "helper": "import subprocess\ndef f():\n    subprocess.run(['x'], env=child_env())\n",
    "route helper": "import subprocess\ndef f():\n    subprocess.Popen(['explorer', 'p'], env=_child_env(desktop=True))\n",
    "module helper": "import subprocess\ndef f():\n    subprocess.run(['x'], env=engine_process.engine_env({'HF_HUB_OFFLINE': '1'}))\n",
    "through a local name": "import subprocess\ndef f():\n    env = engine_process.engine_env()\n    subprocess.run(['x'], env=env)\n",
    "splat and env": "import subprocess\ndef f():\n    quiet = {'creationflags': 0}\n    subprocess.Popen(['x'], **quiet, env=child_env())\n",
    "constants are not starters": "import subprocess\ndef f():\n    return getattr(subprocess, 'CREATE_NO_WINDOW', 0), subprocess.PIPE, subprocess.TimeoutExpired\n",
    "annotation": "import subprocess\ndef f(p: subprocess.Popen) -> subprocess.CompletedProcess[str]:\n    ...\n",
    "asyncio.run is not a process": "import asyncio\ndef f(c):\n    return asyncio.run(c)\n",
    "another run": "def f(session):\n    return session.run(None, {})\n",
    "os.environ read elsewhere": "import os, subprocess\ndef f():\n    base = os.environ.get('LOCALAPPDATA')\n    subprocess.run(['x', base], env=child_env())\n",
    "asyncio with helper": "import asyncio\nasync def f():\n    await asyncio.create_subprocess_exec('x', env=child_env())\n",
}


def test_the_detector_flags_every_planted_way_to_leak_the_environment():
    missed = [name for name, source in BAD.items() if not scan(source)[0]]
    assert missed == []
    assert len(BAD) >= 35


def test_the_detector_passes_the_planted_correct_calls():
    wrong = {name: scan(source)[0] for name, source in GOOD.items() if scan(source)[0]}
    assert wrong == {}


def test_the_detector_counts_process_starts_and_names_the_line():
    findings, sites = scan("import subprocess\n\n\ndef f():\n    subprocess.run(['a'], env=child_env())\n    subprocess.run(['b'])\n")
    assert sites == 2 and findings == [(6, "subprocess.run without env=")]


# --- the package ---------------------------------------------------------------------------------------------------------

def test_every_process_the_plugin_starts_gets_the_minimal_environment():
    findings, sites = [], 0
    for path in _package_sources():
        rel = path.relative_to(PACKAGE).as_posix()
        found, count = scan(path.read_text(encoding="utf-8"))
        sites += count
        findings += [f"{rel}:{line}: {text}" for line, text in found]
    assert findings == []
    # 74 at a5576c3b (66 subprocess.run + 8 subprocess.Popen); a new start is added here on purpose, with its env.
    # 75 since w45 (CUT-207): timeline_export/render_film.py check_segment_parameters reads each segment with ffprobe.
    # 74 since w45-s19 item 3: that probe runs through resolver.probe_output (count_frames' cancellable Popen, its env
    # unchanged), so render_film's own subprocess.run is gone; no start without its env.
    # 77 with audio effects (issue #14): ffprobe + ebur128 in generation/audio_effects.py, the source-to-FLAC copy in
    # routes/audio/effects_1.py; each with its env.
    # 79 with effects automation: the preview's source window (cut_source) and the cut of its render to exactly
    # IN -> OUT, both in generation/audio_effects.py; each with its env.
    # 80 with the delay of a late sound (timeline/speech.py sound_start).
    assert sites == 80, sites


def test_only_the_helper_reads_the_whole_environment():
    """``os.environ`` as a whole (items(), copy(), dict(), ** spread, iteration) is read in one module only."""
    whole = []
    for path in _package_sources():
        rel = path.relative_to(PACKAGE).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if not (_dotted(node) in {"os.environ", "_os.environ"} or (isinstance(node, ast.Name) and node.id == "environ" and isinstance(node.ctx, ast.Load))):
                continue
            parent = parents.get(node)
            single = (isinstance(parent, ast.Attribute) and parent.attr in {"get", "setdefault", "pop"}) or (
                isinstance(parent, ast.Subscript) and parent.value is node) or (
                isinstance(parent, ast.Compare) and node in parent.comparators)
            if not single and rel != HELPER:
                whole.append(f"{rel}:{node.lineno}")
    assert whole == []


def test_the_helper_is_the_only_definition_of_the_child_environment():
    definitions = []
    for path in _package_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        definitions += [f"{path.relative_to(PACKAGE).as_posix()}:{node.name}" for node in ast.walk(tree)
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ENV_MAKERS]
    assert definitions == [f"{HELPER}:child_env", f"{HELPER}:engine_env"]
