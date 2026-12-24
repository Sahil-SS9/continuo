"""Issue #44: on Windows one Hermes process loaded the plugin's routes and composition_root.py from
two spellings of the same folder (one upper-case drive and folder names, one all lower-case), and an
ImageFilmCompositionError the route normally catches ended a request as a bare 500.

Mechanism (read, not run live): Hermes' plugin host keeps one FastAPI app per dashboard API path STRING
(hermes_cli/plugin_host_child.py op_asgi, ``asgi_apps[str(api_path)]``), so the same plugin_api.py reached through two
spellings of one folder is executed twice in one process. Each execution loads studio_core afresh under its fixed
package name and replaces the earlier tree in sys.modules. The first load's routes catch the class they bound at load
time (_ImageFilmCompositionError), but its root was resolved at call time from sys.modules: the second load's module,
whose ImageFilmCompositionError is another class.

Reproduced here in a fresh interpreter (no earlier import of this pytest process interferes): plugin_api.py loaded the
way the Hermes host loads it, twice, through the path as it is and through its lower-cased spelling (the same file on a
case-insensitive file system), then the first load's own module-state boundary (the one /projects/open-recent uses)
meets an unavailable Image root.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import pytest

from tests.backend.helpers import repository_root

ROOT = repository_root()
API = ROOT / "backend" / "film-suite" / "dashboard" / "plugin_api.py"

_TWICE = """
    import importlib.util, json, os, sys
    from pathlib import Path
    from unittest import mock
    sys.path.insert(0, os.getcwd())
    from tests.backend.helpers import add_hermes_agent_to_sys_path, own_name
    add_hermes_agent_to_sys_path()
    spellings = [sys.argv[1], sys.argv[2]]
    assert spellings[0] != spellings[1] and os.path.samefile(*spellings), spellings
    loads = []
    for path in spellings:  # as hermes_cli/plugin_host_child.py op_asgi loads a dashboard api: one name, path-keyed
        name = "hermes_dashboard_plugin_film-suite"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        loads.append(module)
    first, second = loads
    current = sys.modules[own_name("film_suite_studio_core") + ".image_core.composition_root"]
    facts = {"first_bound_is_current": first._image_film_composition_module is current,
             "second_bound_is_current": second._image_film_composition_module is current,
             "classes_differ": first._ImageFilmCompositionError is not second._ImageFilmCompositionError}
    patches = [mock.patch.object(m, "_stable_active_profile_snapshot", return_value=None)
               for m in {id(x): x for x in (first._image_film_composition_module, second._image_film_composition_module, current)}.values()]
    for patch in patches:
        patch.start()
    for label, module in (("first", first), ("second", second)):
        try:
            root, state = module._module_root_or_state()
            facts[label] = {"raised": None, "root": root is not None, "state": state}
        except Exception as exc:
            facts[label] = {"raised": type(exc).__name__, "caught_class": type(exc) is module._ImageFilmCompositionError}
    print(json.dumps(facts, sort_keys=True))
"""


@pytest.mark.skipif(os.name != "nt", reason="two spellings of one path need a case-insensitive file system")
def test_a_plugin_loaded_twice_through_two_spellings_keeps_catching_its_image_root_failures():
    lowered = str(API).lower()
    assert lowered != str(API) and os.path.samefile(lowered, API)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(_TWICE), str(API), lowered], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    facts = json.loads(done.stdout.strip().splitlines()[-1])
    assert facts["classes_differ"] and facts["second_bound_is_current"] and not facts["first_bound_is_current"], facts
    unavailable = {"image": {"state": "unavailable", "code": "image_film_unavailable", "message": "Image and Film state is unavailable"}}
    for label in ("first", "second"):
        assert facts[label] == {"raised": None, "root": False, "state": unavailable}, facts
