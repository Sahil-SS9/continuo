import gc
import weakref

from tests.backend.helpers import load_repository_plugin_api


def test_a_loaded_api_is_frozen_but_new_cycles_are_collected():
    load_repository_plugin_api()  # Warm shared imports before measuring one copy.
    before = gc.get_freeze_count()
    api = load_repository_plugin_api()
    assert gc.get_freeze_count() - before >= 50_000
    assert gc.is_tracked(api.router)
    assert not any(obj is api.router for obj in gc.get_objects())

    class Cycle:
        pass

    cycle = Cycle()
    cycle.link = cycle
    ref = weakref.ref(cycle)
    del cycle
    assert gc.isenabled()
    gc.collect()
    assert ref() is None
    assert not any(obj is api.router for obj in gc.get_objects())
