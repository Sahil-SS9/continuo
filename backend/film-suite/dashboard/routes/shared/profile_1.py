from __future__ import annotations


def _active_hermes_home() -> Path | None:
    from hermes_constants import get_hermes_home

    value = get_hermes_home()
    return None if value is None else Path(value)


def _profile_context() -> contextvars.Context:
    """For work on a thread of its own: the caller's profile, not the authority of the request that started it. Hermes
    serves several profiles from one process, and a new thread falls back to the profile of the process."""
    context = contextvars.Context()
    setter = getattr(sys.modules.get("hermes_constants"), "set_hermes_home_override", None)
    if setter is not None:
        context.run(setter, _active_hermes_home())
    return context
