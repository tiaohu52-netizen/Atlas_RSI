"""Record the declaration a shipped pipeline passes into its own worker function."""

from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def recorded(module, name, sink):
    """Call through module.name unchanged while recording each positional request."""
    original = getattr(module, name)

    def spy(request, *args, **kwargs):
        sink.append(request)
        return original(request, *args, **kwargs)

    setattr(module, name, spy)
    try:
        yield sink
    finally:
        setattr(module, name, original)


def request_declaring(calls, key):
    """The captured request that declares key, or None when no captured call does."""
    for request in calls:
        if isinstance(request, dict) and key in request:
            return request
    return None
