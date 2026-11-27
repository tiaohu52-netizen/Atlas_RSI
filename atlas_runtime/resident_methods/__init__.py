"""Resolve bundled and installed methods on the native resident research surface."""

from importlib import import_module
from importlib.util import find_spec
from functools import partial

from ..extensions import installed


def _call_installed(entry, live, study):
    return entry.load()(live, study)


def resolve(name):
    if not isinstance(name, str) or not name:
        raise ValueError("resident research requires a named method")
    entry = installed("atlas.resident_research").get(name)
    module = f"{__name__}.{name}"
    bundled = name.isidentifier() and not name.startswith("_") and find_spec(module) is not None
    if bundled and entry is not None:
        raise ValueError(f"resident research method {name!r} is already bundled")
    if bundled:
        method = import_module(module)
        return method.run, getattr(method, "read_only", False) is True
    if entry is not None:
        return partial(_call_installed, entry), False
    raise NotImplementedError(f"needs_backend: install a resident research method for {name!r}")
