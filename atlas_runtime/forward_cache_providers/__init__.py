"""Discover providers able to attest the purity of a loaded forward."""

from functools import cache
from importlib import import_module
from pkgutil import iter_modules

from ..extensions import installed


ENTRY_GROUP = "atlas.forward_cache_providers"


@cache
def _bundled():
    names = sorted(entry.name for entry in iter_modules(__path__) if not entry.name.startswith("_"))
    return tuple((f"builtin:{name}", import_module(f"{__name__}.{name}").prepare) for name in names)


def bind_bundled(loaded, *, device):
    """Bind stock providers before edits can replace the loaded forward surface."""
    bindings = []
    for name, prepare in _bundled():
        declaration = prepare(loaded, device=device)
        if declaration is not None:
            bindings.append((name, declaration))
    return tuple(bindings)


def installed_declarations(loaded, *, device):
    """Installed factories own qualification against the current loaded model."""
    for name, entry in sorted(installed(ENTRY_GROUP).items()):
        declaration = entry.load()(loaded, device=device)
        if declaration is not None:
            yield f"installed:{name}", declaration
