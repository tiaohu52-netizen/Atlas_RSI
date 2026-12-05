"""First-class executable fictional models, symbolic operators, and epistemic certification.

The self-description of this package is not in this docstring. It is in the registry:
atlas_runtime/data/fictional_models.json, read through atlas_runtime.specimens.registry.

    from atlas_runtime.specimens import registry
    registry.describe()             # every fictional-model object, structured
    registry.describe(role="F3")    # only the calibration standards
    registry.self_check()           # completeness and consistency census

This docstring used to carry a prose list of about twenty groups of module names. That
list was a second, hand-maintained copy of the truth -- which is exactly why the system
could not describe itself: prose cannot answer "what does each object do, and what must
it never be used for", and it rots the moment a module is added. The registry is now the
only authoritative list; this docstring says where to find it.

Submodules are imported lazily by callers so pure-symbolic components remain usable
without optional tensor/model packages installed.
"""

from __future__ import annotations

_LAZY = ("registry", "describe", "self_check", "entries", "entry")


def __getattr__(name):
    if name in _LAZY:
        import importlib

        module = importlib.import_module(".registry", __name__)
        if name == "registry":
            return module
        return getattr(module, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


__all__ = ["registry", "describe", "self_check", "entries", "entry"]
