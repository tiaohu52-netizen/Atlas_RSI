"""Read instance-owned fields, including slots, without assuming a cache implementation."""
from collections.abc import Mapping
from inspect import isroutine


def cache_members(value):
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (tuple, list)):
        return dict(enumerate(value))
    if isinstance(value, type) or isroutine(value):
        return None
    fields = dict(vars(value)) if hasattr(value, "__dict__") else {}
    has_slots = False
    for cls in type(value).__mro__:
        slots = vars(cls).get("__slots__", ())
        for name in ([slots] if isinstance(slots, str) else slots):
            has_slots = True
            if name.startswith("__") and not name.endswith("__"):
                name = "_" + cls.__name__.lstrip("_") + name
            if name not in ("__dict__", "__weakref__") and hasattr(value, name):
                fields[name] = getattr(value, name)
    return fields if fields or has_slots or hasattr(value, "__dict__") else None
