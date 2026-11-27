"""Compatibility imports for callers of the original grouped-KV producer package."""

from importlib import import_module
import sys

for _name in ("layout", "snapshot_io", "construct", "experiment", "preregister", "observe"):
    _module = import_module(f"atlas_runtime.specimens.hf_kv_twins.{_name}")
    globals()[_name] = _module
    sys.modules[f"{__name__}.{_name}"] = _module
