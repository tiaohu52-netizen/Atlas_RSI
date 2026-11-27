from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from .base import Loaded
from .registry import resolve


def load_observed(spec: str, device: str = "cpu", *, specs: Iterable[Any] = (), **kwargs) -> Loaded:
    """Load a model and attach Atlas observe-only nodes before returning it."""
    adapter = resolve(spec)
    return adapter.load_with_observer(spec, device=device, specs=specs, **kwargs)
