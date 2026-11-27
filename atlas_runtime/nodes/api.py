from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from .contracts import NodeSpec
from .attachment import AtlasAttachment


def observe(model, manifest: Optional[Dict[str, Any]] = None,
            specs: Optional[Iterable[NodeSpec]] = None, **kwargs) -> AtlasAttachment:
    """Create and attach a read-only Atlas observer to an existing model."""
    return AtlasAttachment(model, manifest, specs, **kwargs).attach()
