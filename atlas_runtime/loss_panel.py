"""Paired log-loss contrasts across documents and materials."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from statistics import fmean
from atlas_runtime.contract.generated import schema_id
from .forward_projections.categorical_log_scores import output_schema as PANEL_SCHEMA

CONTRAST_SCHEMA = schema_id("material_loss_contrast")


def compare(panel, parent, alternative):
    if panel.get("schema") != PANEL_SCHEMA or parent == alternative:
        raise ValueError("select two distinct predictors measured on one log-loss panel")
    values = defaultdict(lambda: defaultdict(list))
    assigned = {}
    for observation in panel["observations"]:
        document, material = observation["document"], observation["material"]
        if not all(isinstance(x, str) and x for x in (document, material)):
            raise ValueError("each observation needs a document and material")
        if assigned.setdefault(document, material) != material:
            raise ValueError("a document belongs to multiple materials")
        losses = observation["losses"]
        a, b = losses[parent], losses[alternative]
        if not all(isinstance(x, (float,int)) and not isinstance(x,bool) and math.isfinite(x) and x >= 0 for x in (a,b)):
            raise ValueError("log losses must be finite and nonnegative")
        values[material][document].append(b-a)
    if not values:
        raise ValueError("the panel contains no observations")
    means = {material:{doc:fmean(rows) for doc,rows in docs.items()} for material,docs in values.items()}
    return {"schema": CONTRAST_SCHEMA, "parent": parent, "alternative": alternative,
            "unit": "nats", "aggregation": "mean per document, then equal document weights within material",
            "panel_sha256": sha256(json.dumps(panel,sort_keys=True,allow_nan=False,ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
            "document_changes":means, "changes":{material:fmean(docs.values()) for material,docs in means.items()}}
