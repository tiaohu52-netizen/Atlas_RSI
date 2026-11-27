"""Original comparison panel and sealed-edge provenance for one resident edit campaign."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def edge_keys(panel):
    return {digest((prefix, token)) for prefix, tokens in panel.edges.items() for token in tokens}


@dataclass
class Campaign:
    name: str
    origin: int
    panel_digest: str
    baseline: dict | None = None
    exposed: set = field(default_factory=set)
    opened_audit: set = field(default_factory=set)

    @classmethod
    def resume(cls, live, raw, study):
        if study.lineage is None:
            return None
        # Fit can adapt; identity, order, target and weights of the comparison panel must not.
        validation = [{**c.descriptor(), "prefix": c.prefix, "accepted": c.paths,
                       "reference_weights": c.reference} for c in study.panels["validation"].cases]
        key = digest({"source": raw["source"], "references": study.references, "validation": validation,
                      "regions": study.regions, "policy": study.policy})
        campaign = live._cooperative_campaign
        if campaign is None or campaign.name != study.lineage:
            if study.origin_revision != live.revision:
                raise ValueError("cannot resume an unknown lineage at a later model revision")
            campaign = cls(study.lineage, live.revision, key)
        elif campaign.origin != study.origin_revision or key != campaign.panel_digest:
            raise ValueError("lineage origin, validation panel, policy or allowed coordinates changed")
        if campaign.baseline is None and live.revision != campaign.origin:
            raise ValueError("lineage has no adopted measurement at its declared original revision")
        learned = edge_keys(study.panels["fit"]) | edge_keys(study.panels["validation"])
        sealed = edge_keys(study.panels["audit"])
        if learned & campaign.opened_audit:
            raise ValueError("lineage would use a previously opened audit edge for fit or validation")
        if sealed & (campaign.opened_audit | campaign.exposed):
            raise ValueError("lineage audit contains an already exposed teacher-forced edge")
        # Mark before access, including a model or native callback that fails part way.
        campaign.exposed.update(learned)
        live._cooperative_campaign = campaign
        return campaign

    def open_audit(self, panel):
        self.opened_audit.update(edge_keys(panel))
