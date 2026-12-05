"""Shared contracts for open Atlas computation providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Protocol, Tuple

FAMILIES = ("nonlinear", "unstructured", "structural")
EVIDENCE_LEVELS = ("P0", "P1", "P2", "P3", "P4")
RESULT_STATUSES = ("ready", "needs_input", "needs_backend", "undetermined", "error")


@dataclass(frozen=True)
class ProviderManifest:
    id: str
    version: str
    family: str
    capabilities: Tuple[str, ...]
    input_schemas: Tuple[str, ...]
    output_schema: str
    evidence_level: str
    deterministic: bool
    read_only: bool
    authority: str
    resources: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("provider id must be nonempty")
        if not self.version.strip():
            raise ValueError("provider version must be nonempty")
        if self.family not in FAMILIES:
            raise ValueError(f"unknown provider family {self.family!r}")
        if not self.capabilities or any(not item.strip() for item in self.capabilities):
            raise ValueError("provider capabilities must be nonempty names")
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("provider capabilities must be unique")
        if any(not item.strip() for item in self.input_schemas):
            raise ValueError("input schema identities must be nonempty")
        if not self.output_schema.strip():
            raise ValueError("output schema identity must be nonempty")
        if self.evidence_level not in EVIDENCE_LEVELS:
            raise ValueError(f"unknown evidence level {self.evidence_level!r}")
        if not self.authority.strip():
            raise ValueError("provider authority must be explicit")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "version": self.version,
            "family": self.family,
            "capabilities": list(self.capabilities),
            "input_schemas": list(self.input_schemas),
            "output_schema": self.output_schema,
            "evidence_level": self.evidence_level,
            "deterministic": self.deterministic,
            "read_only": self.read_only,
            "authority": self.authority,
            "resources": dict(self.resources),
            "description": self.description,
        }


@dataclass(frozen=True)
class ComputeRequest:
    id: str
    capability: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    params: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("request id must be nonempty")
        if not self.capability.strip():
            raise ValueError("request capability must be nonempty")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "capability": self.capability,
            "inputs": dict(self.inputs),
            "params": dict(self.params),
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class ComputeResult:
    request_id: str
    provider_id: str
    capability: str
    status: str
    value: Any = None
    evidence_level: str = "P0"
    provenance: Mapping[str, Any] = field(default_factory=dict)
    issues: Tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not self.request_id.strip() or not self.provider_id.strip() or not self.capability.strip():
            raise ValueError("result identity fields must be nonempty")
        if self.status not in RESULT_STATUSES:
            raise ValueError(f"unknown result status {self.status!r}")
        if self.evidence_level not in EVIDENCE_LEVELS:
            raise ValueError(f"unknown evidence level {self.evidence_level!r}")
        if self.status == "ready" and self.value is None:
            raise ValueError("ready results require a value")
        if self.status != "ready" and self.value is not None:
            raise ValueError("non-ready results must not carry a value")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "provider_id": self.provider_id,
            "capability": self.capability,
            "status": self.status,
            "value": self.value,
            "evidence_level": self.evidence_level,
            "provenance": dict(self.provenance),
            "issues": [dict(item) for item in self.issues],
        }


class ComputeProvider(Protocol):
    manifest: ProviderManifest

    def invoke(self, request: ComputeRequest) -> ComputeResult:
        """Execute one declared capability without hiding failure."""
