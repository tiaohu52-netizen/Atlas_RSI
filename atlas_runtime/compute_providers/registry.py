"""Discovery and fail-closed resolution for open computation providers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from atlas_runtime.extensions import installed

from .contract import ComputeProvider, ComputeRequest, ComputeResult, ProviderManifest

ENTRY_POINTS = "atlas.compute_providers"


@dataclass(frozen=True)
class ProviderResolution:
    status: str
    provider: Optional[ComputeProvider] = None
    candidates: Tuple[str, ...] = ()
    reason: str = ""


def version_compatible(consumer: str, provider: str) -> bool:
    """Same-major providers with an equal or newer minor satisfy the consumer."""
    def parts(value: str) -> Optional[Tuple[int, int]]:
        fields = value.split(".")
        if len(fields) < 2:
            return None
        try:
            return int(fields[0]), int(fields[1])
        except ValueError:
            return None

    left = parts(consumer)
    right = parts(provider)
    if left is None or right is None:
        return False
    return left[0] == right[0] and left[1] <= right[1]


class ProviderRegistry:
    def __init__(self, providers: Iterable[ComputeProvider] = ()) -> None:
        self._providers: List[ComputeProvider] = list(providers)

    def _entry_point_providers(self) -> Tuple[List[ComputeProvider], List[Dict[str, str]]]:
        loaded: List[ComputeProvider] = []
        unavailable: List[Dict[str, str]] = []
        for name, entry in sorted(installed(ENTRY_POINTS).items()):
            try:
                provider = entry.load()
            except Exception as exc:  # discovery must preserve environment faults
                unavailable.append({"name": name, "status": "unavailable", "reason": str(exc)})
                continue
            if not isinstance(getattr(provider, "manifest", None), ProviderManifest):
                unavailable.append({"name": name, "status": "unavailable",
                                    "reason": "entry point does not export a ProviderManifest"})
                continue
            loaded.append(provider)
        return loaded, unavailable

    def inventory(self) -> List[Dict[str, Any]]:
        external, unavailable = self._entry_point_providers()
        rows: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for provider in [*self._providers, *external]:
            manifest = provider.manifest
            if manifest.id in seen:
                raise ValueError(f"duplicate compute provider id {manifest.id!r}")
            seen.add(manifest.id)
            rows.append({"status": "ready", **manifest.to_dict()})
        rows.extend(unavailable)
        return sorted(rows, key=lambda row: (row.get("id", row.get("name", "")), row["status"]))

    def resolve(self, capability: str, version: str = "1.0", family: str | None = None) -> ProviderResolution:
        external, unavailable = self._entry_point_providers()
        candidates: List[ComputeProvider] = []
        for provider in [*self._providers, *external]:
            manifest = provider.manifest
            if capability not in manifest.capabilities:
                continue
            if family is not None and manifest.family != family:
                continue
            if not version_compatible(version, manifest.version):
                continue
            candidates.append(provider)
        if len(candidates) == 1:
            return ProviderResolution("resolved", provider=candidates[0],
                                      candidates=(candidates[0].manifest.id,))
        if len(candidates) > 1:
            return ProviderResolution("ambiguous",
                                      candidates=tuple(item.manifest.id for item in candidates),
                                      reason="multiple compatible providers declare this capability")
        if unavailable:
            return ProviderResolution("unavailable", reason="; ".join(
                f"{item['name']}: {item['reason']}" for item in unavailable))
        return ProviderResolution("missing", reason="no available provider declares this capability")

    def invoke(self, request: ComputeRequest, version: str = "1.0",
               family: str | None = None) -> ComputeResult:
        resolution = self.resolve(request.capability, version=version, family=family)
        if resolution.status != "resolved" or resolution.provider is None:
            return ComputeResult(
                request_id=request.id,
                provider_id="<unresolved>",
                capability=request.capability,
                status="needs_backend",
                evidence_level="P4",
                provenance={"request": request.to_dict(), "resolution": resolution.status},
                issues=({"kind": resolution.status, "message": resolution.reason},),
            )
        provider = resolution.provider
        try:
            result = provider.invoke(request)
        except ImportError as exc:
            return ComputeResult(
                request_id=request.id,
                provider_id=provider.manifest.id,
                capability=request.capability,
                status="needs_backend",
                evidence_level="P4",
                provenance={"request": request.to_dict(), "provider": provider.manifest.to_dict()},
                issues=({"kind": "missing_dependency", "message": str(exc)},),
            )
        except Exception as exc:
            return ComputeResult(
                request_id=request.id,
                provider_id=provider.manifest.id,
                capability=request.capability,
                status="error",
                evidence_level="P4",
                provenance={"request": request.to_dict(), "provider": provider.manifest.to_dict()},
                issues=({"kind": "provider_failure", "message": str(exc)},),
            )
        if not isinstance(result, ComputeResult):
            raise TypeError("compute provider must return ComputeResult")
        if (result.request_id != request.id or result.provider_id != provider.manifest.id
                or result.capability != request.capability):
            raise ValueError("compute provider returned a mismatched result identity")
        return result


_default_registry: ProviderRegistry | None = None


def default_registry() -> ProviderRegistry:
    global _default_registry
    if _default_registry is None:
        from .builtin import builtin_providers

        _default_registry = ProviderRegistry(builtin_providers())
    return _default_registry


def inventory() -> List[Dict[str, Any]]:
    return default_registry().inventory()


def resolve(capability: str, version: str = "1.0", family: str | None = None) -> ProviderResolution:
    return default_registry().resolve(capability, version=version, family=family)


def invoke(request: ComputeRequest, version: str = "1.0", family: str | None = None) -> ComputeResult:
    return default_registry().invoke(request, version=version, family=family)
