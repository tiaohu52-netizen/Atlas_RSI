"""Resolve physical write regions and perform byte-verified, scoped transactions."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .cooperative_study import fields, integer, interval, items, text
from .parameter_edit import ParameterEditRestoreError, _digest


@dataclass(frozen=True)
class Region:
    id: str
    parameter: str
    module: Any  # resolve_rectangles verifies the concrete affine operator.
    rows: tuple[int, int]
    cols: tuple[int, int]

    @property
    def view(self):
        return self.module.weight[slice(*self.rows), slice(*self.cols)]

    def descriptor(self):
        return {"id": self.id, "parameter": self.parameter, "rows": list(self.rows), "cols": list(self.cols)}


def _storage(tensor):
    import torch

    if tensor.layout == torch.strided and not tensor.is_meta and tensor.numel():
        return (tensor.device, tensor.untyped_storage().data_ptr())
    return None


def resolve_regions(model, study):
    return resolve_rectangles(model, study.regions, study.budget["max_elements"])


def resolve_rectangles(model, specs, max_elements):
    import torch

    integer(max_elements, 1, "max_elements")
    modules = dict(model.named_modules(remove_duplicate=False))
    aliases = {}
    for iterator in (model.named_parameters, model.named_buffers):
        for name, tensor in iterator(remove_duplicate=False):
            key = _storage(tensor)
            if key is not None:
                aliases.setdefault(key, []).append(name)
    regions = {}
    elements = 0
    for spec in items(specs, "regions"):
        fields(spec, ("id", "parameter", "rows", "cols"), "region")
        name = text(spec["id"], "region.id")
        path = text(spec["parameter"], "region.parameter")
        owner, _, attr = path.rpartition(".")
        module = modules.get(owner)
        # Fusing a local delta with the forward only has known semantics on this affine operator.
        if (attr != "weight" or type(module) is not torch.nn.Linear or
                "forward" in module.__dict__ or type(module.weight) is not torch.nn.Parameter):
            raise NotImplementedError(f"needs_backend: {path} requires a plain torch.nn.Linear weight")
        w = module.weight
        if w.ndim != 2 or not w.is_floating_point() or not w.is_contiguous() or w.is_meta:
            raise NotImplementedError(f"needs_backend: {path} requires a materialized contiguous floating matrix")
        if aliases.get(_storage(w)) != [path]:
            raise NotImplementedError(f"needs_backend: tied or aliased storage at {path}: {aliases.get(_storage(w))}")
        rows, cols = interval(spec["rows"], "rows"), interval(spec["cols"], "cols")
        if rows[1] > w.shape[0] or cols[1] > w.shape[1]:
            raise ValueError(f"{name}: region outside parameter shape {list(w.shape)}")
        if name in regions:
            raise ValueError(f"duplicate region id {name}")
        for prev in regions.values():
            if (prev.parameter == path and rows[0] < prev.rows[1] and prev.rows[0] < rows[1]
                    and cols[0] < prev.cols[1] and prev.cols[0] < cols[1]):
                raise ValueError(f"overlapping regions: {prev.id} and {name}")
        elements += (rows[1] - rows[0]) * (cols[1] - cols[0])
        if elements > max_elements:
            raise ValueError(f"study requires {elements}, exceeding max_elements={max_elements}")
        regions[name] = Region(name, path, module, rows, cols)
    return regions


@dataclass
class Replacement:
    region: Region
    before_digest: str
    after: Any  # Materialized tensor in the destination's actual dtype.
    after_digest: str

    def receipt(self):
        return {**self.region.descriptor(), "op": "low_rank", "before_digest": self.before_digest,
                "after_digest": self.after_digest, "dtype": str(self.after.dtype),
                "numel": self.after.numel()}


def materialize(region, terms, scale, parent_digest):
    """Round the low-rank sum once to the storage precision before a real candidate forward."""
    import torch

    with torch.no_grad():
        target = region.view.detach()
        if scale == 0 or not terms:
            if not torch.isfinite(target).all().item():
                raise ValueError(f"nonfinite parent block in {region.parameter}")
            return Replacement(region, parent_digest, target.clone(), parent_digest)
        working = torch.float64 if target.dtype == torch.float64 else torch.float32
        after = target.to(dtype=working, copy=True)
        for term in terms:
            u = torch.as_tensor(term["u"], device=target.device, dtype=working)
            v = torch.as_tensor(term["v"], device=target.device, dtype=working)
            if u.shape != (target.shape[0],) or v.shape != (target.shape[1],):
                raise ValueError("Rust direction factors do not match the addressed rectangle")
            after.addr_(u, v, alpha=scale * term["coefficient"])
        after = after.to(target.dtype)
        if not torch.isfinite(after).all().item():
            raise ValueError(f"nonfinite change in {region.parameter}")
        return Replacement(region, parent_digest, after, _digest(after))


@contextmanager
def transaction(patches, commit=False):
    """Restores original stored bytes after a trial or any partial/unverified write."""
    import torch

    backups = []
    with torch.no_grad():
        for patch in patches:
            if _digest(patch.region.view) != patch.before_digest:
                raise ValueError(f"parent bytes changed in {patch.region.parameter}")
            if _digest(patch.after) != patch.after_digest:
                raise ValueError(f"candidate bytes changed in {patch.region.parameter}")
        completed = False
        try:
            for patch in patches:
                target = patch.region.view
                backups.append((patch, target.detach().clone()))
                target.copy_(patch.after)
                if _digest(target) != patch.after_digest:
                    raise ValueError(f"candidate storage verification failed for {patch.region.parameter}")
            yield
            completed = True
        finally:
            if not (completed and commit):
                errors = []
                for patch, saved in reversed(backups):
                    try:
                        target = patch.region.view
                        target.copy_(saved)
                        if _digest(target) != patch.before_digest:
                            raise RuntimeError("restored bytes do not match")
                    except BaseException as exc:
                        errors.append(f"{patch.region.parameter}: {exc}")
                if errors:
                    raise ParameterEditRestoreError("could not restore resident parent: " + ", ".join(errors))
