"""Reuse verified products and exact tensor selections from eligible model calls."""
from base64 import b64decode
from dataclasses import dataclass
import hashlib
from pathlib import Path

from .forward_observe_values import tensor_bytes
from .forward_projections import projection_key


def _ordered(value):
    # Dict insertion order is observable to a Python model, including inside a nested argument.
    if isinstance(value, dict):
        return ["mapping", [[key, _ordered(entry)] for key, entry in value.items()]]
    if isinstance(value, list):
        return ["list", [_ordered(entry) for entry in value]]
    return ["scalar", value]


@dataclass
class _Products:
    observation: str
    raw: str
    summary: dict
    projections: dict


def _product_keys(model_identity, frame, group, formula_context):
    from .forward_cache import cache_key
    from .forward_projections import resolve

    def key(product, identity=None):
        return cache_key(model_identity, frame, ["forward-observe/2", group["address"], product, identity])

    requested, projections = set(), {}
    for consumer in group["consumers"].values():
        requested.update(consumer["summary"])
        project = consumer["project"]
        if project is not None:
            try:
                version = getattr(resolve(project["name"]), "cache_revision", None)
            except (ImportError, ValueError, NotImplementedError, AttributeError):
                continue
            if isinstance(version, str) and version:
                serial = projection_key(project)
                projections[serial] = key("project", [serial, version])
    summaries = {}
    for name in sorted(requested):
        identity = formula_context(name)
        if identity is not None:
            summaries[name] = key("summary", [name, identity])
    return _Products(key("tensor"), key("exact values"), summaries, projections)


def _formula_context():
    from . import ir_eval, ir_fold

    signatures = None
    binary = None

    def identity(name):
        nonlocal signatures, binary
        try:
            spec = ir_fold.fold_spec(name)
            if spec.get("identity"):
                return spec
            if signatures is None:
                signatures = ir_eval.formula_signatures()
                path = Path(ir_fold.ATLAS_BIN).resolve()
                stat = path.stat()
                binary = [str(path), stat.st_size, stat.st_mtime_ns]
            digest = signatures[spec["formula"]]["digest"]
            if digest:
                return {"spec": spec, "formula_digest": digest, "native_binary": binary}
        except (KeyError, OSError, ir_fold.FoldUnavailable, ir_eval.IrEvalError):
            pass
        return None

    return identity


def _save_names(group):
    return next((consumer["name"] for consumer in group["consumers"].values()
                 if consumer["retain"] == "safetensors"), None)


def _dtype(metadata):
    import torch

    return getattr(torch, metadata["dtype"].removeprefix("torch."))


def _tensor(raw, metadata):
    import torch

    dtype = _dtype(metadata)
    tensor = torch.frombuffer(bytearray(raw), dtype=dtype) if raw else torch.empty(0, dtype=dtype)
    return tensor.reshape(metadata["shape"]).to(metadata["device"])


def _retained_bytes(group, capture, result):
    import torch

    retention = result.get("retention", {})
    if retention.get("bytes", {}).get("status") == "observed":
        return b64decode(retention["bytes"]["value"]["data_base64"])
    if retention.get("safetensors", {}).get("status") == "observed":
        return tensor_bytes(capture.saved[_save_names(group)])
    if retention.get("values", {}).get("status") == "observed":
        tensor = torch.tensor(retention["values"]["value"], dtype=_dtype(result)).reshape(result["shape"])
        return tensor_bytes(tensor)
    return None


class ObservationCache:
    def __init__(self, request, loaded, device, args, kwargs, groups):
        self.cache = None
        self.keys = {}
        self.hits = set()
        self.replayed = set()
        self.seen = set()
        self.product_hits = {}
        self.writes = 0
        self.status = "disabled"
        self.reason = None
        self.read_only = False
        self.execution_contract = None
        if "cache" not in request:
            return
        config = request["cache"]
        if not isinstance(config, dict) or config.keys() - {"root", "max_bytes", "read_only", "execution_contract"} or (
                not isinstance(config.get("root"), str) or not config["root"]):
            raise ValueError("cache requires its own root path and an optional max_bytes budget")
        self.read_only = config.get("read_only", False)
        if type(self.read_only) is not bool:
            raise ValueError("cache.read_only must be boolean")
        from .forward_cache import DEFAULT_MAX_BYTES, ForwardCache, forward_identity
        from .forward_cache_identity import validate_execution_contract

        declaration = validate_execution_contract(config["execution_contract"]) if "execution_contract" in config else None
        cache = ForwardCache(config["root"], max_bytes=config.get("max_bytes", DEFAULT_MAX_BYTES))
        if not cache.max_bytes:
            return
        if any(key in kwargs for key in ("past_key_values", "past_key_value")):
            self.status, self.reason = "ineligible", "explicit past cache input"
            return
        identity = forward_identity(loaded, device=device, execution_contract=declaration)
        if identity is None:
            self.status, self.reason = "ineligible", "no compatible pure forward contract and execution identity"
            return
        self.cache = cache
        self.status = "miss"
        self.execution_contract = identity["contract"]
        formula_context = _formula_context()
        frame = _ordered([args, kwargs])
        for group in groups:
            self.keys[group["id"]] = _product_keys(identity, frame, group, formula_context)

    def _lookup(self, key):
        record = self.cache.lookup(key)
        if record is not None:
            self.seen.add(key)
        return record

    def _products(self, keys):
        record = self._lookup(keys.observation)
        if record is None:
            return None
        value, _ = record
        for kind, fields in (("summary", keys.summary), ("projections", keys.projections)):
            for name, key in fields.items():
                hit = self._lookup(key)
                if hit is not None:
                    value.setdefault(kind, {})[name] = hit[0]
        return value

    def _retained(self, keys, metadata):
        hit = self._lookup(keys.raw)
        if hit is not None and hit[0]["blob"] in hit[1]:
            try:
                return _tensor(hit[1][hit[0]["blob"]], metadata)
            except (RuntimeError, TypeError, ValueError, AttributeError):
                self.seen.discard(keys.raw)
        return None

    def lookup(self, groups, capture):
        if self.cache is None:
            return groups
        proposals = {}
        retained_groups = set()
        for group in groups:
            ident = group["id"]
            keys = self.keys[ident]
            consumers = group["consumers"].values()
            retain = any(consumer["retain"] for consumer in consumers)
            if retain:
                retained_groups.add(ident)
            cached = self._products(keys)
            if cached is None:
                continue
            missing_summaries = {name for consumer in consumers for name in consumer["summary"]} - cached.get("summary", {}).keys()
            missing_projects = {projection_key(consumer["project"]) for consumer in consumers if consumer["project"]} - cached.get("projections", {}).keys()
            self.product_hits[ident] = {"summary": set(cached.get("summary", {})), "projections": set(cached.get("projections", {}))}
            capture.results[ident] = cached
            if not (retain or missing_summaries or missing_projects):
                self.hits.add(ident)
            elif missing_summaries <= keys.summary.keys() and missing_projects <= keys.projections.keys():
                tensor = self._retained(keys, cached)
                if tensor is not None:
                    proposals[ident] = tensor
        # Retention is admitted in observed hook order when it can exceed the budget.
        # Reconstruct the complete set only when every requested retention fits from cached payloads.
        stable_budget = retained_groups <= proposals.keys() and sum(
            capture.results[ident]["selection_bytes"] for ident in retained_groups) <= capture.budget
        cold = []
        for group in groups:
            ident = group["id"]
            if ident in self.hits:
                continue
            if ident in proposals and (stable_budget or ident not in retained_groups):
                capture.results[ident] = capture.consume(group, proposals.pop(ident))
                self.hits.add(ident)
                self.replayed.add(ident)
            else:
                cold.append(group)
        if self.hits or self.product_hits:
            self.status = "partial" if cold else "hit"
        return cold

    def _remember(self, key, value, blobs):
        if key in self.seen:
            return False
        if self.cache.remember(key, value, blobs):
            self.seen.add(key)
            return True
        return False

    def remember(self, group, capture):
        if self.read_only:
            return
        ident = group["id"]
        if ident not in self.keys:
            return
        value = capture.results.get(ident)
        if not value or value["status"] != "observed":
            return
        keys = self.keys[ident]
        saved = {k: v for k, v in value.items() if k not in {"summary", "retention", "projections"}}
        wrote = self._remember(keys.observation, saved, {})
        for section, entries in (("summary", keys.summary), ("projections", keys.projections)):
            for name, product in value.get(section, {}).items():
                if name in entries and product["status"] == "observed":
                    wrote |= self._remember(entries[name], product, {})
        if keys.raw not in self.seen and "retention" in value:
            try:
                raw = _retained_bytes(group, capture, value)
            except (RuntimeError, NotImplementedError, TypeError, ValueError):
                raw = None
            if raw is not None:
                digest = "sha256:" + hashlib.sha256(raw).hexdigest()
                wrote |= self._remember(keys.raw, {"blob": digest}, {digest: raw})
        self.writes += wrote

    def report(self):
        return {"status": self.status, "hits": len(self.hits), "eligible_observations": len(self.keys),
                "replayed_from_values": len(self.replayed),
                "product_hits": sum(len(names) for entry in self.product_hits.values() for names in entry.values()),
                "writes": self.writes, **({"reason": self.reason} if self.reason is not None else {}),
                **({"execution_contract": self.execution_contract} if self.execution_contract else {})}

