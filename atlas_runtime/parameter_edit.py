"""Deterministic, reversible weight-level edits over caller-selected parameters.

Sibling of :mod:`parameter_intervention` (which is noise-based). This module
applies an *exact* declared transform — ``zero`` / ``scale`` / ``set`` — to a
named parameter (whole tensor or a flat block), supports coalitions (several
parameters edited together), and restores every touched block on context exit
or on a failed application.

Precision is carried by the IR, not by ad-hoc Python arithmetic: base/delta
norms are evaluated through :mod:`ir_eval` (``slice_norm`` / ``ratio``) when the
block fits the caller-declared inline limit; before/after SHA-256 digests are
always recorded so the exact edit and its restoration are verifiable. Blocks
larger than the inline limit still get edited and digested; their norm metrics
are honestly ``None`` (``metric_skipped``), never computed in Python (PY-1).

This module does not load checkpoints, select model paths, or run forward
passes; it edits explicitly supplied tensors only.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import data_tables, ir_eval

#: Operation vocabulary lives in data, not in code (PY-4).
OPERATIONS = data_tables.ref("protocol_tables", "parameter_edit.operations", kind="tuple")


@dataclass(frozen=True)
class ParameterEditSpec:
    """One exact edit of one named parameter (optionally a flat block).

    ``value`` / ``start`` 缺席一律表示为 ``None``（不折叠成数值）：``zero`` 不取
    value；``scale`` / ``set`` 在校验层对 ``None`` 具名报错；``start=None`` 的解释
    是「块从位置 0 开始」（协议规则，单点声明在此），不是把缺失冒充成 0。
    """
    parameter: str
    op: str
    value: Optional[float] = None
    start: Optional[int] = None
    stop: Optional[int] = None  # None => whole tensor


@dataclass
class _SavedBlock:
    parameter: str
    start: int
    stop: int
    original_or_offset: Any
    before_digest: str


def _digest(view: Any, limit: int = 4 * 1024 * 1024) -> str:
    from .model_identity import _byte_chunks

    h = hashlib.sha256()
    for raw in _byte_chunks(view.detach(), limit):
        h.update(raw)
    return "sha256:" + h.hexdigest()


class ParameterEditRestoreError(RuntimeError):
    """One or more saved blocks could not be restored and verified."""


class ParameterEdit:
    """Temporarily apply exact parameter edits and restore them on exit."""

    def __init__(self, parameters: Mapping[str, Any], specs: Sequence[ParameterEditSpec],
                 metric_inline_limit: int, journal_chunk_bytes: Optional[int] = None):
        import torch

        if (not isinstance(metric_inline_limit, int) or isinstance(metric_inline_limit, bool)
                or metric_inline_limit <= 0):
            raise TypeError("metric_inline_limit must be a positive integer")
        self.parameters = parameters
        self.specs = list(specs)
        self.metric_inline_limit = metric_inline_limit
        if journal_chunk_bytes is not None and (type(journal_chunk_bytes) is not int or journal_chunk_bytes < 1):
            raise ValueError("journal_chunk_bytes must be a positive integer")
        self.journal_chunk_bytes = journal_chunk_bytes
        self._journal = None
        self.saved: List[_SavedBlock] = []
        self.readings: List[Dict[str, Any]] = []
        self._active = False
        self._torch = torch

    def _validate(self) -> None:
        torch = self._torch
        if not self.specs:
            raise ValueError("at least one parameter edit spec is required")
        spans: Dict[str, List[tuple]] = {}
        for spec in self.specs:
            parameter = self.parameters.get(spec.parameter)
            if parameter is None or not torch.is_tensor(parameter):
                raise KeyError("parameter not found or is not a tensor: %s" % spec.parameter)
            if not parameter.is_floating_point():
                raise TypeError("parameter must have floating dtype: %s" % spec.parameter)
            if self.journal_chunk_bytes is not None and (
                    self.journal_chunk_bytes < parameter.element_size() or not parameter.is_contiguous()):
                raise ValueError("disk rollback needs contiguous storage and space for at least one element per transfer")
            if spec.op not in OPERATIONS:
                raise ValueError("unsupported edit op %r (allowed: %s)"
                                 % (spec.op, ", ".join(OPERATIONS)))
            numel = int(parameter.numel())
            start = 0 if spec.start is None else int(spec.start)
            stop = numel if spec.stop is None else int(spec.stop)
            if start < 0 or start >= stop or stop > numel:
                raise ValueError("invalid flat block [%d,%d) for %s with %d elements"
                                 % (start, stop, spec.parameter, numel))
            if spec.op in ("scale", "set"):
                if not isinstance(spec.value, (int, float)) or isinstance(spec.value, bool):
                    raise TypeError("value must be numeric for op %r" % spec.op)
                if not math.isfinite(float(spec.value)):
                    raise ValueError("value must be finite")
            existing = spans.setdefault(spec.parameter, [])
            if any(start < s_stop and s_start < stop for s_start, s_stop in existing):
                raise ValueError("overlapping edit blocks for %s" % spec.parameter)
            existing.append((start, stop))

    def __enter__(self) -> "ParameterEdit":
        if self._active:
            raise RuntimeError("parameter edit is already active")
        self._validate()
        self._active = True
        try:
            if self.journal_chunk_bytes is not None:
                from .weight_journal import open_disk
                self._journal = open_disk()
            self._apply()
        except BaseException:
            self.restore()
            raise
        return self

    def _originals(self, view, source):
        if self._journal is None:
            yield view, source
        else:
            from .weight_journal import originals
            yield from originals(self._journal, source, view, self.journal_chunk_bytes // view.element_size())

    def _release(self):
        self.saved.clear()
        self._active = False
        if self._journal is not None:
            self._journal.close()
            self._journal = None

    def _apply(self) -> None:
        torch = self._torch
        with torch.no_grad():
            for spec in self.specs:
                param = self.parameters[spec.parameter]
                numel = int(param.numel())
                start = 0 if spec.start is None else int(spec.start)
                stop = numel if spec.stop is None else int(spec.stop)
                view = param.view(-1)[start:stop]
                if self._journal is None:
                    source = view.detach().clone()
                    before = _digest(source)
                else:
                    from .weight_journal import store_bits
                    source = self._journal.seek(0, 2)
                    before = store_bits(self._journal, view, self.journal_chunk_bytes // view.element_size())
                self.saved.append(_SavedBlock(spec.parameter, start, stop, source, before))
                if spec.op == "zero":
                    view.zero_()
                elif spec.op == "scale":
                    view.mul_(float(spec.value))
                elif spec.op == "set":
                    view.fill_(float(spec.value))
                after = _digest(view, self.journal_chunk_bytes or 4 * 1024 * 1024)
                reading: Dict[str, Any] = {
                    "parameter": spec.parameter, "op": spec.op,
                    "value": float(spec.value) if spec.op in ("scale", "set") else None,
                    "flat_range": [start, stop], "numel": int(view.numel()),
                    "before_digest": before, "after_digest": after,
                    "changed": before != after,
                }
                if self._journal is not None:
                    elements = self.journal_chunk_bytes // view.element_size()
                    reading["rollback_storage"] = dict(kind="disk", journal_bytes=view.nbytes,
                        largest_transfer_bytes=min(view.numel(), elements) * view.element_size())
                if view.numel() <= self.metric_inline_limit:
                    orig_vals, delta = [], []
                    for part, original in self._originals(view, source):
                        orig_vals.extend(original.float().reshape(-1).cpu().tolist())
                        diff = part.detach().float() - original.to(part.device).float()
                        delta.extend(diff.reshape(-1).cpu().tolist())
                    base_norm = float(ir_eval.evaluate(
                        "slice_norm", [("x", orig_vals, "scalar")], out_unit="scalar"))
                    delta_norm = float(ir_eval.evaluate(
                        "slice_norm", [("x", delta, "scalar")], out_unit="scalar"))
                    reading["base_norm"] = base_norm
                    reading["delta_norm"] = delta_norm
                    reading["relative_delta_norm"] = (None if base_norm == 0.0 else float(
                        ir_eval.evaluate("ratio", [("x", delta_norm, "scalar"),
                                                   ("y", base_norm, "scalar")], out_unit="ratio")))
                else:
                    reading["base_norm"] = None
                    reading["delta_norm"] = None
                    reading["relative_delta_norm"] = None
                    reading["metric_skipped"] = "block exceeds metric_inline_limit"
                self.readings.append(reading)

    def restore(self) -> None:
        restore_error = None
        try:
            with self._torch.no_grad():
                for saved in reversed(self.saved):
                    try:
                        view = self.parameters[saved.parameter].view(-1)[saved.start:saved.stop]
                        for part, original in self._originals(view, saved.original_or_offset):
                            part.copy_(original)
                        if _digest(view, self.journal_chunk_bytes or 4 * 1024 * 1024) != saved.before_digest:
                            raise RuntimeError("restoration digest mismatch for %s" % saved.parameter)
                    except BaseException as exc:
                        restore_error = exc
        finally:
            self._release()
        if restore_error is not None:
            raise ParameterEditRestoreError("failed to restore one or more parameter blocks") from restore_error

    def commit(self) -> None:
        """Keep a successful edit on its caller-owned tensor and release rollback copies."""
        from .weight_journal import tiles

        if not self._active:
            raise RuntimeError("parameter edit is not active")
        for block in self.saved:
            actual = self.parameters[block.parameter].detach().view(-1)[block.start:block.stop]
            limit = self.journal_chunk_bytes or 4 * 1024 * 1024
            for part in tiles(actual, max(1, limit // actual.element_size())):
                if not self._torch.isfinite(part).all().item():
                    raise ValueError(f"non-finite edited values in {block.parameter}")
        self._release()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.restore()
        return False


def apply_parameter_edit(parameters: Mapping[str, Any], specs: Sequence[ParameterEditSpec],
                         metric_inline_limit: int, journal_chunk_bytes: Optional[int] = None) -> ParameterEdit:
    """Create a reversible exact edit over caller-owned loaded parameter tensors.

    ``metric_inline_limit`` is a caller resource declaration capping how many
    elements may be inlined into the IR metric evaluator; it has no default.
    """
    if not specs:
        raise ValueError("at least one parameter edit spec is required")
    return ParameterEdit(parameters, specs, metric_inline_limit, journal_chunk_bytes)
