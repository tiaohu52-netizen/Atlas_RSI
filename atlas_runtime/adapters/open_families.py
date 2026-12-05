"""Small, deterministic non-Torch model-family entry points.

These are execution fixtures, not claims about real model quality. They make
open-family protocol testable without importing a framework or loading a
checkpoint: ``forward`` returns a logits-like surface (L1). The stateful family
changes only through its explicit state and can be reset for reproducible replay.

``readout`` no longer computes arithmetic in Python (PY-1). hit / nll / entropy
are L2 derived quantities: they are named by ``atlas.computation/2`` IR documents
and evaluated by the Rust formula kernels ``atlas.top1_hit`` / ``atlas.nll_mean`` /
``atlas.softmax_entropy_rows`` + ``atlas.estimator_mean`` via the single ``atlas``
binary. Python only supplies L1 logits and target indices; if the evaluator is
unavailable the call fails with ``IrEvalError`` — no Python fallback, no NaN, no 0.
See ``ir/open_family_readout.json`` for the registered derivation and boundaries.
"""
from __future__ import annotations

import hashlib
import tracemalloc
from typing import Any, Dict, Iterable, List, Optional

from .. import ir_eval
from .base import EXECUTION_READY, Loaded, ModelAdapter, execution_declaration

_SOURCE = "atlas_runtime.adapters.open_families"
_MEMORY_BOUND = 1024 * 1024 * 1024
_MAX_TOKENS = 4096


def _ids(value: Iterable[int], *, vocab_size: int) -> List[int]:
    if isinstance(value, (str, bytes)):
        raise TypeError("token ids must be an iterable of integers")
    try:
        raw = list(value)
    except TypeError as exc:
        raise TypeError("token ids must be an iterable of integers") from exc
    if not raw:
        raise ValueError("input_ids must contain at least one token")
    if len(raw) > _MAX_TOKENS:
        raise ValueError("input_ids exceeds the maximum token budget")
    out = []
    for token in raw:
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError("token ids must contain integers, not coerced values")
        if not 0 <= token < vocab_size:
            raise ValueError("token id is outside the vocabulary")
        out.append(token)
    return out


class _PythonSurface:
    vocab_size = 17

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self._hook_bus = None
        self.provenance = {
            "source": _SOURCE,
            "synthetic": True,
            "framework": "python-stdlib",
            "seed": self.seed,
            "memory_bound_bytes": _MEMORY_BOUND,
            "replay": "same spec and token ids produce identical outputs",
        }

    def attach_hook_bus(self, bus: Any):
        prev = self._hook_bus
        self._hook_bus = bus

        def _detach() -> None:
            if self._hook_bus is bus:
                self._hook_bus = prev

        return _detach

    def _emit_surface_hooks(self, ids: List[int], logits: List[List[float]]) -> List[List[float]]:
        bus = self._hook_bus
        if bus is None:
            return logits
        if bus.has_hooks("post_forward"):
            ctx = bus.emit("post_forward", target="surface", role="unembed", args=(ids,), output=logits)
            if ctx.modified and ctx.output is not None:
                logits = ctx.output
        return logits

    def _score(self, token: int, position: int, state: int = 0) -> List[float]:
        values = []
        for candidate in range(self.vocab_size):
            raw = "%d:%d:%d:%d:%d" % (self.seed, token, position, state, candidate)
            digest = hashlib.sha256(raw.encode("ascii")).digest()
            values.append((int.from_bytes(digest[:4], "little") / 2**32) * 2.0 - 1.0)
        return values

    @staticmethod
    def _readout_from_logits(logits: List[List[float]], targets: List[int]) -> Dict[str, Any]:
        """L1 logits ⇒ L2 读数；**这里一个算式都没有**，全部交给 Rust 公式求值。

        输入合法性是读数身份的一部分，仍在这里校验（不是算术）；求值失败由
        ``ir_eval.IrEvalError`` 带原始 CLI 说明抛出，不降级成 Python 计算。
        """
        if len(logits) != len(targets):
            raise ValueError("target_ids must have the same length as input_ids")
        for row, target in zip(logits, targets):
            if not 0 <= target < len(row):
                raise ValueError("target_ids contains a token outside the vocabulary")
        args = [("logits", logits, "scalar"), ("target", targets, "index")]
        hit = ir_eval.evaluate("top1_hit", args, out_unit="probability", quantity="hit")
        nll = ir_eval.evaluate("nll_mean", args, out_unit="nll", quantity="nll")
        row_entropy = ir_eval.evaluate(
            "softmax_entropy_rows", [("logits", logits, "scalar")],
            out_unit="scalar", quantity="entropy_row")
        entropy = ir_eval.evaluate(
            "estimator_mean", [("x", row_entropy, "scalar")],
            out_unit="scalar", quantity="entropy")
        return {
            "hit": hit, "nll": nll, "entropy": entropy,
            "derivation": {
                "level": "l2",
                "evaluator": "atlas compute run (atlas.computation/2)",
                "hit": "atlas.top1_hit",
                "nll": "atlas.nll_mean",
                "entropy": "atlas.softmax_entropy_rows -> atlas.estimator_mean",
            },
        }


class BlackBoxModel(_PythonSurface):
    """Opaque deterministic surface: no inspectable weights or Torch modules."""

    def forward(self, input_ids: Iterable[int]) -> Dict[str, Any]:
        ids = _ids(input_ids, vocab_size=self.vocab_size)
        if self._hook_bus is not None and self._hook_bus.has_hooks("pre_forward"):
            ctx = self._hook_bus.emit("pre_forward", target="surface", role="embed", args=(ids,))
            if ctx.modified and ctx.args:
                ids = _ids(ctx.args[0], vocab_size=self.vocab_size)
        logits = [self._score(token, pos) for pos, token in enumerate(ids)]
        logits = self._emit_surface_hooks(ids, logits)
        return {"logits": logits, "provenance": dict(self.provenance)}

    def readout(self, input_ids: Iterable[int], target_ids: Optional[Iterable[int]] = None) -> Dict[str, Any]:
        ids = _ids(input_ids, vocab_size=self.vocab_size)
        targets = _ids(target_ids, vocab_size=self.vocab_size) if target_ids is not None else ids
        result = self._readout_from_logits(self.forward(ids)["logits"], targets)
        result["provenance"] = dict(self.provenance)
        return result


class StatefulModel(_PythonSurface):
    """Deterministic counter-state model with explicit replay/reset semantics."""

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.state = 0
        self.provenance["state"] = "explicit counter; reset() restores state=0"

    def reset(self) -> None:
        self.state = 0

    def forward(self, input_ids: Iterable[int]) -> Dict[str, Any]:
        ids = _ids(input_ids, vocab_size=self.vocab_size)
        if self._hook_bus is not None and self._hook_bus.has_hooks("pre_forward"):
            ctx = self._hook_bus.emit("pre_forward", target="surface", role="embed", args=(ids,))
            if ctx.modified and ctx.args:
                ids = _ids(ctx.args[0], vocab_size=self.vocab_size)
        start = self.state
        logits = []
        for pos, token in enumerate(ids):
            logits.append(self._score(token, start + pos, start))
        logits = self._emit_surface_hooks(ids, logits)
        self.state += len(ids)
        return {"logits": logits, "state_before": start, "state_after": self.state,
                "provenance": dict(self.provenance)}

    def readout(self, input_ids: Iterable[int], target_ids: Optional[Iterable[int]] = None) -> Dict[str, Any]:
        ids = _ids(input_ids, vocab_size=self.vocab_size)
        targets = _ids(target_ids, vocab_size=self.vocab_size) if target_ids is not None else ids
        start = self.state
        logits = [self._score(token, start + pos, start) for pos, token in enumerate(ids)]
        result = self._readout_from_logits(logits, targets)
        self.state += len(ids)
        result.update({"state_before": start, "state_after": self.state,
                       "provenance": dict(self.provenance)})
        return result


class _OpenFamilyAdapter(ModelAdapter):
    model_cls = _PythonSurface
    access_mode = ""
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "readout"])

    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        if device != "cpu":
            raise ValueError("%s synthetic adapter is CPU-only and framework-free" % self.name)
        location = self.location_of(spec)
        if not location or "/" in location or "\\" in location:
            raise ValueError("synthetic scheme requires a non-empty symbolic location")
        unknown = set(kw) - {"seed"}
        if unknown:
            raise TypeError("unsupported synthetic load kwargs: %s" % ", ".join(sorted(unknown)))
        seed_value = kw.pop("seed", 0)
        if isinstance(seed_value, bool) or not isinstance(seed_value, int):
            raise TypeError("seed must be an integer")
        seed = seed_value
        model = self.model_cls(seed=seed)
        tracemalloc.start()
        try:
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        provenance = dict(model.provenance)
        provenance["peak_alloc_bytes"] = int(peak)
        # 这是加载器自己的记录（与别的适配器一样：name / class / capabilities / execution），
        # 不是契约产物 —— 所以这里**不写** `schema`。以前写的
        # `atlas.synthetic_execution/1` 在 Rust 注册表里查不到，也没有读者；
        # 自造一个契约版本号就是 PY-7 禁的第二来源（要成为契约，先由 Rust 声明类型再注册 kind）。
        manifest = {
            "name": "%s-synthetic" % self.name,
            "class": type(model).__name__,
            "n_params": 0,
            "n_trainable": 0,
            "roles": {},
            "capabilities": {"execution": True, "readout": True, "chat": False,
                              "torch": False, "stateful": self.access_mode == "stateful",
                              "reset": hasattr(model, "reset")},
            "execution": self.execution_for_load(access_mode=self.access_mode, device="cpu"),
            "provenance": provenance,
        }
        return Loaded(model=model, manifest=manifest,
                      meta={"name": manifest["name"], "spec": spec, "device": "cpu",
                            "adapter": self.name, "provenance": provenance}, roles={})


class BlackBoxAdapter(_OpenFamilyAdapter):
    name = "blackbox"
    kinds = ("blackbox:", "synthetic-blackbox:", "nonchat:", "nontorch:")
    summary = "可复现、无框架的黑盒 synthetic forward/readout surface"
    synthetic = True
    capabilities = ("readout",)
    model_cls = BlackBoxModel
    access_mode = "black-box"


class StatefulAdapter(_OpenFamilyAdapter):
    name = "stateful"
    kinds = ("stateful:", "synthetic-stateful:")
    summary = "可复现、显式 reset 的有状态 synthetic forward/readout surface"
    synthetic = True
    capabilities = ("readout", "reset")
    model_cls = StatefulModel
    access_mode = "stateful"


class SpecimenModel:
    """First-class non-Torch white-box Transformer specimen adapter surface (F2/F3)."""

    def __init__(
        self,
        seed: int = 0,
        *,
        vocab_size: int = 17,
        d_model: int = 8,
        n_heads: int = 2,
        n_layers: int = 2,
        d_ff: int = 12,
        moe_num_experts: int = 0,
    ):
        from ..specimens.transformer_hybrid import MicroTransformerConfig, MicroTransformerSpecimen

        self.seed = int(seed)
        self.vocab_size = int(vocab_size)
        cfg = MicroTransformerConfig(
            vocab_size=self.vocab_size,
            d_model=int(d_model),
            n_heads=int(n_heads),
            n_layers=int(n_layers),
            d_ff=int(d_ff),
            moe_num_experts=int(moe_num_experts),
        )
        self.specimen = MicroTransformerSpecimen.create(cfg, seed=self.seed)
        self.config = self.specimen.config
        self._kv_cache = self.specimen.empty_cache()
        self.state = 0
        self.provenance = {
            "source": _SOURCE,
            "synthetic": True,
            "fictional_stratum": "F2",
            "framework": "atlas-specimen-transformer",
            "seed": self.seed,
            "replay": "same spec, revision, and token ids produce identical outputs",
        }

    @property
    def revision(self) -> int:
        return self.specimen.revision

    def reset(self) -> None:
        self._kv_cache = self.specimen.empty_cache()
        self.state = 0

    def empty_cache(self):
        return self.specimen.empty_cache()

    def attach_hook_bus(self, bus: Any):
        return self.specimen.attach_hook_bus(bus)

    def atlas_roles(self) -> Dict[str, List[str]]:
        return self.specimen.atlas_roles()

    def named_modules(self):
        return self.specimen.named_modules()

    def named_parameters_2d(self):
        return self.specimen.named_parameters_2d()

    def edit_weight(self, parameter: str, delta):
        return self.specimen.edit_weight(parameter, delta)

    def forward_token(self, token_id: int, pos: int, kv_cache, **kwargs):
        return self.specimen.forward_token(int(token_id), int(pos), kv_cache, **kwargs)

    def _coerce_ids(self, input_ids: Any) -> List[int]:
        if hasattr(input_ids, "detach"):
            raw = input_ids.detach().cpu().tolist()
            if raw and isinstance(raw[0], list):
                raw = raw[0]
            return _ids(raw, vocab_size=self.vocab_size)
        return _ids(input_ids, vocab_size=self.vocab_size)

    def forward(self, input_ids: Any, use_cache: bool = False) -> Dict[str, Any]:
        ids = self._coerce_ids(input_ids)
        cache = self._kv_cache if use_cache else self.specimen.empty_cache()
        start = self.state if use_cache else 0
        logits: List[List[float]] = []
        for offset, token in enumerate(ids):
            step_logits, _ = self.specimen.forward_token(token, start + offset, cache)
            logits.append(step_logits)
        if use_cache:
            self.state += len(ids)
        return {
            "logits": logits,
            "revision": self.specimen.revision,
            "state_before": start,
            "state_after": self.state if use_cache else len(ids),
            "provenance": dict(self.provenance),
        }

    def __call__(self, input_ids: Any = None, **kwargs: Any) -> Dict[str, Any]:
        return self.forward(input_ids if input_ids is not None else kwargs.get("ids"), use_cache=bool(kwargs.get("use_cache", False)))

    def readout(self, input_ids: Iterable[int], target_ids: Optional[Iterable[int]] = None) -> Dict[str, Any]:
        ids = self._coerce_ids(input_ids)
        targets = self._coerce_ids(target_ids) if target_ids is not None else ids
        out = self.forward(ids, use_cache=False)
        result = _PythonSurface._readout_from_logits(out["logits"], targets)
        result["revision"] = self.specimen.revision
        result["provenance"] = dict(self.provenance)
        return result


class SpecimenAdapter(ModelAdapter):
    name = "specimen"
    kinds = ("specimen:", "fictional:", "hybrid:")
    summary = "Atlas 虚构模型替身（非 Torch 自回归 Transformer，支持角色探针、Hook 与可微/权重编辑）"
    synthetic = True
    capabilities = ("readout", "reset", "hooks", "editable")
    execution = execution_declaration(EXECUTION_READY, surface=["forward", "forward_token", "readout", "edit_weight", "hooks"])

    def load(self, spec: str, device: str = "cpu", **kw) -> Loaded:
        if device != "cpu":
            raise ValueError("specimen adapter is CPU-only and framework-free")
        location = self.location_of(spec)
        if not location or "/" in location or "\\" in location:
            raise ValueError("specimen scheme requires a non-empty symbolic location")
        allowed = {"seed", "vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "moe_num_experts"}
        unknown = set(kw) - allowed
        if unknown:
            raise TypeError("unsupported specimen load kwargs: %s" % ", ".join(sorted(unknown)))
        seed_value = kw.get("seed", 0)
        if isinstance(seed_value, bool) or not isinstance(seed_value, int):
            raise TypeError("seed must be an integer")
        if location == "moe" and "moe_num_experts" not in kw:
            kw["moe_num_experts"] = 4
        model = SpecimenModel(**kw)
        roles = model.atlas_roles()
        n_params = sum(len(mat) * (len(mat[0]) if mat else 0) for mat in model.named_parameters_2d().values())
        provenance = dict(model.provenance)
        manifest = {
            "name": f"specimen-{location}",
            "class": type(model).__name__,
            "n_params": int(n_params),
            "n_trainable": int(n_params),
            "roles": roles,
            "capabilities": {
                "execution": True,
                "readout": True,
                "chat": False,
                "torch": False,
                "stateful": True,
                "reset": True,
                "hooks": True,
                "editable": True,
                "vocab_size": model.vocab_size,
            },
            "execution": self.execution_for_load(access_mode="white-box-specimen", device="cpu"),
            "provenance": provenance,
        }
        return Loaded(
            model=model,
            manifest=manifest,
            meta={
                "name": manifest["name"],
                "spec": spec,
                "device": "cpu",
                "adapter": self.name,
                "provenance": provenance,
            },
            roles=roles,
        )
