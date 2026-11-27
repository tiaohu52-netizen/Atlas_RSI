# -*- coding: utf-8 -*-
"""两个“会话”外壳：把模块级钩子接入生成循环 / 训练循环的生命周期。

两者都不拥有模型，也不拥有优化器；它们只负责：

* 在正确的时机开/关观测（``__enter__`` / ``close``）；
* 把模块钩子事件与生命周期事件（loss / 梯度 / 步数 / token）交给同一个回调；
* 保证 ``close`` 之后模型上**一个钩子都不剩**（``hook_count == 0``）。

``GenerationSession`` 对“模型怎么生成”保持开放，并按以下顺序选择路径：

1. 采样 / beam 等非贪心参数 → 原样交给 ``model.generate``（不改变既有语义）；
2. 模型的 ``generate`` 显式接受 ``observer`` / ``on_token`` → 仍由模型自己的循环驱动，
   逐 token 事件与模块钩子事件都到达回调（兼容路径）；
3. 否则，若模型是可前向的标准 causal LM → 走 :func:`run_greedy_generation`
   的真实 KV-cache 贪心循环（prefill 一次 + 逐 token 解码）；
4. 都不满足 → 原样调用 ``model.generate``，token 事件与 cache 状态如实记缺失。

所有路径都返回 :class:`GenerationResult`；它保留 ``sequences`` 张量代理，
既有 ``out[:, n:]`` / ``out["sequences"]`` 调用不受影响。
"""
from __future__ import annotations
from atlas_runtime.py_discipline import default

import inspect
import math
from collections.abc import Mapping
from typing import Any, Dict, Iterable, List, Optional

from .. import ir_fold
from .attachment import AtlasAttachment
from .contracts import NodeSpec, ObservationEvent
from .generation import (GenerationResult, looks_like_causal_lm,
                         result_from_model_generate, run_greedy_generation)
from .stream import GradientMoments

__all__ = ["GenerationResult", "GenerationSession", "TrainingSession"]


def _torch():
    """torch 是重依赖：惰性导入（PY-10），模块导入本身没有副作用。"""
    import torch as _t
    return _t


class GenerationSession:
    """一次生成过程的观测会话。

    ``persist=True`` 时正常退出 ``with`` 不关闭钩子（允许跨多次 ``generate`` 复用，
    ``selfexpr`` 就这么用）；只有显式 ``close()`` 才移除钩子并清空存储。
    **异常退出总是关闭钩子**——观测会话不允许把失败路径的钩子留在模型上。

    生成后的状态：

    * ``last_result`` / ``token_events`` —— 统一返回与逐 token 事件；
    * ``cache`` —— 最近一次生成的 cache 对账（``supported`` / ``prefill_len`` /
      ``decode_steps`` / ``final_len`` / ``reason`` 等）；
    * ``phase`` —— prefill/decode 序列（``model.generate`` 不透明路径为空）。
    """

    def __init__(self, model: nn.Module, manifest: Optional[Dict[str, Any]] = None,
                 specs: Optional[Iterable[NodeSpec]] = None, *, callback=None,
                 max_bytes: int = 64 * 1024 * 1024, persist: bool = False):
        self.model = model
        self.manifest = manifest or {}
        self.callback = callback
        self.attachment = AtlasAttachment(model, manifest, specs, max_bytes=max_bytes,
                                          callback=self._on_observation)
        self.tokens = 0
        self.steps = 0
        self.logits = None
        self.persist = persist
        self.token_ids: List[Any] = []
        self.token_events: List[Dict[str, Any]] = []
        self.phase: List[Dict[str, Any]] = []
        self.cache: Dict[str, Any] = {"supported": False,
                                      "reason": "no generation run yet"}
        self.last_result: Optional[GenerationResult] = None
        self._closed = False


    # ------------------------------------------------------------------ 基础
    @property
    def hook_count(self) -> int:
        """当前挂着的钩子数（``close`` 之后必须是 0）。"""
        return self.attachment.hook_count

    @property
    def closed(self) -> bool:
        return self._closed

    def _on_observation(self, event: ObservationEvent) -> None:
        if self.callback:
            self.callback(event)

    def _lifecycle(self, **payload: Any) -> None:
        """token 事件：带 ``node=token`` 身份，聚合器可据此归组。"""
        payload.setdefault("node", "token")
        payload.setdefault("level", "l1")
        if self.callback:
            self.callback(payload)

    def __enter__(self) -> "GenerationSession":
        self._closed = False
        self.attachment.attach()
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None or not self.persist:
            self.close()  # 失败路径一律移除钩子，persist=True 也不留残余
        return False

    # ------------------------------------------------------------------ token
    def observe_token(self, token_id: Any = None, *, logits: Any = None,
                      index: Optional[int] = None, cache_position: Optional[int] = None,
                      cache_len: Optional[int] = None,
                      phase: Optional[str] = None) -> Dict[str, Any]:
        """记录一个生成出的 token（模型自己的解码循环 / 本会话的贪心循环调用）。

        返回写进回调的字典，方便调用方断言；``logits`` 若给出会折成摘要，
        绝不保留词表张量。``cache_position`` / ``cache_len`` / ``phase`` 是
        KV-cache 对账字段，缺测时保持缺省（不补 0）。
        """
        self.tokens += 1
        if index is None:
            index = self.tokens
        self.steps = max(self.steps, int(index))
        self.token_ids.append(token_id)
        payload: Dict[str, Any] = {"event": "token", "status": "ok",
                                   "index": int(index),
                                   "token": token_id, "total_tokens": self.tokens}
        if cache_position is not None:
            payload["cache_position"] = int(cache_position)
        if cache_len is not None:
            payload["cache_len"] = int(cache_len)
        if phase is not None:
            payload["phase"] = str(phase)
        if logits is not None:
            try:
                target = None
                if type(token_id) is int and logits.ndim > 0 and logits.numel() == logits.shape[-1]:
                    target = _torch().tensor([token_id])
                    payload["selected_logit"] = logits.detach().reshape(-1)[token_id].item()
                payload["summary"] = self.observe_logits(logits, target)
            except Exception as exc:  # 摘要失败不该毁掉生成：如实记原因
                payload["summary"] = None
                payload["reason"] = "logits summary failed: %s" % exc
        self.token_events.append(dict(payload))
        self._lifecycle(**payload)
        return payload

    #: ``observe_token`` 的别名，便于把对象直接当 ``on_token`` 回调传给模型。
    token_step = observe_token

    def observe_logits(self, logits: "torch.Tensor",
                       token_ids: Optional["torch.Tensor"] = None) -> Dict[str, Any]:
        """在线 logits 摘要：**读数交 IR 折叠**（熵 / NLL），不保留词表张量。

        原来这里用 ``torch.softmax`` / ``log_softmax`` 现算熵与 NLL（设计 §3.2 PY-1 的
        违例：它们是 L2）。现在 logits 是 L1，熵与 NLL 由 ``atlas.computation/2``
        经 ``atlas compute run`` 求得，结果自带 ``derivation``。

        ``top_margin``（第一名与第二名之差）**本版本产不出来**：它要按名次取前二，
        公式库里没有排序/名次内核，而比较内核不做按名字的广播 ⇒ 交 ``None`` 并记进
        ``missing``，登记在 ``atlas_runtime/data/summary_formulas.json`` 的
        ``needs_formula``（问题保留，不由 Python 代算）。
        """
        torch = _torch()
        rows = logits.detach().to("cpu").to(torch.float32)
        if rows.ndim == 1:
            rows = rows.unsqueeze(0)
        elif rows.ndim == 3:
            rows = rows.reshape(int(rows.shape[0]) * int(rows.shape[1]), int(rows.shape[-1]))
        inputs = [("logits", "scalar", rows.tolist(), "readout")]
        nodes = [ir_fold.node("entropy_rows", "softmax_entropy_rows",
                              [("logits", "logits")], "scalar[pos]"),
                 ir_fold.node("entropy", "estimator_mean",
                              [("x", "node:entropy_rows")], "scalar")]
        outputs = [("o.entropy", "entropy", "entropy")]
        if token_ids is not None:
            target = token_ids.detach().to("cpu").to(torch.int64).reshape(-1)
            if int(target.numel()) != int(rows.shape[0]):
                raise ValueError("token_ids 与 logits 的位置数不一致（%d vs %d）"
                                 % (int(target.numel()), int(rows.shape[0])))
            inputs.append(("target", "index", [int(v) for v in target.tolist()], "readout"))
            nodes.append(ir_fold.node("nll", "nll_mean",
                                      [("logits", "logits"), ("target", "target")], "nll"))
            outputs.append(("o.nll", "nll", "nll"))
        doc = ir_fold.document("ir.session.observe_logits", inputs, nodes, outputs,
                               meta={"why": "logits 摘要的熵/NLL 是 L2：交 Rust 公式求值（PY-1）",
                                     "formula_home": "crates/atlas-formula/formulas/model_math.atlas"})
        folded = ir_fold.run_document(doc)
        result: Dict[str, Any] = {
            "entropy": float(folded["o.entropy"]["value"]),
            "top_margin": None,
            "missing": [{"quantity": "top_margin",
                         "reason": "needs_formula: %s"
                                   % ir_fold.needs_formula("top2_margin")}],
            "derivation": {"entropy": folded["o.entropy"]["derivation"]},
        }
        if "o.nll" in folded:
            result["nll"] = float(folded["o.nll"]["value"])
            result["derivation"]["nll"] = folded["o.nll"]["derivation"]
        return result

    # ------------------------------------------------------------------ 生成
    def generate(self, **kwargs) -> GenerationResult:
        """在会话内跑一次生成，统一返回 :class:`GenerationResult`。

        路径顺序见模块文档。贪心循环只在模型是标准 causal LM 且 ``generate``
        不接受 observer 时启用；采样 / beam 等参数原样交给 ``model.generate``。
        ``keep_scores``（默认 True，最多保留最近 32 步）与 ``max_stored_scores``
        是会话参数，不会被传进模型。
        """
        kwargs = dict(kwargs)
        keep_scores = bool(kwargs.pop("keep_scores", True))
        max_stored = int(kwargs.pop("max_stored_scores", 32))
        use_cache_given = "use_cache" in kwargs
        use_cache = kwargs.pop("use_cache", True)
        input_ids = kwargs.get("input_ids")
        max_new = kwargs.get("max_new_tokens", default("max_new_tokens"))
        eos_token_id = kwargs.get("eos_token_id")
        start = len(self.token_events)
        sampling = _sampling_requested(kwargs)
        duck_observer = _generate_accepts_observer(self.model)
        can_loop = (not sampling and not duck_observer and input_ids is not None
                    and looks_like_causal_lm(self.model, self.manifest))
        if use_cache_given and _generate_accepts_kwarg(self.model, "use_cache"):
            kwargs["use_cache"] = use_cache

        with self:
            if sampling or not (duck_observer or can_loop):
                out = self._call_generate(**kwargs)
                result = result_from_model_generate(
                    out, input_ids=input_ids,
                    token_events=self.token_events[start:],
                    keep_scores=keep_scores, max_stored_scores=max_stored,
                    reason=("model.generate is opaque: it exposes no prefill/decode "
                            "phases and no KV cache"),
                    metadata={"sampling": sampling, "duck_observer": duck_observer,
                              "causal_lm": False})
            elif duck_observer:
                out = self._call_generate(**kwargs)
                result = result_from_model_generate(
                    out, input_ids=input_ids,
                    token_events=self.token_events[start:],
                    keep_scores=keep_scores, max_stored_scores=max_stored,
                    reason=("model.generate accepted observer/on_token but is opaque: "
                            "it exposes no prefill/decode phases or KV cache"),
                    metadata={"sampling": False, "duck_observer": True,
                              "causal_lm": False})
            else:
                consumed = {"input_ids", "max_new_tokens", "eos_token_id", "use_cache",
                            "attention_mask"}
                ignored = sorted(k for k in kwargs if k not in consumed)
                result = run_greedy_generation(
                    self.model, input_ids, max_new,
                    eos_token_id=eos_token_id,
                    use_cache=bool(True if use_cache is None else use_cache),
                    observer=self,
                    attention_mask=kwargs.get("attention_mask"),
                    keep_scores=keep_scores, max_stored_scores=max_stored,
                    metadata={"sampling": False, "duck_observer": False,
                              "causal_lm": True,
                              "ignored_generation_kwargs": ignored})
            self.last_result = result
            self.cache = dict(result.cache)
            self.phase = list(result.phase)
            self.logits = result.scores
            return result

    def _call_generate(self, **kwargs):
        generate = getattr(self.model, "generate", None)
        if generate is None:
            raise AttributeError("%s has no generate()" % type(self.model).__name__)
        try:
            params = inspect.signature(generate).parameters
        except (TypeError, ValueError):
            params = {}
        if "observer" in params:
            return generate(observer=self, **kwargs)
        if "on_token" in params:
            return generate(on_token=self.observe_token, **kwargs)
        return generate(**kwargs)

    # ------------------------------------------------------------------ 关闭
    def close(self) -> None:
        """移除全部钩子并清空捕获存储（可重入）。"""
        self.attachment.close()
        self._closed = True


class TrainingSession:
    """训练循环的生命周期观测：前向 / loss / 反向 / 梯度 / 步进。

    顺序契约（每一步）：``before_forward`` → 模块钩子事件 →
    ``after_forward``（含 loss）→ ``after_backward``（含梯度摘要）→ ``after_step``。
    所有事件走同一个 ``callback``，模块钩子事件是
    :class:`ObservationEvent`，生命周期事件是普通 ``dict``（带 ``event`` 键）。
    """

    def __init__(self, model: nn.Module, *, observer: Optional[Any] = None,
                 specs: Optional[Iterable[NodeSpec]] = None, manifest: Optional[Dict[str, Any]] = None,
                 callback=None, max_bytes: int = 64 * 1024 * 1024):
        self.model = model
        self.observer = observer
        self.step = 0
        self.callback = callback
        self.attachment = AtlasAttachment(model, manifest or {}, specs, max_bytes=max_bytes,
                                          callback=self._emit) if specs else None
        self.gradients = GradientMoments()
        self.last_loss: Optional[float] = None
        self.last_grad_norm: Optional[float] = None
        self.history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ 基础
    @property
    def hook_count(self) -> int:
        """当前挂着的钩子数（``close`` 之后必须是 0）。"""
        return self.attachment.hook_count if self.attachment is not None else 0

    @property
    def closed(self) -> bool:
        return self.attachment is None or self.attachment.session is None

    def _emit(self, event) -> None:
        if self.callback:
            self.callback(event)

    def _note(self, payload: Dict[str, Any]) -> None:
        """生命周期事件：统一补上 ``node=step<N>`` 身份，便于聚合器归类。"""
        payload.setdefault("node", "step%d" % self.step)
        payload.setdefault("level", "l1")
        self.history.append(payload)
        self._emit(payload)

    def __enter__(self) -> "TrainingSession":
        if self.attachment:
            self.attachment.attach()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    # ------------------------------------------------------------------ 循环
    def before_forward(self, batch: Any) -> None:
        """前向之前：先通知外部 observer，再记录生命周期事件。"""
        if self.observer and hasattr(self.observer, "before_forward"):
            self.observer.before_forward(self.step, batch)
        self._note({"event": "before_forward", "step": self.step,
                    "batch_shape": _shape_of(batch)})

    def after_forward(self, output: Any) -> None:
        """前向之后：抽 loss（若有），再通知外部 observer。"""
        loss = _loss_of(output)
        if loss is not None:
            self.last_loss = float(loss.detach().float().cpu())
            self._note({"event": "training_loss", "step": self.step,
                        "loss": self.last_loss})
        self._note({"event": "after_forward", "step": self.step,
                    "has_loss": loss is not None})
        if self.observer and hasattr(self.observer, "after_forward"):
            self.observer.after_forward(self.step, output)

    def gradient_summary(self) -> Dict[str, Any]:
        """当前 ``.grad`` 的梯度摘要（与手算 ``sum(g**2)`` 同口径）。

        累加用 float64：小张量时与 ``torch`` 手算逐位一致，长序列也不丢精度。
        """
        norm_sq = 0.0
        elements = 0
        parameters = 0
        named: Dict[str, Dict[str, Any]] = {}
        for name, parameter in self.model.named_parameters():
            grad = parameter.grad
            if grad is None:
                continue
            parameters += 1
            local_sq = float(_torch().sum(grad.detach().double() ** 2))
            norm_sq += local_sq
            elements += int(grad.numel())
            named[name] = {"norm_sq": local_sq, "norm": math.sqrt(max(local_sq, 0.0)),
                           "elements": int(grad.numel())}
        return {"event": "gradient_summary", "step": self.step,
                "norm": math.sqrt(max(norm_sq, 0.0)), "norm_sq": norm_sq,
                "elements": elements, "parameters": parameters,
                "parameters_detail": named}

    def after_backward(self) -> None:
        """反向之后：算梯度摘要（并入在线累积），再通知外部 observer。"""
        summary = self.gradient_summary()
        self.gradients.add("parameters", summary["norm"],
                           elements=summary["elements"])
        self.last_grad_norm = summary["norm"]
        self._note(summary)
        self._note({"event": "after_backward", "step": self.step,
                    "grad_norm": self.last_grad_norm})
        if self.observer and hasattr(self.observer, "after_backward"):
            self.observer.after_backward(self.step)

    def after_step(self) -> None:
        """优化器步进之后：通知外部 observer，步数 +1。"""
        if self.observer and hasattr(self.observer, "after_optimizer_step"):
            self.observer.after_optimizer_step(self.step)
        self._note({"event": "after_step", "step": self.step,
                    "grad_norm": self.last_grad_norm, "loss": self.last_loss})
        self.step += 1

    # ------------------------------------------------------------------ 关闭
    def close(self) -> None:
        """移除全部钩子（模型 / 梯度）、清空存储，并关闭外部 observer。"""
        if self.attachment:
            self.attachment.close()
        if self.observer and hasattr(self.observer, "close"):
            self.observer.close()


def _shape_of(batch: Any) -> Any:
    """批次形状的可序列化描述（张量 → list，其它 → 类型名）。"""
    if isinstance(batch, _torch().Tensor):
        return list(batch.shape)
    return type(batch).__name__


def _loss_of(output: Any) -> Any:
    """从训练输出里取 loss：``output.loss`` 或 ``output["loss"]``（两者都常见的约定）。"""
    loss = getattr(output, "loss", None)
    if loss is None and isinstance(output, Mapping):
        loss = output.get("loss")
    return loss


def _scores_of(output: Any) -> Any:
    """从生成输出里取逐步 logits：``output.scores`` 或 ``output["scores"]``。"""
    scores = getattr(output, "scores", None)
    if scores is None and isinstance(output, Mapping):
        scores = output.get("scores")
    return scores


def _generate_accepts_observer(model: Any) -> bool:
    """``model.generate`` 是否显式接受 ``observer`` / ``on_token``（不认 ``**kwargs``）。"""
    generate = getattr(model, "generate", None)
    if not callable(generate):
        return False
    try:
        params = inspect.signature(generate).parameters
    except (TypeError, ValueError):
        return False
    return "observer" in params or "on_token" in params


def _generate_accepts_kwarg(model: Any, name: str) -> bool:
    """``model.generate`` 是否接受某个命名参数（显式声明或 ``**kwargs``）。"""
    generate = getattr(model, "generate", None)
    if not callable(generate):
        return False
    try:
        params = inspect.signature(generate).parameters
    except (TypeError, ValueError):
        return True  # 读不到签名：保持旧行为，让模型自己报错
    if name in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _sampling_requested(kwargs: Dict[str, Any]) -> bool:
    """非贪心解码（采样 / beam / 非零 temperature 等）必须交给模型自己的 generate。"""
    if kwargs.get("do_sample") is True:
        return True
    beams = kwargs.get("num_beams")
    if beams is not None and not isinstance(beams, bool):
        try:
            if float(beams) > 1:
                return True
        except (TypeError, ValueError):
            pass
    temperature = kwargs.get("temperature")
    if temperature is not None:
        try:
            if float(temperature) > 0:
                return True
        except (TypeError, ValueError):
            pass
    top_p = kwargs.get("top_p")
    if top_p is not None:
        try:
            if float(top_p) < 1.0:
                return True
        except (TypeError, ValueError):
            pass
    top_k = kwargs.get("top_k")
    if top_k is not None:
        try:
            if int(top_k) > 0:
                return True
        except (TypeError, ValueError):
            pass
    return False
