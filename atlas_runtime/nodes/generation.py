# -*- coding: utf-8 -*-
"""统一生成返回与真实贪心解码循环（prefill 一次 + 逐 token KV-cache）。

这个模块只做三件事：

* :class:`GenerationResult` —— ``sequences`` / ``scores`` / ``token_events`` /
  ``cache`` / ``phase`` / ``status`` / ``metadata`` 的统一返回形状；
* :func:`run_greedy_generation` —— 真正使用 ``past_key_values`` 的贪心循环；
  模型不接受 cache 时**显式**回退到全前缀重算，``cache.supported=False`` 并写明原因；
* :func:`result_from_model_generate` —— 把 ``model.generate`` 的不透明输出包成同一形状，
  保留 ``sequences`` 与 token 事件，cache/phase 如实标成不可观测。

设计边界：

* 不硬编码模型名、层数或家族；cache 能力只从 ``forward`` 签名与真实返回值判断。
* ``cache.final_len`` 是**最后一次前向之后**的 cache 长度。KV-cache 循环里最后生成的
  token 尚未回灌，所以它等于 ``prefill_len + decode_steps``，比 ``sequences`` 少 1。
* 本模块不拥有钩子生命周期；``GenerationSession`` 负责 ``AtlasAttachment`` 的
  attach/close（含异常路径）。
"""
from __future__ import annotations

import inspect
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from .cache_length import CacheLengthObservation, cache_length


__all__ = [
    "GenerationResult",
    "cache_length",
    "forward_accepts_kv_cache",
    "looks_like_causal_lm",
    "result_from_model_generate",
    "run_greedy_generation",
]

_MISSING = object()


# ============================================================================
# 统一返回
# ============================================================================
@dataclass
class GenerationResult:
    """一次生成的结构化返回。

    ``sequences`` 是唯一的权威值；其余字段是它的观测/对账附件。
    ``scores`` 只在调用方要求时保留，并且只保留最近 ``max_stored_scores`` 步，
    不会无限存词表张量。为兼容既有调用方，本对象对 ``sequences`` 做了最小张量代理
    （``result[:, n:]`` / ``result["sequences"]`` / ``result.shape`` 仍可用）；
    新代码应直接读 ``result.sequences``。
    """

    sequences: torch.Tensor
    scores: Optional[List[torch.Tensor]] = None
    token_events: List[Dict[str, Any]] = field(default_factory=list)
    cache: Dict[str, Any] = field(default_factory=dict)
    phase: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "ok"
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- 兼容视图（不要在这些属性上做科学判断） --------------------------
    @property
    def logits(self) -> Optional[List[torch.Tensor]]:
        """``scores`` 的别名（按开关保留，可能为 ``None``）。"""
        return self.scores

    @property
    def shape(self):
        return self.sequences.shape

    def __getitem__(self, item):
        if isinstance(item, str):
            if item == "sequences":
                return self.sequences
            if item in ("scores", "logits"):
                return self.scores
            raise KeyError(item)
        return self.sequences[item]

    def __len__(self) -> int:
        return int(self.sequences.shape[0])

    def __iter__(self):
        return iter(self.sequences)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def detach(self):
        return self.sequences.detach()

    def cpu(self):
        return self.sequences.cpu()

    def to(self, *args, **kwargs):
        return self.sequences.to(*args, **kwargs)

    def tolist(self):
        return self.sequences.tolist()

    def summary(self) -> Dict[str, Any]:
        """可序列化摘要（不复制 logits）。"""
        return {
            "status": self.status,
            "sequences": self.sequences.detach().cpu().tolist(),
            "n_new_tokens": self.metadata.get("generated_tokens"),
            "cache": dict(self.cache),
            "phases": [p.get("phase") for p in self.phase],
            "n_token_events": len(self.token_events),
            "metadata": dict(self.metadata),
        }


# ============================================================================
# 小工具
# ============================================================================
def _signature(callable_obj: Any) -> Optional[Dict[str, inspect.Parameter]]:
    try:
        return dict(inspect.signature(callable_obj).parameters)
    except (TypeError, ValueError):
        return None


def _has_var_keyword(params: Optional[Dict[str, inspect.Parameter]]) -> bool:
    return bool(params) and any(p.kind is inspect.Parameter.VAR_KEYWORD
                                for p in params.values())


def forward_accepts_kv_cache(model: Any) -> bool:
    """``forward`` 是否**可能**接受 ``past_key_values`` / ``use_cache``。

    只做签名判断；模型即使接受参数也可能忽略它们，真正的判定在
    :func:`run_greedy_generation` 里检查返回的 ``past_key_values``。
    """
    forward = getattr(model, "forward", None)
    if not callable(forward):
        return False
    params = _signature(forward)
    if params is None:
        return True  # 读不到签名：用一次真实前向去验证（失败会显式回退）
    if "past_key_values" not in params:
        return False
    return "use_cache" in params or _has_var_keyword(params)


def _split_output(output: Any):
    """``(logits, past_key_values, past_key_present)``；不伪造缺失字段。"""
    import torch
    if isinstance(output, torch.Tensor):
        return output, None, False
    if isinstance(output, Mapping):
        logits = output.get("logits")
        if "past_key_values" in output:
            return logits, output.get("past_key_values"), True
        return logits, None, False
    logits = getattr(output, "logits", None)
    past = getattr(output, "past_key_values", _MISSING)
    if logits is None and isinstance(output, (tuple, list)) and output:
        logits = output[0]
        past = output[1] if len(output) > 1 else _MISSING
    if logits is None and isinstance(output, torch.Tensor):
        logits = output
    return logits, (None if past is _MISSING else past), past is not _MISSING


def _last_logits(logits: torch.Tensor, expected_vocab=None) -> torch.Tensor:
    import torch
    if not isinstance(logits, torch.Tensor):
        raise TypeError("model forward logits 必须是 torch.Tensor，得到 %r" % type(logits))
    if expected_vocab is not None and logits.ndim and logits.shape[-1] != expected_vocab:
        raise NotImplementedError(f"needs_backend: output-to-token mapping for {logits.shape[-1]} scores "
                                  f"and a declared vocabulary of {expected_vocab}")
    if logits.dim() not in (2, 3):
        raise ValueError("logits 必须是 (batch, seq, vocab) 或 (batch, vocab)，得到 %s"
                         % (tuple(logits.shape),))
    # Some per-channel quantizers bind scales to the sequence axis. Dequantize
    # those tensors before indexing so their scale coordinates remain valid.
    if logits.is_quantized and logits.qscheme() not in (torch.per_tensor_affine, torch.per_tensor_symmetric):
        logits = logits.dequantize()
    last = logits[:, -1, :] if logits.dim() == 3 else logits
    return last.dequantize() if last.is_quantized else last


def _is_kwarg_rejection(exc: TypeError) -> bool:
    text = str(exc)
    return ("past_key_values" in text or "use_cache" in text
            or "unexpected keyword" in text)


def _call_forward(model: Any, input_ids: torch.Tensor, *, past: Any = None,
                  use_cache: Optional[bool] = None,
                  attention_mask: Optional[torch.Tensor] = None, logits_to_keep=None):
    kwargs: Dict[str, Any] = {"input_ids": input_ids}
    if use_cache is not None:
        kwargs["use_cache"] = bool(use_cache)
        kwargs["past_key_values"] = past
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if logits_to_keep is not None:
        kwargs["logits_to_keep"] = logits_to_keep
    return model(**kwargs)


def _call_plain(model: Any, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None, logits_to_keep=None):
    kwargs: Dict[str, Any] = {"input_ids": input_ids}
    params = _signature(getattr(model, "forward", None))
    if attention_mask is not None and (params is None or "attention_mask" in params
                                       or _has_var_keyword(params)):
        kwargs["attention_mask"] = attention_mask
    if logits_to_keep is not None:
        kwargs["logits_to_keep"] = logits_to_keep
    return model(**kwargs)


def _extend_mask(mask: Optional[torch.Tensor], extra: int,
                 batch: int, device: torch.device) -> Optional[torch.Tensor]:
    import torch
    if mask is None or extra <= 0:
        return mask
    return torch.cat([mask, mask.new_ones((batch, int(extra)))], dim=1)


def _eos_tensor(eos_token_id: Any, batch: int, device: torch.device) -> Optional[torch.Tensor]:
    import torch
    if eos_token_id is None:
        return None
    if isinstance(eos_token_id, (list, tuple)):
        values = [int(v) for v in eos_token_id]
        if len(values) == 1:
            values = values * batch
        if len(values) != batch:
            raise ValueError("eos_token_id 列表长度 %d 与 batch=%d 不一致"
                             % (len(values), batch))
        return torch.tensor(values, dtype=torch.long, device=device)
    return torch.full((batch,), int(eos_token_id), dtype=torch.long, device=device)


def _observe_token(observer: Any, token: int, *, logits: torch.Tensor,
                   index: int, cache_position: Optional[int],
                   cache_len: Optional[int], phase: str) -> Any:
    """调用 observer；只传它签名接受的参数（不因额外字段把回调打崩）。"""
    if observer is None:
        return None
    callback = getattr(observer, "observe_token", None) or getattr(observer, "token_step", None)
    if callback is None:
        return None
    kwargs: Dict[str, Any] = {"logits": logits, "index": index,
                              "cache_position": cache_position,
                              "cache_len": cache_len, "phase": phase}
    params = _signature(callback)
    if params is not None and not _has_var_keyword(params):
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return callback(token, **kwargs)


def _field(config, key):
    return config.get(key) if isinstance(config, Mapping) else getattr(config, key, None)


def _model_config(model, manifest=None):
    config = getattr(model, "config", None)
    supplied = _field(manifest, "config")
    if supplied is not None and all(_field(config, key) is None for key in
                                    ("vocab_size", "text_config", "is_encoder_decoder", "is_decoder")):
        return supplied
    return config


def _has_output_head(model):
    getter = getattr(model, "get_output_embeddings", None)
    try:
        return callable(getter) and getter() is not None
    except (AttributeError, NotImplementedError):
        return False


def _other_output_contract(model, config):
    can_generate = getattr(model, "can_generate", None)
    if _field(config, "is_encoder_decoder"):
        return True
    if not callable(can_generate) or can_generate():
        return False
    # A decoder may expose causal logits without a library-level generate method.
    return not (_field(config, "is_decoder") and _has_output_head(model))


def inferred_output_width(model, manifest=None):
    # A model that explicitly owns its token generation can also own a distinct or padded output vocabulary.
    if callable(getattr(model, "can_generate", None)):
        return None
    config = _model_config(model, manifest)
    return _field(config, "vocab_size") or _field(_field(config, "text_config"), "vocab_size")


def looks_like_causal_lm(model: Any, manifest: Optional[Dict[str, Any]] = None) -> bool:
    """是否是可按 ``input_ids`` 前向的标准 causal LM（不认模型名/家族）。"""
    forward = getattr(model, "forward", None)
    if not callable(forward):
        return False
    params = _signature(forward)
    if params is not None and "input_ids" not in params and not _has_var_keyword(params):
        return False
    config = _model_config(model, manifest)
    if _other_output_contract(model, config):
        return False
    if _field(config, "vocab_size") is not None:
        return True
    can_generate = getattr(model, "can_generate", None)
    return callable(can_generate) and can_generate() and _has_output_head(model)


# ============================================================================
# 真实贪心循环
# ============================================================================
def run_greedy_generation(model: Any, input_ids: torch.Tensor, max_new_tokens: int,
                          eos_token_id: Any = None, use_cache: bool = True,
                          observer: Any = None, *, attention_mask: Optional[torch.Tensor] = None,
                          keep_scores: bool = False, max_stored_scores: int = 32,
                          metadata: Optional[Dict[str, Any]] = None) -> GenerationResult:
    """一次 prefill + 逐步 ``past_key_values`` 解码的真实贪心循环。

    * 模型接受 cache 时：prefill 用完整 prompt，之后每步只送入**新 token**；
      绝不每步重跑完整前缀冒充 cache。
    * 模型不接受 cache（签名拒绝、或返回 ``past_key_values=None``）时：显式回退到
      全前缀重算，``cache.supported=False`` 且 ``cache.reason`` 写明哪一步失败。
    * 每一步都调用 ``observer.observe_token(token, logits=..., index=step+1, ...)``。
    """
    import torch
    if _other_output_contract(model, _model_config(model)):
        raise NotImplementedError("needs_backend: a decoder-only next-token forward for this model")
    expected_vocab = inferred_output_width(model)
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.as_tensor(input_ids, dtype=torch.long)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.dim() != 2 or input_ids.shape[1] < 1:
        raise ValueError("input_ids 必须是 (batch, seq) 且 seq >= 1")
    max_new = int(max_new_tokens)
    if max_new < 1:
        raise ValueError("max_new_tokens 必须是正整数")
    max_stored = max(1, int(max_stored_scores))
    batch, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    device = input_ids.device

    cache: Dict[str, Any] = {
        "supported": False,
        "requested": bool(use_cache),
        "prefill_len": prompt_len,
        "decode_steps": 0,
        "final_len": None,
        "positions": [],
        "lengths": [],
        "consistent": None,
        "length_observable": False,
        "source": "full_prefix_recompute",
        "reason": None,
    }
    calls = {"prefill": 0, "decode": 0, "full_prefix_recompute": 0}
    phase: List[Dict[str, Any]] = []
    token_events: List[Dict[str, Any]] = []
    scores: List[torch.Tensor] = []
    scores_dropped = 0

    # ---- prefill：只跑一次 -------------------------------------------------
    past = None
    logits = None
    out = None
    clock = CacheLengthObservation()
    if use_cache and forward_accepts_kv_cache(model):
        try:
            out = _call_forward(model, input_ids, past=None, use_cache=True,
                                attention_mask=attention_mask)
        except TypeError as exc:
            if not _is_kwarg_rejection(exc):
                raise
            cache["reason"] = ("forward rejected past_key_values/use_cache (%s); "
                               "fell back to full-prefix recompute" % exc)
        else:
            calls["prefill"] += 1
            logits, past, past_present = _split_output(out)
            if logits is None:
                raise RuntimeError("model forward returned no logits")
            if not past_present or past is None:
                cache["reason"] = ("forward accepted use_cache but returned no "
                                   "past_key_values; full-prefix recompute")
                past = None
            else:
                length = clock.observe(past, prompt_len)
                cache["supported"] = True
                cache["source"] = "kv_cache"
                cache["length_observable"] = length is not None
                if length is None:
                    cache["reason"] = ("past_key_values returned but cache length is "
                                       "unreadable; cache reconciliation incomplete")
                elif int(length) != prompt_len:
                    cache["consistent"] = False
                    cache["reason"] = ("prefill cache length %d != prompt length %d"
                                       % (int(length), prompt_len))
                else:
                    cache["consistent"] = True
    elif not use_cache:
        cache["reason"] = "use_cache=False requested; full-prefix recompute"
    else:
        cache["reason"] = ("model forward does not accept past_key_values/use_cache; "
                           "full-prefix recompute")

    if out is None:
        out = _call_plain(model, input_ids, attention_mask=attention_mask)
        calls["prefill"] += 1
        logits, _ignored, _present = _split_output(out)
        if logits is None:
            raise RuntimeError("model forward returned no logits")
        past = None

    # ---- 逐步解码 ----------------------------------------------------------
    seq = input_ids
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    eos = _eos_tensor(eos_token_id, batch, device)
    generated = 0
    decode_steps = 0
    for step in range(max_new):
        last = _last_logits(logits, expected_vocab)  # (batch, vocab)
        next_ids = torch.argmax(last, dim=-1)
        if keep_scores:
            scores.append(last.detach().to("cpu").clone())
            if len(scores) > max_stored:
                scores.pop(0)
                scores_dropped += 1
        values = [int(v) for v in next_ids.detach().to("cpu").tolist()]
        seq = torch.cat([seq, next_ids.view(batch, 1).to(device=device)], dim=1)
        generated += 1

        phase_name = "prefill" if step == 0 else "decode"
        forward_kind = ("prefill" if step == 0
                        else ("decode" if cache["supported"] else "full_prefix_recompute"))
        clen = clock.length if cache["supported"] else None
        position = prompt_len + step
        entry = {
            "phase": phase_name,
            "step": step,
            "forward": forward_kind,
            "input_len": prompt_len if step == 0 else (1 if forward_kind == "decode"
                                                       else prompt_len + step),
            "sequence_len": prompt_len + step + 1,
            "position": position,
            "cache_supported": bool(cache["supported"]),
            "cache_len": clen,
        }
        phase.append(entry)
        cache["positions"].append(position)
        cache["lengths"].append(clen)
        if cache["supported"] and clen is not None and int(clen) != position:
            cache["consistent"] = False
            cache["reason"] = ("cache length %d != expected %d at step %d"
                               % (int(clen), position, step))

        for row, token in enumerate(values):
            token_events.append({
                "event": "token", "status": "ok", "index": step + 1,
                "token": token, "total_tokens": step + 1,
                "position": position, "cache_position": position,
                "cache_len": clen, "phase": phase_name,
            })
            if observer is not None:
                row_logits = last[row:row + 1] if batch > 1 else last
                _observe_token(observer, token, logits=row_logits, index=step + 1,
                               cache_position=position, cache_len=clen,
                               phase=phase_name)

        if eos is not None:
            finished = finished | (next_ids == eos)
            if bool(finished.all()):
                break
        if step + 1 >= max_new:
            break

        # ---- 下一步 logits -------------------------------------------------
        decode_steps += 1
        mask = _extend_mask(attention_mask, step + 1, batch, device)
        if cache["supported"]:
            try:
                out = _call_forward(model, next_ids.view(batch, 1), past=past,
                                    use_cache=True, attention_mask=mask)
            except TypeError as exc:
                if not _is_kwarg_rejection(exc):
                    raise
                cache["supported"] = False
                cache["source"] = "full_prefix_recompute"
                past = None
                cache["reason"] = ("decode forward rejected past_key_values/use_cache (%s); "
                                   "fell back to full-prefix recompute" % exc)
                out = _call_plain(model, seq, attention_mask=mask)
                calls["full_prefix_recompute"] += 1
            else:
                calls["decode"] += 1
                new_logits, new_past, new_present = _split_output(out)
                if new_logits is None:
                    raise RuntimeError("decode forward returned no logits")
                if not new_present or new_past is None:
                    cache["supported"] = False
                    cache["source"] = "full_prefix_recompute"
                    past = None
                    cache["reason"] = ("decode forward returned no past_key_values; "
                                       "fell back to full-prefix recompute")
                    out = _call_plain(model, seq, attention_mask=mask)
                    calls["full_prefix_recompute"] += 1
                else:
                    logits, past = new_logits, new_past
                    clock.observe(past, 1)
                    if clock.length is not None and not cache["length_observable"]:
                        cache["length_observable"] = True
                        cache["reason"] = None
                    continue
        else:
            out = _call_plain(model, seq, attention_mask=mask)
            calls["full_prefix_recompute"] += 1
        logits, _ignored, _present = _split_output(out)
        if logits is None:
            raise RuntimeError("model forward returned no logits")

    # ---- 收尾对账 ----------------------------------------------------------
    cache["decode_steps"] = decode_steps
    final_len = clock.length if cache["supported"] else None
    cache["final_len"] = final_len
    cache["length_source"] = clock.source if cache["supported"] else None
    if cache["length_source"] == "observed_tensor_growth":
        cache["growth_witnesses"] = clock.growth_witnesses()
    if cache["supported"]:
        expected = prompt_len + max(0, generated - 1)
        if final_len is not None:
            if int(final_len) != expected:
                cache["consistent"] = False
                cache["reason"] = ("final cache length %d != expected %d"
                                   % (int(final_len), expected))
            elif cache["consistent"] is None:
                cache["consistent"] = True
        else:
            if cache["consistent"] is not False:
                cache["consistent"] = None
            cache["reason"] = cache["reason"] or "cache length unreadable at end of generation"

    info = dict(metadata or {})
    info.update({
        "mode": cache["source"],
        "model_class": type(model).__name__,
        "prompt_len": prompt_len,
        "batch": batch,
        "generated_tokens": generated,
        "prefill_calls": calls["prefill"],
        "decode_calls": calls["decode"],
        "full_prefix_recompute_calls": calls["full_prefix_recompute"],
        "requested_use_cache": bool(use_cache),
        "keep_scores": bool(keep_scores),
        "scores_stored": len(scores),
        "scores_dropped": scores_dropped,
    })
    return GenerationResult(
        sequences=seq,
        scores=scores or None,
        token_events=token_events,
        cache=cache,
        phase=phase,
        status="ok" if generated else "missing",
        metadata=info,
    )


# ============================================================================
# model.generate 路径的统一包装
# ============================================================================
def _sequences_of(output: Any) -> torch.Tensor:
    import torch
    if isinstance(output, GenerationResult):
        return output.sequences
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, Mapping):
        sequence = output.get("sequences")
    else:
        sequence = getattr(output, "sequences", None)
    if sequence is None and isinstance(output, (tuple, list)) and output:
        sequence = output[0]
    if sequence is None:
        raise ValueError("generation output has no sequences")
    if not isinstance(sequence, torch.Tensor):
        sequence = torch.as_tensor(sequence, dtype=torch.long)
    return sequence


def _scores_of(output: Any) -> Optional[List[Any]]:
    import torch
    if isinstance(output, GenerationResult):
        return output.scores
    if isinstance(output, Mapping):
        scores = output.get("scores")
    else:
        scores = getattr(output, "scores", None)
    if scores is None:
        return None
    if isinstance(scores, torch.Tensor):
        return [scores]
    return list(scores)


def _input_len(input_ids: Any) -> Optional[int]:
    import torch
    if isinstance(input_ids, torch.Tensor):
        return int(input_ids.shape[-1]) if input_ids.dim() >= 1 else None
    if isinstance(input_ids, (list, tuple)):
        return len(input_ids)
    return None


def result_from_model_generate(output: Any, *, input_ids: Any = None,
                               token_events: Optional[Iterable[Dict[str, Any]]] = None,
                               keep_scores: bool = True,
                               max_stored_scores: int = 32,
                               reason: Optional[str] = None,
                               metadata: Optional[Dict[str, Any]] = None) -> GenerationResult:
    """把 ``model.generate`` 的输出包成 :class:`GenerationResult`。

    ``model.generate`` 不暴露 prefill/decode，也不暴露 KV cache，所以
    ``phase`` 为空、``cache.supported=False``、``cache.reason`` 写明不可观测；
    不根据 ``sequences`` 长度倒推内部步数。
    """
    sequences = _sequences_of(output)
    prompt_len = _input_len(input_ids)
    max_stored = max(1, int(max_stored_scores))
    raw_scores = _scores_of(output) if keep_scores else None
    scores: Optional[List[torch.Tensor]] = None
    dropped = 0
    if raw_scores:
        kept = list(raw_scores)
        if len(kept) > max_stored:
            dropped = len(kept) - max_stored
            kept = kept[-max_stored:]
        scores = kept
    cache = {
        "supported": False,
        "requested": None,
        "prefill_len": prompt_len,
        "decode_steps": None,
        "final_len": None,
        "positions": [],
        "lengths": [],
        "consistent": None,
        "length_observable": False,
        "source": "model_generate",
        "reason": reason or ("model.generate is opaque: it exposes no prefill/decode "
                             "phases and no KV cache"),
    }
    info = dict(metadata or {})
    info.update({
        "mode": "model_generate",
        "prompt_len": prompt_len,
        "generated_tokens": (int(sequences.shape[-1]) - prompt_len
                             if prompt_len is not None and sequences.dim() >= 1 else None),
        "keep_scores": bool(keep_scores),
        "scores_stored": len(scores or []),
        "scores_dropped": dropped,
    })
    return GenerationResult(
        sequences=sequences,
        scores=scores,
        token_events=list(token_events or []),
        cache=cache,
        phase=[],
        status="ok",
        metadata=info,
    )
