"""Record operands of attention operators actually entered by one ordinary forward."""
from copy import deepcopy
import math

import torch
from torch.overrides import TorchFunctionMode

from .attention_observation_contract import EVENT_SCHEMA, OBSERVATION_SCHEMA, TENSOR_DTYPES, decode_tensor, verify_event
from .cooperative_lineage import digest
from .forward_observe import _frame, _tensor_inputs
from .forward_observe_values import byte_payload, tensor_bytes
from .model_identity import state_sha256


_FIELDS = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")
_QKV = _FIELDS[:3]
_DEFAULTS = dict(attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False)
_SNAPSHOT_ERRORS = (TypeError, AttributeError, ValueError, RuntimeError)
_FRAME_FIELDS = {"input_ids", "args", "kwargs"}
_UNSET = object()


class AttentionContractViolation(ValueError):
    """这次调用的操作数/参数不满足**可观察契约**（undetermined），不是能力缺失。

    与 ``NotImplementedError``（``needs_backend``：缺后端）分开：本类只表示这次
    输入不可观察，Atlas 不据此判断该算子或该模型做不到。
    """


def _options(request):
    frame = request.get("frame", {key: value for key, value in request.items() if key in _FRAME_FIELDS})
    if "frame" in request and (_FRAME_FIELDS.intersection(request)
                               or not isinstance(frame, dict) or frame.keys() - _FRAME_FIELDS):
        raise ValueError("use either a frame object with input_ids/args/kwargs or top-level forward inputs")
    arguments = _frame(frame)
    calls = request.get("calls")
    if calls is not None and (not isinstance(calls, list) or any(type(i) is not int or i < 0 for i in calls)
                              or len(set(calls)) != len(calls)):
        raise ValueError("calls must be distinct nonnegative attention call ordinals")
    retain = request.get("retain", list(_QKV))
    if (not isinstance(retain, list) or any(type(role) is not str or role not in (*_QKV, "output") for role in retain)
            or len(set(retain)) != len(retain)):
        raise ValueError("retain must list distinct query, key, value or output roles")
    budget = request.get("max_retained_bytes", 16 * 1024 * 1024)
    if type(budget) is not int or budget < 0:
        raise ValueError("max_retained_bytes must be a nonnegative integer")
    return frame, arguments, set(calls) if calls is not None else None, retain, budget


def _ordinary(tensor):
    return (type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.layout == torch.strided
            and not tensor.is_nested and not tensor.is_quantized and not tensor.is_meta)


def _dtype(tensor):
    return str(tensor.dtype).removeprefix("torch.")


def _tensor_size(tensor):
    return tensor.numel() * tensor.element_size()


def _snapshot(tensor, *, sequence_axes):
    return {
        "shape": list(tensor.shape), "dtype": _dtype(tensor), "device": str(tensor.device),
        "stride": list(tensor.stride()), "storage_offset": tensor.storage_offset(),
        "layout": sequence_axes,
        "bytes": byte_payload(tensor_bytes(tensor)),
    }


def _layout(tensor):
    return {"batch_axes": list(range(max(tensor.ndim - 3, 0))),
            "head_axis": -3 if tensor.ndim >= 3 else None, "position_axis": -2, "feature_axis": -1}


def _parameters(args, kwargs):
    return {**_DEFAULTS, **dict(zip(_FIELDS, args)), **kwargs}


def _coordinates(q, k, v, gqa):
    if not all(_ordinary(t) and _dtype(t) in TENSOR_DTYPES and t.is_floating_point()
               and t.ndim >= 2 and t.numel() for t in (q, k, v)):
        raise AttentionContractViolation("attention operands violate the observation contract: nonempty ordinary strided floating tensors with matrix axes are required")
    if torch.is_autocast_enabled(q.device.type):
        raise AttentionContractViolation("autocast violates the observation contract: operands may be converted after this API boundary; observe outside autocast")
    if q.shape[-1] != k.shape[-1] or k.shape[-2] != v.shape[-2]:
        raise AttentionContractViolation("attention operands violate the observation contract: feature width and key/value positions must agree")
    head_map = None
    leading = [tuple(t.shape[:-2]) for t in (q, k, v)]
    if gqa:
        if not all(sh for sh in leading) or k.shape[-3] != v.shape[-3] or q.shape[-3] % k.shape[-3]:
            raise AttentionContractViolation("attention GQA violates the observation contract: head counts do not describe contiguous equal-sized groups")
        width = q.shape[-3] // k.shape[-3]
        head_map = [head // width for head in range(q.shape[-3])]
        leading = [(*shape[:-1], q.shape[-3]) for shape in leading]
    scores = (*torch.broadcast_shapes(*leading), q.shape[-2], k.shape[-2])
    return scores, head_map


def _mask_descriptor(mask, causal):
    if mask is None:
        return {"kind": "none"}
    if causal:
        return {"kind": "unsupported", "reason": "combined causal flag and explicit mask need backend-specific semantics"}
    if not _ordinary(mask):
        return {"kind": "unsupported", "reason": f"uninterpreted attention mask {type(mask).__qualname__}"}
    if mask.dtype == torch.bool:
        return {"kind": "boolean", "true_means": "visible"}
    if _dtype(mask) in TENSOR_DTYPES and mask.is_floating_point():
        return {"kind": "additive", "addition": "pre-softmax score", "negative_infinity": "excluded"}
    return {"kind": "unsupported", "reason": "attention mask has no supported boolean or floating semantics"}


class _AttentionCalls(TorchFunctionMode):
    def __init__(self, calls, retain, budget):
        self.selected = calls
        self.retain = retain
        self.budget = budget
        self.used = 0
        self.calls = 0
        self.events = []
        self.functional = torch._C._nn.scaled_dot_product_attention
        self.aten_packet = torch.ops.aten.scaled_dot_product_attention
        self.aten = self.aten_packet.default

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is self.functional:
            boundary = "torch.nn.functional.scaled_dot_product_attention"
        elif func is self.aten or func is self.aten_packet:
            boundary = "aten::scaled_dot_product_attention"
        else:
            return func(*args, **kwargs)
        ordinal = self.calls
        self.calls += 1
        if self.selected is not None and ordinal not in self.selected:
            return func(*args, **kwargs)
        event = {"schema": EVENT_SCHEMA, "ordinal": ordinal, "boundary": boundary,
                 "status": "observed", "tensors": {}}
        try:
            self._before(event, _parameters(args, kwargs))
        except _SNAPSHOT_ERRORS as exc:
            event.update(status="unsupported", reason=str(exc), tensors={})
            event.get("mask", {}).pop("tensor", None)

        output = func(*args, **kwargs)
        if event["status"] == "observed" and "output" in self.retain:
            try:
                self._output(event, output)
            except _SNAPSHOT_ERRORS as exc:
                event.update(status="unsupported", reason=str(exc), tensors={})
                event["mask"].pop("tensor", None)
        if event["status"] == "observed":
            self.used += event["retained_bytes"]
        else:
            event["retained_bytes"] = 0
        self.events.append(event)
        return output

    def _before(self, event, parameters):
        q, k, v = (parameters[name] for name in _QKV)
        causal, gqa, scale, dropout = (parameters[name] for name in ("is_causal", "enable_gqa", "scale", "dropout_p"))
        mask = parameters["attn_mask"]
        event.update(is_causal=causal, causal_alignment="upper_left" if causal else None,
                     enable_gqa=gqa, dropout_p=float(dropout) if math.isfinite(dropout) else None,
                     scale_argument=float(scale) if scale is not None and math.isfinite(scale) else None,
                     mask=_mask_descriptor(mask, causal), operand_layouts={})
        for role, tensor in zip(_QKV, (q, k, v)):
            if _ordinary(tensor) and tensor.ndim >= 2:
                event["operand_layouts"][role] = {"shape": list(tensor.shape), "stride": list(tensor.stride()),
                                                  "dtype": _dtype(tensor), "layout": _layout(tensor)}
        scores, head_map = _coordinates(q, k, v, gqa)
        event.update(score_shape=list(scores), kv_head_map=head_map,
                     head_axis=-1 if head_map is not None else None,
                     scale=1 / math.sqrt(q.shape[-1]) if scale is None else event["scale_argument"],
                     scale_source="inverse_sqrt_query_width" if scale is None else "explicit")
        if event["mask"]["kind"] == "unsupported":
            raise NotImplementedError("needs_backend: %s" % event["mask"]["reason"])
        if event["scale"] is None or dropout != 0:
            raise AttentionContractViolation("attention parameters violate the observation contract: a finite scale and zero dropout are required for deterministic attention")
        if mask is not None and tuple(torch.broadcast_shapes(mask.shape, scores)) != scores:
            raise AttentionContractViolation("attention mask violates the observation contract: it does not broadcast to the observed score coordinates")

        tensors = {role: parameters[role] for role in self.retain if role != "output"}
        size = sum(_tensor_size(tensor) for tensor in tensors.values())
        if mask is not None:
            size += _tensor_size(mask)
        output_size = math.prod((*scores[:-1], v.shape[-1])) * q.element_size() if "output" in self.retain else 0
        event["required_bytes"] = size + output_size
        if self.used + event["required_bytes"] > self.budget:
            event.update(status="budget", reason="event exceeds remaining max_retained_bytes")
            return
        if event["mask"]["kind"] == "additive" and (mask.isnan() | mask.isposinf()).any().item():
            event["mask"] = {"kind": "unsupported", "reason": "additive attention has NaN or positive infinity"}
            raise AttentionContractViolation("attention mask violates the observation contract: %s" % event["mask"]["reason"])
        event["tensors"] = {role: _snapshot(tensor, sequence_axes=_layout(tensor)) for role, tensor in tensors.items()}
        if mask is not None:
            mask_layout = {"score_axes": list(range(len(scores) - mask.ndim, len(scores)))}
            event["mask"]["tensor"] = _snapshot(mask, sequence_axes=mask_layout)
        event["retained_bytes"] = size

    def _output(self, event, output):
        if not _ordinary(output) or _dtype(output) not in TENSOR_DTYPES:
            raise AttentionContractViolation("attention output violates the observation contract: no lossless ordinary tensor representation")
        size = event["retained_bytes"] + _tensor_size(output)
        event["required_bytes"] = size
        if self.used + size > self.budget:
            event.update(status="budget", reason="event exceeds remaining max_retained_bytes", tensors={})
            event["mask"].pop("tensor", None)
            return
        event["tensors"]["output"] = _snapshot(output, sequence_axes=_layout(output))
        event["retained_bytes"] = size


def _state(model):
    try:
        return state_sha256(model, 4 * 1024 * 1024, include_nonpersistent=True), None
    except _SNAPSHOT_ERRORS as exc:
        return None, str(exc)


class AttentionScope:
    """Observe one host-selected forward and return its original output unchanged."""

    def __init__(self, loaded, request, device, *, checkpoint=_UNSET, subject_context=None):
        from .research_context import canonical_model, checkpoint_fingerprint, frame_fingerprint

        frame, self.arguments, calls, retain, budget = _options(request)
        self.capture = _AttentionCalls(calls, retain, budget)
        self.model = loaded.model
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.request = request
        manifest, meta = getattr(loaded, "manifest", None) or {}, getattr(loaded, "meta", None) or {}
        model_spec = canonical_model(request["model"]) if "model" in request else None
        loaded_spec = meta.get("spec") or manifest.get("spec")
        if isinstance(loaded_spec, str) and loaded_spec:
            loaded_spec = canonical_model(loaded_spec)
            if model_spec is not None and model_spec != loaded_spec:
                raise ValueError("the loaded model spec differs from the selected model")
            model_spec = loaded_spec
        if checkpoint is _UNSET:
            checkpoint = checkpoint_fingerprint(model_spec) if model_spec is not None else None
        if "expected_checkpoint" in request and request["expected_checkpoint"] != checkpoint:
            raise ValueError("the local checkpoint differs from the selected checkpoint identity")
        self.subject = {"model": model_spec, "checkpoint": checkpoint, "revision": None,
                        "frame": frame_fingerprint(frame), "device": str(self.device)}
        if subject_context is not None:
            if not isinstance(subject_context, dict) or self.subject.keys() & subject_context.keys():
                raise ValueError("attached attention context cannot replace the measured subject")
            # An established host can attest additional live-session facts. Snapshot them before invoking.
            context = deepcopy(subject_context)
            digest(context)
            self.subject.update(context)
        self.provenance = {"model_type": f"{type(self.model).__module__}.{type(self.model).__qualname__}",
                           "adapter": meta.get("adapter") or manifest.get("adapter"),
                           "device": str(self.device), "torch": str(torch.__version__),
                           "observer": "torch.overrides.TorchFunctionMode",
                           "scope": "eager SDPA operator entry and optional returned tensor in this observed execution"}
        self.started = False
        self.result = None

    def invoke(self, call=None):
        if self.started:
            raise ValueError("an attention observation scope can invoke only one model forward")
        if call is None:
            call = self.model if callable(self.model) else getattr(self.model, "forward", None)
        if not callable(call):
            raise NotImplementedError("needs_backend: this model has no callable forward surface")
        raw_args, raw_kwargs = self.arguments
        args, kwargs = _tensor_inputs(raw_args, self.device), _tensor_inputs(raw_kwargs, self.device)
        before, before_error = _state(self.model)
        if "expected_revision" in self.request and self.request["expected_revision"] != before:
            raise ValueError("the loaded model differs from the selected revision")
        self.started = True
        with self.capture:
            output = call(*args, **kwargs)
        after, after_error = _state(self.model)
        self.result = self._finish(before, after, before_error or after_error)
        return output

    def report(self):
        if self.result is None:
            raise ValueError("the scoped model forward has not completed")
        return self.result

    def _finish(self, before, after, state_error):
        capture = self.capture
        revision = before if before == after else None
        frame_id = self.subject["frame"]
        self.subject["revision"] = revision
        gaps = []
        if revision is None:
            reason = state_error or "stored model state changed during the selected forward"
            gaps.append({"kind": "revision_unverified", "reason": reason})
            for event in capture.events:
                if event["status"] == "observed":
                    event.update(status="unsupported", reason=reason)
        for event in capture.events:
            event.update(revision=revision, frame_id=frame_id, provenance=self.provenance, subject=self.subject)
            event["event_id"] = digest(event)
        missing = sorted(capture.selected - {e["ordinal"] for e in capture.events}) if capture.selected is not None else []
        if not capture.calls:
            gaps.append({"kind": "boundary_unobserved",
                         "reason": "no supported eager SDPA callable was entered during this forward"})
        if missing:
            gaps.append({"kind": "calls_unobserved", "ordinals": missing})
        states = {event["status"] for event in capture.events}
        status = ("unobserved" if not states else
                  "observed" if states == {"observed"} and not missing else
                  "partial" if "observed" in states else
                  "budget" if states == {"budget"} else "unsupported")
        return {"schema": OBSERVATION_SCHEMA, "status": status, "model_forward_calls": 1,
                "total_attention_calls": capture.calls, "events": capture.events, "gaps": gaps,
                "revision": revision, "state_before": before, "state_after": after, "frame_id": frame_id,
                "retained_bytes": capture.used, "max_retained_bytes": capture.budget,
                "provenance": self.provenance, "subject": self.subject}


def run_attention_observation(loaded, request, device, *, checkpoint=_UNSET):
    """Observe the normal model call without selecting or replaying an attention backend."""
    capture = AttentionScope(loaded, request, device, checkpoint=checkpoint)
    with torch.no_grad():
        capture.invoke()
    return capture.report()
