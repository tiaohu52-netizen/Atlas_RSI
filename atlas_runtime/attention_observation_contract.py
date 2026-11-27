"""Wire identity and exact tensor payloads for a single observed attention call."""
from base64 import b64decode
from hashlib import sha256
import math
import sys

from atlas_runtime.contract.generated import schema_id
from .cooperative_lineage import digest


ATTENTION_OBSERVATION_SCHEMA = OBSERVATION_SCHEMA = schema_id("attention_observation")
ATTENTION_KERNEL_OBSERVATION_SCHEMA = ATTENTION_EVENT_SCHEMA = EVENT_SCHEMA = schema_id("attention_kernel_observation")
TENSOR_DTYPES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8, "bool": 1}


def verify_event(event):
    """Check the content identity, including tensor and mask payloads."""
    if not isinstance(event, dict) or event.get("schema") != EVENT_SCHEMA:
        raise ValueError("expected a typed attention call observation")
    actual = digest({key: value for key, value in event.items() if key != "event_id"})
    if event.get("event_id") != actual:
        raise ValueError("attention event differs from its content identity")
    if event.get("status") == "observed" and not all(
            isinstance(event.get(key), str) and event[key]
            for key in ("revision", "frame_id")):
        raise ValueError("observed attention needs a verified model revision and frame identity")


def _verify_coordinates(event, tensors, mask):
    scores = event.get("score_shape")
    q, k, v = (tensors[role]["shape"] for role in ("query", "key", "value"))
    if (not isinstance(scores, list) or len(scores) < 2 or any(type(n) is not int or n < 1 for n in scores)
            or any(len(shape) < 2 or not all(shape) for shape in (q, k, v))):
        raise ValueError("invalid recorded attention coordinates")
    if q[-1] != k[-1] or k[-2] != v[-2] or scores[-2:] != [q[-2], k[-2]]:
        raise ValueError("attention operands differ from their recorded score coordinates")
    dtype = tensors["query"]["dtype"]
    if dtype == "bool" or any(tensors[role]["dtype"] != dtype for role in ("key", "value")):
        raise ValueError("attention Q/K/V require a common floating dtype")
    leading = [shape[:-2] for shape in (q, k, v)]
    head_map = event.get("kv_head_map")
    if event.get("enable_gqa"):
        if (not all(leading) or len(scores) < 3 or event.get("head_axis") != -1 or k[-3] != v[-3]
                or q[-3] != scores[-3] or q[-3] % k[-3]
                or head_map != [i // (q[-3] // k[-3]) for i in range(q[-3])]):
            raise ValueError("the recorded GQA map differs from the operand heads")
        leading = [shape[:-1] for shape in leading]
        scores = [*scores[:-3], *scores[-2:]]
    elif head_map is not None:
        raise ValueError("a GQA map requires the recorded GQA flag")

    def broadcasts(shape, target):
        return len(shape) <= len(target) and all(a in (1, b) for a, b in zip(reversed(shape), reversed(target)))

    rank = max(map(len, leading))
    padded = [[1] * (rank - len(shape)) + shape for shape in leading]
    if not all(broadcasts(shape, scores[:-2]) for shape in leading) or [
            max(axis) for axis in zip(*padded)] != scores[:-2]:
        raise ValueError("the operand leading axes do not fit the recorded score axes")
    mask_payload = mask.get("tensor")
    if mask_payload is not None:
        score_shape = event["score_shape"]
        if (mask["kind"] not in ("boolean", "additive") or (mask["kind"] == "boolean") != (mask_payload["dtype"] == "bool")
                or not broadcasts(mask_payload["shape"], score_shape)):
            raise ValueError("the recorded mask dtype or layout differs from its declared semantics")
    if event["is_causal"] and mask["kind"] != "none":
        raise ValueError("causal attention replay requires its recorded implicit support alone")


def verify_observation(attention, *, require_available=True):
    """Verify same-call evidence and reject archives that cannot supply Q/K/V for replay."""
    if (not isinstance(attention, dict) or attention.get("schema") != OBSERVATION_SCHEMA
            or not isinstance(attention.get("events"), list)):
        raise ValueError("expected an atomic attention observation collection")
    frame, revision = attention.get("frame_id"), attention.get("revision")
    if not isinstance(frame, str) or not frame or (revision is not None and (not isinstance(revision, str) or not revision)):
        raise ValueError("the attention observation needs its measured frame and revision")
    subject = attention.get("subject")
    if subject is not None and (not isinstance(subject, dict) or subject.get("frame") != frame
                                or subject.get("revision") != revision):
        raise ValueError("the supplied subject differs from the captured frame or revision")
    event_ids, ordinals = set(), set()
    available = False
    for event in attention["events"]:
        verify_event(event)
        if event.get("subject") != subject or event.get("frame_id") != frame or event.get("revision") != revision:
            raise ValueError("attention kernel event is outside the observed frame and revision")
        event_id, ordinal = event["event_id"], event.get("ordinal")
        if type(ordinal) is not int or ordinal < 0 or event_id in event_ids or ordinal in ordinals:
            raise ValueError("duplicate or invalid observed attention kernel event")
        event_ids.add(event_id)
        ordinals.add(ordinal)
        tensors, mask = event.get("tensors", {}), event.get("mask", {})
        if not isinstance(tensors, dict) or not isinstance(mask, dict):
            raise ValueError("invalid attention tensor or mask evidence")
        for operand in tensors.values():
            _tensor_data(operand)
        if "tensor" in mask:
            _tensor_data(mask["tensor"])
        counterpart = event.get("decoded_cache")
        if counterpart is not None:
            if not isinstance(counterpart, dict) or not isinstance(counterpart.get("tensors"), dict):
                raise ValueError("invalid decoded attention cache evidence")
            for operand in counterpart["tensors"].values():
                _tensor_data(operand)
        support = mask.get("kind") == "none" or (
            mask.get("kind") in ("boolean", "additive") and "tensor" in mask)
        scale = event.get("scale")
        if (event.get("status") == "observed" and {"query", "key", "value"} <= tensors.keys()
                and support and type(scale) in (int, float) and math.isfinite(scale)
                and type(event.get("is_causal")) is bool and type(event.get("dropout_p")) in (int, float)
                and event["dropout_p"] == 0
                and (not event["is_causal"] or event.get("causal_alignment") == "upper_left")):
            _verify_coordinates(event, tensors, mask)
            available = True
    if require_available and not available:
        raise ValueError("no verified attention call supplies replayable Q/K/V and support")


def _tensor_data(entry):
    if not isinstance(entry, dict) or not isinstance(entry.get("bytes"), dict):
        raise ValueError("invalid lossless attention tensor descriptor")

    shape, dtype, payload = entry["shape"], entry["dtype"], entry["bytes"]
    if (not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape)
            or dtype not in TENSOR_DTYPES
            or payload["encoding"] != "base64" or payload["byte_order"] != "little"):
        raise ValueError("invalid lossless attention tensor descriptor")
    if sys.byteorder != "little":
        raise NotImplementedError("attention tensor decoding needs a little-endian host")
    raw = b64decode(payload["data_base64"], validate=True)
    if math.prod(shape) * TENSOR_DTYPES[dtype] != len(raw):
        raise ValueError("attention tensor bytes do not match its shape and dtype")
    if payload["sha256"] != "sha256:" + sha256(raw).hexdigest():
        raise ValueError("attention tensor differs from its content identity")
    return shape, dtype, raw


def decode_tensor(entry):
    """Verify and decode logical row-major storage without converting its element dtype."""
    import torch

    shape, dtype, raw = _tensor_data(entry)
    storage_dtype = getattr(torch, dtype)
    if not raw:
        return torch.empty(shape, dtype=storage_dtype)
    return torch.frombuffer(bytearray(raw), dtype=storage_dtype).reshape(shape)
