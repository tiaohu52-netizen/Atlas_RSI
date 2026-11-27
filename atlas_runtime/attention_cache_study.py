"""Compute local cache sensitivity and paired controls from atomic kernel events."""

from atlas_runtime.contract.generated import schema_id

BOUND_SCHEMA = schema_id("attention_cache_bound")
SUMMARY_SCHEMA = schema_id("attention_cache_bound_summary")

_ROLES = ("query", "key", "value")
_KV = ("key", "value")
_CONDITION = (
    "For shared visible support with fixed query, scale and additive bias, each visible key displacement has "
    "L2 <= eK and each visible value displacement has L2 <= eV. TV <= tanh(C*eK/2) and context L2 <= "
    "D*TV_upper + eV, with C=scaled_query_l2_upper and D=value_box_diameter_upper per row. "
    "Singleton support has TV=0."
)


def _control_options(comparison):
    if comparison is None:
        return {"kind": "symmetric_grid", "bits": 8}
    if not isinstance(comparison, dict):
        raise ValueError("comparison needs a named cache representation or a decoded pair")
    kind = comparison.get("kind")
    fields = {"symmetric_grid": {"bits", "group"}, "decoded": {"events"}, "conditional_only": set()}
    if not isinstance(kind, str) or kind not in fields or set(comparison) - {"kind", *fields[kind]}:
        raise ValueError("unrecognized attention cache comparison")
    if kind == "symmetric_grid":
        bits, group = comparison.get("bits"), comparison.get("group")
        if type(bits) is not int or not 2 <= bits <= 8 or (group is not None and (type(group) is not int or group < 1)):
            raise ValueError("symmetric_grid needs bits in [2, 8] and an optional positive feature group size")
    if kind == "decoded" and (not isinstance(comparison.get("events"), dict) or not comparison["events"]):
        raise ValueError("decoded comparison requires pairs indexed by reference event_id")
    return comparison


def _kernel(event, decode_tensor):
    import math
    import torch

    scale = event.get("scale")
    dropout = event.get("dropout_p")
    if (type(scale) not in (int, float) or not math.isfinite(scale) or type(dropout) not in (int, float)
            or type(event.get("is_causal")) is not bool or dropout != 0):
        raise ValueError("kernel evidence requires an effective scale, known causal support and zero dropout")
    source = event["tensors"]
    tensors = {role: decode_tensor(source[role]) for role in _ROLES}
    options = {"scale": scale}
    if event.get("kv_head_map") is not None:
        options.update(kv_head_map=event["kv_head_map"], head_axis=event["head_axis"])
    elif event.get("enable_gqa") is True:
        raise ValueError("GQA evidence is missing the query to KV head map")
    mask = event["mask"]
    if mask["kind"] == "boolean":
        options["mask"] = decode_tensor(mask["tensor"])
    elif mask["kind"] == "additive":
        bias = decode_tensor(mask["tensor"])
        if not bias.is_floating_point() or not (bias.isfinite() | bias.isneginf()).all():
            raise ValueError("additive attention mask requires finite scores or negative infinity")
        options["bias"] = bias
    elif mask["kind"] != "none":
        raise ValueError("kernel evidence cannot establish the visible support")
    if event["is_causal"]:
        if event.get("causal_alignment") != "upper_left":
            raise ValueError("causal kernel evidence requires the observed support alignment")
        # PyTorch SDPA's is_causal is upper-left even if the query and key lengths differ.
        query_count = tensors["query"].shape[-2]
        stops = torch.arange(1, query_count + 1).clamp(max=tensors["key"].shape[-2])
        options["key_ranges"] = torch.stack((torch.zeros_like(stops), stops), dim=-1)
    return tensors, options


def _reference(tensors, policy):
    from hashlib import sha256

    from .cache_intervention_quant import symmetric_grid
    from .forward_observe_values import tensor_bytes

    requested = {"axis": -1, "bits": policy["bits"], "group": policy.get("group")}
    variant, sizes = {}, {}
    for role in _KV:
        original = tensors[role]
        restored, packed = symmetric_grid(original, requested)
        if not restored.isfinite().all():
            raise ValueError(f"the reference representation failed to decode finite {role} values")
        variant[f"decoded_{role}"] = restored
        sizes[role] = {
            "changed_elements": int((restored != original).sum()), "elements": original.numel(),
            "native_dtype": str(original.dtype).removeprefix("torch."),
            "native_bytes": original.numel() * original.element_size(),
            "payload_bytes": {name: tensor.numel() * tensor.element_size() for name, tensor in packed.items()},
            "effective_group": min(requested["group"] or original.shape[-1], original.shape[-1]),
            "decoded_sha256": "sha256:" + sha256(tensor_bytes(restored)).hexdigest(),
        }
    return variant, {"kind": "reference_counterfactual", "representation": {"codec": "symmetric_grid", **requested},
                     "scope": "observed K/V encoded and decoded offline, hard-decoded into the observed dtype",
                     "tensors": sizes}


def _decoded(event, pair, origin, decode_tensor):
    if not isinstance(pair, dict) or not isinstance(pair.get("provenance"), dict) or not pair["provenance"]:
        raise ValueError("a decoded pair requires evidence provenance for both K/V tensors")
    if origin == "caller_supplied" and pair.get("reference_event_id") != event["event_id"]:
        raise ValueError("a decoded pair must identify its original kernel event")
    raw = pair.get("tensors")
    if not isinstance(raw, dict) or set(raw) != set(_KV):
        raise ValueError("a decoded pair requires exactly the decoded key and value tensors")
    decoded = {f"decoded_{role}": decode_tensor(raw[role]) for role in _KV}
    receipt = {"kind": "provided_decoded_pair", "origin": origin, "provenance": pair["provenance"],
               "tensors": {role: {"shape": raw[role]["shape"], "dtype": raw[role]["dtype"],
                                  "sha256": raw[role]["bytes"]["sha256"]} for role in _KV}}
    return decoded, receipt


def study(attention, *, comparison=None, condition=None, key_block=256, return_contexts=False):
    from .attention_cache_bound import attention_cache_bound, checked_condition
    from .attention_observation_contract import decode_tensor, verify_observation

    verify_observation(attention, require_available=False)
    frame_id, revision, subject = attention["frame_id"], attention.get("revision"), attention.get("subject")
    if type(key_block) is not int or key_block < 1 or type(return_contexts) is not bool:
        raise ValueError("key_block must be positive and return_contexts must be boolean")
    policy = _control_options(comparison)
    radii = checked_condition({} if condition is None else condition)
    if policy["kind"] == "decoded" and policy["events"].keys() - {event["event_id"] for event in attention["events"]}:
        raise ValueError("decoded pairs name unknown attention kernel event identities")
    events = []
    for event in attention["events"]:
        event_id = event["event_id"]
        result = {"event_id": event_id, "ordinal": event["ordinal"]}
        if event["status"] != "observed" or revision is None:
            reason = event.get("reason") or ("the model revision was not verified" if revision is None else "kernel operands unavailable")
            events.append({**result, "status": "unavailable", "reason": reason, "observation_status": event["status"]})
            continue
        try:
            tensors, options = _kernel(event, decode_tensor)
        except (ArithmeticError, KeyError, TypeError, ValueError, RuntimeError, NotImplementedError) as exc:
            events.append({**result, "status": "unavailable", "reason": str(exc), "observation_status": "observed"})
            continue

        decoded = {}
        receipt = {"kind": "unavailable", "reason": "no decoded cache supplied for this event"}
        if policy["kind"] == "decoded" and event_id in policy["events"]:
            decoded, receipt = _decoded(event, policy["events"][event_id], "caller_supplied", decode_tensor)
        elif (comparison is None or policy["kind"] == "decoded") and event.get("decoded_cache") is not None:
            decoded, receipt = _decoded(event, event["decoded_cache"], "kernel_observation", decode_tensor)
        elif policy["kind"] == "symmetric_grid":
            try:
                decoded, receipt = _reference(tensors, policy)
            except (ArithmeticError, RuntimeError, ValueError) as exc:
                receipt = {"kind": "unavailable", "reason": str(exc), "requested": policy}
        try:
            rows = attention_cache_bound(**tensors, **decoded, **options, condition=radii, key_block=key_block,
                                         return_contexts=return_contexts and bool(decoded))
        except ArithmeticError as exc:
            if receipt["kind"] != "reference_counterfactual":
                raise
            receipt = {"kind": "unavailable", "reason": str(exc), "requested": policy}
            rows = attention_cache_bound(**tensors, **options, condition=radii, key_block=key_block)
        if rows["query_shape"] != event["score_shape"][:-1]:
            raise ValueError("the replayed query rows do not match the recorded kernel score coordinates")
        events.append({**result, "status": "defined" if any(row["status"] == "defined" for row in rows["rows"]) else "undefined",
                       "comparison": receipt, "kernel": {key: event.get(key) for key in ("scale", "is_causal", "kv_head_map",
                                                                                         "head_axis", "boundary")},
                       "mask_kind": event["mask"]["kind"], "result": rows})
    return {"schema": BOUND_SCHEMA, "frame_id": frame_id, "revision": revision, "events": events,
            "status": "defined" if any(event["status"] == "defined" for event in events) else "unavailable",
            "subject": subject, "observation_gaps": attention.get("gaps", []),
            "condition": {"assumptions": _CONDITION, "radii": radii or None},
            "scope": "local Euclidean attention-head context before output projection, with common query and visible support",
            "reference_policy": policy if policy["kind"] != "decoded" else {"kind": "decoded"},
            "observation_scope": "captured operands; changed contexts are deterministic CPU binary64 replays"}


def _maximum(rows, fields):
    maximum = {}
    for event_id, row, measure in rows:
        for field in fields:
            if field in measure and (field not in maximum or measure[field] > maximum[field]["value"]):
                maximum[field] = {"value": measure[field], "event_id": event_id, "coordinates": row["coordinates"]}
    return maximum


def summarize(bound):
    if not isinstance(bound, dict) or bound.get("schema") != BOUND_SCHEMA:
        raise ValueError("attention cache summary requires a local attention cache bound report")
    conditional, by_comparison = [], {}
    visible_pairs = undefined_rows = 0
    sources = []
    for event in bound["events"]:
        source = {key: event[key] for key in ("event_id", "ordinal", "status")}
        if event["status"] == "unavailable":
            sources.append({**source, "reason": event.get("reason"), "observation_status": event.get("observation_status")})
            continue
        kind = event["comparison"]["kind"]
        groups = by_comparison.setdefault(kind, {"caps": [], "observations": []})
        visible_pairs += event["result"]["visible_pairs"]
        sources.append({**source, "comparison": event["comparison"], "mask_kind": event["mask_kind"], "kernel": event["kernel"]})
        for row in event["result"]["rows"]:
            if row["status"] != "defined":
                undefined_rows += 1
                continue
            conditional.append((event["event_id"], row, row["conditional"]))
            if "bound" in row:
                groups["caps"].append((event["event_id"], row, row["bound"]))
            if "observed" in row:
                groups["observations"].append((event["event_id"], row, row["observed"]))
    return {"schema": SUMMARY_SCHEMA, "status": bound["status"], "frame_id": bound["frame_id"], "revision": bound["revision"],
            "subject": bound.get("subject"), "observation_gaps": bound["observation_gaps"],
            "scope": bound["scope"], "observation_scope": bound["observation_scope"], "condition": bound["condition"],
            "defined_rows": len(conditional), "undefined_rows": undefined_rows, "visible_pairs": visible_pairs, "sources": sources,
            "conditional_maxima": _maximum(conditional, ("scaled_query_l2_upper", "value_box_diameter_upper",
                                                          "key_only_context_l2_upper", "tv_upper", "context_l2_upper")),
            "comparisons": {name: {"bound_rows": len(entries["caps"]), "observed_rows": len(entries["observations"]),
                                    "upper_maxima": _maximum(entries["caps"], ("tv_upper", "context_l2_upper", "max_value_error_upper")),
                                    "replay_maxima": _maximum(entries["observations"], ("tv", "context_l2", "tv_excess", "context_l2_excess"))}
                            for name, entries in by_comparison.items() if entries["caps"]}}
