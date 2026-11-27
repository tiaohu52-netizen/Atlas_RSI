"""Local bounds for a fixed query in scaled dot-product attention with shared visible support.

For a visible score change d, p'/p = exp(d)/E_p exp(d). If exp(d) is in [a,b] with
mean m, convexity bounds E|exp(d)-m| by 2(b-m)(m-a)/(b-a). Maximizing half that
quantity divided by m at m=sqrt(ab) gives TV <= tanh((max d - min d)/4). This is
the finite softmax case of the sharp Hilbert-metric inequality (Cohen and Fausti,
arXiv:2309.02413). TV here denotes half the L1 distance.

The positive and negative parts of p'-p have equal mass TV. Their normalized value
averages belong to the same convex hull, hence ||(p'-p)V||_2 <= diam(V) TV.
Adding ||p'(V'-V)||_2 <= max ||V'_j-V_j||_2 gives an envelope before evaluating
either softmax. The Euclidean diagonal of the visible value box bounds its diameter.
"""
from itertools import product
import math
import operator

import torch

from .attention_cache_bound_interval import (
    context_upper, difference_norm_upper, nonnegative_product_upper, oscillation_upper, score_intervals, tv_upper,
)


def _tensor(value):
    return value.detach() if torch.is_tensor(value) else torch.as_tensor(value, dtype=torch.float64)


def _arrange(value, order):
    tensor = _tensor(value)
    if tensor.ndim < 2 or not tensor.is_floating_point() or tensor.is_meta:
        raise ValueError("attention requires materialized floating matrices with position and feature dimensions")
    if order is not None:
        if len(order) != tensor.ndim or set(order) != set(range(tensor.ndim)):
            raise ValueError("a layout must permute every tensor axis exactly once")
        tensor = tensor.permute(*order)
    if not tensor.numel():
        raise ValueError("empty attention tensor")
    return tensor


def _broadcast_input(value, shape, *, boolean=False, integer=False):
    if value is None:
        return None
    if torch.is_tensor(value) or boolean or integer:
        tensor = torch.as_tensor(value)
    else:
        tensor = torch.as_tensor(value, dtype=torch.float64)
    if boolean and tensor.dtype != torch.bool:
        raise ValueError("mask must be boolean with True for visible keys, or use additive bias")
    if integer and (tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool):
        raise ValueError("key_ranges must contain integer start and stop coordinates")
    try:
        return tensor.broadcast_to(shape)
    except RuntimeError as err:
        raise ValueError(f"input is not broadcastable to attention coordinates {shape}") from err


def _leading(matrices, head_map, head_axis):
    shapes = [list(t.shape[:-2]) for t in matrices]
    rank = max(map(len, shapes))
    shapes = [[1] * (rank - len(s)) + s for s in shapes]
    if head_map is not None:
        if type(head_axis) is not int or not -rank <= head_axis < rank:
            raise ValueError("kv_head_map needs an explicit head_axis among the canonical leading dimensions")
        head_axis %= rank
        head_map = tuple(operator.index(v) for v in head_map)
        if len(head_map) != shapes[0][head_axis] or any(h < 0 for h in head_map):
            raise ValueError("kv_head_map needs one valid KV head per query head")
        for s in shapes[1:]:
            if max(head_map) >= s[head_axis]:
                raise ValueError("kv_head_map points beyond a supplied key/value head")
            s[head_axis] = len(head_map)
    elif head_axis is not None:
        raise ValueError("head_axis requires kv_head_map")
    return torch.broadcast_shapes(*shapes), head_map, head_axis


def _at(tensor, leading, head_map=None, head_axis=None):
    origin = list(leading)
    if head_map is not None:
        origin[head_axis] = head_map[origin[head_axis]]
    dims = tensor.shape[:-2]
    coords = origin[len(origin)-len(dims):]
    return tensor[tuple(0 if size == 1 else i for i, size in zip(coords, dims))]


def checked_condition(condition):
    if not isinstance(condition, dict) or (condition and (
            set(condition) != {"key_l2_upper", "value_l2_upper"} or any(
                type(radius) not in (int, float) or not math.isfinite(radius) or radius < 0
                for radius in condition.values()))):
        raise ValueError("condition needs both finite nonnegative L2 radii, or an empty mapping")
    return condition


def _row(query, matrices, row_mask, row_bias, start, stop, scale, block, observe, return_contexts, condition):
    q = query.to("cpu", torch.float64)
    if not torch.isfinite(q).all():
        raise ValueError("nonfinite query")

    def chunks():
        for offset in range(start, stop, block):
            part = slice(offset, min(stop, offset+block))
            live = row_mask[part].to("cpu") if row_mask is not None else None
            bias = row_bias[part].to("cpu", torch.float64) if row_bias is not None else None
            if bias is not None:
                finite_support = ~bias.isneginf()
                live = finite_support if live is None else live & finite_support
            if live is not None and not live.any():
                continue
            tensors = [m[part].to("cpu", torch.float64) for m in matrices]
            if live is not None:
                tensors = [m[live] for m in tensors]
                bias = bias[live] if bias is not None else None
            if any(not m.isfinite().all() for m in tensors) or (bias is not None and not bias.isfinite().all()):
                raise ValueError("nonfinite attention value on the visible support")
            yield (*tensors, bias)

    # Center both score vectors on their respective first visible keys. Shared logit offsets cancel.
    def scores(k, k2, bias):
        base = ((k - anchor_k) @ q) * scale
        changed = ((k2 - anchor_k2) @ q) * scale
        if bias is not None:
            delta = bias - anchor_bias
            base, changed = base + delta, changed + delta
        if not base.isfinite().all() or not changed.isfinite().all():
            raise ArithmeticError("visible attention scores exceed finite binary64 magnitude")
        return base, changed

    visible = 0
    paired = len(matrices) == 4
    lower = upper = vlow = vhigh = value_error = None
    logs = torch.full((2,), -math.inf, dtype=torch.float64)
    for *values, bias in chunks():
        k, v = values[:2]
        vmin, vmax = v.amin(0), v.amax(0)
        if paired:
            k2, v2 = values[2:]
            lo, hi = score_intervals(q, k, k2, scale)
            error = difference_norm_upper(v2, v).amax()
            if not visible:
                lower, upper, value_error = lo.amin(), hi.amax(), error
            else:
                lower, upper = torch.minimum(lower, lo.amin()), torch.maximum(upper, hi.amax())
                value_error = torch.maximum(value_error, error)
        if not visible:
            vlow, vhigh = vmin, vmax
            if observe:
                anchor_k, anchor_k2 = k[0].clone(), k2[0].clone()
                anchor_v, anchor_v2 = v[0].clone(), v2[0].clone()
                anchor_bias = bias[0].clone() if bias is not None else None
        else:
            vlow, vhigh = torch.minimum(vlow, vmin), torch.maximum(vhigh, vmax)
        visible += len(k)
        if observe:
            a, b = scores(k, k2, bias)
            logs = torch.logaddexp(logs, torch.stack((torch.logsumexp(a, 0), torch.logsumexp(b, 0))))
    if not visible:
        return dict(visible_keys=0, status="undefined", reason="softmax on empty visible support")
    diameter = difference_norm_upper(vhigh, vlow).item()
    if not math.isfinite(diameter):
        raise ArithmeticError("outward value diameter exceeds finite binary64 magnitude")
    row = dict(status="defined", visible_keys=visible)
    if condition is not None:
        query_norm = difference_norm_upper(q, torch.zeros_like(q)).item()
        score_factor = nonnegative_product_upper(abs(scale.item()), query_norm) if scale else 0.
        if not math.isfinite(score_factor):
            raise ArithmeticError("outward query scale exceeds finite binary64 magnitude")
        # Softmax is constant on a singleton support, irrespective of key error.
        row["conditional"] = dict(scaled_query_l2_upper=score_factor, value_box_diameter_upper=diameter,
                                  key_only_context_l2_upper=diameter if score_factor and visible > 1 else 0.)
        if condition:
            key_radius, value_radius = condition["key_l2_upper"], condition["value_l2_upper"]
            osc_cap = nonnegative_product_upper(2., nonnegative_product_upper(score_factor, key_radius)) if visible > 1 else 0.
            tv_cap = tv_upper(osc_cap)
            row["conditional"].update(tv_upper=tv_cap, context_l2_upper=context_upper(diameter, tv_cap, value_radius))
    if not paired:
        return row
    osc = oscillation_upper(upper, lower)
    max_error = value_error.item()
    if not all(math.isfinite(v) for v in (osc, max_error)):
        raise ArithmeticError("outward attention operands exceed finite binary64 magnitude")
    tv_cap = tv_upper(osc)
    cap = context_upper(diameter, tv_cap, max_error)
    row["bound"] = dict(score_oscillation_upper=osc, tv_upper=tv_cap, value_box_diameter_upper=diameter,
                        max_value_error_upper=max_error, context_l2_upper=cap)
    if observe:
        tv = torch.zeros((), dtype=torch.float64)
        base_ctx, changed_ctx = torch.zeros_like(anchor_v), torch.zeros_like(anchor_v)
        for k, v, k2, v2, bias in chunks():
            a, b = scores(k, k2, bias)
            p, pp = (a-logs[0]).exp(), (b-logs[1]).exp()
            tv += (p - pp).abs().sum() / 2
            base_ctx += p @ (v - anchor_v)
            changed_ctx += pp @ (v2 - anchor_v2)
        # Common value translations have an exact coefficient of one in each context.
        difference = (changed_ctx - base_ctx) + (anchor_v2 - anchor_v)
        largest = difference.abs().amax()
        l2 = (largest * torch.linalg.vector_norm(difference / largest)).item() if largest else 0.
        if not math.isfinite(l2):
            raise ArithmeticError("observed context difference exceeds finite binary64 magnitude")
        row["observed"] = dict(tv=tv.item(), context_l2=l2, tv_excess=max(0., tv.item()-tv_cap),
                               context_l2_excess=max(0., l2-cap))
        if return_contexts:
            row["observed"].update(context=(base_ctx+anchor_v).tolist(), decoded_context=(changed_ctx+anchor_v2).tolist())
    return row


@torch.no_grad()
def attention_cache_bound(query, key, value, *, scale, decoded_key=None, decoded_value=None, mask=None,
                          bias=None, layouts=None, kv_head_map=None, head_axis=None, key_ranges=None,
                          key_block=256, observe=True, return_contexts=False, condition=None):
    """Canonical matrices are [..., position, feature]. True mask entries are visible to both programs.

    `layouts` maps query/key/value to permutations taking each tensor to its canonical order.
    `key_ranges[..., query, :]` are start/stop coordinates for causal or sliding windows without
    allocating a quadratic mask. Linear scratch per key block; no pairwise value distances.
    `condition={}` requests the codec-independent sensitivity. Optional `key_l2_upper`
    and `value_l2_upper` instantiate it for a uniform radius per visible vector.
    """
    if type(key_block) is not int or key_block < 1 or not math.isfinite(float(scale)):
        raise ValueError("supply a positive key_block and a finite common attention scale")
    if condition is not None:
        checked_condition(condition)
    paired = condition is None or decoded_key is not None or decoded_value is not None
    observe = observe and paired
    if return_contexts and not observe:
        raise ValueError("return_contexts requires observed attention outputs")
    if torch.tensor(torch.finfo(torch.float64).tiny, dtype=torch.float64).div(2).item() == 0:
        raise ArithmeticError("outward binary64 operations require gradual underflow")
    scale = torch.tensor(float(scale), dtype=torch.float64)
    layouts = {} if layouts is None else layouts
    if set(layouts) - {"query", "key", "value"}:
        raise ValueError("unrecognized attention layout key")
    q, k, v = [_arrange(t, layouts.get(name)) for name, t in (("query", query), ("key", key), ("value", value))]
    k2 = k if decoded_key is None else _arrange(decoded_key, layouts.get("key"))
    v2 = v if decoded_value is None else _arrange(decoded_value, layouts.get("value"))
    if (k2.shape != k.shape or v2.shape != v.shape or q.shape[-1] != k.shape[-1]
            or k.shape[-2] != v.shape[-2]):
        raise ValueError("key/query features, key/value positions and decoded shapes must agree")
    leading, mapping, axis = _leading((q, k, v), kv_head_map, head_axis)
    queries, keys = q.shape[-2], k.shape[-2]
    shape = (*leading, queries)
    mask = _broadcast_input(mask, (*shape, keys), boolean=True)
    bias = _broadcast_input(bias, (*shape, keys))
    ranges = _broadcast_input(key_ranges, (*shape, 2), integer=True)
    rows = []
    for index in product(*(range(n) for n in leading)):
        query_matrix = _at(q, index)
        matrices = [_at(t, index, mapping, axis) for t in ((k, v, k2, v2) if paired else (k, v))]
        for i, query_row in enumerate(query_matrix):
            coord = (*index, i)
            start, stop = (0, keys) if ranges is None else ranges[coord].tolist()
            if not 0 <= start <= stop <= keys:
                raise ValueError("key range is outside the supplied keys")
            row = _row(query_row, matrices, None if mask is None else mask[coord],
                       None if bias is None else bias[coord], start, stop, scale, key_block, observe, return_contexts,
                       condition)
            rows.append(dict(coordinates=list(coord), **row))
    return dict(rows=rows, query_shape=list(shape), coordinates="leading dimensions followed by query position",
                scope="fixed query, shared mask and additive bias, Euclidean attention-head context before output projection",
                arithmetic="outward CPU binary64 for bounds, ordinary CPU binary64 for observed softmax and contexts",
                visible_pairs=sum(row["visible_keys"] for row in rows), key_block=key_block)
