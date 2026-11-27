"""Outward binary64 enclosures for the local attention bound, evaluated on CPU."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
import math

import torch


def _toward(x, up):
    return torch.nextafter(x, torch.full_like(x, math.inf if up else -math.inf))


def _add(a, b, up):
    result = a + b
    exact = (a == 0) | (b == 0) | (a == -b)
    return torch.where(exact, result, _toward(result, up))


def _multiply(a, b, up):
    result = a * b
    exact = (a == 0) | (b == 0) | (a.abs() == 1) | (b.abs() == 1)
    return torch.where(exact, result, _toward(result, up))


def _sum(x, up):
    """Pairwise directed summation on the last dimension, including an odd trailing lane."""
    while x.shape[-1] > 1:
        pairs = x.shape[-1] // 2 * 2
        reduced = _add(x[..., :pairs:2], x[..., 1:pairs:2], up)
        x = torch.cat((reduced, x[..., -1:]), dim=-1) if pairs < x.shape[-1] else reduced
    return x[..., 0]


def score_intervals(q, k, changed, scale):
    """Enclose scale * q @ (changed-k) for each key from the actual stored input values."""
    low, high = _add(changed, -k, False), _add(changed, -k, True)
    low, high = (torch.where(q >= 0, low, high), torch.where(q >= 0, high, low))
    lo = _sum(_multiply(q, low, False), False)
    hi = _sum(_multiply(q, high, True), True)
    if scale < 0:
        lo, hi = hi, lo
    return _multiply(lo, scale, False), _multiply(hi, scale, True)


def difference_norm_upper(a, b):
    # Normalize before squaring, so a representable norm need not have a representable square.
    magnitude = _add(torch.maximum(a, b), -torch.minimum(a, b), True)
    largest = magnitude.amax(-1, keepdim=True)
    scale = torch.where(largest == 0, 1., largest)
    ratio = magnitude / scale
    ratio = torch.where((magnitude == 0) | (magnitude == scale), ratio, _toward(ratio, True))
    square_sum = _sum(_multiply(ratio, ratio, True), True)
    root = square_sum.sqrt()
    root = torch.where((square_sum == 0) | (square_sum == 1), root, _toward(root, True))
    return _multiply(root, largest.squeeze(-1), True)


def oscillation_upper(maximum, minimum):
    return _add(maximum, -minimum, True).item()


def tv_upper(oscillation):
    """Upper-round tanh(oscillation/4). Decimal exp is correctly rounded to nearest."""
    if oscillation == 0:
        return 0.
    if math.isinf(oscillation):
        return 1.
    with localcontext() as context:
        context.prec = 64
        context.rounding = ROUND_FLOOR
        exponent = Decimal.from_float(oscillation).copy_negate() / 2
        lower = max(Decimal(0), exponent.exp().next_minus())
        denominator = 1 + lower
        context.rounding = ROUND_CEILING
        result = (1 - lower) / denominator
    return min(1., math.nextafter(float(result), math.inf), math.nextafter(oscillation / 4, math.inf))


def nonnegative_product_upper(a, b):
    if not a or not b or a == 1. or b == 1.:
        return a * b
    return math.nextafter(a * b, math.inf)


def context_upper(diameter, tv, value_error):
    product = math.nextafter(diameter * tv, math.inf) if diameter and tv else 0.
    result = math.nextafter(product + value_error, math.inf) if product and value_error else product + value_error
    if not math.isfinite(result):
        raise ArithmeticError("the context envelope exceeds finite binary64 magnitude")
    return result
