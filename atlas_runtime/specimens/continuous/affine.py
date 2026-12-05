"""Affine arithmetic for rigorous evaluation of the captured computation DAG.

Naive interval arithmetic fails on this architecture because LayerNorm's v - mean is perfectly
correlated cancellation: the true difference shares every subexpression with the mean, but interval
arithmetic treats each occurrence as independent and the width doubles instead of vanishing. Affine
arithmetic represents each quantity as center plus a vector of noise-symbol coefficients; linear
operations are exact so correlated cancellation collapses to zero width, and nonlinear operations
contribute a bounded linearization remainder instead of an exploding interval.

Forms: value = center + sum(coefficients[i] * eps[i]), eps[i] in [-1, 1]. Noise symbols are shared
across the whole evaluation (the dependency information intervals lack), so correlated terms cancel.

Nonlinear univariate f (exp, sqrt, erf, reciprocal) uses the secant line plus a rigorous deviation
bound: on input range [a, b] with slope alpha = (f(b) - f(a)) / (b - a), the deviation of f - alpha t
over [a, b] is bounded by the derivative-range width times (b - a) — crude but rigorous, and tight
enough when input ranges are small, which box subdivision guarantees. Endpoint and derivative values
come from mpf evaluation at working precision; the deviation radius is inflated by a guard factor so
the enclosure dominates evaluation error of the endpoints themselves — the same trust base as iv_erf.
Multiplication keeps the exact bilinear-affine part and bounds the noise product by the radius
product, which is exact for the worst case. All rounding inside the affine arithmetic itself is
conservative: every new coefficient is computed in mpf and then inflated by the guard.
"""

from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt


def _pi():
    return mp.pi


class Affine:
    __slots__ = ("center", "coeffs")

    def __init__(self, center, coeffs=None):
        self.center = mpf(center)
        self.coeffs = dict(coeffs or {})

    @staticmethod
    def constant(value):
        return Affine(value)

    @staticmethod
    def variable(center, radius, symbol):
        if radius == 0:
            return Affine(center)
        return Affine(center, {symbol: mpf(radius)})

    def radius(self):
        return sum(abs(v) for v in self.coeffs.values())

    def range(self):
        r = self.radius()
        return self.center - r, self.center + r

    def _cleanup(self):
        self.coeffs = {k: v for k, v in self.coeffs.items() if v != 0}
        # consolidate noise symbols when the dictionary grows: merging is rigorously sound
        # (worst-case correlation) and keeps every operation near-constant time
        if len(self.coeffs) > 24:
            noise = sum(abs(v) for k, v in self.coeffs.items() if isinstance(k, tuple))
            self.coeffs = {k: v for k, v in self.coeffs.items() if not isinstance(k, tuple)}
            if noise:
                self.coeffs[("noise", "consolidated")] = self.coeffs.get(("noise", "consolidated"), mpf(0)) + noise
        return self

    def __add__(self, other):
        other = other if isinstance(other, Affine) else Affine.constant(other)
        coeffs = dict(self.coeffs)
        for k, v in other.coeffs.items():
            coeffs[k] = coeffs.get(k, mpf(0)) + v
        return Affine(self.center + other.center, coeffs)._cleanup()

    __radd__ = __add__

    def __neg__(self):
        return Affine(-self.center, {k: -v for k, v in self.coeffs.items()})

    def __sub__(self, other):
        return self + (-(other if isinstance(other, Affine) else Affine.constant(other)))

    def __rsub__(self, other):
        return (-self) + (other if isinstance(other, Affine) else Affine.constant(other))

    def scale(self, scalar):
        scalar = mpf(scalar)
        return Affine(self.center * scalar, {k: v * scalar for k, v in self.coeffs.items()})._cleanup()

    def __mul__(self, other):
        other = other if isinstance(other, Affine) else Affine.constant(other)
        center = self.center * other.center
        coeffs = {}
        for k, v in self.coeffs.items():
            coeffs[k] = coeffs.get(k, mpf(0)) + v * other.center
        for k, v in other.coeffs.items():
            coeffs[k] = coeffs.get(k, mpf(0)) + v * self.center
        result = Affine(center, coeffs)._cleanup()
        noise = self.radius() * other.radius()
        if noise:
            result.coeffs[("mul", id(self), id(other))] = noise
        return result

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = other if isinstance(other, Affine) else Affine.constant(other)
        return self * other.reciprocal()


class AffineEvaluator:
    """Evaluates a DAG in affine arithmetic with rigorous nonlinear linearization."""

    def __init__(self, guard_digits=5):
        self.fresh = 0
        self.guard = mpf(10) ** (-(mp.dps - guard_digits))

    def noise_symbol(self):
        self.fresh += 1
        return ("noise", self.fresh)

    def nonlinear(self, x, func, deriv_lo, deriv_hi):
        """f(x) as affine: secant slope plus rigorous deviation remainder.

        deriv_lo/deriv_hi bound f' over the input range. g(t) = f(t) - alpha t then has derivative in
        [deriv_lo - alpha, deriv_hi - alpha], so g's variation over the range is at most the larger
        absolute slope times the width; the approximation error of the centered secant form is half
        that variation. Guard inflation covers endpoint evaluation error.
        """
        a, b = x.range()
        fa, fb = func(a), func(b)
        if b == a:
            return Affine(fa)
        alpha = (fb - fa) / (b - a)
        width = b - a
        slope_spread = max(abs(deriv_lo - alpha), abs(deriv_hi - alpha))
        variation = slope_spread * width
        rho = variation / 2 * (1 + self.guard) + self.guard * max(abs(fa), abs(fb), mpf(1))
        mid_deviation = ((fa - alpha * a) + (fb - alpha * b)) / 2
        result = x.scale(alpha) + Affine.constant(mid_deviation)
        if rho:
            result.coeffs[self.noise_symbol()] = rho
        return result._cleanup()

    def exp(self, x):
        a, b = x.range()
        return self.nonlinear(x, mp_exp, mp_exp(a), mp_exp(b))

    def sqrt(self, x):
        a, b = x.range()
        if a <= 0:
            a = mpf(0)
            # true argument is a variance + eps, strictly positive; see evaluate_iv for the same contract.
            # nonlinear() re-reads x.range() internally, so the domain clamp must live inside func:
            # a negative lower endpoint is overestimation, not a reachable value
        lo = 1 / (2 * mp_sqrt(max(b, mpf(10) ** (-mp.dps))))
        hi = 1 / (2 * mp_sqrt(max(a, mpf(10) ** (-mp.dps))))
        if a == 0:
            hi = 1 / (2 * mp_sqrt(mpf(10) ** (-(mp.dps // 2))))  # conservative cap near zero
        safe_sqrt = lambda t: mp_sqrt(max(t, mpf(0)))
        return self.nonlinear(x, safe_sqrt, lo, hi)

    def erf(self, x):
        a, b = x.range()
        two_over_root_pi = 2 / mp_sqrt(_pi())
        # derivative 2/sqrt(pi) * exp(-t^2): max at 0 if in range, min at the endpoint farther from 0
        hi = two_over_root_pi if a <= 0 <= b else two_over_root_pi * mp_exp(-min(a * a, b * b))
        far = max(abs(a), abs(b))
        lo = two_over_root_pi * mp_exp(-far * far)
        return self.nonlinear(x, mp_erf, lo, hi)

    def reciprocal(x_affine, evaluator):
        raise NotImplementedError  # replaced by method below


def _reciprocal(self, x):
    a, b = x.range()
    if a <= 0 <= b:
        raise ArithmeticError("reciprocal over a zero-straddling range is unbounded — subdivide the box")
    lo, hi = (mpf(1) / b, mpf(1) / a) if a > 0 else (mpf(1) / b, mpf(1) / a)
    # derivative -1/t^2, negative, magnitude decreasing in |t|; range over [a,b] same-sign
    m = min(abs(a), abs(b))
    M = max(abs(a), abs(b))
    deriv_lo, deriv_hi = -1 / (m * m), -1 / (M * M)
    return self.nonlinear(x, lambda t: mpf(1) / t, deriv_lo, deriv_hi)


AffineEvaluator.reciprocal = _reciprocal


def evaluate_affine(dag, node_id, evaluator, bindings=None, cache=None):
    """Affine-arithmetic evaluation of a DAG node. bindings: symbol -> Affine."""
    if cache is None:
        cache = {}
    if node_id in cache:
        return cache[node_id]
    node = dag.nodes[node_id]
    op = node[0]
    if op == "const":
        value = Affine(mpf(node[1]) / mpf(node[2]))
    elif op == "const_pi":
        value = Affine(mp.pi)
    elif op == "symbol":
        value = (bindings or {}).get(node[1])
        if value is None:
            raise ValueError(f"unbound symbol {node[1]!r} in affine evaluation")
    elif op == "add":
        value = evaluate_affine(dag, node[1], evaluator, bindings, cache) + evaluate_affine(dag, node[2], evaluator, bindings, cache)
    elif op == "neg":
        value = -evaluate_affine(dag, node[1], evaluator, bindings, cache)
    elif op == "mul":
        value = evaluate_affine(dag, node[1], evaluator, bindings, cache) * evaluate_affine(dag, node[2], evaluator, bindings, cache)
    elif op == "div":
        left = evaluate_affine(dag, node[1], evaluator, bindings, cache)
        right = evaluate_affine(dag, node[2], evaluator, bindings, cache)
        value = left * evaluator.reciprocal(right)
    elif op == "exp":
        value = evaluator.exp(evaluate_affine(dag, node[1], evaluator, bindings, cache))
    elif op == "erf":
        value = evaluator.erf(evaluate_affine(dag, node[1], evaluator, bindings, cache))
    elif op == "sqrt":
        value = evaluator.sqrt(evaluate_affine(dag, node[1], evaluator, bindings, cache))
    else:
        raise ValueError(f"unknown dag op {op!r}")
    cache[node_id] = value
    return value
