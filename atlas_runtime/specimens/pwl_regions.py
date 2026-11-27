from fractions import Fraction
from itertools import islice, product

from atlas_runtime.specimens.pwl_island import bounded_equivalence, region_divergence


class PiecewisePolynomialSystem:
    def __init__(self, dim, guards, branches, readout, initial):
        self.dim = dim
        self.guards = [([Fraction(c) for c in vec], Fraction(threshold)) for vec, threshold in guards]
        self.branches = {
            tuple(signs): [{tuple(mono): Fraction(coeff) for mono, coeff in poly.items()} for poly in branch]
            for signs, branch in branches.items()
        }
        self.readout = {tuple(mono): Fraction(coeff) for mono, coeff in readout.items()}
        self.initial = [Fraction(v) for v in initial]

    def _eval(self, poly, x):
        total = Fraction(0)
        for mono, coeff in poly.items():
            term = coeff
            for var, power in enumerate(mono):
                term *= x[var] ** power
            total += term
        return total

    def step(self, x):
        signs = tuple(
            sum(vec[j] * x[j] for j in range(self.dim)) >= threshold
            for vec, threshold in self.guards
        )
        branch = self.branches[signs]
        return [self._eval(poly, x) for poly in branch], signs

    def output(self, x):
        return self._eval(self.readout, x)

    def run(self, inputs):
        x = list(self.initial)
        outputs = []
        trace = []
        for u in inputs:
            x[0] += Fraction(u)
            x, signs = self.step(x)
            outputs.append(self.output(x))
            trace.append(signs)
        return outputs, trace


def _p_add(a, b):
    out = dict(a)
    for mono, coeff in b.items():
        value = out.get(mono, Fraction(0)) + coeff
        if value:
            out[mono] = value
        else:
            out.pop(mono, None)
    return out


def _p_sub(a, b):
    return _p_add(a, {mono: -coeff for mono, coeff in b.items()})


def _p_mul(a, b):
    out = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            mono = tuple(p + q for p, q in zip(ma, mb))
            value = out.get(mono, Fraction(0)) + ca * cb
            if value:
                out[mono] = value
            else:
                out.pop(mono, None)
    return out


def _p_pow(poly, power, width):
    result = {tuple([0] * width): Fraction(1)}
    base = poly
    while power:
        if power & 1:
            result = _p_mul(result, base)
        power >>= 1
        if power:
            base = _p_mul(base, base)
    return result


def _p_compose(poly, states, width):
    out = {}
    zero = tuple([0] * width)
    for mono, coeff in poly.items():
        term = {zero: coeff}
        for var, power in enumerate(mono):
            if power:
                term = _p_mul(term, _p_pow(states[var], power, width))
        out = _p_add(out, term)
    return out


def _monomial_bounds(mono, boxes):
    lo, hi = Fraction(1), Fraction(1)
    for var, power in enumerate(mono):
        if not power:
            continue
        a, b = boxes[var]
        if power % 2:
            vlo, vhi = a ** power, b ** power
        else:
            ends = (a ** power, b ** power)
            vlo = Fraction(0) if a <= 0 <= b else min(ends)
            vhi = max(ends)
        corners = (lo * vlo, lo * vhi, hi * vlo, hi * vhi)
        lo, hi = min(corners), max(corners)
    return lo, hi


def _poly_bounds(poly, boxes):
    total_lo, total_hi = Fraction(0), Fraction(0)
    for mono, coeff in poly.items():
        lo, hi = _monomial_bounds(mono, boxes)
        if coeff < 0:
            lo, hi = coeff * hi, coeff * lo
        else:
            lo, hi = coeff * lo, coeff * hi
        total_lo += lo
        total_hi += hi
    return total_lo, total_hi


def _guard_classes(system, states, boxes):
    zero = tuple([0] * len(boxes))
    classes = []
    for vec, threshold in system.guards:
        poly = {zero: -threshold}
        for j, coeff in enumerate(vec):
            if coeff:
                poly = _p_add(poly, {mono: c * coeff for mono, c in states[j].items()})
        lo, hi = _poly_bounds(poly, boxes)
        if lo >= 0:
            classes.append(1)
        elif hi < 0:
            classes.append(-1)
        else:
            classes.append(0)
    return classes


def _sign_match(classes, signs):
    certified = True
    for cls, sign in zip(classes, signs):
        if cls == 1 and not sign:
            return False, False
        if cls == -1 and sign:
            return False, False
        if cls == 0:
            certified = False
    return True, certified


def _sample_points(boxes, budget):
    points = []
    seen = set()

    def take(iterable):
        for point in iterable:
            if len(points) >= budget:
                return
            if point not in seen:
                seen.add(point)
                points.append(point)

    take(islice(product(*boxes), budget))
    take([tuple((lo + hi) / 2 for lo, hi in boxes)])
    for denom in (3, 4, 5):
        if len(points) >= budget:
            break
        grids = [[lo + (hi - lo) * Fraction(k, denom) for k in range(denom + 1)] for lo, hi in boxes]
        take(islice(product(*grids), budget - len(points)))
    return points


def box_equivalence(sys_a, sys_b, input_box, horizon, budget=256):
    boxes = [(Fraction(lo), Fraction(hi)) for lo, hi in input_box]
    if len(boxes) != horizon:
        raise ValueError("input_box needs one interval per step")
    if any(lo > hi for lo, hi in boxes):
        raise ValueError("each input interval needs lo <= hi")
    width = horizon
    zero = tuple([0] * width)

    def symbolic_initial(system):
        return [{zero: value} if value else {} for value in system.initial]

    def inject(states, step):
        mono = tuple(1 if j == step else 0 for j in range(width))
        out = [dict(poly) for poly in states]
        out[0] = _p_add(out[0], {mono: Fraction(1)})
        return out

    def advance(system, states, signs):
        return [_p_compose(poly, states, width) for poly in system.branches[tuple(signs)]]

    samples = _sample_points(boxes, budget)
    searched = [False]

    def find_witness():
        if searched[0]:
            return None
        searched[0] = True
        for point in samples:
            out_a, _ = sys_a.run(point)
            out_b, _ = sys_b.run(point)
            if out_a != out_b:
                position = next(i for i in range(len(out_a)) if out_a[i] != out_b[i])
                return {"inputs": list(point), "position": position,
                        "values": [out_a[position], out_b[position]]}
        return None

    paths = [(symbolic_initial(sys_a), symbolic_initial(sys_b), True)]
    guard_uncertified = False
    witness_missing = False
    for step in range(horizon):
        following = []
        for states_a, states_b, certified in paths:
            injected_a = inject(states_a, step)
            injected_b = inject(states_b, step)
            classes_a = _guard_classes(sys_a, injected_a, boxes)
            classes_b = _guard_classes(sys_b, injected_b, boxes)
            for signs_a in product((False, True), repeat=len(sys_a.guards)):
                feasible_a, cert_a = _sign_match(classes_a, signs_a)
                if not feasible_a:
                    continue
                next_a = advance(sys_a, injected_a, signs_a)
                read_a = _p_compose(sys_a.readout, next_a, width)
                for signs_b in product((False, True), repeat=len(sys_b.guards)):
                    feasible_b, cert_b = _sign_match(classes_b, signs_b)
                    if not feasible_b:
                        continue
                    next_b = advance(sys_b, injected_b, signs_b)
                    read_b = _p_compose(sys_b.readout, next_b, width)
                    difference = _p_sub(read_a, read_b)
                    if difference:
                        witness = find_witness()
                        if witness is not None:
                            return {"status": "different", "witness": witness}
                        witness_missing = True
                        continue
                    path_certified = certified and cert_a and cert_b
                    if not path_certified:
                        guard_uncertified = True
                    following.append((next_a, next_b, path_certified))
        paths = following
    if guard_uncertified:
        return {"status": "undetermined", "reason": "guard-sign-not-certified"}
    if witness_missing:
        return {"status": "undetermined", "reason": "witness-not-found"}
    return {"status": "equivalent", "horizon": horizon,
            "region_sequences": len(paths),
            "certification": "exact-rational-interval-bounds"}