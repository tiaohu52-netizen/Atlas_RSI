"""Worst paired mean at fixed within-group changes and a KL bound on group proportions."""
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
import math


from atlas_runtime.contract.generated import schema_id


GROUP_SHIFT_SCHEMA = schema_id("group_shift")


def _up(value):
    """Round a finite bound outward when returning it as binary64."""
    f = float(value)
    return math.nextafter(f, math.inf) if f < value else f


def group_shift(changes, prior, radius):
    """Optimize E_Q[change] under KL(Q || prior) <= radius in natural units.

    Probabilities are reported as binary64 weights. Normalize by their sum when
    replaying, as for the submitted prior. Certify the rounded witness itself.
    """
    if not changes or set(changes) != set(prior):
        raise ValueError("each observed group needs a declared reference probability")
    names = list(changes)
    raw = [float(prior[n]) for n in names]
    values = [float(changes[n]) for n in names]
    radius = float(radius)
    if (not math.isfinite(radius) or radius < 0 or not all(map(math.isfinite, values))
            or any(not 0 <= w <= 1 + 1e-14 for w in raw) or abs(math.fsum(raw) - 1) > 1e-14):
        raise ValueError("supply finite changes, a normalized prior and a nonnegative KL radius")
    if 0. in raw:
        support = {n: w for n, w in zip(names, raw) if w}
        result = group_shift({n:changes[n] for n in support}, support, radius)
        result["witness"] = {n:result["witness"].get(n, 0.) for n in names}
        return result
    mass = list(map(Decimal.from_float, raw))
    rho = Decimal.from_float(radius)
    with localcontext() as ctx:
        # Preserve 1 - p for a rare group, and cancellations in KL near a tiny positive radius.
        smallest = min([*mass, rho] if rho else mass)
        ctx.prec = max(70, 52 - smallest.adjusted() + len(str(len(raw))))
        prior_total = sum(mass)
        p = [w / prior_total for w in mass]
        losses = list(map(Decimal.from_float, values))
        low, high = min(losses), max(losses)
        span = high - low
        exact_losses = list(map(Fraction.from_float, values))
        def exact_probabilities(weights):
            w = list(map(Fraction.from_float, weights))
            total = sum(w)
            return [v/total for v in w]
        def exact_mean(q):
            return sum(v*x for v,x in zip(q,exact_losses))
        exact_p = exact_probabilities(raw)
        nominal = exact_mean(exact_p)

        def replay(weights):
            stored = list(map(float, weights))
            q = exact_probabilities(stored)
            kl = Decimal(0)
            with localcontext() as bounds:
                for w, base in zip(q, exact_p):
                    if not w or w == base:
                        continue
                    bounds.rounding = ROUND_CEILING
                    ratio = w/base
                    # Decimal.ln/exp are correctly rounded to nearest. The adjacent
                    # representable value on the upper side encloses the exact function.
                    log_hi = (Decimal(ratio.numerator)/Decimal(ratio.denominator)).ln().next_plus()
                    bounds.rounding = ROUND_CEILING if log_hi >= 0 else ROUND_FLOOR
                    weight = Decimal(w.numerator)/Decimal(w.denominator)
                    bounds.rounding = ROUND_CEILING
                    kl += weight * log_hi
            return stored, q, max(Decimal(0), kl)

        def finish(weights, bound):
            stored, q, kl = replay(weights)
            if kl > rho:
                # Outward rounding onto binary64 coordinates can leave the ball.
                # Search convex mixtures with the feasible prior and check the delivered numbers.
                safe, probe, fraction = replay(raw), Decimal(0), Decimal(1)
                decimal_q = [Decimal(w.numerator)/Decimal(w.denominator) for w in q]
                for _ in range(64):
                    mid = (probe + fraction) / 2
                    trial = replay([a + mid * (b-a) for a,b in zip(p,decimal_q)])
                    if trial[2] <= rho:
                        safe, probe = trial, mid
                    else:
                        fraction = mid
                stored, q, kl = safe
            mean = exact_mean(q)
            return dict(nominal=float(nominal), witness_mean=float(mean), upper=_up(min(high, max(mean, bound))),
                        witness=dict(zip(names, stored)), witness_kl_nats=_up(kl), radius_nats=radius)

        if not rho or not span:
            return finish(raw, high if not span else nominal)
        maximum_mass = sum(w for w,x in zip(p, losses) if x == high)
        if rho >= -maximum_mass.ln():
            return finish([w/maximum_mass if x == high else 0 for w,x in zip(p,losses)], high)
        # Keep the tilt dimensionless even when the losses span the full binary64 range.
        scaled = [(x-high)/span for x in losses]
        def tilt(beta):
            weights = [w*(beta * x).exp() for w,x in zip(p,scaled)]
            total = sum(weights)
            q = [w/total for w in weights]
            logz = total.ln()
            kl = beta * sum(w*x for w,x in zip(q,scaled)) - logz
            return q, kl, logz

        center = sum(w*x for w,x in zip(p,scaled))
        variance = sum(w*(x-center)**2 for w,x in zip(p,scaled))
        left, right = Decimal(0), min(Decimal(1), (2*rho/variance).sqrt())
        while tilt(right)[1] < rho:
            left, right = right, right * 2
        for _ in range(64):
            mid = (left+right)/2
            if tilt(mid)[1] <= rho:
                left = mid
            else:
                right = mid
        q, _, _ = tilt(left)
        # Any positive eta yields a valid dual bound. Certify this particular eta
        # independently of the precision, convergence and feasibility of the tilt solver.
        eta = span/right
        with localcontext() as bounds:
            bounds.rounding = ROUND_FLOOR
            denominator = sum(mass)
            bounds.rounding = ROUND_CEILING
            numerator = sum(w * ((x-high)/eta).exp().next_plus() for w,x in zip(mass,losses))
            log_hi = (numerator/denominator).ln().next_plus()
            dual = high + eta * (rho + log_hi)
        return finish(q, dual)
