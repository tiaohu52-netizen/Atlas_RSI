"""Anytime bounds on the total variation of two finite-horizon continuation laws."""
from fractions import Fraction
from decimal import Decimal
from heapq import nlargest, nsmallest
import math


def _integer_weights(weights):
    """Express nonnegative finite rational weights on one exact integer scale."""
    if not len(weights):
        raise ValueError("empty conditional distribution")
    pairs = []
    common = 1
    for value in weights:
        if isinstance(value, bool):
            raise ValueError("a conditional mass must be a nonnegative finite weight")
        n, d = (value.as_integer_ratio() if hasattr(value, "as_integer_ratio")
                else Fraction(value).as_integer_ratio())
        n, d = int(n), int(d)
        if n < 0 or d <= 0:
            raise ValueError("conditional masses must be finite and nonnegative")
        pairs.append((n, d))
        common = math.lcm(common, d)
    exact = [n*(common//d) for n, d in pairs]
    norm = sum(exact)
    if not norm:
        raise ValueError("zero conditional mass")
    return exact,norm


def _lattice(weights, denominator):
    """Quantize exact rational weights using cumulative floors; bound the actual row error."""
    exact,norm=_integer_weights(weights)
    counts = []
    cumulative = previous = error = 0
    for w in exact:
        cumulative += w * denominator
        boundary = cumulative // norm
        count = boundary - previous
        counts.append(count)
        error += abs(count*norm-w*denominator)
        previous = boundary
    # Round TV upward to a numerator over denominator, using exact integer division.
    return counts, (error + 2*norm-1)//(2*norm)


def _ratio(x, direction=0):
    try:
        value=float(x)
    except OverflowError:
        value=None
    if value is not None and direction<0 and value>x:
        value=math.nextafter(value,-math.inf)
    elif value is not None and direction>0 and value<x:
        value=math.nextafter(value,math.inf)
    try:
        rational=str(x)
    except ValueError:
        rational=format(Decimal(x.numerator),"f")+"/"+format(Decimal(x.denominator),"f")
    return {"value": value, "fraction": rational}


def bound(read_pair, *, horizon, node_budget, probability_bits, stop_ids=()):
    """Each query reads both full conditional vectors at the identical observed history."""
    if any(type(n) is not int or n<0 for n in (horizon,node_budget)):
        raise ValueError("horizon and node budget must be nonnegative integers")
    if type(probability_bits) is not int or probability_bits<1:
        raise ValueError("probability_bits must be a positive integer")
    if any(type(i) is not int or i < 0 for i in stop_ids):
        raise ValueError("stop IDs must be nonnegative integer outcome indices")
    stops = set(stop_ids)
    grid = 1 << probability_bits
    # Only the still-queryable highest-overlap branches need an in-memory prefix.
    # All other unresolved mass still counts against the reported upper bound.
    pending = [(Fraction(-1), (), 1, 1)] if horizon else []
    unresolved, finished, error = Fraction(1), Fraction(0), Fraction(0)
    lower, upper, vocab = Fraction(0), Fraction(bool(horizon)), None
    trace = []
    while pending and len(trace) < node_budget:
        _, path, p, q = pending.pop(0)
        left = node_budget - len(trace) - 1
        raw_p, raw_q = read_pair(path)
        if len(raw_p) != len(raw_q) or (vocab is not None and len(raw_p) != vocab):
            raise ValueError("continuation laws require a common ordered output alphabet")
        vocab = len(raw_p)
        if any(i >= vocab for i in stops):
            raise ValueError("stop ID outside the shared output alphabet")
        pn, pe = _lattice(raw_p, grid)
        qn, qe = _lattice(raw_q, grid)
        depth = len(path)
        scale = grid**depth
        unresolved -= Fraction(min(p,q), scale)
        error += Fraction(p*pe+q*qe, scale*grid)
        overlap = [min(p*a,q*b) for a,b in zip(pn, qn)]
        terminal = sum(overlap) if depth+1 == horizon else sum(overlap[i] for i in stops)
        finished += Fraction(terminal, scale*grid)
        unresolved += Fraction(sum(overlap)-terminal, scale*grid)
        if depth+1 < horizon and left:
            expandable = (i for i,m in enumerate(overlap) if m and i not in stops)
            for i in nlargest(left, expandable, key=overlap.__getitem__):
                pending.append((-Fraction(overlap[i],scale*grid), path+(i,), p*pn[i], q*qn[i]))
        pending = nsmallest(left, pending)
        lower = max(lower, 1-finished-unresolved-error)
        upper = min(upper, 1-finished+error)
        trace.append({"suffix":list(path), "lower":_ratio(lower,-1), "upper":_ratio(upper,1),
                      "unresolved_lattice_overlap":_ratio(unresolved),
                      "rounding_allowance":_ratio(error)})
    return {"horizon":horizon, "node_budget":node_budget, "queried_prefixes":len(trace),
            "alphabet_size":vocab, "probability_bits":probability_bits, "stop_ids":sorted(stops),
            "lower":_ratio(lower,-1), "upper":_ratio(upper,1), "trace":trace}


def evaluate(read, req):
    if "event" in req:
        if "tail_sampling" in req:
            raise ValueError("select an event probability or the tail sampling estimator of total variation")
        from .continuation_event import evaluate as evaluate_event
        return evaluate_event(read, req)
    if "tail_sampling" in req:
        from .continuation_tail import estimate
        if req["horizon"] != 2:
            raise ValueError("conditional tail integration currently requires a two-step event space")
        return {"horizon":2, "tail_sampling":estimate(read, probability_bits=req["probability_bits"],
                 stop_ids=req.get("stop_ids", ()), **req["tail_sampling"])}
    return bound(read, horizon=req["horizon"], node_budget=req["node_budget"],
                 probability_bits=req["probability_bits"], stop_ids=req.get("stop_ids", ()))


def table_bound(req):
    table = {}
    for row in req["conditionals"]:
        path = tuple(row["suffix"])
        if path in table or any(type(i) is not int or i<0 for i in path):
            raise ValueError("invalid or repeated suffix")
        table[path] = row["parent"], row["edited"]
    def read(path):
        if path not in table:
            raise ValueError(f"missing paired conditional weights at suffix {path}")
        return table[path]
    return evaluate(read, req)
