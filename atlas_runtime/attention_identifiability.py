"""Exact affine and softmax-reachability certificates for a fixed visible key/value set."""
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

from .linear_equivalence import number, wire


def _rows(data):
    rows = [[number(x) for x in row] for row in data]
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("supply nonempty rectangular matrices")
    return rows


def _integers(row):
    common = lcm(*(x.denominator for x in row))
    return [int(x*common) for x in row]


def _rank(rows, with_witness=False):
    """Fraction-free row elimination. The trailing identity traces dependencies in original rows."""
    n, width = len(rows), len(rows[0])
    pivots, first = {}, None
    for i, row in enumerate(rows):
        trace = [int(i == j) for j in range(n)] if with_witness else []
        r = _integers(row + trace)
        for col in range(width):
            if not r[col]:
                continue
            if col not in pivots:
                pivots[col] = r
                break
            p = pivots[col]
            g = gcd(p[col], r[col])
            s, t = p[col] // g, r[col] // g
            r = [s*a - t*b for a, b in zip(r, p, strict=True)]
            g = reduce(gcd, r, 0)
            if g > 1:
                r = [x//g for x in r]
        else:
            if with_witness and first is None:
                first = r[width:]
    return len(pivots), first


def _exact_mean(p, values):
    return [sum(w*x for w, x in zip(p, column, strict=True)) for column in zip(*values, strict=True)]


def _query_panel(keys, values, queries):
    outputs = {}
    collision = None
    distributions = set()
    for query in queries:
        q = [number(x) for x in query]
        if len(q) != len(keys[0]):
            raise ValueError("each query needs one coordinate per key dimension")
        logits = [sum(x*y for x,y in zip(q,key,strict=True)) for key in keys]
        if any(z.denominator != 1 for z in logits):
            raise ValueError("exact base-two query panel requires integral dot products")
        mass = [Fraction(2)**int(z-max(logits)) for z in logits]
        total = sum(mass)
        p = tuple(x/total for x in mass)
        distributions.add(p)
        out = tuple(_exact_mean(p, values))
        previous = outputs.setdefault(out, (p,query))
        if collision is None and previous[0] != p:
            collision = dict(query_1=previous[1], query_2=query,
                             probabilities_1=list(map(wire, previous[0])), probabilities_2=list(map(wire,p)),
                             mean=list(map(wire,out)),
                             tv=wire(sum(abs(x-y) for x,y in zip(previous[0],p,strict=True))/2))
    return dict(queries=len(queries), distinct_distributions=len(distributions),
                distinct_outputs=len(outputs), collision=collision)


def certificate(keys, values, queries=()):
    """Column ranks are exact over the supplied stored values. Query space here is unrestricted."""
    k, v = _rows(keys), _rows(values)
    n = len(v)
    if len(k) != n:
        raise ValueError("keys and values need the same visible positions")
    left = [[1, *x] for x in v]
    rv, dep = _rank(left, True)
    rk, _ = _rank([[1, *x] for x in k])
    rjoint, _ = _rank([x+y for x,y in zip(left,k,strict=True)])
    result = dict(positions=n, key_width=len(k[0]), value_width=len(v[0]), affine_value_rank=rv,
                  affine_key_rank=rk, combined_rank=rjoint, simplex_nullity=n-rv,
                  all_positive_distributions_query_reachable=rk==n, keys_affine_in_values=rv==rjoint)
    if dep is not None:
        mass = sum(max(x, 0) for x in dep)
        # Both mixtures have positive support, normalized mass, the same writeout, and TV = 1/2.
        p = [Fraction(1, 2*n) + Fraction(max(x, 0), 2*mass) for x in dep]
        q = [Fraction(1, 2*n) + Fraction(max(-x, 0), 2*mass) for x in dep]
        if (min(p+q) <= 0 or sum(p) != 1 or sum(q) != 1 or _exact_mean(p,v) != _exact_mean(q,v)
                or sum(abs(x-y) for x,y in zip(p,q,strict=True)) != 1):
            raise ArithmeticError("inconsistent affine dependence witness")
        result["simplex_witness"] = dict(dependence=dep, positive_mass=mass, tv="1/2",
                                          verified_equal_value_mean=True)
    if rv == n:
        result["reachable_identifiability"] = "unique_by_affine_independence"
    elif rv == rjoint:
        result["reachable_identifiability"] = "unique_by_key_mean"
    elif rk == n:
        result["reachable_identifiability"] = "ambiguous_by_full_score_rank"
    else:
        result["reachable_identifiability"] = "undetermined"
    if queries:
        result["base_two_query_panel"] = _query_panel(k,v,queries)
        if result["base_two_query_panel"]["collision"]:
            if result["reachable_identifiability"].startswith("unique"):
                raise ArithmeticError("query collision contradicts uniqueness")
            result["reachable_identifiability"] = "ambiguous_by_query_witness"
    return result


def measure(loaded, req, device):
    import base64
    import zlib
    import numpy as np
    import torch
    from .cache_intervention import _native_forward, _tokens
    from .cache_intervention_layout import cache_tensors, observe
    from .cooperative_lineage import digest
    from .transfer_fit import fixed_parent

    layout = req["value_observation"]
    axes = layout["axes"]
    if sorted(axes) != [0,1,2,3] or any(type(a) != int for a in axes):
        raise ValueError("declare physical axes in batch, head, position, feature order")
    docs = req["documents"]
    if not docs or len({d["id"] for d in docs}) != len(docs):
        raise ValueError("supply distinct identified documents")
    reports = []
    with fixed_parent(loaded, req["fingerprint_chunk_bytes"], req.get("expected_parent")) as parent, torch.no_grad():
        for doc in docs:
            ids = _tokens(doc["tokens"], device)
            if ids.shape[0] != 1:
                raise ValueError("supply one sequence per document")
            _, cache = _native_forward(loaded.model, ids, None, True)
            slots = observe(cache_tensors, cache)
            parts = []
            for role in ("key", "value"):
                t = slots[layout["layer"],role].permute(axes)
                h = layout["kv_head"]
                if type(h) != int or not 0 <= h < t.shape[1] or t.shape[0] != 1:
                    raise ValueError("requested KV head or batch missing")
                parts.append(t[0,h].double().cpu().tolist())
            panels = {}
            for label, which in doc["visible_positions"].items():
                if (len(which) != len(set(which)) or not which or any(type(i) != int or i<0 or
                        i>=min(len(parts[0]),len(parts[1])) for i in which)):
                    raise ValueError("declare distinct actual visible cache indices for this query")
                k,v = [[rows[i] for i in which] for rows in parts]
                panels[label] = dict(stored_keys_sha256=digest(k),stored_values_sha256=digest(v),
                                     **certificate(k,v))
            report = dict(id=doc["id"],material=doc.get("material"),panels=panels)
            if req.get("include_stored_rows", False):
                arrays = {}
                for role, rows in zip(("key","value"),parts,strict=True):
                    matrix = np.asarray(rows,dtype="<f8")
                    arrays[role] = dict(shape=list(matrix.shape),encoding="base64/zlib/float64-le",
                                        data=base64.b64encode(zlib.compress(matrix.tobytes())).decode("ascii"))
                report["stored_rows"] = arrays
            reports.append(report)
    return dict(parent_sha256=parent, restored_parent=True, forwards=len(reports), emitted_tokens=0,
                observation=layout, documents=reports)

