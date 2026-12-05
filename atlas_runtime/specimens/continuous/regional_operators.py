"""Regional operator composition: answer attribution/evaluation questions per certified
region, with cross-region conclusions explicitly labeled branch-dependent (direction D step 4).

The composition contract: a question about the continuous specimen is answered INSIDE each
certified region using the exact machines (certified sensitivity, certified evaluation), and
the combined report carries an explicit branch-dependence declaration — a cross-region
conclusion is a conjunction over regions, never a silent blend. Evidence levels: P1 for
per-region certified content; the composition itself is a structural theorem (P2) since
region adjacency is a chain by the parallel-plane theorem.
"""
from fractions import Fraction

from .exact_graph import certified_sensitivity


def regional_attribution(cap, tokens, shadow, regions, position, output, dps=20, certifier=None):
    """Answer the sensitivity question independently inside each certified region.

    regions: list of boxes OR (box, shadow) pairs. Branch capture is shadow-dependent — the
    DAG records the branch path containing the shadow point, so a region query is only
    meaningful when the shadow sits inside that region. Pairs let each region carry its own
    interior shadow; bare boxes use the shared shadow (correct only when it is interior).
    The report never merges intervals across regions — merging would require a theorem about
    the boundary, which is exactly the branch dependence the report must expose rather than hide.
    """
    per_region = []
    for index, spec in enumerate(regions):
        paired = isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], list)
        box, region_shadow = (spec[0], list(spec[1])) if paired else (spec, shadow)
        if certifier is not None:
            cert = certifier(box, region_shadow)
        else:
            cert = certified_sensitivity(cap, tokens, region_shadow, box, position, output, dps=dps)
        entry = {"region_index": index, "status": cert.get("status", "certified"),
                 "region_certified": cert.get("region_certified", cert.get("certified", False))}
        if entry["region_certified"]:
            entry["sensitivity"] = cert["sensitivities"]
        per_region.append(entry)
    certified_count = sum(1 for e in per_region if e["region_certified"])
    # cross-region semantics: do the signs agree everywhere certified? a structural comparison,
    # labeled branch-dependent because each region's answer is valid strictly inside that region
    signs = []
    for e in per_region:
        if not e["region_certified"]:
            signs.append(None)
            continue
        row = {}
        for name, interval in e["sensitivity"].items():
            lo, hi = interval["lower"], interval["upper"]
            row[name] = "positive" if lo > 0 else "negative" if hi < 0 else "undetermined"
        signs.append(row)
    agreement = {}
    for name in (signs[0] or {}):
        vals = [s[name] for s in signs if s is not None]
        agreement[name] = "uniform:" + vals[0] if len(set(vals)) == 1 else "varies:" + ",".join(vals)
    return {
        "format": "atlas-regional-attribution-v1",
        "evidence": {"per_region": "P1", "composition": "P2-chain-adjacency"},
        "tokens": tokens,
        "position": position, "output": output,
        "regions_queried": len(regions), "regions_certified": certified_count,
        "per_region": per_region,
        "cross_region": {
            "sign_agreement": agreement,
            "branch_dependence": "each region's certificate is valid strictly inside that region; "
                                 "cross-region conclusions are conjunctions over branches, not blends",
        },
    }


def _volume(box):
    volume = 1.0
    for low, high in box:
        volume *= float(high - low)
    return volume


def subdivide(certify, box, max_depth=6):
    certified, boundary, exhausted = [], [], 0
    total = _volume(box)

    def recurse(candidate, depth):
        nonlocal exhausted
        try:
            ok = certify(candidate).get("certified", False)
        except ArithmeticError:
            ok = False
        if ok:
            certified.append(candidate)
            return
        if depth >= max_depth:
            boundary.append({"box": [[str(x), str(y)] for x, y in candidate],
                             "volume_fraction": _volume(candidate) / total})
            exhausted += 1
            return
        widths = [float(high - low) for low, high in candidate]
        axis = widths.index(max(widths))
        low, high = candidate[axis]
        middle = (low + high) / 2
        first, second = list(candidate), list(candidate)
        first[axis] = (low, middle)
        second[axis] = (middle, high)
        recurse(first, depth + 1)
        recurse(second, depth + 1)

    recurse(box, 0)
    return {
        "format": "atlas-region-derivation-v1",
        "certified_volume_fraction": sum(_volume(b) for b in certified) / total if total else 0,
        "certified_boxes": certified,
        "boundary_candidate_boxes": boundary,
        "depth_exhausted_boxes": exhausted,
        "max_depth": max_depth,
    }


def derive_regions(box, cap=None, tokens=None, shadow=None, certify=None, max_depth=6, dps=20):
    if certify is None:
        if cap is None:
            raise ValueError("derive_regions needs a capture or an explicit certifier")
        from .exact_graph import capture_symbolic, certify_conditions_box, evaluate_box_conditions_affine

        if getattr(cap, "branch_conditions", None):
            certify = lambda candidate: certify_conditions_box(cap, candidate, dps)
        else:
            def certify(candidate):
                trace, knobs = capture_symbolic(cap, tokens, shadow)
                return evaluate_box_conditions_affine(cap, trace, knobs, candidate, dps)
    report = subdivide(certify, box, max_depth)
    report["regions"] = [
        (candidate, [(low + high) / 2 for low, high in candidate])
        for candidate in report["certified_boxes"]
    ]
    return report
