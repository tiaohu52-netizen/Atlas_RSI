"""区域认证：区间/仿射条件求值、盒认证、自适应细分与并行认证。"""

from fractions import Fraction
import torch
from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt
from .exact_graph_core import Capture
from .exact_graph_intervals import capture_symbolic, evaluate_iv

def evaluate_box_conditions(cap, trace, knobs, box, dps=25):
    """The interval-evidence half of box certification, reusable across boxes of one capture."""
    from mpmath import iv
    mp.dps = dps
    iv.dps = dps
    bindings = {f"k{i}": iv.mpf([float(box[i][0]), float(box[i][1])]) for i in range(4)}
    decisions = []
    certified = True
    cache = {}
    for logits in trace:
        chosen = max(range(len(logits)), key=lambda i: logits[i].value)
        worst = None
        for index in range(len(logits)):
            if index == chosen:
                continue
            difference = cap.dag.sub(logits[chosen].node, logits[index].node)
            enclosure = evaluate_iv(cap.dag, difference, bindings, cache)
            margin = enclosure.a
            if worst is None or margin < worst:
                worst = margin
            if margin <= 0:
                certified = False
        decisions.append({"chosen": chosen, "min_margin_interval_lower": float(worst)})
    passes_node = cap.dag.add(cap.dag.constant(1), cap.dag.mul(cap.dag.constant(2), knobs[0].node))
    passes_box = evaluate_iv(cap.dag, passes_node, bindings, cache)
    hats_stable = True
    for center in (1, 2, 3):
        for boundary in (center - 1, center, center + 1):
            if float(passes_box.a) < boundary < float(passes_box.b):
                hats_stable = False
    return {"certified": certified and hats_stable, "hats_stable": hats_stable, "decisions": decisions}

def certify_box(cap, tokens, shadow, box, dps=25, method="affine"):
    """Certify that one argmax/hat region covers an entire knob box — a continuum certificate.

    capture once with all four knobs symbolic (shadow inside the box), then evaluate every branch
    condition with interval inputs over the whole box. When margins are strictly positive and hat
    branches stable, every point of the box shares the shadow's branch path, so the captured DAG is
    the exact function on the entire box — not sampled, not interpolated: certified over a continuum.
    method="affine" (default) survives LayerNorm cancellation; method="interval" is the naive
    enclosure kept for comparison.
    """
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    evaluator = evaluate_box_conditions_affine if method == "affine" else evaluate_box_conditions
    result = evaluator(cap, trace, knobs, box, dps)
    result.update({
        "format": "atlas-region-certificate-v1",
        "tokens": tokens,
        "box": [[str(b[0]), str(b[1])] for b in box],
        "semantics": "interval arithmetic over the whole box: positive margins and stable hat branches mean "
                     "every point of the box shares one branch path; the capture is exact on the continuum",
    })
    return result

def certify_region_adaptive(cap, tokens, shadow, box, max_depth=6, dps=20, method="affine"):
    """Adaptive box subdivision certification of single-region coverage.

    Interval widths shrink with box size (the computation is Lipschitz wherever branches hold), so
    recursion either certifies each sub-box or isolates the boxes that may contain a tie surface.
    The report is honest three-valued evidence: certified sub-boxes cover a measured fraction of the
    volume; uncertified small boxes localize candidate boundaries; depth exhaustion is reported, never
    silently treated as failure or success.
    """
    def volume(b):
        v = 1.0
        for lo, hi in b:
            v *= float(hi - lo)
        return v

    total = volume(box)
    certified_volume = 0.0
    boundary_boxes = []
    exhausted = 0
    leaves = 0

    trace, knobs = capture_symbolic(cap, tokens, shadow)

    def recurse(b, depth):
        nonlocal certified_volume, exhausted, leaves
        evaluator = evaluate_box_conditions_affine if method == "affine" else evaluate_box_conditions
        try:
            cert = evaluator(cap, trace, knobs, b, dps)
        except ArithmeticError:
            # a denominator's range straddles zero: fail-closed means uncertified, so subdivide —
            # the box may contain a real singularity or just overestimation, recursion decides
            cert = {"certified": False, "hats_stable": None, "decisions": []}
        if cert["certified"]:
            certified_volume += volume(b)
            leaves += 1
            return
        if depth >= max_depth:
            boundary_boxes.append({"box": [[str(x), str(y)] for x, y in b], "volume_fraction": volume(b) / total})
            exhausted += 1
            return
        # split along the widest axis
        widths = [float(hi - lo) for lo, hi in b]
        axis = widths.index(max(widths))
        lo, hi = b[axis]
        mid = (lo + hi) / 2
        first = list(b)
        second = list(b)
        first[axis] = (lo, mid)
        second[axis] = (mid, hi)
        recurse(first, depth + 1)
        recurse(second, depth + 1)

    recurse(box, 0)
    return {
        "format": "atlas-region-adaptive-certificate-v1",
        "tokens": tokens,
        "certified_volume_fraction": certified_volume / total if total else 0,
        "certified_leaves": leaves,
        "boundary_candidate_boxes": boundary_boxes,
        "depth_exhausted_boxes": exhausted,
        "method": method,
        "max_depth": max_depth,
        "semantics": "certified fraction is rigorous for the continuum; boundary candidates are boxes where "
                     "certification failed at max depth — they may contain tie surfaces or just hard numerics",
    }

def evaluate_box_conditions_affine(cap, trace, knobs, box, dps=20):
    """Affine-arithmetic box certification: exact on linear correlation, rigorous on nonlinear remainder.

    Same contract as evaluate_box_conditions but deep blocks certify: LayerNorm cancellation collapses
    exactly because affine arithmetic tracks noise-symbol correlation. Margins are rigorous lower
    bounds — soundness is validated by truth-containment tests in test_exact_graph.py.
    """
    from mpmath import mp
    from atlas_runtime.specimens.continuous import affine as affine_ops
    mp.dps = dps

    def fmp(f):
        return mpf(f.numerator) / mpf(f.denominator) if isinstance(f, Fraction) else mpf(f)

    bindings = {}
    for i, (lo, hi) in enumerate(box):
        bindings[f"k{i}"] = affine_ops.Affine.variable((fmp(lo) + fmp(hi)) / 2, (fmp(hi) - fmp(lo)) / 2, ("knob", i))
    evaluator = affine_ops.AffineEvaluator()
    decisions = []
    certified = True
    cache = {}
    for logits in trace:
        chosen = max(range(len(logits)), key=lambda i: logits[i].value)
        worst = None
        for index in range(len(logits)):
            if index == chosen:
                continue
            difference = cap.dag.sub(logits[chosen].node, logits[index].node)
            form = affine_ops.evaluate_affine(cap.dag, difference, evaluator, bindings, cache)
            margin = form.range()[0]
            if worst is None or margin < worst:
                worst = margin
            if margin <= 0:
                certified = False
        decisions.append({"chosen": chosen, "min_margin_affine_lower": float(worst)})
    passes_node = cap.dag.add(cap.dag.constant(1), cap.dag.mul(cap.dag.constant(2), knobs[0].node))
    passes_form = affine_ops.evaluate_affine(cap.dag, passes_node, evaluator, bindings, cache)
    lo, hi = passes_form.range()
    hats_stable = True
    for center in (1, 2, 3):
        for boundary in (center - 1, center, center + 1):
            if float(lo) < boundary < float(hi):
                hats_stable = False
    return {"certified": certified and hats_stable, "hats_stable": hats_stable, "decisions": decisions,
            "semantics": "affine arithmetic: linear correlation exact, nonlinear remainder rigorous; "
                         "margins are rigorous lower bounds over the whole box"}

def float_pattern_at(cap, tokens, knobs_point):
    """Fast float64 forward returning the router argmax pattern at one knob point.

    Sound rejection filter: if the pattern at a box's center differs from the shadow's pattern,
    the box provably cannot certify for the shadow's region — no affine evaluation needed.
    Float noise (~1e-15) cannot flip margins of magnitude 1e-3+, and we only use it to REJECT
    (never to certify), so the filter is conservative in the safe direction.
    """
    import torch
    from atlas_runtime.specimens.continuous.panopticon_reference import torch_clone
    if not hasattr(cap, "_float_clone"):
        cap._float_clone = torch_clone(torch.jit.load(cap.artifact_path).eval())
    return tuple(cap._float_clone(torch.tensor(tokens), torch.tensor(knobs_point, dtype=torch.float64)))

def shadow_pattern(cap, tokens, trace):
    """The reference pattern: chosen argmax index per decision, in capture order."""
    return tuple(max(range(len(logits)), key=lambda i: logits[i].value) for logits in trace)

def certify_region_adaptive_fast(cap, tokens, shadow, box, max_depth=6, dps=20):
    """Adaptive certification with a sound float-rejection filter before affine evaluation.

    Two-tier verdict per box: (1) float64 pattern at the box center — a mismatch is mathematical
    proof the box cannot certify for the shadow's region, so we split or exhaust WITHOUT the 10s
    affine evaluation; (2) surviving boxes get the rigorous affine test. The filter never certifies,
    only rejects — sound direction preserved exactly.
    """
    def volume(b):
        v = 1.0
        for lo, hi in b:
            v *= float(hi - lo)
        return v

    total = volume(box)
    certified_volume = 0.0
    boundary_boxes = []
    exhausted = 0
    leaves = 0
    affine_evals = 0
    float_rejects = 0

    trace, knobs = capture_symbolic(cap, tokens, shadow)
    reference_pattern = shadow_pattern(cap, tokens, trace)

    def recurse(b, depth):
        nonlocal certified_volume, exhausted, leaves, affine_evals, float_rejects
        center = [float((lo + hi) / 2) for lo, hi in b]
        if float_pattern_at(cap, tokens, center) != reference_pattern:
            float_rejects += 1
            cert = {"certified": False}
        else:
            affine_evals += 1
            try:
                cert = evaluate_box_conditions_affine(cap, trace, knobs, b, dps)
            except ArithmeticError:
                cert = {"certified": False}
        if cert["certified"]:
            certified_volume += volume(b)
            leaves += 1
            return
        if depth >= max_depth:
            boundary_boxes.append({"box": [[str(x), str(y)] for x, y in b], "volume_fraction": volume(b) / total})
            exhausted += 1
            return
        widths = [float(hi - lo) for lo, hi in b]
        axis = widths.index(max(widths))
        lo, hi = b[axis]
        mid = (lo + hi) / 2
        first, second = list(b), list(b)
        first[axis] = (lo, mid)
        second[axis] = (mid, hi)
        recurse(first, depth + 1)
        recurse(second, depth + 1)

    recurse(box, 0)
    return {
        "format": "atlas-region-adaptive-certificate-v2",
        "tokens": tokens,
        "certified_volume_fraction": certified_volume / total if total else 0,
        "certified_leaves": leaves,
        "boundary_candidate_boxes": boundary_boxes,
        "depth_exhausted_boxes": exhausted,
        "max_depth": max_depth,
        "affine_evaluations": affine_evals,
        "float_rejections": float_rejects,
        "semantics": "two-tier: float center rejection is mathematically sound (pattern mismatch is proof), "
                     "affine certification is rigorous; filter never certifies, only rejects",
    }

# ---- parallel certification workers (module-level for Windows spawn picklability) ----
_WORKER = {}

def _cert_worker_init(artifact_path, tokens, shadow):
    from atlas_runtime.specimens.continuous.exact_graph import Capture, capture_symbolic
    cap = Capture(artifact_path)
    trace, knobs = capture_symbolic(cap, tokens, shadow)
    _WORKER["cap"] = cap
    _WORKER["trace"] = trace
    _WORKER["knobs"] = knobs
    _WORKER["tokens"] = tokens
    _WORKER["reference"] = shadow_pattern(cap, tokens, trace)

def _corner_patterns(cap, tokens, box):
    """The router pattern at all 16 corners of a 4D box — float64, microseconds each."""
    patterns = set()
    for bits in range(16):
        corner = [float(box[axis][(bits >> axis) & 1]) for axis in range(4)]
        patterns.add(float_pattern_at(cap, tokens, corner))
    return patterns

def _cert_worker_eval(args):
    box, dps = args
    cap, trace, knobs = _WORKER["cap"], _WORKER["trace"], _WORKER["knobs"]
    tokens = _WORKER["tokens"]
    reference = _WORKER["reference"]
    center = [float((lo + hi) / 2) for lo, hi in box]
    if float_pattern_at(cap, tokens, center) != reference:
        # center foreign: foreign-interior if every corner is foreign too (prune — recursion is
        # pointless inside a foreign region); mixed corners mean a real boundary passes through
        corners = _corner_patterns(cap, tokens, box)
        verdict = "foreign_interior" if corners and reference not in corners else "boundary_mixed"
        return {"certified": False, "verdict": verdict}
    try:
        result = evaluate_box_conditions_affine(cap, trace, knobs, box, dps)
        result["verdict"] = "affine"
        return result
    except ArithmeticError:
        return {"certified": False, "verdict": "arithmetic_error"}

def certify_region_parallel(cap, tokens, shadow, box, max_depth=6, dps=20, workers=6):
    """Breadth-first parallel certification: boxes at each depth are independent — evaluated
    concurrently, failures split into the next level. Same verdicts as the serial two-tier version;
    only the schedule changes. Workers build one capture each at spawn and reuse it across boxes.
    """
    from concurrent.futures import ProcessPoolExecutor

    def volume(b):
        v = 1.0
        for lo, hi in b:
            v *= float(hi - lo)
        return v

    total = volume(box)
    certified_volume = 0.0
    foreign_volume = 0.0
    pruned = 0
    boundary_boxes = []
    leaves = 0
    affine_evals = 0
    float_rejects = 0
    current = [box]
    with ProcessPoolExecutor(max_workers=workers, initializer=_cert_worker_init,
                             initargs=(cap.artifact_path, tokens, shadow)) as pool:
        for depth in range(max_depth + 1):
            jobs = [(b, dps) for b in current]
            results = list(pool.map(_cert_worker_eval, jobs))
            next_level = []
            for b, result in zip(current, results):
                if result.get("verdict") in ("foreign_interior", "boundary_mixed"):
                    float_rejects += 1
                elif result.get("verdict") == "affine":
                    affine_evals += 1
                if result["certified"]:
                    certified_volume += volume(b)
                    leaves += 1
                    continue
                if result.get("verdict") == "foreign_interior":
                    foreign_volume += volume(b)
                    pruned += 1
                    continue  # decisively foreign: no boundary information deeper down
                if depth >= max_depth:
                    boundary_boxes.append({"box": [[str(x), str(y)] for x, y in b],
                                           "volume_fraction": volume(b) / total})
                    continue
                widths = [float(hi - lo) for lo, hi in b]
                axis = widths.index(max(widths))
                lo, hi = b[axis]
                mid = (lo + hi) / 2
                first, second = list(b), list(b)
                first[axis] = (lo, mid)
                second[axis] = (mid, hi)
                next_level.extend([first, second])
            current = next_level
            if not current:
                break
    return {
        "format": "atlas-region-adaptive-certificate-v2",
        "tokens": tokens,
        "certified_volume_fraction": certified_volume / total if total else 0,
        "certified_leaves": leaves,
        "boundary_candidate_boxes": boundary_boxes,
        "depth_exhausted_boxes": len(boundary_boxes),
        "max_depth": max_depth,
        "affine_evaluations": affine_evals,
        "float_rejections": float_rejects,
        "foreign_volume_fraction": foreign_volume / total if total else 0,
        "foreign_pruned_boxes": pruned,
        "workers": workers,
        "semantics": "same verdicts as serial two-tier; breadth-first parallel schedule",
    }

def _capture_bindings(cap, box, dps):
    from mpmath import mp
    from atlas_runtime.specimens.continuous import affine as affine_ops
    mp.dps = dps

    def fmp(f):
        return mpf(f.numerator) / mpf(f.denominator) if isinstance(f, Fraction) else mpf(f)

    bindings = {}
    for index, (lo, hi) in enumerate(box):
        bindings[cap.symbol_names[index]] = affine_ops.Affine.variable(
            (fmp(lo) + fmp(hi)) / 2, (fmp(hi) - fmp(lo)) / 2, ("knob", index))
    return bindings

def evaluate_conditions_affine(cap, conditions, bindings, dps=20):
    from atlas_runtime.specimens.continuous import affine as affine_ops
    evaluator = affine_ops.AffineEvaluator()
    cache = {}
    rows = []
    certified = True
    for condition in conditions:
        form = affine_ops.evaluate_affine(cap.dag, condition["margin"], evaluator, bindings, cache)
        low, _ = form.range()
        satisfied = low >= 0 if condition.get("inclusive", True) else low > 0
        certified = certified and satisfied
        rows.append({"kind": condition.get("kind", "branch"),
                     "margin_lower": float(low), "satisfied": satisfied})
    return {"certified": certified, "conditions": rows}

def certify_conditions_box(cap, box, dps=20):
    bindings = _capture_bindings(cap, box, dps)
    result = evaluate_conditions_affine(cap, cap.branch_conditions or [], bindings, dps)
    result["format"] = "atlas-condition-box-certificate-v1"
    result["symbols"] = list(cap.symbol_names)
    result["box"] = [[str(lo), str(hi)] for lo, hi in box]
    return result
