"""Selection-strategy ablation on the autonomous_models mechanism families.

Three arms per target: disagreement-driven selection (default), uniform shuffle,
ascending sequential scan. Same seed, same budget, same held-out reservation.
Metric: first observation round by which every subface of the planted support is
measured (same confirmation rule as active-model-study.json).

Run: python -m examples.selection_ablation OUTPUT.json
"""

import argparse
import json
import math
import platform
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_runtime.specimens.active import Surface, research


def make_target(seed, axes, degree, family):
    """Reproduce examples.autonomous_models.emit() targets as callables."""
    rng = random.Random(seed)
    support = sorted(rng.sample(range(axes), degree))
    original, changed = -rng.randint(2, 9), rng.randint(2, 9)
    axis_names = tuple(f"x{i}" for i in range(axes))
    support_names = {axis_names[i] for i in support}
    if family == "new_instrument":
        coefficient = changed
        def observe(active):
            v = {a: 1 for a in active}
            total = sum(v.get(a, 0) for a in axis_names)
            return (-3. + total + coefficient * math.prod(v.get(a, 0) for a in support_names),)
    else:
        coefficient = original
        def observe(active):
            active = set(active)
            return (2. + coefficient * math.prod(1 for a in support_names if a in active) * (support_names <= active),)
    calls = [0]
    def counted(active):
        calls[0] += 1
        return observe(active)
    return axis_names, support_names, counted, calls, support, coefficient


def confirm_round(report, support_names, axis_names):
    """First trial round (1-based) where every subface of support is observed."""
    support_mask = sum(1 << axis_names.index(a) for a in support_names)
    needed = {m for m in range(1 << len(axis_names)) if m & support_mask == m}
    seen = set()
    for index, row in enumerate(report["trials"], 1):
        if "observed" in row:
            mask = sum(1 << axis_names.index(a) for a in row["changed"])
            seen.add(mask)
            if needed <= seen:
                return index
    return None


def run_condition(axes, degree, budget, family, seeds):
    rows = []
    for strategy in ("disagree", "shuffle", "sequential"):
        for seed in seeds:
            axis_names, support_names, observe, calls, support, coefficient = make_target(
                seed, axes, degree, family)
            report = research(Surface(axis_names, observe, {}), budget, seed=seed,
                              strategy=strategy)
            row = dict(family=family, axes=axes, degree=degree, budget=budget,
                       strategy=strategy, seed=seed, support=support,
                       coefficient=coefficient,
                       observation_calls=calls[0],
                       observed_inputs=report["observed_inputs"],
                       possible_inputs=report["possible_inputs"],
                       reference_reproduced=report["reference_reproduced"],
                       exhaustive=report["exhaustive"],
                       confirm_round=confirm_round(report, support_names, axis_names),
                       rounds=len(report["trials"]))
            if report.get("audit"):
                row["audit_within_tolerance"] = report["audit"]["within_tolerance"]
                row["audit_max_abs_error"] = report["audit"]["max_abs_error"]
            if report.get("limitation"):
                row["limitation"] = report["limitation"]
            rows.append(row)
    return rows


def environment():
    env = {"os": platform.system(), "device": "cpu", "python": platform.python_version()}
    for name in ("torch", "numpy", "transformers"):
        try:
            module = __import__(name)
            env[name] = module.__version__
        except ImportError:
            pass
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    seeds = (41, 7, 13, 23, 57, 91, 5, 64)
    rows = []
    for family in ("new_instrument", "product"):
        rows += run_condition(4, 3, 18, family, seeds)
        rows += run_condition(5, 3, 24, family, seeds)
    evidence = dict(
        environment=environment(),
        interface="python -m examples.selection_ablation OUTPUT.json",
        scope=("Callable surfaces reproducing examples.autonomous_models mechanism semantics "
               "(NewInstrument: -3 + sum + c*prod(support); Product: 2 + c*prod(support)). "
               "Same seeds select the same support/coefficients as the serialized artifacts. "
               "The claims of this study are about the instrument's corner-selection rule: "
               "planted-truth surfaces are the calibration domain for exactly this question. "
               "No statement about any particular real model is made or needed here."),
        confirmation_rule="first observation round by which all 2^degree subfaces of the planted support were measured",
        arms=["disagree", "shuffle", "sequential"],
        seeds=list(seeds),
        rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2))
    print(json.dumps(dict(rows=len(rows), output=str(args.output))))


if __name__ == "__main__":
    main()
