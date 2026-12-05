"""Audit-veto sweep: how often does the held-out audit reject the fitted specimen?

Graded continuous surfaces over mechanism families whose truth is known:
- linear: truly in the anchored polynomial hypothesis class (expect survival);
- product interior: matches on corners, curves inside (expect veto);
- smooth/sin: strong mismatch (expect veto);
- quadratic interior: inside class only if the fit degree covers it.

Run: python -m examples.audit_veto_sweep OUTPUT.json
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


def family(name, seed):
    rng = random.Random(seed)
    if name == "linear":
        w = [rng.uniform(-3, 3) for _ in range(2)]
        b = rng.uniform(-2, 2)
        return (lambda p: (b + w[0] * p.get("x", 0) + w[1] * p.get("y", 0),)), dict(w=w, b=b)
    if name == "product_interior":
        c = rng.uniform(2, 9)
        return (lambda p: (16. * c * p.get("x", 0) * (1 - p.get("x", 0))
                           * p.get("y", 0) * (1 - p.get("y", 0)),)), dict(c=c)
    if name == "quadratic":
        c = rng.uniform(-4, 4)
        return (lambda p: (1. + c * p.get("x", 0) * p.get("x", 0)
                           - 2. * p.get("x", 0) * p.get("y", 0),)), dict(c=c)
    if name == "smooth":
        f = rng.uniform(5, 9)
        return (lambda p: (math.sin(f * p.get("signal", 0)),)), dict(freq=f)
    raise ValueError(name)


def environment():
    env = {"os": platform.system(), "device": "cpu", "python": platform.python_version()}
    for name in ("torch", "numpy"):
        try:
            env[name] = __import__(name).__version__
        except ImportError:
            pass
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    seeds = (41, 7, 13, 23, 57, 91, 5, 64)
    rows = []
    for name in ("linear", "quadratic", "product_interior", "smooth"):
        for seed in seeds:
            observe, truth = family(name, seed)
            axes = ("signal",) if name == "smooth" else ("x", "y")
            surface = Surface(axes, lambda active: observe(dict.fromkeys(active, 1)), {},
                              continuous=axes, observe_levels=observe)
            report = research(surface, 12 if name == "smooth" else 24, seed=seed)
            audit = report.get("audit") or {}
            rows.append(dict(family=name, seed=seed, truth=truth,
                             exhaustive=report["exhaustive"],
                             observed_inputs=report["observed_inputs"],
                             rounds=len(report["trials"]),
                             limitation=report.get("limitation"),
                             audit_within_tolerance=audit.get("within_tolerance"),
                             audit_max_abs_error=audit.get("max_abs_error"),
                             audit_points=len(audit.get("trials", []))))
    evidence = dict(
        environment=environment(),
        interface="python -m examples.audit_veto_sweep OUTPUT.json",
        scope=("Graded continuous surfaces on callable targets with known interior truth. "
               "Veto = audit.within_tolerance is False. Linear/quadratic are in-class controls; "
               "product_interior and smooth are mismatches. The claims are about the audit's "
               "specificity as an instrument verdict: whether held-out points distinguish "
               "in-class from out-of-class mechanisms."),
        rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2))
    print(json.dumps(dict(rows=len(rows), output=str(args.output))))


if __name__ == "__main__":
    main()
