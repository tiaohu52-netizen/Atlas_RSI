"""Axis-group screening study: can a 16-axis declared surface be reduced
to its true mechanism inside a corner-study budget?

Callable surfaces over 16 declared binary axes, where the true support is
a small junta of different shapes:
- three_mains: three additive axes spread across the split tree;
- main_and_pair: two main effects plus their interaction;
- pure_pair: a pure two-way term invisible to every proper subset group;
- two_pairs: two disjoint pure pairs straddling the same split;
- pure_triple: a pure three-way term (reach limit of the pairwise probe).

Run: python -m examples.axis_screening_study OUTPUT.json
"""

import argparse
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_runtime.specimens.active import Surface, research
from atlas_runtime.specimens.interpret import explain
from atlas_runtime.adapters.executable import PolynomialModel

AXES = tuple(f"x{i}" for i in range(16))


def mechanism(name):
    if name == "three_mains":
        def f(active):
            s = set(active)
            return (1.0 + ("x1" in s) + 2.0 * ("x9" in s) + 0.5 * ("x14" in s),)
        return f, ["x1", "x9", "x14"], dict(base=1.0, x1=1.0, x9=2.0, x14=0.5)
    if name == "main_and_pair":
        def f(active):
            s = set(active)
            return (1.0 + 2.0 * ("x3" in s) + 1.5 * ("x11" in s)
                    + 3.0 * ("x3" in s and "x11" in s),)
        return f, ["x3", "x11"], dict(base=1.0, x3=2.0, x11=1.5, x3_x11=3.0)
    if name == "pure_pair":
        def f(active):
            s = set(active)
            return (1.0 + 3.0 * ("x3" in s and "x11" in s),)
        return f, ["x3", "x11"], dict(base=1.0, x3_x11=3.0)
    if name == "two_pairs":
        def f(active):
            s = set(active)
            return (1.0 + 3.0 * ("x3" in s and "x11" in s)
                    + 2.0 * ("x5" in s and "x9" in s),)
        return f, ["x3", "x5", "x9", "x11"], dict(base=1.0, x3_x11=3.0, x5_x9=2.0)
    if name == "pure_triple":
        def f(active):
            s = set(active)
            return (1.0 + 2.0 * ("x3" in s and "x7" in s and "x11" in s),)
        return f, ["x3", "x7", "x11"], dict(base=1.0, x3_x7_x11=2.0)
    raise ValueError(name)


def decisions(queries):
    counts = {}
    for row in queries:
        d = row.get("decision", "reference")
        counts[d] = counts.get(d, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()

    rows = []
    for name in ("three_mains", "main_and_pair", "pure_pair", "two_pairs", "pure_triple"):
        f, support, terms = mechanism(name)
        calls = []

        def observe(active, f=f):
            calls.append(tuple(active))
            return f(active)

        surface = Surface(AXES, observe, {}, forward_calls=lambda: len(calls))
        report = research(surface, 40, seed=41, max_axes=4, screen_axes=True)
        scr = report["axis_screening"]
        fitted = PolynomialModel(report["specimen"])
        row = dict(
            family=name,
            declared_axes=len(AXES),
            support=support,
            mechanism_terms=terms,
            kept_axes=list(report["axes"]),
            screening_queries=len(scr["queries"]),
            decision_counts=decisions(scr["queries"]),
            pair_axes=scr["pair_axes"],
            unresolved_axes=scr.get("unresolved_axes", []),
            limitation=scr.get("limitation"),
            observation_calls=len(calls),
            exhaustive=report["exhaustive"],
            forward_full=(list(fitted.forward(tuple(support)))
                          if set(support) <= set(report["axes"]) else None),
            forward_reference=list(fitted.forward(())),
            audit_within_tolerance=report.get("audit", {}).get("within_tolerance"),
            audit_max_abs_error=report.get("audit", {}).get("max_abs_error"),
            commit_chain_count=report["commit_chain"]["count"],
        )
        if name == "pure_pair":
            row["explanation"] = explain(report["specimen"], result=report)
        rows.append(row)

    doc = dict(
        environment=dict(
            os=platform.system(),
            device="cpu",
            python=platform.python_version(),
        ),
        interface="python -m examples.axis_screening_study OUTPUT.json",
        scope=("Callable surfaces on 16 declared binary axes whose true "
               "support is a planted junta. The study covers the axis-group "
               "screening stage and the straddling-pair probe: whether the "
               "reduced axis set contains the true support, how many real "
               "observations it costs, and where the probe's reach ends. "
               "No statement about any particular real model is made."),
        rows=rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
