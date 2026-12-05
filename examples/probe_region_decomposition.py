"""Empirical probe for direction D step 3: how many argmax regions does the knob space have?

For fixed tokens, the router's argmax decisions (3 blocks x 4 positions = 12 per forward) partition
knob space into regions within which the function is a single branch-free symbolic composition.
This probe samples the space with torch float64 and counts distinct decision patterns — an estimate
of region count and of which decisions actually vary. It is empirical evidence for tractability,
not a certified decomposition; certified boundary location is the next step.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from atlas_runtime.specimens.continuous.panopticon_reference import torch_clone


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()


def routing_pattern(clone, tokens, knobs):
    return tuple(clone(tokens, knobs))


def main():
    artifact = str(WORK / "graded-architectures-20261125" / "models" / "graded.artifact")
    module = torch_clone(torch.jit.load(artifact).eval())
    generator = torch.Generator().manual_seed(20261125)
    token_sets = [[3, 11, 5, 29], [0, 1, 2, 3], [31, 30, 29, 28]]
    report = {}
    for tokens in token_sets:
        patterns = {}
        samples = 400
        for _ in range(samples):
            knobs = torch.rand(4, generator=generator).tolist()
            pattern = routing_pattern(module, tokens, knobs)
            patterns[pattern] = patterns.get(pattern, 0) + 1
        per_decision_variation = 0
        if len(patterns) > 1:
            for index in range(12):
                if len({p[index] for p in patterns}) > 1:
                    per_decision_variation += 1
        report[str(tokens)] = {
            "samples": samples,
            "distinct_patterns": len(patterns),
            "decisions_that_vary": per_decision_variation,
            "top_patterns": sorted(({"count": c, "pattern": list(p)} for p, c in patterns.items()),
                                   key=lambda row: -row["count"])[:5],
        }
    out = WORK / "panopticon-20261125" / "region-probe.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({k: {"distinct": v["distinct_patterns"], "varying_decisions": v["decisions_that_vary"]}
                      for k, v in report.items()}))


if __name__ == "__main__":
    main()
