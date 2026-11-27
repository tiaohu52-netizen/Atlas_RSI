"""Independently check the archived quantization goal over the complete case simplex."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from .alias_attention_reference import save
from .validate_attention_goal import outputs, read


SCHEMA = "atlas.mixture_selection/1"


def compare(selection, actual):
    cases = {case["id"]: case for case in selection["cases"]}
    candidates = sorted(next(iter(cases.values()))["scores"])
    losses = {name: {case: Fraction(str(row["scores"][name]["mean_kl_nats"])) for case, row in cases.items()}
              for name in candidates}
    # A linear functional attains its maximum at a vertex. Evaluate every
    # candidate, alternative and vertex directly with exact rational arithmetic.
    regret = {name: max(losses[name][case] - losses[alternative][case]
                        for case in cases for alternative in candidates) for name in candidates}
    means = {name: sum(losses[name].values()) / len(cases) for name in candidates}
    robust = min(candidates, key=lambda name: (regret[name], means[name], name))
    nominal = min(candidates, key=lambda name: (means[name], name))
    if actual["status"] != "selected" or actual["robust"]["candidate"] != robust or actual["nominal"]["candidate"] != nominal:
        raise ValueError("the archived selection differs from an exact simplex vertex calculation")
    if actual["budget"] is not None or set(actual["eligible_candidates"]) != set(candidates):
        raise ValueError("the full-simplex comparison added a budget absent from the archived artifact")
    frozen = actual["archive_comparison"]
    if frozen["manifest_sha256"] != selection["freeze"]["manifest_sha256"] or frozen["panel"] != selection["panel"]:
        raise ValueError("the archived selection lost the manifest or calibration panel identity")
    for case, row in cases.items():
        expected = {"original_candidate": row["selected"],
                    "candidate_bytes": {name: value["tensor_bytes"] for name, value in row["scores"].items()}}
        if frozen["cases"][case] != expected:
            raise ValueError(f"the archive-derived report changed candidate identities or costs in {case}")
    for candidate, result in actual["candidates"].items():
        witness = result["witness"]
        p = {case: Fraction(weight) for case, weight in witness["exact_mixture"].items()}
        rival = witness["competitor"]
        realized = sum(p[case] * (losses[candidate][case] - losses[rival][case]) for case in cases)
        if sum(p.values()) != 1 or realized != regret[candidate] or Fraction(witness["exact_regret"]) != realized:
            raise ValueError(f"the exact worst-case witness failed for {candidate}")
    return {"cases": list(cases), "candidates": len(candidates), "simplex_vertex_comparisons": len(candidates)**2 * len(cases),
            "nominal_recipe": nominal, "robust_recipe": robust, "worst_regret_nats": float(regret[robust]),
            "exact_worst_regret": str(regret[robust]), "archive_manifest_sha256": frozen["manifest_sha256"],
            "archive_panel": frozen["panel"], "case_costs_and_selections_preserved": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path, help="Original Task derived result containing the archived selection")
    parser.add_argument("task", type=Path, help="Completed native goal Task")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = read(args.selection)["values"]["atlas.quantization_selection/1"]
    values, counters = outputs(read(args.task))
    if any(step["n_forward"] or step["emitted_tokens"] for step in counters.values()):
        raise ValueError("archived recipes must be compared without model execution")
    result = compare(archive, values[SCHEMA])
    save(args.output, {**result, "steps": counters})
    print(json.dumps(result, ensure_ascii=False))
