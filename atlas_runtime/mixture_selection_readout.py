"""Evaluate named source mixtures from aligned per-sequence readout measurements."""
import math
import re

from .mixture_selection import select


def select_archived_readout(archive):
    """Compare common recipes over the complete simplex of frozen specimen cases."""
    freeze = archive["freeze"]
    digest = freeze["manifest_sha256"]
    panel = archive["panel"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or not isinstance(panel, str) or not panel:
        raise ValueError("archive comparison requires the selection panel and manifest identity")
    losses, cases = {}, {}
    for case in archive["cases"]:
        name = case["id"]
        if not isinstance(name, str) or not name or name in cases or name not in freeze["cases"]:
            raise ValueError("selection case IDs must agree with the frozen manifest cases")
        selected = case["selected"]
        scores = case["scores"]
        if selected != freeze["cases"][name]["candidate"] or (selected is not None and selected not in scores):
            raise ValueError(f"archive selection changed in case {name!r}")
        costs = {candidate: row["tensor_bytes"] for candidate, row in scores.items()}
        if not costs or any(type(cost) is not int or cost < 0 for cost in costs.values()):
            raise ValueError(f"case {name!r} requires measured byte counts for its candidates")
        for candidate, row in scores.items():
            losses.setdefault(candidate, {})[name] = row["mean_kl_nats"]
        cases[name] = {"original_candidate": selected, "candidate_bytes": costs}
    if cases.keys() != freeze["cases"].keys() or any(row.keys() != cases.keys() for row in losses.values()):
        raise ValueError("compare the same measured recipes across all frozen cases")
    report = select({"losses": losses, "exact": True})
    report["archive_comparison"] = {
        "manifest_sha256": digest, "panel": panel, "cases": cases,
        "weights": "all mixtures of these measured specimen cases",
        "objective": "mean KL in nats with no added byte budget",
        "original_selection": "preserved per case under the archived fit procedure",
    }
    return report


def evaluate(options, labels, vectors, scores, budget, frozen=None):
    if not isinstance(options, dict) or options.keys() - {"choice", "nominal", "bounds", "exact"}:
        raise ValueError("readout mixture_selection accepts choice, nominal, bounds and exact")
    choice = options.get("choice", "robust")
    if choice not in ("nominal", "robust"):
        raise ValueError("a frozen integer head requires a nominal or robust choice")
    if not labels or any(not isinstance(s, str) or not s for s in labels):
        raise ValueError("mixture_selection needs a source for each measured sequence")
    indices = {}
    for i, source in enumerate(labels):
        indices.setdefault(source, []).append(i)
    losses = {}
    for arm, tensor in vectors.items():
        per_sequence = tensor.tolist()
        losses[arm] = {s: math.fsum(per_sequence[i] for i in ids)/len(ids) for s, ids in indices.items()}
    costs = {arm: measured["tensor_bytes"] for arm, measured in scores.items()}
    info = dict(choice=choice, source_counts={s:len(ids) for s,ids in indices.items()},
                losses=losses, costs=costs, budget=budget)
    required = set(indices) if frozen is None else set(frozen["mixture_sources"])
    if frozen is not None:
        choices = frozen["mixture_candidates"]
        if frozen["candidate"] != choices[choice] or any(a is not None and a not in scores for a in choices.values()):
            raise ValueError("frozen head differs from its mixture selection")
        missing = sorted(required - indices.keys())
        info["additional_sources"] = sorted(indices.keys() - required)
        if missing:
            info.update(status="incomplete_source_panel", missing_sources=missing,
                        frozen_candidates=choices)
            return info, choices
    comparison = select(dict(losses={arm:{s:row[s] for s in required} for arm,row in losses.items()},
                             costs=costs, budget=budget, **{k:v for k,v in options.items() if k != "choice"}))
    info.update(status=comparison["status"], nominal_mixture=comparison["nominal_mixture"],
                source_bounds=comparison["source_bounds"], eligible_candidates=comparison["eligible_candidates"])
    if frozen is None:
        choices = {policy:comparison.get(policy, {}).get("candidate") for policy in ("nominal", "robust")}
    if comparison["status"] == "selected":
        # The audit rival is allowed to change. The policies being scored stay fixed.
        for policy, arm in choices.items():
            if arm not in comparison["candidates"]:
                raise ValueError("frozen head is outside the measured budget")
            info[policy] = comparison["candidates"][arm]
        if frozen is not None:
            info["status"] = "evaluated"
    return info, choices
