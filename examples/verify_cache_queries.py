"""Recompute the public cache query experiments from native task receipts and integer byte counts."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def collect(directory, kind):
    folder = directory/kind
    sealed = folder/"sealed"
    task = read(folder/"task.json")
    study = task["steps"][0]["request"]["study"]
    freeze = read(folder/"fit-report.json")["frozen"]
    selected = freeze["payload"]["selected"]
    supported = freeze["payload"]["sources"]
    checked(not study["mixture"].get("bounds"), "this independent oracle enumerates full-simplex vertices")
    frame = study["confirmation"]["frame"]
    data = dict(task=task["id"], model=freeze["payload"]["model"], freeze_sha256=freeze["sha256"],
                bits=[x["bits"] for x in study["space"]["choices"]], regions=len(freeze["payload"]["regions"]),
                budget=study["budget"], frozen=selected, panels={})
    support = {}
    oracle_error = 0.
    summary_calls = 0
    seen_prefixes, seen_documents, donors = set(), set(), set()
    if kind == "specimen":
        from safetensors import safe_open
        from examples.cache_query_model import closed_form_kl
        with safe_open(folder/"checkpoint"/"model.safetensors", framework="np") as weights:
            table = weights.get_tensor("values.weight")
            table = table.reshape(len(table), 2, -1)
            gates = weights.get_tensor("gates.weight")
    for step in task["steps"]:
        name = step["id"]
        if step["request"]["op"] != "cache_policy_study":
            continue
        sealed_path = sealed/(name+"-report.json")
        path = sealed_path if sealed_path.is_file() else folder/(name+"-report.json")
        report = read(path)
        panel_path = folder/(name+"-inputs.json")
        checked(sha(panel_path)==step["request"]["panel"]["sha256"], "input panel changed")
        panel = {r["id"]: r for r in read(panel_path)}
        for unit, row in panel.items():
            prefix = tuple(row["prefix"])
            checked(prefix not in seen_prefixes, "prefix reused between panels")
            seen_prefixes.add(prefix)
            checked(unit not in seen_documents, "source unit reused between panels")
            seen_documents.add(unit)
            for q in row["queries"]:
                if "suffix_document" in q:
                    donor = q["suffix_document"]
                    checked(donor not in donors, "source document reused across donors")
                    donors.add(donor)
        losses, costs = {}, {}
        forwarded = sum(v["forwards"] for v in report["controls"].values())
        for candidate, obs in report["candidates"].items():
            groups = defaultdict(list)
            prices = []
            for unit, cell in obs["prefixes"].items():
                row = panel[unit]
                size = cell["bytes"]
                original = sum(x["nbytes"] for x in report["controls"][unit]["slots"])
                physical = sum(sum(piece["bytes"].values()) for piece in size["pieces"])
                checked(original == size["original"] and physical == size["encoded"] and
                        original - sum(x["original"] for x in size["pieces"]) + physical == size["payload"],
                        "cache payload accounting mismatch")
                prices.append(Fraction(size["payload"], original))
                measured = defaultdict(list)
                for query in row["queries"]:
                    q = cell["queries"][query["id"]]
                    kl = math.fsum(v for seq in q["position_kl_nats"] for v in seq) / q["positions"]
                    checked(abs(q["mean_kl_nats"]-kl) < 1e-12, "position KL average mismatch")
                    measured[query["source"]].append(kl)
                    if kind == "specimen":
                        bits = [data["bits"][int(s)] for s in candidate.split(".")]
                        expected = closed_form_kl(table[row["prefix"]].tolist(), gates[query["tokens"][0]].tolist(), bits)
                        oracle_error = max(oracle_error, abs(kl-expected))
                for source, values in measured.items():
                    groups[source].append(math.fsum(values)/len(values))
            losses[candidate] = {s: math.fsum(v)/len(v) for s,v in groups.items()}
            checked(all(abs(value-obs["losses"][s]) < 1e-12 for s,value in losses[candidate].items()), "source loss")
            costs[candidate] = max(prices)
            forwarded += obs["forwards"]
        checked(forwarded == report["forwards"] and report["emitted_tokens"] == 0, "forward accounting")
        summary_calls += forwarded
        eligible = [c for c in costs if costs[c] <= Fraction(str(study["budget"]["fraction"]))]
        minima = {s:min(losses[c][s] for c in eligible) for s in next(iter(losses.values()))}
        risk = {c:max(losses[c][s]-minima[s] for s in supported) for c in eligible}
        choices = {}
        for policy, c in selected.items():
            recorded = (report["selection"] if name=="fit" else report["frozen_policy_readings"])[policy]
            checked(abs(recorded["worst_regret"]-risk[c]) < 1e-12, "full-simplex worst regret mismatch")
            witness = recorded["witness"]
            difference = sum(p*(losses[c][s]-losses[witness["competitor"]][s]) for s,p in witness["mixture"].items())
            checked(abs(difference-risk[c]) < 1e-12, "reported adversarial mixture did not attain the regret")
            choices[policy] = dict(candidate=c, cost_fraction=str(costs[c]), losses=losses[c],
                                   worst_regret_nats=risk[c], witness=witness,
                                   new_source_regret={s:losses[c][s]-v for s,v in minima.items() if s not in supported})
        max_control = max(o["max_abs_logit_delta"] for r in report["controls"].values() for o in r["suffixes"].values())
        section = dict(prefixes=len(panel), covered_sources=supported, observed_sources=sorted(minima),
                       forward_calls=forwarded, measured_candidates=len(losses), feasible_candidates=len(eligible),
                       max_control_logit_error=max_control, selected=choices, input_sha256=sha(panel_path),
                       receipt_sha256=sha(path), best_observed_worst_regret_nats=min(risk.values()))
        if name == "fit":
            checked(abs(min(risk.values())-risk[selected["robust"]]) < 1e-12, "robust fit is not optimal")
            search = report["search"]
            residuals = [(abs(v),row["candidate"],s) for row in search["observations"] for s,v in row.get("interaction",{}).items()]
            section.update(space_size=search["space_size"], exhaustive=search["exhaustive"],
                           joint_interventions=len([row for row in search["observations"] if "interaction" in row]),
                           largest_abs_additive_prediction_error=max(residuals, default=None))
        else:
            section["paired_by_source"] = report["paired_by_source"]
        if name in ("sample", "complement"):
            # Independently recompute the frame outcome at each prefix against only the frozen pair.
            for unit in panel:
                a,b = (selected[k] for k in ("nominal","robust"))
                delta = [Fraction(str(report["candidates"][b]["prefixes"][unit]["losses"][s])) -
                         Fraction(str(report["candidates"][a]["prefixes"][unit]["losses"][s])) for s in supported]
                excess = max(Fraction(0),max(delta))-max(Fraction(0),-min(delta))
                support[unit] = excess > Fraction(str(study["confirmation"]["margin_nats"]))
        data["panels"][name] = section
    checked(not donors.intersection(seen_documents), "a suffix donor also appears as a prefix document")
    recorded = sealed if (sealed/"verify-report.json").is_file() else folder
    decision, census = read(recorded/"decision-report.json"), read(recorded/"verify-report.json")
    checked(census["decision_sha256"] == decision["decision"]["sha256"] and set(support)==set(frame), "frame chain")
    checked(sum(support.values()) == census["population_violations"] and
            sum(support[k] for k in decision["decision"]["payload"]["sample_units"])==decision["violations"], "frame count")
    from scipy.stats import hypergeom
    n, N, k = decision["prefixes"], len(frame), decision["violations"]
    alpha = 1-study["confirmation"]["confidence"]
    bound = max(t for t in range(N+1) if hypergeom.cdf(k,N,t,n) >= alpha)
    checked(bound == census["upper_count"], "independent hypergeometric inversion disagrees")
    checked(census["adopted"] == decision["decision"]["payload"]["adopted"], "confirmation decision changed")
    data.update(forwards=summary_calls, emitted_tokens=0, independent_donor_documents=len(donors),
                confirmation=dict(sample_prefixes=n, population=N, sample_violations=k, upper_count=bound,
                                  confidence=study["confirmation"]["confidence"], confirmed=decision["decision"]["payload"]["confirmed"],
                                  adopted=census["adopted"], actual_violations=census["population_violations"],
                                  bound_covered=census["bound_covered"], confirmation_sha256=sha(recorded/"decision-report.json"),
                                  census_sha256=sha(recorded/"verify-report.json")))
    if kind == "specimen":
        checked(oracle_error < 2e-6, "analytic attention model disagrees with the physical forwards")
        data["maximum_analytic_kl_error_nats"] = oracle_error
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    output = {k:collect(args.directory,k) for k in ("specimen","language")}
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(args.output)
