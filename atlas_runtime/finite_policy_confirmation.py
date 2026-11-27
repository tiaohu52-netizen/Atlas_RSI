"""Confirm a preselected pair on a simple random sample of a committed finite prefix frame."""
from fractions import Fraction
import hashlib
import json
from math import comb
from pathlib import Path
import random

from atlas_runtime.contract.generated import schema_id
from .cache_policy_assessment import _verify_recorded
from .cache_policy_panel import read_panel
from .cooperative_lineage import digest
from .mixture_selection import select


FINITE_POLICY_CONFIRMATION_SCHEMA = schema_id("finite_policy_confirmation")


def frame_entry(row):
    return dict(prefix=digest(row["prefix"]), queries=digest(row["queries"]))


def sample_ids(frame, n, seed):
    if type(n) is not int or not 0 < n < len(frame) or type(seed) is not int:
        raise ValueError("sample a positive number of prefixes and reserve a nonempty complement")
    return set(random.Random(seed).sample(sorted(frame), n))


def upper_population_count(population, sample, violations, confidence):
    """Invert the lower hypergeometric tail with exact integer probabilities."""
    if any(type(v) is not int for v in (population,sample,violations)) or not (0 <= violations <= sample <= population and sample > 0):
        raise ValueError("invalid finite-population counts")
    alpha = 1 - Fraction(str(confidence))
    if not 0 < alpha < 1:
        raise ValueError("confidence must be strictly between zero and one")
    total = comb(population, sample)
    def possible(bad):
        first, last = max(0, sample - (population-bad)), min(sample, bad)
        if violations < first:
            return False
        if violations >= last:
            return True
        def mass(lo, hi):
            return sum(comb(bad, i)*comb(population-bad, sample-i) for i in range(lo, hi+1))
        numerator = (mass(first, violations) if violations-first < last-violations else
                     total-mass(violations+1, last))
        return numerator*alpha.denominator >= total*alpha.numerator
    lo, hi = violations, population - sample + violations
    while lo < hi:
        mid = (lo+hi+1)//2
        if possible(mid):
            lo = mid
        else:
            hi = mid-1
    return lo


def _cost(row, budget):
    size = row["bytes"]
    if "fraction" in budget:
        return Fraction(size["payload"], size["original"])
    return size["payload"]


def _report(value):
    if isinstance(value, dict) and "path" in value:
        raw = Path(value["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != value["sha256"]:
            raise ValueError("stored report differs from its submitted digest")
        return json.loads(raw)
    return value


def check_decision(frozen, study, decision, sample_report, sample_panel):
    expected = confirm(dict(frozen=frozen, study=study, report=sample_report, panel=sample_panel))
    if decision != expected.get("decision"):
        raise ValueError("decision does not reproduce from the observed registered sample")
    return decision["payload"]


def check_partition(panel, cfg, part):
    frame = cfg["frame"]
    sample = sample_ids(frame, cfg["sample_prefixes"], cfg["seed"])
    if part not in ("sample", "complement"):
        raise ValueError("unknown finite-frame partition")
    ids = sample if part == "sample" else set(frame)-sample
    if {r["id"]:frame_entry(r) for r in panel} != {k:frame[k] for k in ids}:
        raise ValueError("the measured prefixes or continuations differ from the registered sample or complement")
    return ids


def confirm(request):
    """The second pass measures the reserved complement without changing the earlier decision."""
    frozen, report, study = request["frozen"], _report(request["report"]), request["study"]
    fit = frozen["payload"]
    if (digest(fit) != frozen["sha256"] or report["frozen_sha256"] != frozen["sha256"] or
            digest(study) != fit["protocol"] or report["model"] != fit["model"] or
            fit["model"].get("identity_version") != 2 or
            report.get("identity_comparison") != "matched recorded execution bindings" or
            report.get("experiment_implementation") != fit["experiment_implementation"]):
        raise ValueError("policy or study differs from the frozen fit")
    cfg, selected = study["confirmation"], fit["selected"]
    if report["shared_prefixes"] or report["missing_sources"] or not selected:
        raise ValueError("confirmation needs new prefixes, both frozen choices and all calibrated sources")
    frame = cfg["frame"]
    frame_prefixes = {entry["prefix"] for entry in frame.values()}
    if len(frame_prefixes) != len(frame) or frame_prefixes.intersection(fit["prefixes"]):
        raise ValueError("the registered frame requires distinct prefixes held out from calibration")
    earlier = request.get("decision")
    panel, _, _ = read_panel(request["panel"])
    expected = check_partition(panel, cfg, "sample" if earlier is None else "complement")
    if report["panel_sha256"] != digest(panel) or report["frame_units"] != {k:frame[k] for k in expected}:
        raise ValueError("the report does not describe the registered sample or complement")
    if earlier is not None:
        saved = check_decision(frozen, study, earlier, request["sample_report"], request["sample_panel"])
    _verify_recorded(report["candidates"])
    incumbent, contender = selected[cfg["incumbent"]], selected[cfg["contender"]]
    arms = sorted({incumbent, contender})
    sources = fit["sources"]
    margin = Fraction(str(cfg["margin_nats"]))
    allowance = Fraction(str(cfg["maximum_excess_fraction"]))
    if not 0 <= allowance <= 1 or margin < 0:
        raise ValueError("invalid allowed violation fraction or per-prefix regret margin")
    budget, rows = study.get("budget"), {}
    for item in panel:
        unit = item["id"]
        records = {a: report["candidates"][a]["prefixes"][unit] for a in arms}
        queries = {q["id"]:(q["source"],len(q["tokens"])) for q in item["queries"]}
        if any({k:(v["source"],v["positions"]) for k,v in row["queries"].items()} != queries for row in records.values()):
            raise ValueError("recorded query roles or positions differ from the measured input panel")
        if any(set(sources)-set(row["losses"]) for row in records.values()) or not set(sources) <= {s for s,_ in queries.values()}:
            raise ValueError("each frame unit must measure every registered source for both policies")
        if budget:
            cap = Fraction(str(next(iter(budget.values()))))
            over = [a for a,row in records.items() if _cost(row,budget) > cap]
            if over:
                rows[unit] = dict(excess_regret_nats=None, violation=contender in over, over_budget=over)
                continue
        losses = {a: {s:r["losses"][s] for s in sources} for a,r in records.items()}
        # Each pairwise worst regret is measured on this prefix with the same allowed source mixtures.
        result = select(dict(losses=losses, bounds=study.get("mixture",{}).get("bounds",{}), exact=True))
        if result["status"] != "selected":
            raise ValueError("no source mixture satisfies the registered constraints")
        def gap(a):
            return Fraction(result["candidates"][a]["witness"]["exact_regret"])
        excess = gap(contender)-gap(incumbent)
        rows[unit] = dict(excess_regret_nats=float(excess), violation=excess>margin, over_budget=[])
    k, n, population = sum(x["violation"] for x in rows.values()), len(rows), len(frame)
    overruns = {a:sum(a in x["over_budget"] for x in rows.values()) for a in arms}
    base = dict(prefixes=n, population=population, violations=k, by_prefix=rows,
                margin_nats=float(margin), maximum_excess_fraction=float(allowance),
                over_budget_prefixes=overruns, model_forwards=0)
    if earlier is not None:
        count = k+saved["sample_violations"]
        return dict(base, status="frame_measured", adopted=saved["adopted"], population_violations=count,
                    population_fraction=count/population, upper_count=saved["upper_count"],
                    frame_budget_violations={a:overruns[a]+saved["sample_budget_violations"][a] for a in arms},
                    bound_covered=count<=saved["upper_count"], decision_sha256=earlier["sha256"])
    upper = upper_population_count(population, n, k, cfg["confidence"])
    supported = Fraction(upper, population) <= allowance and not overruns[contender]
    fallback = None if overruns[incumbent] else incumbent
    payload = dict(adopted=contender if supported else fallback, confirmed=supported,
                   contender=contender, incumbent=incumbent, upper_count=upper, sample_violations=k,
                   sample_units=sorted(expected), fit_sha256=frozen["sha256"], sample_panel=report["panel_sha256"],
                   sample_report=digest(report), sample_budget_violations=overruns)
    return dict(base, status="decided", confidence=cfg["confidence"], upper_fraction=upper/population,
                decision=dict(payload=payload, sha256=digest(payload)))
