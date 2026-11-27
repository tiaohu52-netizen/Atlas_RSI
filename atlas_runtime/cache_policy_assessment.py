"""Assess saved cache-policy measurements, with exact budgets and declared sampling units."""
from collections import defaultdict
from fractions import Fraction
import math

from atlas_runtime.contract.generated import schema_id
from .cooperative_lineage import digest
from .mixture_selection import select


CACHE_POLICY_MEASUREMENTS_SCHEMA = schema_id("cache_policy_measurements")
CACHE_POLICY_ASSESSMENT_SCHEMA = schema_id("cache_policy_assessment")


def _payload(size, budget):
    payload = size["payload"]
    if type(payload) is not int or payload < 0:
        raise ValueError("a cache payload needs a measured nonnegative integer byte count")
    if budget is None or "bytes" in budget:
        return payload
    original = size["original"]
    if type(original) is not int or original <= 0:
        raise ValueError("a fractional cache budget needs a positive original byte count")
    return Fraction(payload, original)


def cost(sizes, budget):
    """Display/search scalar. Admission checks use the integer counts directly."""
    maximum = max(_payload(size, budget) for size in sizes)
    return float(maximum) if isinstance(maximum, Fraction) else maximum


def _budget_observation(prefixes, budget, sources=None):
    samples = {k:row["bytes"] for k,row in prefixes.items() if sources is None or sources.intersection(row["losses"])}
    if not samples:
        return dict(status="no_measured_prefix", prefixes=0)
    prefix = min(samples, key=lambda k: (-_payload(samples[k], budget), k))
    size = samples[prefix]
    actual = _payload(size, budget)
    limit = None if budget is None else next(iter(budget.values()))
    allowed = limit is None or actual <= Fraction(str(limit))
    return dict(status="feasible" if allowed else "over_budget", prefixes=len(samples), prefix=prefix,
                unit="payload_bytes" if budget is None or "bytes" in budget else "payload_over_original",
                cost=float(actual) if isinstance(actual,Fraction) else actual, exact_cost=str(actual),
                payload_bytes=size["payload"], original_bytes=size["original"], limit=limit)


def decision(observed, study, sources=None, *, space_size=None):
    budget = study.get("budget")
    losses = {key: {s: {unit:p["losses"][s] for unit,p in row["prefixes"].items() if s in p["losses"]}
                    for s in row["losses"] if sources is None or s in sources} for key,row in observed.items()}
    options = study.get("mixture", {})
    if options.keys() & {"losses", "costs", "budget"}:
        raise ValueError("source mixture settings cannot replace measured cache losses, costs or the study budget")
    request = dict(losses=losses, **options)
    samples = {k:_budget_observation(row["prefixes"], budget, sources) for k,row in observed.items()}
    if budget is not None:
        request.update(costs={k:v["exact_cost"] for k,v in samples.items()}, budget=next(iter(budget.values())))
    result = select(request)
    exhaustive = None if space_size is None else len(observed) == space_size
    result.update(candidate_coverage=dict(measured=len(observed), space_size=space_size, exhaustive=exhaustive),
                  cost_observations=samples, cost_prefix_scope="represented sources" if sources is not None else "all panel prefixes")
    if result["status"] == "infeasible_budget" and exhaustive is not True:
        result["table_status"] = "infeasible_budget"
        result["status"] = "no_measured_feasible_candidate"
    return result


def query_units(row, query):
    """A document used as a donor connects to the prefix with the same sampling-unit ID."""
    units = [row["id"]]
    for item in (row, query):
        extra = item.get("units", [])
        if not isinstance(extra, (list, tuple)):
            raise ValueError("sampling units must be a list of identifiers")
        units.extend(extra)
    if query.get("suffix_document") is not None:
        units.append(query["suffix_document"])
    if any(not isinstance(u, str) or not u for u in units):
        raise ValueError("sampling units require nonempty string identifiers")
    return list(dict.fromkeys(units))


def _components(unit_sets):
    """Connected components of prefix observations linked by any shared declared unit."""
    owners = defaultdict(list)
    for i, units in enumerate(unit_sets):
        for u in units:
            owners[u].append(i)
    seen, components = set(), []
    for i in range(len(unit_sets)):
        if i in seen:
            continue
        pending = [i]
        seen.add(i)
        values = []
        while pending:
            current = pending.pop()
            values.append(current)
            for u in unit_sets[current]:
                for other in owners.pop(u, ()):
                    if other not in seen:
                        seen.add(other)
                        pending.append(other)
        components.append(sorted(values))
    return components


def paired(observed, selections, settings, panel=None, prefix_order=None):
    import numpy as np

    if any(selections.get(k) not in observed for k in ("nominal", "robust")):
        return {}
    a, b = (observed[selections[k]]["prefixes"] for k in ("robust","nominal"))
    if a.keys() != b.keys():
        raise ValueError("frozen policies were measured on different prefixes")
    original = {row["id"]:row for row in panel} if panel is not None else {}
    if panel is not None and original.keys() != a.keys():
        raise ValueError("panel metadata and measured prefix IDs differ")
    order = list(original or a) if prefix_order is None else prefix_order
    if len(order) != len(a) or set(order) != a.keys() or (panel is not None and list(original) != order):
        raise ValueError("prefix sampling order differs from the recorded observations")
    samples = defaultdict(list)
    for name in order:
        row = a[name]
        if panel is not None:
            queries = original[name]["queries"]
            recorded = {k:r["source"] for k,r in row["queries"].items()}
            if recorded != {q["id"]:q["source"] for q in queries}:
                raise ValueError("panel source/query identities differ from measured readings")
        for s, value in row["losses"].items():
            units = {name}
            complete = True
            if panel is not None:
                for query in original[name]["queries"]:
                    if query["source"] == s:
                        units.update(query_units(original[name], query))
            else:
                queries = [q for q in row.get("queries", {}).values() if q["source"] == s]
                complete = bool(queries) and all("units" in q for q in queries)
                for q in queries:
                    units.update(q.get("units", ()))
            samples[s].append((value - b[name]["losses"][s], units, complete))

    out = {}
    for source, rows in samples.items():
        values, units, known = zip(*rows)
        result = dict(prefix_units=len(rows), mean_robust_minus_nominal=math.fsum(values)/len(rows))
        if not all(known):
            result["interval_status"] = "need_original_panel_sampling_units"
        else:
            groups = _components(units)
            counts = [len(g) for g in groups]
            result.update(declared_unit_clusters=len(groups), cluster_prefix_counts=counts)
            if len(groups) < 2:
                result["interval_status"] = "insufficient_independent_clusters"
            elif settings and settings["draws"]:
                rng = np.random.default_rng(settings["seed"])
                if len(groups) == len(rows):
                    draws = [rng.choice(values, len(values), replace=True).mean() for _ in range(settings["draws"])]
                    key = "paired_prefix_bootstrap_95"
                else:
                    totals = [math.fsum(values[i] for i in g) for g in groups]
                    draws = []
                    for _ in range(settings["draws"]):
                        indices = rng.choice(len(groups), len(groups), replace=True)
                        draws.append(math.fsum(totals[i] for i in indices)/sum(counts[i] for i in indices))
                    key = "paired_cluster_bootstrap_95"
                result[key] = np.quantile(draws, [.025, .975]).tolist()
                result["interval_status"] = "paired_bootstrap_conditional_on_independent_clusters"
        out[source] = result
    return out


def audit(observed, study, selected, calibrated_sources, space_size, panel=None, *,
          calibration_candidates=None, selected_only=False, prefix_order=None):
    sources = set(next(iter(observed.values()))["losses"])
    calibration = set(observed if calibration_candidates is None else calibration_candidates)
    expected = set(selected.values()) if selected_only else calibration
    if observed.keys() != expected or not expected <= calibration:
        raise ValueError("audit observations differ from the declared replay of frozen states")
    full = observed.keys() == calibration
    comparator = "all audit-feasible measured calibration states" if full else "audit-feasible frozen choices only"
    coverage = dict(measured=len(observed), space_size=space_size, exhaustive=len(observed)==space_size,
                    calibration_measured=len(calibration), replayed_all_calibration_candidates=full)
    covered = set(calibrated_sources)
    missing = covered - sources
    comparison = None if missing else decision(observed, study, covered, space_size=space_size)
    if comparison is not None:
        comparison.update(candidate_coverage=coverage, regret_reference=comparator)
    readings, resources = {}, {}
    budget = study.get("budget")
    for policy, candidate in selected.items():
        if candidate not in observed:
            raise ValueError("a frozen candidate is missing its audit measurements")
        prefixes = observed[candidate]["prefixes"]
        scoped = _budget_observation(prefixes, budget, covered)
        resources[policy] = dict(candidate=candidate, covered_sources=scoped,
                                 all_audit_prefixes=_budget_observation(prefixes, budget))
        if comparison is not None:
            reading = comparison.get("candidates", {}).get(candidate)
            if reading is not None and not full:
                reading = dict(reading, regret_reference=comparator, bound_for_full_calibration_comparator="lower")
            readings[policy] = reading if reading is not None else dict(candidate=candidate, status=scoped["status"],
                                                                        budget_observation=scoped)
    return dict(selected=selected, frozen_policy_readings=readings, frozen_policy_budget=resources,
                audit_oracle=comparison, missing_sources=sorted(missing), new_sources=sorted(sources-covered),
                audit_mode="frozen_choices_only" if selected_only else "all_measured_calibration_candidates",
                candidate_coverage=coverage, regret_reference=comparator,
                paired_by_source=paired(observed, selected, study.get("bootstrap"), panel, prefix_order) if selected else {})


def _mean_residual(values, stored):
    if not values or not math.isfinite(stored) or not all(math.isfinite(v) for v in values):
        raise ValueError("recorded loss observations must be nonempty and finite")
    actual = math.fsum(values)/len(values)
    residual = abs(actual - stored)
    # The original device mean and the JSON round trip can round intermediate sums differently.
    if residual > (len(values) + 2) * math.ulp(max(abs(stored), abs(actual))):
        raise ValueError("recorded loss mean differs from its underlying observations")
    return residual


def _verify_recorded(observed):
    stats = dict(prefix_receipts=0, query_means_from_positions=0, recorded_positions=0,
                 prefix_source_means_from_queries=0, candidate_source_means_from_prefixes=0,
                 max_position_mean_residual=0., max_prefix_mean_residual=0., max_source_mean_residual=0.,
                 verified_byte_totals=0, verified_piece_breakdowns=0)
    scopes = set()
    for candidate in observed.values():
        by_source = defaultdict(list)
        for prefix in candidate["prefixes"].values():
            stats["prefix_receipts"] += 1
            size = prefix["bytes"]
            for field in ("original", "payload", "encoded", "unedited"):
                if field in size and (type(size[field]) is not int or size[field] < 0):
                    raise ValueError("recorded byte counts must be nonnegative integers")
            if "scope" in size:
                scopes.add(size["scope"])
            if "encoded" in size and "unedited" in size:
                if size["payload"] != size["encoded"] + size["unedited"]:
                    raise ValueError("recorded payload differs from encoded and unedited byte counts")
                stats["verified_byte_totals"] += 1
            if "pieces" in size:
                encoded = sum(sum(piece["bytes"].values()) for piece in size["pieces"])
                original = size["unedited"] + sum(piece["original"] for piece in size["pieces"])
                if encoded != size["encoded"] or original != size["original"]:
                    raise ValueError("recorded per-region cache byte counts do not match their totals")
                stats["verified_piece_breakdowns"] += 1
            queries = defaultdict(list)
            for q in prefix.get("queries", {}).values():
                queries[q["source"]].append(q["mean_kl_nats"])
                if "position_kl_nats" in q:
                    values = []
                    for batch in q["position_kl_nats"]:
                        values.extend(batch if isinstance(batch, list) else [batch])
                    if q.get("positions", len(values)) != len(values):
                        raise ValueError("recorded KL position count differs from the reported positions")
                    err = _mean_residual(values, q["mean_kl_nats"])
                    stats["query_means_from_positions"] += 1
                    stats["recorded_positions"] += len(values)
                    stats["max_position_mean_residual"] = max(stats["max_position_mean_residual"], err)
            if queries and queries.keys() != prefix["losses"].keys():
                raise ValueError("query and prefix source names differ")
            for s, value in prefix["losses"].items():
                by_source[s].append(value)
                if queries:
                    err = _mean_residual(queries[s], value)
                    stats["prefix_source_means_from_queries"] += 1
                    stats["max_prefix_mean_residual"] = max(stats["max_prefix_mean_residual"], err)
        if by_source.keys() != candidate["losses"].keys():
            raise ValueError("prefix and candidate source names differ")
        for s, values in by_source.items():
            err = _mean_residual(values, candidate["losses"][s])
            stats["candidate_source_means_from_prefixes"] += 1
            stats["max_source_mean_residual"] = max(stats["max_source_mean_residual"], err)
    return dict(stats, recorded_payload_scopes=sorted(scopes))


def reassess(report, study, *, frozen=None, panel=None):
    """Recompute decisions from recorded prefix losses and byte counts, without model calls.

    Audit a historical freeze even when newer exact arithmetic would have made a
    different fit decision. Original panels restore sampling-unit metadata omitted
    from early receipts. Without that metadata only the finite-panel mean is known.
    """
    from .cache_policy_panel import read_panel
    from .cache_policy_search import state_id

    fit = "frozen" in report
    seal = report["frozen"] if fit else frozen
    if not seal:
        raise ValueError("an audit reassessment needs the original calibration freeze")
    payload = seal["payload"]
    if (digest(payload) != seal["sha256"] or payload["protocol"] != digest(study) or
            payload["model"] != report["model"] or not fit and report["frozen_sha256"] != seal["sha256"]):
        raise ValueError("recorded observation, calibration freeze or requested protocol differ")
    observed = report["candidates"]
    calibration = {state_id(s) for s in payload["states"]}
    selected_only = not fit and report.get("audit_mode") == "frozen_choices_only"
    expected = set(payload["selected"].values()) if selected_only else calibration
    if observed.keys() != expected or not expected <= calibration:
        raise ValueError("recorded candidate states differ from the frozen search")
    if panel is not None:
        panel, _, _ = read_panel(panel)
        if digest(panel) != report["panel_sha256"]:
            raise ValueError("original panel differs from the measured panel digest")
    size = len(study["space"]["choices"])**len(payload["regions"])
    result = dict(assessment_revision=2, recomputed_from_recorded_observations=True, forwards=0,
                  panel_sha256=report["panel_sha256"], frozen_sha256=seal["sha256"],
                  recorded_candidates_sha256=digest(observed), verification=_verify_recorded(observed))
    if fit:
        result.update(selection=decision(observed, study, space_size=size), recorded_selected=payload["selected"])
    else:
        result.update(audit(observed, study, payload["selected"], payload["sources"], size, panel,
                            calibration_candidates=calibration, selected_only=selected_only,
                            prefix_order=report.get("prefix_order")))
    return result
