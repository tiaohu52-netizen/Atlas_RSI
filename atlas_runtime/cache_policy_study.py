"""Fit and audit a query-independent cache policy on named, teacher-forced continuations."""
from collections import defaultdict
import math

from .cache_intervention import CacheExperiment
from .cache_policy_assessment import audit as audit_decisions, cost as _cost, decision as _decision, query_units
from .cache_policy_search import explore, regions, rules_for, state_id
from .cache_policy_panel import read_panel
from .cooperative_lineage import digest
from .cache_study_identity import check_frozen_model, experiment_identity, model_identity as _identity, resolve_factory


def _partition_membership(groups):
    """Coordinates follow the reference order; compare observed membership irrespective of provider order."""
    return sorted((digest(group["labels"]), sorted(digest(s) for s in group["selectors"])) for group in groups)


def _experiments(model, panel, study, create):
    prepared, controls, layout = [], {}, None
    for row in panel:
        queries = {q["id"]: q["tokens"] for q in row["queries"]}
        exp = create(model, row["prefix"], queries, max_control_logit_error=study.get("max_control_logit_error"),
                     **study.get("provider_options", {}))
        found = regions(exp.slots, study["space"])
        if layout is None:
            layout = found
        elif found != layout and _partition_membership(found) != _partition_membership(layout):
            raise ValueError("cache partitions differ between these prefixes; compare shared partitions explicitly")
        controls[row["id"]] = dict(slots=exp.slots, suffixes=exp.controls, forwards=exp.setup_forwards)
        prepared.append((row, exp))
    return prepared, controls, layout


def _measure_prefix(row, exp, rules):
    reading = exp.measure(rules)
    within = defaultdict(list)
    for q in row["queries"]:
        within[q["source"]].append(reading["panels"][q["id"]]["mean_kl_nats"])
    means = {source: math.fsum(values) / len(values) for source, values in within.items()}
    receipt = dict(losses=means, bytes=reading["bytes"],
                   queries={q["id"]: dict(source=q["source"], units=query_units(row, q),
                                           **reading["panels"][q["id"]]) for q in row["queries"]})
    return receipt, reading["forwards"]


def _summarize(prefixes, forwards, budget):
    by_source = defaultdict(list)
    for receipt in prefixes.values():
        for source, value in receipt["losses"].items():
            by_source[source].append(value)
    return dict(losses={s: math.fsum(values) / len(values) for s, values in by_source.items()},
                cost=_cost([r["bytes"] for r in prefixes.values()], budget), prefixes=prefixes, forwards=forwards)


def observe(prepared, rules, budget):
    prefixes, forwards = {}, 0
    for row, exp in prepared:
        prefixes[row["id"]], count = _measure_prefix(row, exp, rules)
        forwards += count
    return _summarize(prefixes, forwards, budget)


def _bound_operations(payload, identity, operations, *, partial=False):
    expected = payload["experiment_implementation"]
    if partial:
        matched = (operations["scope"] == expected["scope"] and all(
            item in expected["variants"] for item in operations["variants"]))
    else:
        matched = operations == expected
    if not matched:
        raise ValueError("frozen cache measurement no longer uses the same bound experiment operations")
    missing = identity["unresolved"] + operations["unresolved"]
    if missing:
        raise ValueError("unverified frozen execution, supply atlas_execution_identity: " + ", ".join(missing))


def _retained_storage(prepared):
    """Unique backing bytes for observed prefix KV and retained suffix reference logits. No tensor copies."""
    unique = {}
    for _, exp in prepared:
        provider = getattr(exp, "atlas_retained_tensors", None)
        if callable(provider):
            tensors = provider()
        elif isinstance(exp, CacheExperiment):
            tensors = (*exp._slots.values(), *exp._reference.values())
        else:
            return None
        for tensor in tensors:
            store = tensor.untyped_storage()
            unique[(str(tensor.device), store.data_ptr())] = store.nbytes()
    return sum(unique.values())


def _residency(count, byte_count):
    return dict(max_prepared_prefixes=count, peak_retained_tensor_bytes=byte_count,
                scope="backing storage of prepared prefix KV slots and retained suffix reference logits; excludes model, temporary forwards and report")


def _replay_chunks(model, panel, study, factory, chunk, payload, comparison, identity, states, limit,
                   measure_storage, first_batch=None):
    variants, unresolved, controls = {}, set(), {}
    parts = {state_id(s): {} for s in states}
    forwards = dict.fromkeys(parts, 0)
    peak_bytes, peak_count, complete = 0, 0, True

    def visit(rows):
        nonlocal peak_bytes, peak_count, complete
        prepared, control, layout = first_batch.pop() if first_batch else _experiments(model, rows, study, factory)
        frozen_layout = payload["regions"]
        if layout != frozen_layout and _partition_membership(layout) != _partition_membership(frozen_layout):
            raise ValueError("audit no longer exposes the frozen cache partitions")
        ops = experiment_identity(model, prepared, chunk)
        if comparison == "matched recorded execution bindings":
            _bound_operations(payload, identity, ops, partial=len(rows) != len(panel))
        if measure_storage:
            peak_count = max(peak_count, len(prepared))
            size = _retained_storage(prepared)
            if size is None:
                complete = False
            else:
                peak_bytes = max(peak_bytes, size)
        for state in states:
            rules = rules_for(state, frozen_layout, study["space"]["choices"])
            key = state_id(state)
            for row, exp in prepared:
                parts[key][row["id"]], count = _measure_prefix(row, exp, rules)
                forwards[key] += count
        controls.update(control)
        for record in ops["variants"]:
            variants[digest(record)] = record
        unresolved.update(ops["unresolved"])
        return ops["scope"]

    for offset in range(0, len(panel), limit):
        scope = visit(panel[offset:offset + limit])
    operations = dict(variants=[variants[k] for k in sorted(variants)], unresolved=sorted(unresolved), scope=scope)
    if comparison == "matched recorded execution bindings":
        _bound_operations(payload, identity, operations)
    observed = {key: _summarize(rows, forwards[key], study.get("budget")) for key, rows in parts.items()}
    residency = _residency(peak_count, peak_bytes if complete else None)
    return controls, operations, observed, residency


def _fit_evaluator(model, panel, study, factory, chunk, identity, limit):
    """Keep the whole fit panel or recompute floating controls for each adaptive candidate."""
    choices, budget = study["space"]["choices"], study.get("budget")
    ledger = dict(controls=None, operations=None, residency=None, repeated_setup_forwards=0)
    if limit is None or limit >= len(panel):
        prepared, ledger["controls"], layout = _experiments(model, panel, study, factory)
        ledger["operations"] = experiment_identity(model, prepared, chunk)
        if limit is not None:
            ledger["residency"] = _residency(len(panel), _retained_storage(prepared))

        def evaluate(state):
            return observe(prepared, rules_for(state, layout, choices), budget)
    else:
        first_batch = [_experiments(model, panel[:limit], study, factory)]
        layout = first_batch[0][2]

        def evaluate(state):
            controls, ops, rows, residency = _replay_chunks(
                model, panel, study, factory, chunk, {"regions": layout}, "fitting", identity,
                [state], limit, True, first_batch)
            if ledger["controls"] is None:
                ledger.update(controls=controls, operations=ops, residency=residency)
            else:
                if controls != ledger["controls"] or ops != ledger["operations"]:
                    raise ValueError("recomputed fit controls or bound operations changed between candidates")
                ledger["repeated_setup_forwards"] += sum(entry["forwards"] for entry in controls.values())
                previous = ledger["residency"]["peak_retained_tensor_bytes"]
                current = residency["peak_retained_tensor_bytes"]
                ledger["residency"]["peak_retained_tensor_bytes"] = (
                    None if previous is None or current is None else max(previous, current))
            return rows[state_id(state)]
    return layout, evaluate, ledger


def run(model, request):
    study = request["study"]
    space, budget = study["space"], study.get("budget")
    if budget is not None and (set(budget) not in ({"bytes"}, {"fraction"}) or
                               not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in budget.values())):
        raise ValueError("provide one nonnegative budget in bytes or as a fraction of the observed prefix cache")
    split = study.get("holdout_unit", "prefix")
    if split not in ("prefix", "query", "replay"):
        raise ValueError("holdout_unit must describe prefix, query or replay")
    panel, prefixes, pairs = read_panel(request["panel"])
    if request.get("frame_partition") is not None:
        from .finite_policy_confirmation import check_decision, check_partition
        part = request["frame_partition"]
        check_partition(panel, study["confirmation"], part)
        if part == "complement":
            check_decision(request["frozen"], study, request["decision"], request["sample_report"], request["sample_panel"])
    chunk = study.get("fingerprint_chunk_bytes", 4*1024*1024)
    factory = resolve_factory(study, CacheExperiment)
    identity = _identity(model, chunk, factory)
    frozen = request.get("frozen")
    if frozen is not None:
        payload = frozen["payload"]
        if digest(payload) != frozen["sha256"] or payload["protocol"] != digest(study):
            raise ValueError("frozen cache decision does not match its digest, model or research protocol")
        comparison = check_frozen_model(payload, identity, model, chunk,
                                        request.get("replay_unverified_implementation", False))
        shared_prefixes = set(prefixes).intersection(payload["prefixes"])
        shared_queries = set(pairs).intersection(payload["queries"])
        if (split == "prefix" and shared_prefixes) or (split == "query" and shared_queries):
            raise ValueError(f"audit overlaps calibration at the declared {split} unit")
    limit = request.get("resident_prefixes")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("resident_prefixes must be a positive integer")
    choices = space["choices"]
    residency = None
    repeated_setup = 0
    if frozen is None:
        layout, evaluate, ledger = _fit_evaluator(model, panel, study, factory, chunk, identity, limit)
        trials, search = explore(layout, choices, space["trials"], evaluate,
                                 next(iter(budget.values())) if budget is not None else None,
                                 study.get("mixture", {}).get("bounds"))
        controls, operations = ledger["controls"], ledger["operations"]
        residency, repeated_setup = ledger["residency"], ledger["repeated_setup_forwards"]
        observed = {state_id(s): v for s, v in trials.items()}
        decision = _decision(observed, study, space_size=search["space_size"])
        selected = {k: decision[k]["candidate"] for k in ("nominal", "robust")} if decision["status"] == "selected" else {}
        payload = dict(model=identity, experiment_implementation=operations, protocol=digest(study), prefixes=prefixes, queries=pairs, regions=layout,
                       states=[list(s) for s in trials], selected=selected,
                       sources=sorted(next(iter(observed.values()))["losses"]))
        extra = dict(search=search, selection=decision, frozen=dict(payload=payload, sha256=digest(payload)))
    else:
        layout = payload["regions"]
        selected = payload["selected"]
        states = payload["states"]
        if request.get("selected_only"):
            if not selected:
                raise ValueError("there are no frozen choices to compare")
            states = [s for s in states if state_id(s) in selected.values()]
        controls, operations, observed, residency = _replay_chunks(
            model,panel,study,factory,chunk,payload,comparison,identity,states,limit or len(panel),limit is not None)
        extra = audit_decisions(observed, study, selected, payload["sources"], len(choices)**len(layout), panel,
                                calibration_candidates=[state_id(s) for s in payload["states"]],
                                selected_only=bool(request.get("selected_only")))
        extra.update(frozen_sha256=frozen["sha256"], shared_prefixes=len(shared_prefixes), shared_queries=len(shared_queries))
        extra["identity_comparison"] = comparison
        if comparison == "historical implementation unavailable":
            extra["historical_coordinate_replay"] = dict(historical_model=payload["model"],
                    checked=["freeze digest", "study protocol", "weights", "config", "root type", "class source index", "torch version"],
                    execution_equivalence="unverified")
    if limit is not None:
        extra["cache_residency"] = residency
    if repeated_setup:
        extra["repeated_setup_forwards"] = repeated_setup
    calls = repeated_setup + sum(c["forwards"] for c in controls.values()) + sum(r["forwards"] for r in observed.values())
    if "confirmation" in study:
        from .finite_policy_confirmation import frame_entry
        extra["frame_units"] = {row["id"]:frame_entry(row) for row in panel}
    return dict(assessment_revision=2, prefix_order=[row["id"] for row in panel], model=identity,
                experiment_implementation=operations,
                panel_sha256=digest(panel), controls=controls, candidates=observed,
                forwards=calls, emitted_tokens=0, **extra)
