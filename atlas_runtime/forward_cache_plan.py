"""Select verified cache records for a finite future observation workload."""

from itertools import combinations

from atlas_runtime.contract.generated import schema_id
from .derivation_search import Producer, search
from .forward_cache import DEFAULT_MAX_BYTES, ForwardCache
from .forward_observe import _frame, _groups, _normalize_consumers
from .forward_observe_cache import ObservationCache
from .forward_projections import projection_key


SCHEMA = schema_id("forward_cache_plan")


def _byte_counts(keys, inventory):
    blobs = {digest: size for key in keys for digest, size in inventory[key]["blobs"].items()}
    return sum(inventory[key]["index_bytes"] for key in keys), sum(blobs.values())


def _point(keys, workload, repeats, inventory):
    selected = set(keys)
    hot = [name for name, groups in workload.items() if groups is not None and all(
        any(choice <= selected for choice in options) for options in groups)]
    cold = sorted(repeats.keys() - set(hot))
    index, blobs = _byte_counts(keys, inventory)
    return {"records": sorted(keys), "retained_bytes": index + blobs,
            "index_bytes": index, "shared_blob_bytes": blobs, "hot_queries": sorted(hot),
            "cold_queries": cold, "predicted_forward_calls": sum(repeats[q] for q in cold)}


def _producers(workload, inventory):
    blobs = {digest: size for record in inventory.values() for digest, size in record["blobs"].items()}
    recipes = [Producer("blob:" + digest, "blob:" + digest, "cache blob", source="physical cache",
                        retained_bytes=size, view_key="blob:" + digest) for digest, size in blobs.items()]
    for key, record in inventory.items():
        product = "record:" + key
        deps = {digest: "blob:" + digest for digest in record["blobs"]}
        recipes.append(Producer(product, product, "cache record", deps, source="physical cache",
                                retained_bytes=record["index_bytes"], view_key=product))
    for ordinal, (name, groups) in enumerate(workload.items()):
        if groups is None:
            continue
        query_inputs = {}
        for number, alternatives in enumerate(groups):
            group = f"group:{ordinal}:{number}"
            query_inputs[group] = group
            for option, choice in enumerate(alternatives):
                deps = {key: "record:" + key for key in sorted(choice)}
                recipes.append(Producer(f"{group}:{option}", group, "observation covered", deps))
        recipes.append(Producer("query:" + name, "query:" + name, "query covered", query_inputs))
    return recipes


def select_records(inventory, workload, repeats, *, max_bytes, max_states):
    """Calculate the storage and future-forward Pareto front on an inventory snapshot.

    Each query is a sequence of groups. Every group needs at least one of its
    alternative sets of durable record keys. ``None`` marks an uncovered query.
    """
    if type(max_bytes) is not int or max_bytes < 0 or type(max_states) is not int or max_states < 1:
        raise ValueError("use a nonnegative byte budget and a positive search state budget")
    recipes = _producers(workload, inventory)
    available = sorted(name for name, groups in workload.items() if groups is not None)
    by_forwards = {}

    def keep(point):
        axis = point["predicted_forward_calls"]
        previous = by_forwards.get(axis)
        if previous is None or (point["retained_bytes"], point["records"]) < (
                previous["retained_bytes"], previous["records"]):
            by_forwards[axis] = point

    keep(_point([], workload, repeats, inventory))
    admitted, visited, evaluated = 0, 0, 1
    exhaustive = True
    for length in range(len(available), 0, -1):
        for wanted in combinations(available, length):
            remaining = max_states - admitted
            if remaining <= 0:
                exhaustive = False
                break
            chosen, receipt = search(recipes, {}, ["query:" + name for name in wanted], remaining,
                                     ["retained_bytes"], {"retained_bytes": max_bytes})
            admitted += receipt["states_admitted"]
            visited += receipt["states_visited"]
            evaluated += 1
            if chosen is not None:
                keys = [fact.removeprefix("record:") for fact in chosen if fact.startswith("record:")]
                keep(_point(keys, workload, repeats, inventory))
                exhaustive &= receipt["optimal_for_declared_order"]
            elif receipt["status"] != "cost_budget":
                exhaustive = False
        if admitted >= max_states and length > 1:
            exhaustive = False
            break

    frontier = []
    for point in (by_forwards[count] for count in sorted(by_forwards)):
        if not frontier or point["retained_bytes"] < frontier[-1]["retained_bytes"]:
            frontier.append(point)
    return {"schema": SCHEMA, "selected": frontier[0], "frontier": frontier,
            "frontier_complete": exhaustive, "states_admitted": admitted, "states_visited": visited,
            "query_subsets_evaluated": evaluated, "max_states": max_states, "max_bytes": max_bytes,
            "query_repeats": repeats, "candidate_records": len(inventory),
            "scope": "verified records in the existing cache and declared future queries, fixed read-only cache, "
                     "serialized index plus digest-deduplicated blob bytes, one forward per uncovered query execution"}


def _alternatives(query, groups, resolver, inventory):
    if resolver.cache is None:
        return None, resolver.reason or "forward cache is unavailable for this query"
    result = []
    retained_bytes = 0
    for group in groups:
        keys = resolver.keys[group["id"]]
        consumers = group["consumers"].values()
        summaries = {metric for consumer in consumers for metric in consumer["summary"]}
        projects = {projection_key(consumer["project"]) for consumer in consumers if consumer["project"]}
        if keys.observation not in inventory or summaries - keys.summary.keys() or projects - keys.projections.keys():
            return None, "observation identity or requested derivation is unavailable"
        retain = any(consumer["retain"] for consumer in consumers)
        if retain:
            retained_bytes += inventory[keys.observation]["value"]["selection_bytes"]
        choices = []
        direct = {keys.observation, *keys.summary.values(), *keys.projections.values()}
        if not retain and direct <= inventory.keys():
            choices.append(frozenset(direct))
        if keys.raw in inventory:
            choices.append(frozenset((keys.observation, keys.raw)))
        if not choices:
            return None, "no verified cache record set supplies every requested product"
        result.append(choices)
    if retained_bytes > query.get("max_retained_bytes", 0):
        return None, "the requested retentions exceed the query's own byte budget"
    return result, None


def plan_workload(worker, request):
    existing = request.get("cache")
    if not isinstance(existing, dict) or existing.keys() - {"root", "max_bytes", "read_only", "execution_contract"} or (
            not isinstance(existing.get("root"), str) or not existing["root"]):
        raise ValueError("supply the existing cache root and optional read byte limit")
    source = ForwardCache(existing["root"], max_bytes=existing.get("max_bytes", DEFAULT_MAX_BYTES))
    requests = request.get("queries")
    if not isinstance(requests, list) or not requests:
        raise ValueError("supply nonempty named future observation queries")
    if getattr(worker, "_live_generation", None) is not None:
        raise ValueError("future observation caching requires a fixed nonresident execution")

    repeats, resolved, record_kinds = {}, {}, {}
    for item in requests:
        if not isinstance(item, dict) or set(item) - {"id", "request", "repeats"}:
            raise ValueError("supply a query id, request and optional repetition count")
        name, query, count = item.get("id"), item.get("request"), item.get("repeats", 1)
        if not isinstance(name, str) or not name or name in repeats or not isinstance(query, dict) or (
                type(count) is not int or count < 1):
            raise ValueError("query ids must be distinct and repetition counts must be positive integers")
        if (query.get("op", "forward_observe") != "forward_observe" or query.get("interventions")
                or query.get("primitives", []) != []):
            raise ValueError("plan only read-only forward_observe queries")
        model = query.get("model")
        if not isinstance(model, str) or not model:
            raise ValueError("specify a model for each query")
        consumers, _ = _normalize_consumers(query)
        raw_args, raw_kwargs = _frame(query)
        loaded = worker.load(model, query.get("adapter", ""))
        groups, _ = _groups(loaded.model, consumers)
        config = query.get("cache") or {}
        if not isinstance(config, dict):
            raise ValueError("query cache must be an object")
        contract = {"execution_contract": config["execution_contract"]} if "execution_contract" in config else {}
        context = ObservationCache({"cache": {**existing, **contract}}, loaded, worker.device, raw_args, raw_kwargs, groups)
        repeats[name] = count
        resolved[name] = (query, groups, context)
        for keys in context.keys.values():
            record_kinds[keys.observation] = {"kind": "observation"}
            record_kinds[keys.raw] = {"kind": "exact_values"}
            for metric, key in keys.summary.items():
                record_kinds[key] = {"kind": "summary", "name": metric}
            for projection, key in keys.projections.items():
                record_kinds[key] = {"kind": "projection", "specification": projection}

    inventory = source.inventory(record_kinds)
    workload, gaps = {}, {}
    eligible_records = set()
    for name, (query, groups, resolver) in resolved.items():
        workload[name], reason = _alternatives(query, groups, resolver, inventory)
        if reason is not None:
            gaps[name] = reason
        else:
            eligible_records.update(key for group in workload[name] for choice in group for key in choice)
    inventory = {key: inventory[key] for key in eligible_records}
    budget = request.get("max_bytes", DEFAULT_MAX_BYTES)
    report = select_records(inventory, workload, repeats, max_bytes=budget, max_states=request.get("max_states", 4096))
    report["query_gaps"] = gaps
    report["record_costs"] = {key: {**record_kinds[key], "index_bytes": record["index_bytes"], "blobs": record["blobs"]}
                              for key, record in sorted(inventory.items())}
    report["query_choices"] = {name: [list(map(sorted, group)) for group in groups]
                               if groups is not None else None for name, groups in workload.items()}
    if "seed_root" in request:
        out = request["seed_root"]
        if not isinstance(out, str) or not out:
            raise ValueError("seed_root must name a new cache root")
        path = source.seed(out, {key: inventory[key] for key in report["selected"]["records"]}, max_bytes=budget)
        contract = {"execution_contract": existing["execution_contract"]} if "execution_contract" in existing else {}
        report["seeded_cache"] = {"root": path, "max_bytes": budget, "read_only": True, **contract}
    return report
