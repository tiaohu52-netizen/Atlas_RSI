from itertools import combinations

import pytest

from atlas_runtime.derivation_search import Producer, search


TARGET_SCHEMA = "test.value/1"
PRIORITIES = ["source_calls", "retained_bytes", "steps"]


def _value(name, product, *needs):
    return Producer(name, product, TARGET_SCHEMA, {f"p{index}": need for index, need in enumerate(needs)})


def _view(name, product, source, *, size, view="selected"):
    return Producer(name, product, TARGET_SCHEMA, source=source, retained_bytes=size, view_key=view)


def _reachable(recipes, held):
    available = set(held)
    while True:
        additions = {recipe.product for recipe in recipes if all(need in available for need in recipe.inputs.values())}
        if additions <= available:
            return available
        available |= additions


def _price(recipes):
    measured = [recipe for recipe in recipes if recipe.source is not None]
    runs = {recipe.source for recipe in measured}
    views = {(recipe.source, recipe.view_key, recipe.retained_bytes) for recipe in measured}
    return {"source_calls": len(runs),
            "unpriced_views": len([entry for entry in views if entry[2] is None]),
            "retained_bytes": sum(entry[2] for entry in views if entry[2] is not None),
            "steps": len(runs) + len(recipes) - len(measured)}


def _objective(price, priorities):
    return tuple(value for axis in priorities for value in (
        (price["unpriced_views"], price[axis]) if axis == "retained_bytes" else (price[axis],)))


def _exhaustive(recipes, held, targets, priorities, limits):
    missing = set(targets) - _reachable(recipes, held)
    needed = set(targets) - missing
    best = None
    for count in range(len(recipes) + 1):
        for chosen in combinations(recipes, count):
            outputs = {recipe.product for recipe in chosen}
            if len(outputs) != count or outputs.intersection(held):
                continue
            reachable = _reachable(chosen, held)
            if not (needed | outputs) <= reachable:
                continue
            price = _price(chosen)
            if (any(price[axis] > bound for axis, bound in limits.items())
                    or "retained_bytes" in limits and price["unpriced_views"]):
                continue
            value = _objective(price, priorities)
            best = value if best is None else min(best, value)
    return missing, best


@pytest.mark.parametrize("priorities", [PRIORITIES, ["retained_bytes", "steps", "source_calls"]])
def test_small_multitarget_graphs_against_independent_recipe_subset_enumeration(priorities):
    candidates = [
        _view("local x", "x", "x model", size=4),
        _view("local y", "y", "y model", size=4),
        _view("shared x", "x", "shared model", size=6),
        _view("shared y", "y", "shared model", size=6),
        _value("infer x", "x", "y", "seed"),
        _value("infer y", "y", "x"),
    ]
    terminal = [_value("combine", "x-and-y", "x", "y")]
    targets = ["x", "y", "x-and-y"]
    for count in range(len(candidates) + 1):
        for subset in combinations(candidates, count):
            recipes = [*subset, *terminal]
            for limits in ({}, {"source_calls": 1}, {"retained_bytes": 5}, {"steps": 1}):
                missing, best = _exhaustive(recipes, {"seed"}, targets, priorities, limits)
                chosen, receipt = search(recipes, {"seed"}, targets, 4096, priorities, limits)
                context = ([recipe.name for recipe in recipes], priorities, limits)
                assert set(receipt["missing_targets"]) == missing, context
                if best is None:
                    assert chosen is None and receipt["status"] == "cost_budget", context
                    continue
                assert chosen is not None, context
                actual = _price(tuple(chosen.values()))
                assert set(targets) - missing <= _reachable(chosen.values(), {"seed"}), context
                assert receipt["declared_cost"] == actual, context
                assert _objective(actual, priorities) == best, context
                assert receipt["optimal_for_declared_order"] == bool(set(targets) - missing), context


def test_joint_wants_share_one_source_and_one_view_even_when_solo_plans_choose_separately():
    recipes = [_view("one only", "one", "source one", size=6),
               _view("two only", "two", "source two", size=6),
               _view("one shared", "one", "shared source", size=8),
               _view("two shared", "two", "shared source", size=8)]
    separate = [search(recipes, {}, [name], 128, PRIORITIES, {})[0][name] for name in ("one", "two")]
    chosen, report = search(recipes, {}, ["one", "two"], 128, PRIORITIES, {})
    assert _price(tuple(separate)) == {"source_calls": 2, "unpriced_views": 0, "retained_bytes": 12, "steps": 2}
    assert {recipe.source for recipe in chosen.values()} == {"shared source"}
    assert report["declared_cost"] == {"source_calls": 1, "unpriced_views": 0, "retained_bytes": 8, "steps": 1}
    refused, budget = search(recipes, {}, ["one", "two"], 128, PRIORITIES, {"retained_bytes": 7})
    assert refused is None and budget["status"] == "cost_budget" and budget["cost_pruned"] > 0


def test_unpriced_view_is_reported_and_never_treated_as_a_free_budget_pick():
    unknown = _view("unpriced", "receipt", "unknown source", size=None)
    known = _view("priced", "receipt", "known source", size=10)
    selected, report = search([unknown, known], {}, ["receipt"], 64, ["retained_bytes"], {})
    assert selected["receipt"] is known
    assert report["declared_cost"]["unpriced_views"] == 0
    selected, report = search([unknown], {}, ["receipt"], 64, ["steps"], {})
    assert selected["receipt"] is unknown
    assert report["declared_cost"]["unpriced_views"] == 1
    selected, report = search([unknown], {}, ["receipt"], 64, ["steps"], {"retained_bytes": 100})
    assert selected is None and report["status"] == "cost_budget" and report["cost_pruned"] == 1


def test_cycles_do_not_produce_values_and_missing_join_side_is_localized():
    recipes = [_value("first loop", "a", "b"), _value("second loop", "b", "a"),
               _value("join", "result", "left", "right"), _value("fetch side", "right", "missing source")]
    chosen, report = search(recipes, {"left"}, ["left", "a", "result"], 64, PRIORITIES, {})
    assert chosen == {} and report["status"] == "partial"
    assert report["missing_targets"] == ["a", "result"]
    assert report["gaps"]["result"]["producers"] == {"join": ["right"]}
    assert report["gaps"]["right"]["producers"] == {"fetch side": ["missing source"]}
    assert report["gaps"]["missing source"]["producers"] == {}
    assert report["gaps"]["a"]["producers"] == {"first loop": ["b"]}
    direct = _view("direct a", "a", "measurement", size=1)
    chosen, report = search([*recipes, direct], {}, ["a", "b"], 64, PRIORITIES, {})
    assert chosen["a"] is direct and chosen["b"].name == "second loop"
    assert report["optimal_for_declared_order"]


@pytest.mark.parametrize("first_size,other_size,certified", [(12, 2, False), (2, 12, True)])
def test_max_states_is_admission_bound_and_only_proves_a_cost_when_omissions_cannot_beat_it(
        first_size, other_size, certified):
    recipes = [_view("a first", "wanted", "source a", size=first_size),
               _view("z second", "wanted", "source z", size=other_size)]
    chosen, report = search(recipes, {}, ["wanted"], 2, PRIORITIES, {})
    assert chosen["wanted"] is recipes[0]
    assert report["states_admitted"] == report["states_visited"] == 2
    assert report["omitted_successors"] == 1
    assert report["optimal_for_declared_order"] is certified
    incomplete, stopped = search(recipes, {}, ["wanted"], 1, PRIORITIES, {})
    assert incomplete is None and stopped["status"] == "search_budget"
    assert stopped["states_admitted"] == stopped["states_visited"] == 1
    assert stopped["omitted_successors"] == 2
