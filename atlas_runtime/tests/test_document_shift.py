from fractions import Fraction
from itertools import combinations
import math
import random
from types import SimpleNamespace

import pytest

from atlas_runtime.document_shift import document_shift


def brute_force(dev, audit, prior):
    # Enumerate complete audit panels. Both means are independently recomputed as fractions.
    docs = {**dev, **audit}
    weights = {k:Fraction(w) for k,w in prior.items()}
    def mean(names):
        scores = [sum(Fraction(docs[n][k])*w for k,w in weights.items()) for n in names]
        return sum(scores) / (len(names)*sum(weights.values()))
    observed = mean(audit) - mean(dev)
    ranks = [abs(mean(sample)-mean(set(docs)-set(sample)))
             for sample in combinations(docs,len(audit))]
    return observed, sum(r >= abs(observed) for r in ranks), len(ranks)


def test_exact_tails_match_exhaustive_complete_panels():
    rng = random.Random(744)
    prior = {"a":.125,"b":.375,"c":.5}
    for n in range(2,10):
        for cutoff in range(1,n):
            rows = {str(i):{g:rng.choice([-2.,-1.,0.,0.,1.,2.]) for g in prior} for i in range(n)}
            dev = dict(list(rows.items())[:cutoff])
            audit = dict(list(rows.items())[cutoff:])
            obs, extreme, total = brute_force(dev,audit,prior)
            result = document_shift(dev,audit,prior,1_000)
            assert Fraction(result["observed_difference_exact"]) == obs
            assert (result["extreme_assignments"],result["total_assignments"]) == (extreme,total)
            assert result["p_value"] == float(Fraction(extreme,total))
            reversed_arms = document_shift(audit,dev,prior,1_000)
            assert reversed_arms["p_value"] == result["p_value"]
            assert reversed_arms["observed_difference"] == -result["observed_difference"]


def test_known_24_document_panel_and_explicit_resource_boundary():
    dev = {str(i):{"t":0.} for i in range(12)}
    audit = {str(i+12):{"t":1.} for i in range(12)}
    r = document_shift(dev,audit,{"t":1.},8_192)
    assert r["observed_difference"] == 1.
    assert r["extreme_assignments"] == 2 and r["total_assignments"] == math.comb(24,12)
    assert r["enumerated_half_subsets"] == 8_192
    with pytest.raises(ValueError, match="requires 8192 half subsets"):
        document_shift(dev,audit,{"t":1.},8_191)


def test_panel_imbalance_prunes_impossible_subset_sizes():
    dev = {"d":{"x":-1}}
    audit = {str(i):{"x":i} for i in range(51)}
    r = document_shift(dev,audit,{"x":1},54)
    assert r["total_assignments"] == 52 and r["enumerated_half_subsets"] == 54
    obs, hits, total = brute_force(dev,audit,{"x":1})
    assert Fraction(r["observed_difference_exact"]) == obs
    assert (r["extreme_assignments"],r["total_assignments"]) == (hits,total)


def test_scale_separation_preserves_ranks_and_ties():
    prior = {"offset":.5,"signal":.5}
    rows = [{"offset":1e300,"signal":n} for n in [0,0,1,1]]
    r = document_shift({"a":rows[0],"b":rows[1]},{"c":rows[2],"d":rows[3]},prior,8)
    assert r["observed_difference"] == .5 and r["extreme_assignments"] == 2 and r["total_assignments"] == 6
    # Each document has perfectly opposed group changes. Splitting groups independently would change this rank.
    r = document_shift({"a":{"offset":1.,"signal":-1.}},{"b":{"offset":-2.,"signal":2.}},prior,0)
    assert r["observed_difference"] == 0. and r["p_value"] == 1.
    assert r["enumerated_half_subsets"] == 0


def test_operation_is_available_from_the_public_worker():
    from python.atlas_worker import Worker
    runner = Worker(SimpleNamespace(device="cpu"))
    response = runner.handle(dict(op="document_shift",development={"d":{"a":3}},audit={"u":{"a":-2}},
                                  prior={"a":1.},max_half_subsets=4))[0]["done"]
    assert response["output"]["value"]["observed_difference"] == -5. and response["n_forward"] == 0


@pytest.mark.parametrize("dev,audit,prior,limit", [
    ({"x":{"a":1}},{"x":{"a":2}},{"a":1},4),
    ({"x":{"a":1}},{"y":{"b":2}},{"a":1},4),
    ({"x":{"a":1}},{"y":{"a":2}},{"a":.25},4),
    ({"x":{"a":math.nan}},{"y":{"a":2}},{"a":1},4),
    ({},{"y":{"a":2}},{"a":1},4),
    ({"x":{"a":1}},{"y":{"a":2}},{"a":1},False),
])
def test_invalid_panels_and_budgets(dev,audit,prior,limit):
    with pytest.raises(ValueError):
        document_shift(dev,audit,prior,limit)
