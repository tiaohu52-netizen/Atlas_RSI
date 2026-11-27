"""Adversarial histories, display precision, and reused physical output storage."""
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atlas_runtime.continuation_census import census
from atlas_runtime.continuation_locality import _lattice, bound
from atlas_runtime.continuation_tail import estimate
from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.weight_coordinates import WeightCoordinates


@pytest.mark.parametrize("p", ([2**55-1,1], [2**54+1,2**54-1]))
def test_numeric_lower_and_upper_enclose_unrepresentable_exact_fraction(p):
    truth = Fraction(p[0],sum(p))
    result = bound(lambda _: (p,[0,1]), horizon=1,node_budget=1,probability_bits=55)
    assert Fraction(result["lower"]["fraction"]) == truth == Fraction(result["upper"]["fraction"])
    assert Fraction(result["lower"]["value"]) <= truth <= Fraction(result["upper"]["value"])


def test_biased_user_tickets_cannot_claim_iid_confidence():
    # One child is identical; the unobserved other half is completely disjoint.
    rows = {():([1,1],[1,1]), (0,):([1,1],[1,1]), (1,):([1,0],[0,1])}
    result = estimate(rows.__getitem__,stop_ids=[],probability_bits=42,top_count=0,
                      samples=1000,alpha="1/20",tickets=[0]*1000)
    truth = Fraction(1,2)
    assert result["confidence_interval"] is None
    assert Fraction(result["interval_under_iid_design"][1]["fraction"]) < truth
    lo,hi = [Fraction(v["fraction"]) for v in result["deterministic_interval"]]
    assert lo<=truth<=hi


def test_array_integer_rows_keep_infinite_precision_lattice_arithmetic():
    # Fraction(np.int64) may retain its fixed-width numerator.
    assert _lattice(np.array([2**50,2**50],dtype=np.int64),2**30) == ([2**29,2**29],0)


def test_biased_tickets_that_cover_every_branch_yield_known_integral():
    rows = {():([1,1],[1,1]), (0,):([1,1],[1,1]), (1,):([1,0],[0,1])}
    r = estimate(rows.__getitem__,stop_ids=[],probability_bits=42,top_count=0,
                 samples=1000,alpha="1/20",tickets=[0]*999+[2**41])
    assert r["sample_design_estimate"] == .001
    assert r["all_positive_overlap_branches_read"] and r["point_estimate"] == .5
    assert r["confidence_interval"] == r["deterministic_interval"]
    lo, hi = [Fraction(x["fraction"]) for x in r["deterministic_interval"]]
    assert lo<=Fraction(1,2)<=hi and hi-lo < Fraction(1,10**10)


class ParameterReadout(torch.nn.Module):
    def __init__(self, scores):
        super().__init__()
        self.score = torch.nn.Parameter(torch.tensor(scores,dtype=torch.float64))

    def forward(self,input_ids):
        # A legitimate causal bias-only model. The score view aliases its physical parameter.
        return SimpleNamespace(logits=self.score.expand(*input_ids.shape,-1))


def request(model, point):
    digest_before = state_sha256(model, 64)
    axes = [dict(parameter="score",start=0,stop=1,direction=[1])]
    with WeightCoordinates(model,axes,8,"cpu") as journal:
        journal.apply([point])
        candidate = digest(journal.receipts())
    return dict(prefix=[0],edit=dict(expected_base_digest=digest_before,expected_candidate_sha256=candidate,
                                    candidate_point=[point],axes=axes),
                fingerprint_chunk_bytes=64,first_token_batch=2,single_row_controls=[0,1],tile_elements=8)


def test_overflowed_log_support_with_identical_laws_has_zero_kl():
    m=ParameterReadout([1.7e308,-1.7e308])
    result=census(SimpleNamespace(model=m,graph_execution=None),request(m,0.),"cpu")
    assert result["joint_tv"]==result["kl_parent_to_edited"]==result["kl_edited_to_parent"]==0.


def test_physical_census_snapshots_parent_before_overwriting_aliased_output():
    m = ParameterReadout([0.,0.])
    displacement = 2.
    r = census(SimpleNamespace(model=m,graph_execution=None),request(m,displacement),"cpu")
    p = torch.tensor([.5,.5],dtype=torch.float64)
    q = torch.softmax(torch.tensor([displacement,0.],dtype=torch.float64), dim=0)
    assert r["root_tv"] == pytest.approx(float((p-q).abs().sum())/2,abs=1e-13)
    assert r["joint_tv"] == pytest.approx(float((torch.outer(p,p)-torch.outer(q,q)).abs().sum())/2,abs=1e-13)
    assert torch.equal(m.score.detach(),torch.zeros_like(m.score))


def test_census_rejects_variable_root_alphabet_before_length_one_broadcast():
    class DifferentVocabularyAtRoot(ParameterReadout):
        def forward(self,input_ids):
            result = super().forward(input_ids)
            if input_ids.shape[1] == 1 and self.score[0] > 0:
                result.logits = result.logits[:,:,:1]
            return result
    model = DifferentVocabularyAtRoot([0.,0.])
    with pytest.raises(ValueError,match="(vocab|alphabet|shape|readout)"):
        census(SimpleNamespace(model=model,graph_execution=None),request(model,2.),"cpu")
    assert torch.equal(model.score.detach(),torch.zeros_like(model.score))

