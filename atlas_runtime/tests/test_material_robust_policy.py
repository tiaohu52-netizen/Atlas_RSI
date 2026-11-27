import hashlib
import json

import numpy as np
import pytest

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.material_robust_audit import assess, dose_matched_expectation, forced_splits, mixture_path, paired_summary
from atlas_runtime.material_robust_policy import OverrideSpace, learn, risks
from atlas_runtime.state_policy_evaluation import Bank


def make_bank(shift):
    # Each document changes the feature threshold and contains both conflicting contexts.
    x=np.tile(np.arange(-3,4,dtype=float),12) + np.repeat(np.arange(12)*.01,7)
    diff=np.where(x>shift,-.4,.8)
    base=np.full(len(x),3.)
    return Bank(np.column_stack((x,np.sin(x))),np.column_stack((base,base+diff/2,base+diff)),
                np.arange(13)*7,["d"+str(i) for i in range(12)],["state","amplitude"],[0.,.5,1.])


def test_all_conditional_overrides_reproduce_direct_physical_means():
    groups={"a":make_bank(1),"b":make_bank(2)}
    base={"amplitudes":[0.,.5,1.],"tree":{"feature":"state","threshold":0.,"low":{"action":0.},"high":{"action":.5}}}
    space=OverrideSpace(groups,[.25,.5,.75],["amplitude","state"])
    table=space.candidates(base)
    for index in np.ndindex(table.shape[:-1]):
        np.testing.assert_allclose(table[index],risks(groups,space.extend(base,index)),atol=5e-15)


def test_full_mixture_envelope_including_ties_and_zero_prior_mass():
    # Enumerate every empirical three-source mixture of eight documents, i.e. every TV level on the grid.
    means={"a":.7,"b":-.1,"c":-.3}
    prior={"a":0.,"b":.5,"c":.5}
    envelope=mixture_path(means,prior)
    line=envelope["breakpoints"]
    for r in np.arange(9)/8:
        measured=[]
        for a in range(9):
            for b in range(9-a):
                proportions=np.asarray([a,b,8-a-b])/8
                if abs(proportions-np.asarray(list(prior.values()))).sum()/2<=r:
                    measured.append(proportions@np.asarray(list(means.values())))
        pred=np.interp(r,[k["radius"] for k in line],[k["worst"] for k in line])
        assert pred==pytest.approx(max(measured))
    assert envelope["first_nonnegative_radius"]==pytest.approx(.2)
    assert mixture_path(dict(a=-1.,b=-1.),dict(a=.8,b=.2))["first_nonnegative_radius"] is None
    with pytest.raises(ValueError,match="sum to one"):
        mixture_path(dict(a=1.),dict(a=0.))


def test_paired_maxima_uses_recomputed_worst_stratum():
    report=paired_summary({"a":[-.1,-.1],"b":[.05,.05]},
                          {"a":[.7,.7],"b":[-.2,-.2]},{"a":.5,"b":.5},
                          {"draws":100,"level":.95,"seed":1})
    w=report["worst_proposed_minus_worst_original"]
    assert w["mean"]==pytest.approx(-.65)
    assert w["simultaneous_envelope"]==pytest.approx([-.65,-.65])
    assert report["mixture_proposed_vs_original"]["worst_over_simplex"]==pytest.approx(.25)


def test_dose_matched_exchange_equals_exhaustive_actual_response_average():
    from itertools import permutations
    b=make_bank(0).subset([0])
    old=np.array([.5,.5,.5,1.,1.,0.,0.])
    new=np.array([0.,.5,1.,0.,1.,.5,1.])
    measured=[]
    for a in permutations(new[:3]):
        for c in permutations(new[3:5]):
            for d in permutations(new[5:]):
                measured.append(b.observed(np.array([*a,*c,*d])).mean())
    assert dose_matched_expectation(b,old,new)[0]==pytest.approx(np.mean(measured))


def test_forcing_nested_state_split_preserves_its_sibling():
    tree=dict(feature="outer",threshold=.5,low={"action":0.},
              high=dict(feature="inner",threshold=.9,low={"action":1.},high={"action":.5}))
    variants={path:t for path,_,_,t in forced_splits(tree)}
    assert variants["high/low"]==dict(feature="outer",threshold=.5,low={"action":0.},high={"action":1.})
    assert set(variants)=={"low","high","high/low","high/high"}


def test_fit_and_audit_disallow_reused_documents_and_misbound_weights(tmp_path):
    bank=make_bank(1.)
    path=tmp_path/"bank.npz"
    def save(ids):
        np.savez(path,features=bank.x,losses=bank.loss,offsets=bank.offsets,document_ids=ids,
                 feature_names=bank.names,amplitudes=bank.alphas,parent_sha256="parent",
                 edit_sha256="edit",panel_sha256="panel")
        return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    parent_sha256="parent",edit_sha256="edit",panel_sha256="panel")
    ref=save(bank.ids)
    policy={"amplitudes":bank.alphas,"tree":{"action":0.}}
    request=dict(materials={"a":bank.ids[:6],"b":bank.ids[6:]},banks={"test":ref},depth=2,worst_weights=[0.,1.],
                 selection_worst_weight=1.,quantiles=[.25,.5,.75],original=policy,split_counts=[2,2],
                 seed=12,shortlist=2,recursion=dict(trials=10,depth=2,virtual_trials=4,seed=9))
    fit=learn(request)
    assert fit["selected"]==digest(fit["policy"])
    assert fit["policy"]!=policy
    assert fit["recursive"]["parent_calls"]>=2
    report=tmp_path/"fit.json"
    report.write_text(json.dumps(fit),encoding="utf8")
    audit=dict(banks=request["banks"],materials=request["materials"],
               fit_report=dict(path=str(report),sha256=hashlib.sha256(report.read_bytes()).hexdigest()),
               bootstrap=dict(draws=100,seed=1,level=.95),material_weights={"a":.5,"b":.5})
    with pytest.raises(ValueError,match="used in induction"):
        assess(audit)
    new=["new-"+i for i in bank.ids]
    audit.update(banks={"test":save(new)},materials={"a":new[:6],"b":new[6:]})
    rep=assess(audit)
    assert rep["models"]["test"]["primary"]["worst_proposed"]["mean"]<0
    audit["banks"]["test"]["parent_sha256"]="unrelated"
    with pytest.raises(ValueError,match="another parent"):
        assess(audit)
