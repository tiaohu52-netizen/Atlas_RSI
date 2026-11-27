import math

import pytest
import torch

from atlas_runtime.intervention_amplitude import _residual_child, predictions
from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.tests.test_worker_live import PrefixModel, at, station
from atlas_runtime.weight_coordinates import WeightCoordinates


def test_temperature_chord_matches_affine_logits_and_fisher_at_origin():
    z=torch.tensor([2.,0.,-3.,1.],dtype=torch.float64)
    slope=torch.tensor([.3,-.5,1.2,-.2],dtype=torch.float64)
    h=.05
    alphas=[-.2,0.,.25,.5,1.]
    token=2
    values,local,actual,base=predictions([z,z+slope,z+h*slope,z-h*slope],token,h,alphas,2)
    p=z.softmax(0)
    curvature=float(torch.dot(p,(slope-torch.dot(p,slope)).square()))
    assert local["network_curvature"]==pytest.approx(0.,abs=1e-12)
    assert local["fisher"]==pytest.approx(curvature)
    assert local["slope"]==pytest.approx(float(torch.dot(p,slope)-slope[token]))
    for a in alphas:
        exact=float(-(z+a*slope).log_softmax(0)[token]+z.log_softmax(0)[token])
        assert values[a]["endpoint_exponential"]==pytest.approx(exact,abs=1e-12)
    assert actual[1.]!=pytest.approx(local["slope"])


def test_second_order_separates_network_curvature_and_is_gauge_invariant():
    h=.125
    a=torch.tensor([-2.,1.,3.],dtype=torch.float64)
    b=torch.tensor([0.,2.,-.5],dtype=torch.float64)
    c=torch.tensor([1.,-4.,0.],dtype=torch.float64)
    def rows(shifts):
        return [a+k*b+.5*k*k*c+s for k,s in zip([0.,1.,h,-h],shifts)]
    p=a.softmax(0)
    f,s,_,_=predictions(rows([0.]*4),1,h,[.5],2)
    shifted,stats,_,_=predictions(rows([10.,1.,-12.,-2.]),1,h,[.5],2)
    assert stats==pytest.approx(s,abs=1e-10)
    assert f[.5]==pytest.approx(shifted[.5],abs=1e-12)
    assert s["network_curvature"]==pytest.approx(float(torch.dot(p,c)-c[1]))
    assert f[.5]["local_second_order"]!=f[.5]["local_fisher"]


def test_virtual_child_corrects_only_selected_coordinates_at_observed_points():
    proposed={0.:[0.,1.],.5:[1.,2.],1.:[0.,5.]}
    measured={0.:[3.,2.],1.:[-1.,1.]}
    child=_residual_child(proposed,measured,{0})
    assert child=={0.:[3.,1.],.5:[2.,2.],1.:[-1.,5.]}


def test_live_geometry_measures_autograd_and_preserves_prior_flags(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model=PrefixModel(dtype=torch.float64)
    model.readout.weight.requires_grad_(False)
    req,_=station(model,monkeypatch)
    state=req("open",model="causal",input_ids=[0],fingerprint_chunk_bytes=64)
    axes=[dict(parameter="readout.weight",start=0,stop=1,scale=1.)]
    with WeightCoordinates(model,axes,1) as path:
        path.apply([1.]);receipt=digest(path.receipts())
    data=dict(method="transfer_mechanism",phase="amplitude",parent_sha256=state["weight_chain"],
              tested_direction={"axes":axes,"point":[1.],"edits_sha256":receipt}, source_prior={"one":1.},
              panels={"fit":{"one":[dict(document="d",prefix=[0],target=0)]}}, physical_trials=2,
              levels=[-.5,.25],h=.0625,vocab_chunk=2,tile_elements=1,max_gradient_elements=6,
              boundary_probe={"factors":[.5,1.5],"maximum_alpha":2.})
    actual=req("research",**at(state),study=data)["research"]
    baseline=model(torch.tensor([[0]])).logits[0,0].softmax(0)
    expected=float((baseline[0]-1.)*model.emb.weight[0,0])
    assert actual["local"]["autograd_slope"]==pytest.approx([expected,expected])
    assert actual["vjp_backwards"]==1 and all(p.grad is None for p in model.parameters())
    assert not model.readout.weight.requires_grad and actual["measured_forward_calls"]>=7
