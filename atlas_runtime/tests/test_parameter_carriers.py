from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.carrier_routes import TiedRows
from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.parameter_carriers import inspect_document, study
from atlas_runtime.weight_coordinates import WeightCoordinates


class Tied(torch.nn.Module):
    def __init__(self,other_path=False):
        super().__init__()
        self.emb=torch.nn.Embedding(7,3,dtype=torch.float64)
        self.out=torch.nn.Linear(3,7,dtype=torch.float64)
        self.out.weight=self.emb.weight
        self.other_path=other_path
        with torch.no_grad():
            self.emb.weight.copy_(torch.linspace(-1,1,21).reshape(7,3))
            self.out.bias.copy_(torch.linspace(-.3,.1,7))
    def get_input_embeddings(self):return self.emb
    def get_output_embeddings(self):return self.out
    def forward(self,input_ids,position_ids=None,use_cache=False,output_hidden_states=False):
        x=self.emb(input_ids)
        p=torch.arange(x.shape[1]) if position_ids is None else position_ids
        h=torch.tanh(x.cumsum(1)+p.reshape(1,-1,1)*.03)
        if self.other_path:
            h=h+self.emb.weight[2]*.5
        return dict(logits=self.out(h),hidden_states=[x,h] if output_hidden_states else None)


def candidate(m):
    axe=[dict(parameter="out.weight",start=6,stop=9,direction=[.2,-.1,.4])]
    with WeightCoordinates(m,axe,2,"cpu") as j:
        j.apply([1.]);signature=digest(j.receipts())
    return dict(axes=axe,candidate_point=[1.],expected_base_digest=state_sha256(m,64),
                expected_candidate_sha256=signature)


def test_four_path_closure_and_no_input_exposure(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    m=Tied()
    edit=candidate(m)
    with WeightCoordinates(m,edit["axes"],2,"cpu") as journal:
        routes=TiedRows(m,journal,edit,"cpu")
        rows,err=inspect_document(routes,[0,1,2,3,5],[1,2,3,4],1,1e-10,2)
        assert rows[1]["input_nll_delta"]==rows[1]["interaction_nll"]==0
        assert rows[1]["target_row_edited"] and rows[2]["input_row_exposure"]==1
        assert rows[2]["hidden_displacement"]>0 and max(err.values())<1e-12
        assert rows[2]["previous_readout_step"]>0 and len(rows[2]["trace_rms"])==2
        assert rows[2]["physical_nll_delta"]==pytest.approx(rows[2]["kl"]-rows[2]["target_advantage"])
    assert state_sha256(m,64)==edit["expected_base_digest"]


def test_unaccounted_weight_use_is_exposed_and_parent_restores(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    m=Tied(other_path=True)
    edit=candidate(m)
    with pytest.raises(ValueError,match="closure error"),WeightCoordinates(m,edit["axes"],2) as journal:
        inspect_document(TiedRows(m,journal,edit,"cpu"),[1,2,3],[1,2],1,1e-9,2)
    assert state_sha256(m,64)==edit["expected_base_digest"] and not list(tmp_path.iterdir())


def test_measured_norm_and_true_row_knockout():
    class Normalized(Tied):
        def __init__(self):
            super().__init__()
            self.norm=torch.nn.LayerNorm(3,dtype=torch.float64)
        def forward(self,input_ids,position_ids=None,use_cache=False,output_hidden_states=False):
            x=self.emb(input_ids)
            h=self.norm(x.cumsum(1))
            return dict(logits=self.out(h),hidden_states=[x,h])
    m=Normalized()
    edit=candidate(m)
    with torch.no_grad(),WeightCoordinates(m,edit["axes"],2,"cpu") as journal:
        routes=TiedRows(m,journal,edit,"cpu",{"norm":"norm"})
        p=routes([2,1],[1,2],trace=True)
        child=routes([2,1],[1,2],physical=True,trace=True)
        omitted=routes([2,1],[1,2],physical=True,omit_row=2)
        assert torch.equal(p.logits,omitted.logits)
        assert not torch.equal(child.pre_norm,p.pre_norm)
        assert not torch.equal(child.logits,p.logits)
        wrong=TiedRows(m,journal,edit,"cpu",{"norm":"emb"})
        with pytest.raises(ValueError,match="normalization output"):
            wrong([2,1],[1,2],trace=True)
    assert state_sha256(m,64)==edit["expected_base_digest"]


def test_recursive_probe_keeps_validation_disjoint_and_trace_repeatable(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    m=Tied();edit=candidate(m)
    p=lambda name:[dict(document=f"{name}-{i}",group="control",prefix=[i,2,3],target=1) for i in range(3)]
    q=dict(edit=edit,panels={"design":p("a"),"validation":p("b")},positions=[1,2,3],focus_positions=[2],
           panel_documents={"design":2,"validation":2},position_offset=2,seed=4,logit_tolerance=1e-10,
           fingerprint_chunk_bytes=64,tile_elements=2,vocab_chunk=3,
           recursion=dict(panel="design",documents=2,levels=[-1,0,1],audit_points=[[1,-1]],trials=8,
                          depth=2,virtual_trials=2,seed=13,repeat_tolerance=0))
    loaded=SimpleNamespace(model=m,meta={})
    r=study(loaded,q,"cpu")
    assert r["recursion"]["virtual_calls"]>0 and r["parent_restored"]
    assert r["panels"]["validation"]["summary"]["2"]["documents"]==2
    q["panels"]["validation"]=p("a")
    q["panel_documents"]={"design":3,"validation":3}
    with pytest.raises(ValueError,match="disjoint"):study(loaded,q,"cpu")
