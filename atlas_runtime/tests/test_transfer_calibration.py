from types import SimpleNamespace
import math

import numpy as np
import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.transfer_calibration import DistributionStudy,document_risk,update_metrics
from atlas_runtime.transfer_gradients import PanelReader
from atlas_runtime.transfer_readout import Readout,discover,documents
from atlas_runtime.weight_coordinates import WeightCoordinates


class TiedReadout(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(123)
        self.tokens=torch.nn.Embedding(5,4)
        self.norm=torch.nn.LayerNorm(4)
        self.head=torch.nn.Linear(4,5,bias=False)
        self.head.weight=self.tokens.weight

    def get_output_embeddings(self):return self.head

    def forward(self,input_ids,logits_to_keep=0):
        h=self.norm(self.tokens(input_ids).cumsum(1))
        return {"logits":self.head(h[:,-logits_to_keep:])}


def examples():
    rows=[]
    for i in range(8):
        seq=[i%5,1,2,(i+1)%5,2]
        for p in (2,4):
            rows.append(dict(document=f"d{i}",group=f"p{p}",prefix=seq[:p],target=seq[p]))
    return rows


def test_analytic_temperature_derivatives_and_source_binding():
    model=TiedReadout();rows=examples();reader=PanelReader(model,"cpu",3)
    binding=discover(model,reader,rows[0]["prefix"])
    assert binding["head"]=="head" and binding["norm"]=="norm" and set(binding["aliases"])=={"tokens.weight","head.weight"}
    read=Readout(model,reader,binding,[0,1]);read.claim_tolerance=1e-6
    docs=documents(rows);stats,count,_=read.fit(docs,rows)
    assert count==32 and read.max_error==0
    def nll(t):
        values=[]
        for seq in docs.values():
            z=model(torch.tensor([seq[:-1]]))["logits"][0].detach().double()
            y=torch.tensor(seq[1:])
            values.append(torch.nn.functional.cross_entropy(z*t,y).item())
        return np.mean(values)
    step=1e-3;a,b,c=nll(1-step),nll(1),nll(1+step)
    assert (c-a)/(2*step)==pytest.approx(stats["dense"]["temp_first"],abs=1e-6)
    assert (c-2*b+a)/(step**2)==pytest.approx(stats["dense"]["temp_second"],abs=1e-6)


def test_native_tied_input_rescored_against_original_output_rows(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model=TiedReadout();rows=examples();reader=PanelReader(model,"cpu",3)
    bind=discover(model,reader,rows[0]["prefix"])
    fit=dict(binding=bind,target_ids=[1,2],basis={},max_readout_error=1e-5)
    req=dict(microbatch=3,tile_elements=2,se_multiple=2.,folds=2)
    study=DistributionStudy(SimpleNamespace(model=model),fit,req,"cpu")
    bank=study.readout.terminal_bank(rows);base=state_sha256(model,16)
    axes=study.readout.axes({"tokens":torch.tensor([[.3,-.1,0.,-.1],[.4,0.,-.2,.5]])},1.)
    orig=[model(torch.tensor([r["prefix"]]))["logits"][0,-1].detach().clone() for r in rows]
    actual,sha=study.physical(axes,[1.,1.],rows,bank)
    changes=[];costs=[]
    with WeightCoordinates(model,axes,2) as path:
        path.apply([1.,1.])
        assert digest(path.receipts())==sha
        for ref,row in zip(orig,rows,strict=True):
            new=model(torch.tensor([row["prefix"]]))["logits"][0,-1].detach()
            loss,kl=update_metrics(ref[None],new[None],torch.tensor([row["target"]]))
            changes.append(loss.item());costs.append(kl.item())
    assert actual["mean"]==pytest.approx(np.mean(changes),abs=2e-6)
    assert actual["kl"]==pytest.approx(np.mean(costs),abs=2e-6)
    assert base==state_sha256(model,16) and not list(tmp_path.iterdir())


def test_risk_groups_repeated_positions_and_uses_independent_documents():
    panel=[dict(document=d,group=g) for d,g in (("a","p"),("a","p"),("b","q"),("c","q"))]
    r=document_risk(panel,[0.,2.,3.,-1.],[.1]*4,2.,2)
    assert r["mean"]==1 and r["se"]==pytest.approx(2/np.sqrt(3))
    assert r["target_gain"]==pytest.approx(-.9) and r["positions"]=={"p":1.,"q":1.}
    with pytest.raises(ValueError,match="two documents"):
        document_risk(panel[:2],[0.,2.],[0.,0.],2.,1)


def test_repeated_prefix_prior_reconstructs_relative_odds_and_exposes_missing_support():
    from atlas_runtime.transfer_prefix import prefix_corrections
    model=TiedReadout()
    groups=[[0,1]]*8+[[1,3]]*8
    panel=[dict(document=str(i),group="g",prefix=p,target=(2 if i<8 else 1)) for i,p in enumerate(groups)]
    reader=PanelReader(model,"cpu",4)
    scope=Readout(model,reader,discover(model,reader,groups[0]),[1,2])
    scope.claim_tolerance=1e-6
    bank=scope.terminal_bank(panel)
    cfg=dict(minimum_documents=3,prior_strength=12.,covariance_ridge=.05,fit_ridge=1e-8)
    arms,records=prefix_corrections(panel,bank,scope,cfg)
    assert len(records)==2 and all(r["documents"]==8 for r in records)
    delta=arms["prefix_conditional"]["tokens"]
    for i,row in enumerate(records):
        native=model(torch.tensor([row["prefix"]]))["logits"][0,-1].detach()
        p=native.double().softmax(-1)
        h=bank[groups.index(row["prefix"])]
        expected=torch.full((2,),0.,dtype=torch.float64)
        target=2 if row["prefix"]==groups[0] else 1
        expected[target-1]=math.log1p(8/(12*p[target].item()))
        torch.testing.assert_close((h@delta.T).double(),expected,rtol=0,atol=2e-5)
    assert prefix_corrections(panel,bank,scope,dict(cfg,minimum_documents=50))==({},[])
