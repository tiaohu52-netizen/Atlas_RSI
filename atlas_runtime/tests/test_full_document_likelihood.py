import hashlib
import json
from types import SimpleNamespace
import pytest
import torch

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.full_document_likelihood import compare
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.weight_coordinates import WeightCoordinates


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(7,3)
        self.calls=[]

    def forward(self,input_ids,use_cache=True):
        self.calls.append((input_ids.shape[-1],use_cache))
        return {"state":self.emb(input_ids).cumsum(1)}


class Causal(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.body=Body()
        self.head=torch.nn.Linear(3,7)

    def forward(self,input_ids,use_cache=True):
        return SimpleNamespace(logits=self.head(self.body(input_ids,use_cache=use_cache)["state"]))


def prepare(tmp_path):
    torch.manual_seed(822)
    model=Causal().eval()
    loaded=SimpleNamespace(model=model,meta={})
    axes=[dict(parameter="head.bias",start=3,stop=4,scale=.5)]
    with WeightCoordinates(model,axes,1,"cpu") as journal:
        journal.apply([1.])
        signature=digest(journal.receipts())
    docs=[[1,3,2,6,3,0,2,0],[2,1],[4,6,1,1,0,3,5]]
    panel=tmp_path/"data.jsonl"
    raw=b"".join((json.dumps(dict(document=str(i),tokens=ids))+"\n").encode() for i,ids in enumerate(docs))
    panel.write_bytes(raw)
    q=dict(panel=dict(path=str(panel),sha256=hashlib.sha256(raw).hexdigest()),axes=axes,candidate_point=[1.],
        expected_candidate_sha256=signature,expected_base_digest=state_sha256(model,64),
        sequence_block=2,vocab_block=3,tile_elements=1,journal="cpu",cache_mode="prefix_replay",
        control_sequences=[[2,3,4],[6,2,0,1]],control_max_abs_nll_error=1e-5,
        linear_readout=dict(head="head",backbone="body",hidden=["state"]),
        segments=dict(early=[1,3],later=[3,None],absent=[99,None]),interval=dict(draws=200,seed=7,level=.95))
    return loaded,q,docs


def test_equal_context_all_targets_and_independent_dense_reference(tmp_path):
    loaded,q,docs=prepare(tmp_path)
    model=loaded.model
    report=compare(loaded,dict(q,per_position=True))
    assert model.body.calls and not any(cache for length,cache in model.body.calls)
    assert report["summary"]["all"]["tokens"]==sum(len(x)-1 for x in docs)
    assert report["summary"]["absent"]["documents"]==0 and report["summary"]["later"]["documents"]==2
    assert report["resources"]["peak_fp64_tile_elements"]<=q["sequence_block"]*q["vocab_block"]
    assert report["edits_sha256"]==q["expected_candidate_sha256"]
    with WeightCoordinates(model,q["axes"],1,"cpu") as journal:
        for arm,point in (("parent",0.),("candidate",1.)):
            journal.apply([point])
            for i,doc in enumerate(docs):
                ids=torch.tensor([doc]); z=model(ids,use_cache=False).logits[0,:-1].double()
                target=ids[0,1:]
                losses=-z.log_softmax(-1)[torch.arange(len(target)),target]
                p=report["position_losses"][str(i)]
                assert p["first_target_position"]==1 and p[arm+"_nll"]==pytest.approx(losses.tolist(),abs=2e-6)
                assert p["delta_nll"]==[b-a for a,b in zip(p["parent_nll"],p["candidate_nll"])]
                for key,span in (("all",slice(None)),("early",slice(0,2)),("later",slice(2,None))):
                    r=report["documents"][str(i)][key]
                    assert r[arm+"_nll_sum"]==pytest.approx(losses[span].sum().item(),abs=3e-6)
    assert state_sha256(model,64)==q["expected_base_digest"]


@pytest.mark.parametrize("failure",["candidate","panel","dense","callback"])
def test_stale_inputs_or_interrupted_audit_restore_physical_parent(tmp_path,failure):
    loaded,q,docs=prepare(tmp_path)
    callback=None
    if failure=="candidate":q["expected_candidate_sha256"]="other"
    if failure=="panel":q["panel"]["sha256"]="other"
    if failure=="dense":
        old=loaded.model.forward
        def changed(input_ids,use_cache=False):
            original=old(input_ids,use_cache=use_cache).logits.clone()
            original[...,0]+=1.
            return SimpleNamespace(logits=original)
        loaded.model.forward=changed
    if failure=="callback":
        def callback(*args):raise ValueError("interrupted")
    with pytest.raises(ValueError):
        compare(loaded,q,on_document=callback)
    assert state_sha256(loaded.model,64)==q["expected_base_digest"]
