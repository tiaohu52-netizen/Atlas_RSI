from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, decoders

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.model_identity import state_sha256
from atlas_runtime.transport_readout import read_source, anchors, continuations
from atlas_runtime.transport_readout_fit import fit_target, fit_rows
from atlas_runtime.weight_coordinates import WeightCoordinates


class Body(torch.nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table=torch.nn.Embedding.from_pretrained(table.clone())

    def forward(self,input_ids,use_cache=False):
        return {"h":self.table(input_ids).cumsum(1)}


class Network(torch.nn.Module):
    def __init__(self, table):
        super().__init__()
        self.body=Body(table)
        self.head=torch.nn.Linear(table.shape[1],len(table),bias=False)
        self.head.weight=self.body.table.weight

    def forward(self,input_ids,use_cache=False):
        return SimpleNamespace(logits=self.head(self.body(input_ids,use_cache=use_cache)["h"]))

    def get_input_embeddings(self):
        return self.body.table


def tokenizer(tmp_path,name,vocab,merges=()):
    t=Tokenizer(models.BPE(vocab=vocab,merges=list(merges)))
    t.decoder=decoders.Fuse()
    path=tmp_path/(name+".json")
    t.save(str(path))
    return t,path


def test_character_alignment_embedding_rotation_and_native_tied_responses(tmp_path,monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    src=Network(torch.eye(3))
    tgt=Network(torch.tensor([[0.,0.,1.,0.],[0.,1.,0.,0.],[0.,0.,0.,1.]]))
    _,st=tokenizer(tmp_path,"src",dict(a=0,b=1,c=2))
    _,tt=tokenizer(tmp_path,"tgt",dict(c=0,a=1,b=2))
    texts={"fit":[dict(document=str(i),text=s) for i,s in enumerate(["a","b","c","ab","ac","bc"])],
           "holdout":[dict(document="test"+str(i),text=s) for i,s in enumerate(["bb","cc","aa"])]}
    axes=[dict(parameter="head.weight",start=0,stop=3,direction=[.1,.2,-.4])]
    with WeightCoordinates(src,axes,2) as w:
        w.apply([1.])
        receipt=digest(w.receipts())
    q=dict(anchors=texts,tokenizer=st,tile_elements=2,fingerprint_chunk_bytes=64,max_control_error=1e-7,
           linear_readout=dict(head="head",backbone="body",hidden=["h"]))
    ed=dict(axes=axes,candidate_point=[1.],expected_base_digest=state_sha256(src,64),expected_candidate_sha256=receipt)
    signature=read_source(SimpleNamespace(model=src,meta={}),dict(q,edit=ed),"cpu")
    tgt_hash=state_sha256(tgt,64)
    mapped=fit_target(SimpleNamespace(model=tgt,meta={}),dict(q,tokenizer=tt,source_signature=signature,
                      ridge_fraction=1e-9,shuffle_seed=74,min_fit_anchors=2),"cpu")
    assert mapped["mappings"]==[dict(surface="a",source=0,target=1,fit_witnesses=6,holdout_witnesses=3)]
    row=mapped["edit"]["axes"][0]
    assert row["start"]==4 and row["stop"]==8
    assert state_sha256(tgt,64)==tgt_hash
    assert mapped["readouts"]["learned"]["holdout"]["rmse"]<1e-6
    assert mapped["readouts"]["shuffled"]["holdout"]["rmse"]>.01
    assert mapped["readouts"]["learned"]["source_vs_target_total_holdout"]["rmse"]<1e-6
    bad=dict(ed,expected_candidate_sha256="wrong")
    with pytest.raises(ValueError,match="frozen"):
        read_source(SimpleNamespace(model=src,meta={}),dict(q,edit=bad),"cpu")
    assert state_sha256(src,64)==ed["expected_base_digest"]


def test_exact_text_that_retokenizes_prefix_is_excluded(tmp_path):
    t,_=tokenizer(tmp_path,"merged",dict(a=0,b=1,ab=2),merges=[("a","b")])
    assert continuations(t,["a","b"],[[0],[1]],"b")==[None,1]


def test_anchor_document_and_text_splits_are_disjoint():
    r=dict(text="raw",document="d")
    with pytest.raises(ValueError,match="disjoint"):
        anchors(dict(fit=[r],holdout=[dict(r,text="other")]))
    with pytest.raises(ValueError,match="disjoint"):
        anchors(dict(fit=[r],holdout=[dict(r,document="another")]))


def test_target_fitting_uses_each_words_observed_mask():
    rng=np.random.default_rng(1)
    x=rng.normal(size=(12,3))
    matrix=rng.normal(size=(3,2))
    y=x@matrix
    mask=np.ones((12,2),bool)
    mask[:6,1]=False
    y[:6,1]=9000
    actual,_=fit_rows(x,y,mask,1e-10,35)
    np.testing.assert_allclose(actual.T,matrix,rtol=1e-8,atol=1e-8)


def test_separately_stored_roles_and_interaction_close_on_actual_weights(tmp_path,monkeypatch):
    from atlas_runtime.transport_input_role import measure
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    vocab={ch:i for i,ch in enumerate("abcd")}
    _,path=tokenizer(tmp_path,"chars",vocab)
    src=Network(torch.eye(4))
    tgt=Network(torch.eye(4))
    tgt.head.weight=torch.nn.Parameter(tgt.body.table.weight.detach().clone())
    axes=[dict(parameter="head.weight",start=4*i,stop=4*(i+1),direction=[.03,.02,-.01,.04])
          for i in range(4)]
    with WeightCoordinates(src,axes,4) as journal:
        journal.apply([1.]*4)
        signature=digest(journal.receipts())
    req=dict(anchors={"fit":[dict(document=str(i),text=s) for i,s in enumerate(["a","b","c","d","ab","cd"])],
                      "holdout":[dict(document="test"+str(i),text=s) for i,s in enumerate(["aa","dd","dc"])]},
             tokenizer=str(path),tile_elements=4,fingerprint_chunk_bytes=128,max_control_error=1e-6,
             linear_readout=dict(head="head",backbone="body",hidden=["h"]),ridge_fraction=1e-8,
             min_fit_anchors=2,shuffle_seed=17)
    edit=dict(expected_base_digest=state_sha256(src,128),expected_candidate_sha256=signature,
              axes=axes,candidate_point=[1.]*4)
    s=read_source(SimpleNamespace(model=src,meta={}),dict(req,edit=edit,observe_input_role=True),"cpu")
    target=SimpleNamespace(model=tgt,meta={})
    q=dict(req,source_signature=s)
    t=fit_target(target,q,"cpu")
    result=measure(target,dict(q,transport=t,input_levels=[0,1],geometry_fit_rows=3,lexical_seed=8),"cpu")
    assert result["input_parameter"]=="body.table.weight" and result["output_parameter"]=="head.weight"
    assert result["joint_max_abs_control_error"]<1e-9
    assert t["edit"]["expected_base_digest"]==state_sha256(tgt,128)
