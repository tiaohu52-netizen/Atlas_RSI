import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from atlas_runtime.stream_training import rows_source, stream_request, stream_step
from atlas_runtime.stream_training_loss import causal_objective, linear_causal_objective, linear_nll_sum


def regression(model, row):
    loss = ((model(row["x"])-row["y"]).square() * row["mass"]).sum()
    return loss, row["mass"].sum()


def data():
    g = torch.Generator().manual_seed(771)
    x, y = [torch.randn(9,n,generator=g,dtype=torch.float64) for n in (4,1)]
    w = torch.tensor([0.,1.,.125,5.,.5,0.,0.,2.,.7]).double()[:,None]
    return [dict(x=x[i:j],y=y[i:j],mass=w[i:j],source="guard") for i,j in ((0,1),(1,4),(4,9))]


def test_weighted_stream_is_dense_sgd_with_clipping_and_irregular_last_batch():
    model = nn.Linear(4,1).double()
    model.train()
    model.weight.requires_grad_(False)
    model.bias.grad = torch.ones_like(model.bias)
    control = copy.deepcopy(model)
    control.weight.requires_grad_(True)
    rows = data()
    sums = [regression(control,r) for r in rows]
    loss = sum(a for a,b in sums)/sum(b for a,b in sums)
    g, = torch.autograd.grad(loss, control.weight)
    step, clip = .01, .15
    expected = control.weight.detach() - step*g*min(1.,clip/float(g.norm()))
    stats = stream_step(model, iter(rows), parameters=["weight"], objective=regression, clip_norm=clip,
                        validation=lambda: iter(rows), step_sizes=[1e5,step], commit=True, chunk_bytes=8)
    assert stats["chosen_step"] == step and stats["committed"]
    assert stats["train_loss"] == pytest.approx(float(loss.detach()),abs=1e-13)
    assert stats["gradient_norm"] == pytest.approx(float(g.norm()),abs=1e-13)
    torch.testing.assert_close(model.weight,expected,rtol=0,atol=1e-15)
    assert torch.equal(model.bias,control.bias) and torch.equal(model.bias.grad,torch.ones_like(model.bias))
    assert model.training and not model.weight.requires_grad
    assert stats["resources"]["snapshot_bytes"] == model.weight.nbytes
    assert stats["resources"]["backward_calls"] == 2 and stats["resources"]["forward_calls"] == 12
    assert stats["edits"][0]["before_digest"] != stats["edits"][0]["after_digest"]


def test_zero_write_guard_preview_replay_drift_and_callback_exceptions_are_atomic():
    model = nn.Linear(4,1).double()
    original = copy.deepcopy(model.state_dict())
    rows = data()
    opts = dict(parameters=["weight"],objective=regression,step_sizes=[.05],validation=rows)
    proposal = stream_step(model,rows,**opts)
    assert not proposal["committed"] and proposal["candidate_validation_loss"] < proposal["validation_before"]
    def interrupt(event):
        if event["event"] == "decision":
            raise RuntimeError("interrupt after candidate write")
    with pytest.raises(RuntimeError,match="interrupt"):
        stream_step(model,rows,commit=True,on_event=interrupt,**opts)
    def changing():
        nonlocal turn
        turn += 1
        return [dict(r,x=r["x"]+turn) for r in rows]
    turn=0
    with pytest.raises(ValueError,match="changed"):
        stream_step(model,rows,commit=True,**dict(opts,validation=changing))
    with pytest.raises(ValueError,match="protected"):
        stream_step(model,rows,commit=True,validation_tolerances={"unknown":0.},**opts)
    assert all(torch.equal(model.state_dict()[k], v) for k,v in original.items())


@pytest.mark.parametrize("block",[1,4,23])
def test_tiled_loss_and_all_its_gradients_match_dense_with_biased_head(block):
    g = torch.Generator().manual_seed(17)
    x,w,b = [torch.randn(s,generator=g,dtype=torch.float64).requires_grad_() for s in ((7,5),(13,5),(13,))]
    y = torch.tensor([0,12,3,3,9,7,1])
    masses = torch.arange(7).double()/7
    expected = (nn.functional.cross_entropy(x@w.T+b,y,reduction="none")*masses).sum()
    actual = linear_nll_sum(x,w,b,y,masses,block)
    torch.testing.assert_close(actual,expected,atol=1e-13,rtol=0)
    for measured,ref in zip(torch.autograd.grad(actual,(x,w,b)),torch.autograd.grad(expected,(x,w,b))):
        torch.testing.assert_close(measured,ref,atol=1e-13,rtol=0)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = Backbone()
        self.classifier = nn.Linear(5,13).double()
        self.extra = 0.
    def forward(self, input_ids, use_cache=None, attention_mask=None):
        h = self.core(input_ids)["hidden"]
        return dict(logits=self.classifier(h)*(1+self.extra))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(13,5).double()
    def forward(self,input_ids,use_cache=None,attention_mask=None):
        return dict(hidden=self.embed(input_ids))


def test_normal_entry_reads_jsonl_and_checks_the_actual_output_tail(tmp_path):
    model=Decoder()
    rows=[dict(input_ids=[1,4,8,2],labels=[-100,-100,8,2],weights=[0,0,.1,.3],source="a"),
          dict(input_ids=[1,3,2],attention_mask=[0,1,1],weight=2.,source="b")]
    f=tmp_path/"panel.jsonl"
    f.write_text("\n".join(map(json.dumps,rows)),encoding="utf8")
    dense=stream_request(model,dict(train=rows,parameters=["core.embed.weight"]))
    opts=dict(backbone="core",head="classifier",hidden=["hidden"],vocab_block=4,
              control=dict(input_ids=[1,2],max_abs_error=1e-12))
    result=stream_request(model,dict(train={"path":str(f)},parameters=["core.embed.weight"],linear_readout=opts,
                                     step_sizes=[.01,.1],validation=str(f)))
    assert dense["train_loss"] == pytest.approx(result["train_loss"],abs=1e-13)
    assert dense["gradient_norm"] == pytest.approx(result["gradient_norm"],abs=1e-13)
    assert result["readout_control"]["positions"] == 2
    assert result["resources"]["forward_calls"] == 10
    assert result["resources"]["vocabulary_tiles"]["backward_recomputed_tiles"] == 8
    assert result["resources"]["vocabulary_tiles"]["peak_logit_tile_bytes"] == 64
    assert result["train_mass"] == pytest.approx(2.4)
    model.extra = .5
    with pytest.raises(ValueError,match="differs from native"):
        stream_request(model,dict(train=str(f),parameters=["core.embed.weight"],linear_readout=opts))


def test_tied_parameter_is_counted_once_and_distinct_overlapping_leaves_are_rejected():
    model=nn.Linear(4,1).double()
    model.register_parameter("also_weight",model.weight)
    result=stream_step(model,data(),parameters=["weight","also_weight"],objective=regression,step_sizes=[.01],commit=True)
    assert result["edits"][0]["aliases"] == ["weight","also_weight"] and len(result["edits"])==1
    model.overlap=nn.Parameter(model.weight.detach().reshape(-1)[:2])
    with pytest.raises(NotImplementedError,match="overlapping"):
        stream_step(model,data(),parameters=["weight"],objective=regression,step_sizes=[.1],commit=True)


def test_leaf_release_matches_all_at_once_and_restores_external_grads():
    model = nn.Linear(4,1).double()
    model.weight.grad = torch.ones_like(model.weight)
    existing = model.weight.grad
    dense = copy.deepcopy(model)
    kwargs = dict(parameters=["weight","bias"], objective=regression, step_sizes=[.03], commit=True)
    eager = stream_step(dense,data(),**kwargs,release_leaf_gradients=False)
    stream = stream_step(model,data(),**kwargs)
    assert model.weight.grad is existing and torch.equal(existing,torch.ones_like(existing))
    assert stream["resources"]["gradient_collection"] == "release_after_leaf"
    assert stream["resources"]["peak_microbatch_gradient_bytes"] == model.weight.nbytes
    assert eager["resources"]["peak_microbatch_gradient_bytes"] == model.weight.nbytes + model.bias.nbytes
    assert torch.equal(model.weight,dense.weight) and torch.equal(model.bias,dense.bias)


def test_internal_overlap_and_late_scoring_failure():
    model = nn.Linear(4,1).double()
    model.woven = nn.Parameter(torch.arange(9.,dtype=torch.float64).as_strided((3,3),(1,1)))
    with pytest.raises(ValueError,match="internally overlapping"):
        stream_step(model,data(),parameters=["woven"],objective=regression)
    old = model.weight.detach().clone()
    count=0
    def score(resident,row):
        nonlocal count
        count += 1
        if count == 7:
            raise RuntimeError("late validation read")
        return regression(resident,row)
    with pytest.raises(RuntimeError,match="late"):
        stream_step(model,data(),parameters=["weight"],objective=score,step_sizes=[.03],validation=data(),commit=True)
    assert torch.equal(old,model.weight) and model.weight.grad is None


def test_many_single_class_tiles_preserve_uniform_distribution():
    vocab=1003
    loss=linear_nll_sum(torch.ones(1,1),torch.zeros(vocab,1),None,
                        torch.tensor([vocab-1]),torch.ones(1),vocab_block=1)
    assert abs(float(loss)-math.log(vocab)) < 1e-11


def test_measured_validation_tangent_and_feedback_correction_are_dense_quadratic():
    model=nn.Linear(4,1).double()
    rows=data()
    opts=dict(parameters=["weight"],objective=regression,validation=rows,commit=True,
              backtrack=dict(initial_step=100.,shrink=.2,max_trials=9,armijo=.25))
    result=stream_step(model,rows,**opts)
    slope = result["validation_directional_derivative"]
    assert slope == pytest.approx(-result["gradient_norm"]**2,abs=1e-12)
    assert result["trials"][0]["valid"] is False
    last = result["trials"][-1]
    assert 0 < result["chosen_step"] == last["step"] < 100.
    assert last["validation"]["loss"] <= result["validation_before"] + .25*last["step"]*slope
    assert result["resources"]["validation_backward_calls"] == 2
    # The Taylor remainder along a line through a least-squares objective is exactly c * step².
    curvatures=[t["validation_taylor_residual"]/t["step"]**2 for t in result["trials"]]
    assert max(curvatures)-min(curvatures) < 1e-9


def test_observed_affine_and_changed_output_program_choose_their_actual_routes():
    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.unfamiliar = Backbone()
            self.emit = nn.Linear(5,13).double()
            self.change = False
        def forward(self,input_ids):
            result = self.emit(self.unfamiliar(input_ids)["hidden"])
            return {"logits":result.tanh() if self.change else result}
    m=Reader()
    row={"input_ids":[1,2,3,4]}
    req=dict(parameters=["unfamiliar.embed.weight"],train=[row],linear_readout={
        "discover":True,"vocab_block":3,"control":dict(row,max_abs_error=1e-12)})
    report=stream_request(m,req)
    assert report["readout_discovery"]["route"]=="tiled affine"
    candidate = report["readout_discovery"]["affine_paths"][0]
    assert candidate["backbone"] == "unfamiliar" and candidate["head"]=="emit" and candidate["hidden"]==["hidden"]
    assert report["resources"]["forward_calls"] == 4
    m.change=True
    actual = stream_request(m,req)
    assert actual["readout_discovery"]["route"]=="native logits" and actual["resources"]["forward_calls"]==2
    assert actual["train_loss"]==pytest.approx(stream_step(m,[row],parameters=req["parameters"])["train_loss"])


def test_declared_jsonl_content_identity_is_verified_without_writes(tmp_path):
    file=tmp_path/"data.jsonl"
    file.write_text(json.dumps({"input_ids":[1,2,3]})+"\n")
    m=Decoder()
    initial=m.classifier.weight.detach().clone()
    with pytest.raises(ValueError,match="SHA-256"):
        stream_request(m,dict(parameters=["classifier.weight"],train={"path":str(file),"sha256":"0"*64},
                              step_sizes=[.1],commit=True))
    assert torch.equal(initial,m.classifier.weight)


def test_native_fallback_preserves_observed_hook_and_nonstandard_score_address():
    class Nested(nn.Module):
        def __init__(self):
            super().__init__()
            self.reader = Backbone()
            self.head = nn.Linear(5,13).double()
        def forward(self,input_ids):
            scores = self.head(self.reader(input_ids)["hidden"])
            return {"research":(scores,)}
    m = Nested()
    row = {"input_ids":[1,2,3]}
    cfg = dict(discover=True,control=dict(row,max_abs_error=1e-13),
               output_path=["research",0],vocab_block=3)
    req = dict(parameters=["head.weight"],train=[row],linear_readout=cfg)
    assert stream_request(m,req)["readout_discovery"]["route"] == "tiled affine"
    with m.head.register_forward_hook(lambda module,args,z: 2*z):
        measured = stream_request(m,req)
        ids = torch.tensor([row["input_ids"]])
        native = m(ids)["research"][0][:,:-1].flatten(0,1)
        expected = torch.nn.functional.cross_entropy(native,ids[:,1:].flatten())
        assert measured["readout_discovery"]["route"] == "native logits"
        assert measured["train_loss"] == pytest.approx(float(expected.detach()),abs=1e-13)
        assert measured["resources"]["forward_calls"] == 2


def target_coordinate_squared_error(model, row, objective):
    x = torch.as_tensor(row["features"],dtype=model.weight.dtype,device=model.weight.device)
    weights = torch.as_tensor(row["weights"],dtype=x.dtype,device=x.device)
    targets = torch.as_tensor(row["targets"],dtype=x.dtype,device=x.device)
    output = model(x)[:,objective["coordinate"]]
    return ((output-targets).square()*weights).sum(), weights.sum()


def test_worker_loads_installed_differentiable_tensor_objective(tmp_path,monkeypatch):
    from atlas_runtime import adapters, extensions
    from atlas_runtime.adapters.base import Loaded
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"python"))
    from atlas_worker import Worker
    package = tmp_path/"tensor_study-1.dist-info"
    package.mkdir()
    (package/"METADATA").write_text("Name: tensor-study\nVersion: 1\n",encoding="utf8")
    (package/"entry_points.txt").write_text(
        f"[atlas.training_objectives]\ncoordinate = {__name__}:target_coordinate_squared_error\n",encoding="utf8")
    monkeypatch.syspath_prepend(str(tmp_path))
    extensions.installed.cache_clear()
    model = nn.Linear(2,2,bias=False).double()
    with torch.no_grad():
        model.weight.zero_()
    loaded = Loaded(model,manifest={"n_params":4})
    invalidations = []
    region = SimpleNamespace(graph=object(),versions=(0,),counted=invalidations.append)
    engine = SimpleNamespace(regions={"":region},active={"test"},suspended=False)
    loaded.graph_execution = engine
    suspension = []
    handle = model.register_forward_pre_hook(lambda *args:suspension.append(engine.suspended))
    monkeypatch.setattr(adapters,"load",lambda spec,device:loaded)
    worker = Worker(SimpleNamespace(device="cpu"))
    try:
        req = dict(op="stream_training",model="tensor-study",parameters=["weight"],step_sizes=[.1],commit=True,
                   train=[{"features":[[1,0],[0,1]],"targets":[3.,2.],"weights":[.5,1.5]}],
                   objective={"kind":"coordinate","coordinate":1})
        complete = worker.handle(json.loads(json.dumps(req)))[0]["done"]
        result = complete["output"]["value"]
        assert complete["n_forward"] == 1 and worker.load_counts["loads"] == 1 and worker.resident() == ["tensor-study"]
        assert result["training_objective"]["kind"] == "coordinate" and result["committed"]
        assert suspension == [True] and engine.active == {"test"} and not engine.suspended
        assert region.graph is None and invalidations == ["weight_invalidations"]
        assert result["train_loss"] == 5.25 and result["train_mass"] == 2
        torch.testing.assert_close(model.weight,torch.tensor([[0.,0.],[.15,.3]],dtype=torch.float64))
        with pytest.raises(ValueError,match="choose one"):
            worker.handle(dict(req,linear_readout={}))
        with pytest.raises(NotImplementedError,match="no training objective"):
            worker.handle(dict(req,objective={"kind":"absent"}))
        assert worker.load_counts["loads"] == 1
    finally:
        handle.remove()
        worker.unload("tensor-study")
        extensions.installed.cache_clear()
