"""Compare a full pretrained decoder with its fixed-shape numerical graph under identical weight substitutions."""
import argparse
import hashlib
import json
from pathlib import Path

from examples.transfer_confirmation import freeze


def prepare(root, checkpoint, prior_freeze, candidate=None, label=None):
    import torch
    from transformers import AutoModelForCausalLM
    import onnx

    class Wrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.net=model

        def forward(self, tokens):
            n=tokens.size(1)
            # This specimen declares a causal mask explicitly. The model comparison uses its native mask.
            upper=torch.ones((n,n),dtype=torch.bool).triu(1)
            mask=torch.zeros((1,1,n,n),dtype=torch.float32).masked_fill(upper,torch.finfo(torch.float32).min)
            return self.net(input_ids=tokens,attention_mask=mask,use_cache=False,return_dict=False)[0]
    root=root.resolve()
    directory=root/"graph"
    directory.mkdir(exist_ok=True)
    path=directory/"model.onnx"
    cases=[]
    for raw in (root/"panels"/"fit.jsonl").read_bytes().splitlines():
        row=json.loads(raw)
        if row["group"]=="opening" and row["prefix"] not in [x["inputs"]["input_ids"][0] for x in cases]:
            cases.append(dict(id=row["document"],inputs={"input_ids":[row["prefix"]]}))
        if len(cases)==8:
            break
    if not path.exists():
        model=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True).eval()
        with torch.no_grad():
            torch.onnx.export(Wrapper(model).eval(),(torch.tensor(cases[0]["inputs"]["input_ids"]),),str(path),
                              input_names=["tokens"],output_names=["scores"],opset_version=17,
                              do_constant_folding=False,dynamo=False)
    onnx.checker.check_model(str(path))
    previous=json.loads(prior_freeze.read_bytes())
    target=json.loads(candidate.read_bytes()) if candidate else previous
    axes=target["axes"]
    point=target["candidate_point"] if candidate else previous["candidate"]
    ports={p.name for p in onnx.load(str(path),load_external_data=False).graph.initializer}
    bindings={a["parameter"]:"net."+a["parameter"] for a in axes}
    if any(port not in ports for port in bindings.values()):
        model=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True).eval()
        names=dict(model.named_parameters(remove_duplicate=False))
        for n,port in list(bindings.items()):
            if port not in ports:
                alternatives=["net."+s for s,p in names.items() if p is names[n] and "net."+s in ports]
                if len(alternatives)!=1:
                    raise ValueError("no unique traced port for tied parameter "+n)
                bindings[n]=alternatives[0]
    request=dict(op="graph_correspondence",model=str(checkpoint.resolve()),graph=str(path),
        expected_graph_sha256="sha256:"+hashlib.sha256(path.read_bytes()).hexdigest(),
        expected_base_digest=previous["base_model_digest"],axes=axes,parameter_map=bindings,
        points={"observed":point,"opposite":[-v for v in point]},
        expected_edits_sha256={"observed":target["expected_candidate_sha256"] if candidate else previous["candidate_edits_sha256"]},
        cases=cases,input_map={"input_ids":"tokens"},output_path=["logits"],graph_output="scores",
        kwargs=dict(use_cache=False),output_tolerance=.0002,effect_tolerance=.0003,tile_elements=8192)
    suffix=label or ("selected" if candidate else "full")
    if not suffix.isidentifier():
        raise ValueError("supply an identifier as the run label")
    key=suffix+"-checkpoint-graph"
    freeze(directory/(suffix+"-task.json" if suffix!="full" else "task.json"),dict(id=key,goal="核对完整预训练模型与数值图的干预响应",
        budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=request)]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("directory","checkpoint","prior_freeze"):
        p.add_argument(arg,type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--label")
    a=p.parse_args()
    prepare(a.directory,a.checkpoint,a.prior_freeze,a.candidate,a.label)
