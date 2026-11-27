"""Run matched cross-checkpoint and cross-collection tests on measured physical edit responses."""
import argparse
import json
from pathlib import Path

from examples.material_robust_study import run_worker
from examples.transfer_confirmation import freeze,read,sha


def view(root,model,material,old):
    base=(root.parent/"state-carriers-20261122") if old else root
    directory=base/"audit"/model
    receipt=read(directory/("bank.json" if old else "measured.json"))
    source_req=read(root/"audit"/model/"measured-request.json")
    axes=source_req["edit"]["axes"]
    # This experiment froze complete physical vocabulary rows. Verify row width
    # against model configuration rather than interpreting arbitrary axes as token IDs.
    config=read(Path(source_req["model"])/"config.json")
    width=config.get("hidden_size",config.get("n_embd"))
    if (not width or any(a["stop"]-a["start"]!=width or a["start"]%width for a in axes)
            or len(set(a["parameter"] for a in axes))!=1):
        raise ValueError("physical edit does not consist of complete output token rows")
    tokens=base/"tokens"/model/"documents.jsonl"
    binding=dict(path=str(tokens),sha256=sha(tokens))
    bound=dict(**receipt["bank"],parent_sha256=receipt["parent_sha256"],edit_sha256=receipt["direction_sha256"],panel_sha256=binding["sha256"])
    policies=read(root/"frozen.json")
    return dict(bank=bound,documents=read(base/"protocol.json")["panels"][material]["ids"],
                contrast=[policies["mean_only"],policies["policy"]],unit_readout_terms=True,
                target_rows=dict(tokens=binding,edit_sha256=bound["edit_sha256"],ids=[a["start"]//width for a in axes]))


def study(root):
    directory=root/"reversal";directory.mkdir(exist_ok=True)
    panels={};pairs={}
    for kind in ("code","story","poetry","manual"):
        for model in ("source","smol"):
            panels[f"{model}/new/{kind}"]=view(root,model,kind,False)
        pairs["source-to-smol/"+kind]=dict(panels=["source/new/"+kind,"smol/new/"+kind],paired_documents=True)
    for model in ("source","pythia","smol"):
        new=model+"/new/code"; previous=model+"/old/code"
        panels.setdefault(new,view(root,model,"code",False))
        panels[previous]=view(root,model,"code",True)
        pairs[model+"/old-to-new-code"]=dict(panels=[previous,new],paired_documents=False)
    pairs["pythia-to-smol/code"]=dict(panels=["pythia/new/code","smol/new/code"],paired_documents=True)
    report=run_worker(directory,"shift",dict(op="material_reversal",operation="study",panels=panels,comparisons=pairs,
                      bootstrap=dict(seed=812331,level=.95,draws=2048),minimum_documents=3))
    return report


def challenge(root):
    directory=root/"reversal"
    protocol=read(directory/"forecast-protocol.json")
    known=read(directory/"shift.json")["profiles"]
    measured=read(directory/"scipy-measured.json")
    req=view(root,"smol","code",False)
    token_path=directory/"scipy-tokens.jsonl"
    if sha(token_path)!=protocol["tokens_sha256"]:raise ValueError("new challenge token bytes changed")
    req["bank"]=dict(**measured["bank"],parent_sha256=measured["parent_sha256"],edit_sha256=measured["direction_sha256"],
                     panel_sha256=protocol["tokens_sha256"])
    req["documents"]=[json.loads(line)["document"] for line in token_path.read_bytes().splitlines()]
    del req["target_rows"],req["unit_readout_terms"]
    run_worker(directory,"scipy-forecast",dict(req,op="material_reversal",operation="forecast",
               minimum_documents=protocol["minimum_support_documents"],
               references={m:known[m+"/new/code"] for m in ("source","smol")}))
    prediction=directory/"scipy-forecast.json"
    run_worker(directory,"scipy-score",dict(req,op="material_reversal",operation="score",
               forecast=dict(path=str(prediction),sha256=sha(prediction)),bootstrap=protocol["interval"]))


def route_check(root,model):
    study=root/"reversal"; options=read(root/"audit"/model/"measured-request.json")
    panel=view(root,model,"code",False)
    req=dict(options,op="material_reversal",operation="routes",bank=panel["bank"],
             contrast=panel["contrast"],document_file=options["documents"],documents=panel["documents"],
             max_replay_error=options["control_max_abs_nll_error"])
    run_worker(study,"routes-"+model,req)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["study","challenge","routes"])
    parser.add_argument("root",type=Path)
    parser.add_argument("--model",choices=["source","pythia","smol"])
    args=parser.parse_args()
    if args.action=="routes":route_check(args.root.resolve(),args.model)
    else:(study if args.action=="study" else challenge)(args.root.resolve())
