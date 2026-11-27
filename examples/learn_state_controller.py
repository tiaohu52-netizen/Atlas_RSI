"""Extract causal state responses from development documents and prepare a recursive policy search."""
import argparse
import hashlib
import json
from pathlib import Path


def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def prepare(root,panels,checkpoint,edit_path):
    """Convert the previous three-location development panels into complete observed prefixes."""
    root.mkdir(parents=True,exist_ok=True)
    edit=json.loads(edit_path.read_bytes())
    identity=("expected_base_digest","expected_weight_chain","expected_candidate_sha256","axes","candidate_point")
    for name in ("fit","selection"):
        docs={}
        for line in (panels/(name+".jsonl")).read_bytes().splitlines():
            row=json.loads(line)
            tokens=row["tokens"] if "tokens" in row else row["prefix"]+[row["target"]]
            key=row["document"]
            if key in docs:
                old=docs[key];n=min(len(tokens),len(old))
                if old[:n]!=tokens[:n]:raise ValueError("inconsistent prefix observations in one document")
                if len(old)>=len(tokens):continue
            docs[key]=tokens
        target=root/(name+".jsonl")
        raw=b"".join((json.dumps(dict(document=k,tokens=v),separators=(",",":"))+"\n").encode() for k,v in docs.items())
        target.write_bytes(raw)
        write(root/(name+"-request.json"),dict(op="state_response_bank",model=str(checkpoint.resolve()),
              edit={k:edit[k] for k in identity},documents=dict(path=str(target.resolve()),sha256=hashlib.sha256(raw).hexdigest()),
              amplitudes=[0.,.25,.5,1.],sequence_block=64,vocab_block=4096,tile_elements=512,
              fingerprint_chunk_bytes=262144,control_sequences=[[12,8,21,13,7,9],[231,29,85,14,45]],
              control_max_abs_nll_error=.00015,control_max_abs_feature_error=.0003,bank_path=str((root/(name+".npz")).resolve())))


def configure(root):
    def bank(name):
        p=root/(name+".npz")
        return {"path":str(p.resolve()),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
    base=["hidden","output","parameter","trajectory"]
    req=dict(op="state_policy_fit",fit=bank("fit"),selection=bank("selection"),families={
             "all":base, "no_history":base[:-1], "no_parameter":["hidden","output","trajectory"],
             "no_hidden":["parameter","output"],"output_only":["output"],"trajectory_only":["trajectory"],
             "parameter_only":["parameter"],"hidden_only":["hidden"]},
             objectives=["risk","regression"],depths=[2,4,6],minimum_rows=[72,160],minimum_documents=14,
             challenge_documents=192,se_multiple=1.96,folds=4,seed=67103,anchor_states=18,
             per_family=4,shortlist=32,recursion={"depth":3,"trials":35,"virtual_trials":6,"seed":83723})
    write(root/"learn-request.json",req)


def extract(root):
    rows=[json.loads(x) for x in (root/"learn.ndjson").read_bytes().splitlines() if x]
    report=rows[-1]["done"]["output"]["value"]
    write(root/"learn.json",report)
    write(root/"frozen.json",{k:report[k] for k in ("policy","ablations","selected","selected_metrics","ablation_ids",
                                "fit_bank_sha256","selection_bank_sha256","candidates","challenge_observed")})
    print(report["selected"],report["selected_metrics"],report["candidates"],report["recursion"]["virtual_calls"])


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("action",choices=["prepare","configure","extract"]);a.add_argument("root",type=Path)
    for name in ("panels","checkpoint","edit"):a.add_argument("--"+name,type=Path)
    s=a.parse_args()
    if s.action=="prepare":
        if not all((s.panels,s.checkpoint,s.edit)):a.error("prepare requires --panels, --checkpoint and --edit")
        prepare(s.root,s.panels,s.checkpoint,s.edit)
    else:
        (configure if s.action=="configure" else extract)(s.root)
