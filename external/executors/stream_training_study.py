"""Run independent dense and streamed first-order updates on one local causal checkpoint per arm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf8")


def _memory():
    from examples.process_peak import peak_working_set_bytes

    return dict(process_peak_rss_bytes=peak_working_set_bytes())


def _prepare_rows(panel, sources):
    rows = []
    for entry in json.loads(panel.read_bytes()):
        for q in entry["queries"]:
            if q["source"] in sources:
                prefix, suffix = entry["prefix"], q["tokens"]
                rows.append(dict(input_ids=prefix+suffix, labels=[-100]*len(prefix)+suffix,
                                 source=q["source"], document=entry["id"], weight=sources[q["source"]]))
    if not rows:
        raise ValueError("panel has no selected observations")
    return rows


def _stack(rows):
    length = max(len(row["input_ids"]) for row in rows)
    ids, labels, weights, masks = [], [], [], []
    for row in rows:
        n = len(row["input_ids"])
        ids.append(row["input_ids"]+[0]*(length-n))
        labels.append(row["labels"]+[-100]*(length-n))
        weights.append([row["weight"]]*n+[0.]*(length-n))
        masks.append([1]*n+[0]*(length-n))
    return dict(input_ids=ids, labels=labels, weights=weights, attention_mask=masks)


def _arm(folder, name):
    import torch
    from atlas_runtime import adapters
    from atlas_runtime.model_identity import state_sha256
    from atlas_runtime.stream_training import causal_objective, stream_request

    req = json.loads((folder/"request.json").read_bytes())
    torch.set_num_threads(1)
    model = adapters.load(req["model"],device="cpu").model.eval()
    train = list(map(json.loads,(folder/"train.jsonl").read_text(encoding="utf8").splitlines()))
    audit = list(map(json.loads,(folder/"audit.jsonl").read_text(encoding="utf8").splitlines()))
    def scored(rows):
        sums = {}
        with torch.no_grad():
            for row in rows:
                value, mass = causal_objective(model,row)
                item = sums.setdefault(row["source"],[0.,0.])
                item[0] += float(value)
                item[1] += mass
        return {k:v/m for k,(v,m) in sums.items()}
    before = state_sha256(model,1<<20)
    baseline = scored(audit)
    sampled = [_memory()]
    if name == "dense":
        req.pop("linear_readout")
        req["train"] = [_stack(train)]
    result = stream_request(model,req,on_event=lambda _: sampled.append(_memory()))
    after = scored(audit)
    sampled.append(_memory())
    parameter = model.get_parameter(req["parameters"][0])
    reading = dict(method=name, update=result, audit_before=baseline, audit_after=after,
                   selected_parameter_values=parameter.detach().flatten().tolist(),
                   initial_state=before, final_state=state_sha256(model,1<<20), model_loads=1,
                   rss_before_step=sampled[0], rss_after_step=sampled[-1],
                   peak_process_rss_bytes=max(x["process_peak_rss_bytes"] for x in sampled),
                   audit_forwards=2*len(audit), device="cpu", torch=str(torch.__version__))
    _write(folder/(name+".json"),reading)


def prepare(folder, checkpoint, panel_root, parameter, backbone, head, hidden, block, rates):
    folder.mkdir(parents=True,exist_ok=False)
    files = {}
    by_name = {"train":"fit", "validation":"audit", "audit":"longer"}
    for name, source in by_name.items():
        path = panel_root/(source+"-inputs.json")
        rows = _prepare_rows(path, {"continuation":1., "prefix_echo":.25})
        dest = folder/(name+".jsonl")
        dest.write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf8")
        files[name] = dict(sequences=len(rows), path=dest.name, sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                           source_panel_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    first = json.loads((folder/"train.jsonl").read_text(encoding="utf8").splitlines()[0])["input_ids"]
    req = dict(op="stream_training", model=str(checkpoint.resolve()), parameters=[parameter],
               train=dict(path=str((folder/"train.jsonl").resolve()),sha256=files["train"]["sha256"]),
               validation=dict(path=str((folder/"validation.jsonl").resolve()),sha256=files["validation"]["sha256"]),
               linear_readout=dict(backbone=backbone, head=head, hidden=hidden, vocab_block=block,
                                   control=dict(input_ids=first[:4], max_abs_error=.001)), step_sizes=rates, commit=True)
    _write(folder/"request.json",req)
    _write(folder/"sources.json",files)


def summarize(folder):
    dense,stream=[json.loads((folder/(name+".json")).read_bytes()) for name in ("dense","stream")]
    if dense["initial_state"] != stream["initial_state"]:
        raise ValueError("the two measured methods loaded different checkpoints")
    a,b=dense["update"],stream["update"]
    return dict(checkpoint_state_sha256=dense["initial_state"],sources=json.loads((folder/"sources.json").read_bytes()),
                dense={k:v for k,v in dense.items() if k not in ("selected_parameter_values","initial_state")},
                stream={k:v for k,v in stream.items() if k not in ("selected_parameter_values","initial_state")},
                comparison=dict(selected_parameter_max_abs=max(abs(p-q) for p,q in zip(
                    dense["selected_parameter_values"],stream["selected_parameter_values"],strict=True)),
                    training_loss_abs=abs(a["train_loss"]-b["train_loss"]),
                    gradient_norm_abs=abs(a["gradient_norm"]-b["gradient_norm"]),
                    same_selected_step=a["chosen_step"]==b["chosen_step"],
                    peak_rss_difference_bytes=dense["peak_process_rss_bytes"]-stream["peak_process_rss_bytes"]),
                scope="CPU weighted teacher-forced SGD, one model load per isolated arm; process peak includes interpreter, model and backend; saved-tensor bytes are measured separately")


def native_correction(folder, atlas):
    req=json.loads((folder/"request.json").read_bytes())
    req.pop("step_sizes")
    req["linear_readout"] = dict(discover=True, vocab_block=req["linear_readout"]["vocab_block"],
                                 control=req["linear_readout"]["control"])
    req["backtrack"]=dict(initial_step=100.,shrink=.1,max_trials=6,armijo=.1)
    request=folder/"backtrack-request.json"
    _write(request,req)
    output=subprocess.run([str(atlas),"worker","--device","cpu","--request-file",str(request.resolve())],
                          capture_output=True,encoding="utf8",timeout=900)
    (folder/"native.ndjson").write_text(output.stdout,encoding="utf8")
    frames = [json.loads(line) for line in output.stdout.splitlines() if line.strip()]
    if output.returncode or any("error" in f for f in frames):
        raise RuntimeError((output.stderr+str([f for f in frames if "error" in f]))[-1500:])
    done=next(f["done"] for f in frames if "done" in f)
    result=done["output"]["value"]
    if done["n_forward"]!=result["resources"]["forward_calls"]:
        raise ValueError("Worker and objective disagree on forward count")
    result["native_observation_events"] = sum(1 for f in frames if "observe" in f)
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--panel-root",type=Path)
    p.add_argument("--parameter")
    p.add_argument("--backbone")
    p.add_argument("--head")
    p.add_argument("--hidden",nargs="+")
    p.add_argument("--block",type=int,default=512)
    p.add_argument("--steps",nargs="+",type=float,default=[100.,1.,.1,.01])
    p.add_argument("--arm",choices=("dense","stream"))
    p.add_argument("--atlas",type=Path)
    args=p.parse_args()
    if args.arm:
        _arm(args.folder,args.arm)
    else:
        if any(v is None for v in (args.checkpoint,args.panel_root,args.parameter,args.backbone,args.head,args.hidden)):
            p.error("select the checkpoint, source panel, parameter, backbone, output head and hidden path")
        prepare(args.folder,args.checkpoint,args.panel_root,args.parameter,args.backbone,args.head,args.hidden,
                args.block,args.steps)
        for arm in ("dense","stream"):
            subprocess.run([sys.executable,"-B","-m",__spec__.name,str(args.folder),"--arm",arm],
                           check=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"))
        result=summarize(args.folder)
        if args.atlas:
            result["native_backtrack"]=native_correction(args.folder,args.atlas)
        _write(args.folder/"summary.json",result)
