"""Exercise model-only research through the native Agent and independently check its measurements."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import torch

from examples.architecture_studies import emit


def run_cli(executable, target, name, tasks, settings, env):
    def agent(*args):
        process = subprocess.run([str(executable),"agent",*map(str,args),"--root",str(tasks),"--json"],
                                 env=env, capture_output=True, text=True, encoding="utf8", timeout=180)
        if process.returncode:
            raise RuntimeError(process.stderr + process.stdout)
        return json.loads(process.stdout)
    if settings is None:
        agent("research","--model",target,"--id",name,"--trials","24","--device","cpu")
    else:
        request = tasks.parent/(name+".request.json")
        request.write_text(json.dumps(dict(model=str(target),id=name,trials=24,device="cpu",experiment=settings)))
        agent("research",request)
    deadline = time.monotonic()+240
    while time.monotonic() < deadline:
        attempts = agent("show",name)["steps"][0]["attempts"]
        if attempts and attempts[-1].get("ended_ms"):
            if attempts[-1]["status"] != "ready":
                raise RuntimeError(attempts[-1])
            result = agent("result",name,"explore","--value")
            return result.get("value",result)
        time.sleep(.4)
    raise TimeoutError(name)


def vector_at(module, reference, axes, row, leaves):
    def tensor(desc, fill):
        dtype=getattr(torch, desc["dtype"].split(".")[-1])
        if "values" in desc:
            return torch.tensor(desc["values"], dtype=dtype)
        value=torch.full(desc["shape"],fill,dtype=dtype)
        assert hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()==desc["sha256"]
        return value
    args = {k: tensor(d,0) for k, d in reference["inputs"].items()}
    levels = dict(zip(axes, row["levels"])) if "levels" in row else dict.fromkeys(row["changed"],1.)
    for label, level in levels.items():
        k, _, idx = label.rpartition("[")
        i = int(idx[:-1])
        flat = args[k].reshape(-1)
        alt = tensor(reference["alternatives"][k],1).view(-1)[i]
        flat[i] = torch.lerp(flat[i].double(), alt.double(), level) if 0 < level < 1 else (alt if level else flat[i])
    with torch.inference_mode():
        raw = module(**args)
    values = []
    for leaf in leaves:
        obj = raw
        for part in leaf["path"]:
            # A single ONNX output has a public graph name; the source MLP returns it directly.
            if isinstance(obj, dict):
                obj = obj[part]
            elif not torch.is_tensor(obj):
                obj = obj[part]
        values.extend(obj.reshape(-1)[leaf["indices"]].double().tolist())
    return values


def study(executable, out, seed, with_onnx):
    out.mkdir(parents=True, exist_ok=False)
    folder = out/"models"
    originals = emit(folder, seed, with_onnx=with_onnx)
    changed = copy.deepcopy(originals["mtp"])
    with torch.no_grad():
        changed.heads[-1].bias.add_(.25)
    torch.jit.script(changed).save(str(folder/"changed.artifact"))
    cases = [(k, folder/(k+".artifact"), m, None) for k,m in originals.items()]
    cases += [("last-head-edit",folder/"changed.artifact",changed,None),
              ("two-input-interaction",folder/"multimodal.artifact",originals["multimodal"],{"max_axes":2}),
              ("torch-export",folder/"portable.graph",originals["mlp"],None)]
    if with_onnx:
        cases.append(("onnx",folder/"exchange.graph",originals["mlp"],None))
        missing = out/"missing"
        missing.mkdir()
        shutil.copy2(folder/"exchange.graph",missing/"renamed")
        cases.append(("missing-external",missing/"renamed",None,None))
    report = dict(seed=seed,device="cpu",trials=24,torch=torch.__version__,cases={})
    traces = {}
    with tempfile.TemporaryDirectory(dir=out, prefix="scratch-") as temp:
        env = dict(os.environ, ATLAS_TMPDIR=temp, TMPDIR=temp, TMP=temp, TEMP=temp, PYTHONDONTWRITEBYTECODE="1")
        for key, path, original, settings in cases:
            # Give each arm an empty task root; cross-format agreements compare the same physical inputs.
            raw = run_cli(executable,path,key,out/(key+"-tasks"),settings,env)
            data = json.dumps(raw,ensure_ascii=False,indent=2).encode("utf8")
            (out/(key+".json")).write_bytes(data)
            summary = dict(adapter=raw["access"].get("adapter"), target=raw.get("observation_target"),calls=raw["model_forward_calls"],
                           raw_sha256=hashlib.sha256(data).hexdigest())
            report["cases"][key]=summary
            if original is None:
                assert raw.get("outcome") == "undetermined" and not summary["calls"]
                summary["missing_external_data"] = "coefficients.data" in raw["access"]["reason"]
                assert summary["missing_external_data"]
                continue
            x=raw["experiment"]
            fit=x["specimen"]
            rows=[*x["trials"],*x.get("interior_trials",()),*x.get("audit",{}).get("trials",())]
            leaves=fit["readout"]["leaves"]
            errors=[]
            for row in rows:
                if "observed" in row:
                    direct=vector_at(original,fit["reference"],fit["axes"],row,leaves)
                    errors.append(max(abs(a-b) for a,b in zip(direct,row["observed"],strict=True)))
            assert errors and max(errors)<1e-5 and summary["target"]=="model" and summary["calls"]<=24,(key,errors)
            summary.update(axes=fit["axes"], inputs=fit["reference"]["inputs"], input_source=fit["reference"]["source"],
                           leaves=leaves, direct_comparisons=len(errors), max_direct_error=max(errors),
                           storage=raw["model_declaration"].get("storage_dtypes"), external=raw["model_declaration"].get("external_files"),
                           frozen_audit=x.get("audit",{}).get("max_abs_error"), replay=raw.get("replay"))
            traces[key]={tuple(sorted(r["changed"])):r["observed"] for r in x["trials"] if "observed" in r}
            if key=="two-input-interaction":
                axes=sorted(fit["axes"])
                pos=next(leaf["offset"] for leaf in leaves if leaf["path"]==["joint"])
                v=traces[key]
                summary["joint_mixed_difference"] = v[tuple(axes)][pos]-v[(axes[0],)][pos]-v[(axes[1],)][pos]+v[()][pos]
                assert summary["joint_mixed_difference"]!=0
            print(key,summary["calls"],"forward calls,",len(errors),"direct comparisons",flush=True)
    base,alt=traces["mtp"],traces["last-head-edit"]
    matched=base.keys() & alt.keys()
    assert matched
    differences={}
    for leaf in report["cases"]["mtp"]["leaves"]:
        indices=range(leaf["offset"], leaf["offset"]+len(leaf["indices"]))
        deltas=[alt[k][i]-base[k][i] for k in matched for i in indices]
        differences[leaf["path"][0]]=[min(deltas),max(deltas)]
    assert list(differences.values())[:-1]==[[0.,0.]]*(len(differences)-1)
    assert all(abs(v-.25)<1e-6 for v in list(differences.values())[-1])
    report["head_edit"]=dict(matched_inputs=len(matched), delta_range_by_head=differences)
    arms=["mlp","torch-export"]+(["onnx"] if with_onnx else [])
    common=set.intersection(*(set(traces[a]) for a in arms))
    assert common
    report["equivalent_encodings"]=dict(matched_inputs=len(common), max_abs_error={a:max(
        abs(i-j) for k in common for i,j in zip(traces["mlp"][k],traces[a][k],strict=True)) for a in arms})
    (out/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--atlas", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--with-onnx", action="store_true")
    args=p.parse_args()
    study(args.atlas.resolve(), args.out.resolve(), args.seed, args.with_onnx)
