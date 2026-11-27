"""Use a shared-logit shift and a one-class edit as controls for multi-token prediction."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import torch

from examples.architecture_studies import specimens
from examples.study_architecture_surfaces import run_cli


def study(executable, out, seed=23):
    out.mkdir(parents=True, exist_ok=False)
    base = specimens(seed)["mtp"].eval()
    tokens = torch.tensor([[1, 3, 4, 7, 2]])
    alternative = tokens.roll(1, dims=1)
    selected_class = int(tokens[0, 3])
    delta = .5
    rules = [dict(name=str(h), offset=h, input_path=["symbols"], output_path=["offset_"+str(h)]) for h in (1,2,3)]
    settings = dict(inputs=[{"symbols":tokens.tolist()}, {"symbols":alternative.tolist()}], token_targets=rules)
    results, traces, hashes = {}, {}, {}
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        env = dict(os.environ, ATLAS_TMPDIR=temporary, TMPDIR=temporary, TEMP=temporary, TMP=temporary)
        for arm in ("original", "common", "one_class"):
            model = copy.deepcopy(base)
            with torch.no_grad():
                if arm == "common":
                    model.heads[-1].bias.add_(delta)
                if arm == "one_class":
                    model.heads[-1].bias[selected_class].add_(delta)
            path = out/(arm+".graph")
            torch.jit.script(model).save(str(path))
            r = run_cli(executable, path, arm, out/(arm+"-tasks"), settings, env)
            data = json.dumps(r, ensure_ascii=False, indent=2).encode("utf8")
            (out/(arm+".json")).write_bytes(data)
            hashes[arm] = hashlib.sha256(data).hexdigest()
            fit = r["experiment"]["specimen"]
            leaves = fit["readout"]["leaves"]
            assert [l["indices"] for l in leaves] == [list(range(4)),list(range(3)),list(range(2))]
            traces[arm] = {tuple(sorted(q["changed"])):q["observed"] for q in r["experiment"]["trials"] if "observed" in q}
            results[arm] = r["model_forward_calls"]
    common = sorted(set.intersection(*(set(t) for t in traces.values())))
    assert () in common
    errors = {"common":[], "one_class":[]}
    ranges = {arm:[[],[],[]] for arm in errors}
    reference = {}
    for active in common:
        ids = tokens.clone()
        for key in active:
            i = int(key.rsplit("[",1)[1][:-1])
            ids[0,i] = alternative[0,i]
        with torch.inference_mode():
            logits = base(ids)["offset_3"]
            pk = logits.double().softmax(-1)[0,:2,selected_class].tolist()
        predicted = [(delta if int(ids[0,i+3])==selected_class else 0.)-math.log1p(p*math.expm1(delta)) for i,p in enumerate(pk)]
        for arm in ranges:
            measured = [b-a for a,b in zip(traces["original"][active], traces[arm][active], strict=True)]
            for bag, values in zip(ranges[arm], (measured[:4],measured[4:7],measured[7:])):
                bag.extend(values)
            expected = [0.]*7 + (predicted if arm=="one_class" else [0.,0.])
            errors[arm].append(max(abs(x-y) for x,y in zip(measured, expected,strict=True)))
            if not active:
                reference[arm]=measured[7:]
    assert max(max(v) for v in errors.values()) < 1e-6
    assert reference["one_class"][0] > 0 > reference["one_class"][1]
    report = dict(seed=seed, device="cpu", reference_tokens=tokens.tolist(), edited_head=3, edited_class=selected_class,
                  bias_change=delta, common_distinct_inputs=len(common), forwards=results,
                  delta_log_probability_ranges={a:[[min(v),max(v)] for v in h] for a,h in ranges.items()},
                  third_head_reference_delta_log_probability=reference,
                  max_abs_error_vs_analytic={a:max(v) for a,v in errors.items()},raw_sha256=hashes)
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--seed",type=int,default=23)
    args=parser.parse_args()
    study(args.atlas.resolve(),args.out.resolve(),args.seed)
