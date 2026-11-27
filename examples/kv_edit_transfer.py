"""Freeze document selection before incremental execution, then compare the four paired arms."""
import argparse
import json
import math
from pathlib import Path

from atlas_runtime.state_material_audit import stratified
from atlas_runtime.state_response_bank import checksum


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


def prepare(prior, out, name, count):
    audit=prior/"audit"/name
    bank=read(audit/"bank-task.json")["steps"][0]["request"]
    evaluation=read(audit/"primary-task.json")["steps"][0]["request"]
    selected={}
    for path in sorted((prior/"panels").glob("*.jsonl")):
        docs=sorted(json.loads(line)["document"] for line in path.read_bytes().splitlines())
        if count<2 or len(docs)<count:
            raise ValueError("need at least two documents per material and sufficient material")
        selected[path.stem]=docs[:count]
    if not selected:
        raise ValueError("no material panels")
    config=dict(selected=selected,selection="first identifiers in lexical order, within material",
                bootstrap=evaluation["bootstrap"],material_weights=evaluation["material_weights"])
    req={k:bank[k] for k in ("model","fingerprint_chunk_bytes","tile_elements","vocab_block","edit","documents")}
    req.update(policy=evaluation["policy"]["policy"],bank=evaluation["bank"],
               selected_documents=sum(selected.values(),[]),cache_sample_fractions=[0.,.25,.5,.75,1.],
               include_token_losses=True,op="kv_edit_transfer")
    out.mkdir(parents=True, exist_ok=True)
    for file,data in [("protocol.json",config),("request.json",req)]:
        destination=out/file
        if destination.exists() and read(destination)!=data:
            raise ValueError(f"study already frozen with different {file}")
        write(destination,data)


def summarize(root):
    from atlas_runtime.cooperative_lineage import digest
    summary={}
    protocols=([root/"protocol.json"] if (root/"protocol.json").is_file()
               else sorted(root.glob("*/protocol.json")))
    if not protocols:
        raise ValueError("no frozen study below the supplied root")
    for protocol in protocols:
        output=protocol.with_name("worker.ndjson")
        with output.open(encoding="utf-8-sig") as lines:
            rows=[json.loads(l) for l in lines if l.strip()]
        result=next(x["done"]["output"]["value"] for x in rows if "done" in x)
        config=read(protocol)
        request=read(output.parent/"request.json")
        if (result["parent_sha256"]!=request["edit"]["expected_base_digest"]
                or result["edit_sha256"]!=request["edit"]["expected_candidate_sha256"]
                or result["policy_sha256"]!=digest(request["policy"])
                or result["bank_sha256"]!=request["bank"]["sha256"]
                or result["panel_sha256"]!=request["documents"]["sha256"]
                or not result["parent_restored"] or result["emitted_tokens"]!=0):
            raise ValueError("unexpected study identity, restoration or token source")
        docs={x["document"]:x for x in result["documents"]}
        materials=config["selected"]
        if set(docs)!=set(sum(materials.values(),[])) or len(docs)!=len(result["documents"]):
            raise ValueError("measured panel differs from the frozen selection")
        for row in docs.values():
            arms=row["nll"]
            n=row["targets"]
            for metric,x,y in (("deployment","edit_reset","parent"),("physical_matched","edit_reset","parent_reset"),
                               ("reset_only","parent_reset","parent"),("uninterrupted_trial","edit_reuse","parent")):
                if len(arms[x])!=n or len(arms[y])!=n:
                    raise ValueError("missing a paired token readout")
                recalculated=math.fsum(a-b for a,b in zip(arms[x],arms[y],strict=True))/n
                if not math.isclose(recalculated,row["mean_delta_nll"][metric],abs_tol=1e-12,rel_tol=1e-10):
                    raise ValueError("document effect does not reproduce from measured token losses")
        metric_names=next(iter(docs.values()))["mean_delta_nll"]
        contrasts={}
        per={}
        for metric in metric_names:
            vals={m:[docs[k]["mean_delta_nll"][metric] for k in keys] for m,keys in materials.items()}
            contrasts[metric]=stratified(vals,config["material_weights"],config["bootstrap"])
            for m,values in vals.items():
                per.setdefault(m,{})[metric]=sum(values)/len(values)
        def compare(a,b):
            checks=state=full=0
            sample=None
            for k,record in docs.items():
                left=record["executions"][a]["samples"]
                right=record["executions"][b]["samples"]
                for i,x in left.items():
                    checks+=1
                    if (x["cache"],x["structure"])==(right[i]["cache"],right[i]["structure"]):state+=1
                    elif sample is None:sample=dict(document=k,index=i,left=x,right=right[i])
                    full+=x["logits"]==right[i]["logits"]
            return dict(checks=checks,equal_observed_cache=state,equal_full_logits=full,first_cache_difference=sample)
        work={}
        for arm in next(iter(docs.values()))["executions"]:
            rows=[d["executions"][arm] for d in docs.values()]
            work[arm]=dict(forwards=sum(x["forwards"] for x in rows),
                           prefill=sum(x["modes"].get("prefill",0) for x in rows),
                           decode=sum(x["modes"].get("decode",0) for x in rows),
                           measured_seconds=sum(x["seconds"] for x in rows))
        by_doc={k:d["mean_delta_nll"] for k,d in docs.items()}
        sign_flips={k:sum(d["deployment"]*d[k]<0 for d in by_doc.values())
                    for k in ("physical_matched","fixed_shape")}
        summary[output.parent.name]=dict(contrasts=contrasts,material_means=per,documents=len(docs),
            targets=sum(d["targets"] for d in docs.values()),events=sum(d["executions"]["edit_reset"]["switches"] for d in docs.values()),
            executions=work,document_means=by_doc,opposite_sign_to_deployment=sign_flips,
            maximum_token_decomposition_error=max(d["max_decomposition_error"] for d in docs.values()),
            same_reset_cache=compare("parent_reset","edit_reset"),uninterrupted_cache=compare("parent","edit_reuse"),
            parent_sha256=result["parent_sha256"],candidate_sha256=result["edit_sha256"],policy_sha256=result["policy_sha256"],
            sampled_documents=config["selected"],bank_sha256=result["bank_sha256"],emitted_tokens=result["emitted_tokens"],
            protocol_sha256=checksum(output.parent/"protocol.json"),request_sha256=checksum(output.parent/"request.json"),
            result_sha256=checksum(output))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="verb",required=True)
    f=sub.add_parser("prepare")
    f.add_argument("prior",type=Path)
    f.add_argument("out",type=Path)
    f.add_argument("name")
    f.add_argument("--count",type=int,required=True)
    s=sub.add_parser("summarize")
    s.add_argument("root",type=Path)
    s.add_argument("output",type=Path)
    a=p.parse_args()
    if a.verb=="prepare":prepare(a.prior,a.out,a.name,a.count)
    else:write(a.output,summarize(a.root))
