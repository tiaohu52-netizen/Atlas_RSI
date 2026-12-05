"""Register a separate all-position audit of a pre-target, boundary-dependent weight program."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from examples.full_document_confirmation import preregister, task
from examples.transfer_confirmation import freeze, read, sha


def register(study, checkpoint, previous):
    directory=study/"conditional-confirmation"
    preregister(directory,checkpoint,previous,study,offset=17825792,count=256,seed=5263317,
                extra_sources=sorted((study/"full-document"/"source").glob("*.txt")))
    freeze(directory/"policy-protocol.json",dict(panel_sha256=sha(directory/"protocol.json"),
           information="policy receives only tokens strictly before the scored target; no target, group or document ID",
           primary="mean conditional-minus-parent all-token NLL per document, every document equally weighted",
           criterion="upper endpoint of the paired 95% document percentile interval below zero",
           secondary=["unconditional direction versus parent","number of eligible boundaries and documents",
                      "result after the first 64 positions","different exact hit prefixes"],
           interval=dict(level=.95,draws=8192,seed=869101)))


def bind(study, checkpoint, candidate, policy):
    directory=study/"conditional-confirmation"
    frozen=read(policy)
    if frozen["expected_candidate_sha256"]!=read(candidate)["expected_candidate_sha256"]:
        raise ValueError("policy and intervention must refer to the same frozen weight block receipts")
    freeze(directory/"policy-lock.json",dict(policy_source_sha256=sha(policy),protocol_sha256=sha(directory/"policy-protocol.json"),
           policy=frozen["policy"],candidate_sha256=sha(candidate),expected_candidate_sha256=frozen["expected_candidate_sha256"]))
    task(directory,checkpoint,candidate,task_id="conditional-full-text",per_position=True)


def summarize(study):
    from atlas_runtime.prefix_predicates import decisions
    directory=study/"conditional-confirmation"
    lock=read(directory/"policy-lock.json")
    protocol=read(directory/"protocol.json")
    secondary=read(directory/"policy-protocol.json")
    evidence=read(directory/"report.json")
    option=secondary["interval"]
    if (sha(directory/"policy-protocol.json")!=lock["protocol_sha256"] or sha(directory/"protocol.json")!=secondary["panel_sha256"] or
        lock["expected_candidate_sha256"]!=evidence["edits_sha256"] or protocol["document_file_sha256"]!=evidence["panel_sha256"]):
        raise ValueError("mismatched protocol, direction, or documents")
    docs=read_rows(directory/protocol["document_file"])
    data=evidence["position_losses"]
    if set(data)!=set(docs):
        raise ValueError("missing document response")
    rows=[]
    hits=set()
    for key,ids in docs.items():
        d=data[key]
        if d["first_target_position"]!=1 or len(d["delta_nll"])!=len(ids)-1:
            raise ValueError("incomplete document")
        all_values=d["delta_nll"]
        mask=list(decisions(lock["policy"],ids[:-1]))
        if len(mask)!=len(all_values):
            raise ValueError("prefix program must decide before every external target")
        for i,fired in enumerate(mask,1):
            if fired:
                hits.add(tuple(ids[:i]))
        active=np.where(mask,all_values,0.)
        stats=evidence["documents"][key]["all"]
        assert math.isclose(float(sum(all_values)),stats["paired_nll_sum"],abs_tol=1e-8)
        rows.append(dict(document=key,targets=len(mask),hits=sum(mask),uniform=math.fsum(all_values),
                    conditional=float(active.sum()),later_count=max(0,len(mask)-64),later_sum=float(active[64:].sum()),
                    later_hits=sum(mask[64:])))
    def report(field,count):
        values=np.array([r[field]/r[count] for r in rows if r[count]])
        rng=np.random.default_rng(option["seed"])
        boot=[values[rng.integers(len(values),size=len(values))].mean() for _ in range(option["draws"])]
        return dict(mean=float(values.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
                    token_weighted=math.fsum(r[field] for r in rows)/sum(r[count] for r in rows))
    q=dict(protocol_sha256=sha(directory/"policy-protocol.json"),policy_lock_sha256=sha(directory/"policy-lock.json"),
        native_report_sha256=sha(directory/"report.json"), documents=len(rows),targets=sum(r["targets"] for r in rows),
        hits=sum(r["hits"] for r in rows),documents_with_hits=sum(r["hits"]>0 for r in rows),unique_hit_prefixes=len(hits),
        later_hits=sum(r["later_hits"] for r in rows),conditional=report("conditional","targets"),
        always=report("uniform","targets"),later_conditional=report("later_sum","later_count"),
        causal_semantics="at each supplied prefix use the distribution of the selected fixed weights or the parent; replay prefix when switching")
    q["primary_pass"]=q["conditional"]["interval"][1]<0
    freeze(directory/"conditional-result.json",q)
    print(json.dumps(q,indent=2))


def read_rows(path):
    return {row["document"]:row["tokens"] for row in (json.loads(s) for s in path.read_bytes().splitlines())}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["register","bind","summarize"])
    parser.add_argument("study",type=Path)
    for key in ("checkpoint","previous","candidate","policy"):
        parser.add_argument("--"+key,type=Path)
    a=parser.parse_args()
    if a.phase=="register":
        register(a.study,a.checkpoint,a.previous)
    elif a.phase=="bind":
        bind(a.study,a.checkpoint,a.candidate,a.policy)
    else:
        summarize(a.study)
