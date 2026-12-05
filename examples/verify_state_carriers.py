"""Independently reassemble material effects from frozen action probabilities and verify counterfactual controls."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from atlas_runtime.state_control import actions
from examples.state_materials import MODELS
from examples.transfer_confirmation import read,sha


def verify(root, policy_path, include_transport):
    root=root.resolve()
    protocol=read(root/"protocol.json");lock=read(root/"controller-lock.json")
    package=read(policy_path);policy=package["policy"]
    if sha(root/"protocol.json")!=lock["protocol_sha256"] or sha(policy_path)!=lock["policy_file_sha256"]:
        raise ValueError("different protocol or source policy")
    identifiers=set()
    material_files={}
    for kind,group in protocol["panels"].items():
        path=root/group["path"]
        assert sha(path)==group["sha256"]
        rows=[json.loads(raw) for raw in path.read_bytes().splitlines()]
        ids=[r["document"] for r in rows]
        assert ids==group["ids"] and not identifiers.intersection(ids)
        identifiers.update(ids)
        material_files[kind]=dict(utf8_bytes=sum(len(r["text"].encode()) for r in rows),documents=len(rows),
                                  sha256=group["sha256"])
    models={}
    for key in MODELS:
        directory=root/"audit"/key
        bank_report=read(directory/"bank.json")
        bank=Path(bank_report["bank"]["path"])
        assert sha(bank)==bank_report["bank"]["sha256"]
        bound=lock["direction_and_input"][key]
        inv=read(root/"tokens"/key/"inventory.json")
        assert sha(root/"tokens"/key/"documents.jsonl")==inv["panel_sha256"]==bound["input_sha256"]
        with np.load(bank,allow_pickle=False) as data:
            names=data["feature_names"].tolist();ids=data["document_ids"].tolist();levels=data["amplitudes"].tolist()
            assert set(ids)==identifiers
            assert data["parent_sha256"].item()==bound["model_sha256"] and data["edit_sha256"].item()==bound["edit_sha256"]
            assert data["panel_sha256"].item()==bound["input_sha256"]
            x=data["features"];loss=data["losses"]; offsets=data["offsets"]
            decisions=actions(policy,names,x)
            indices=np.asarray([levels.index(a) for a in decisions])
            change=loss[np.arange(len(indices)),indices]-loss[:,levels.index(0.)]
        assert bank_report["parent_restored"] and bank_report["resources"]["load_counts"]["loads"]==1
        report_path=directory/"primary.json"
        raw=read(report_path);by_mat={}
        replay=directory/"primary-replay.json"
        if replay.exists():
            latest=read(replay)
            if latest["material_equal"]!=raw["material_equal"]:
                raise ValueError("primary estimates changed during replay")
            raw,report_path=latest,replay
        means=[]
        for kind,group in protocol["panels"].items():
            doc_means=[];total=0.;targets=0
            for doc in group["ids"]:
                i=ids.index(doc);a,b=offsets[i:i+2];v=change[a:b]
                doc_means.append(float(v.mean())); total+=float(v.sum());targets+=len(v)
            obs=raw["materials"][kind]
            estimate=obs["mean_summary"]["state"]
            assert math.isclose(float(np.mean(doc_means)),estimate["mean"],abs_tol=1e-12)
            assert sum(obs["actions"].values())==obs["targets"]==targets and targets==inv["materials"][kind]["targets"]
            assert math.isclose(total/targets,estimate["token_weighted"],abs_tol=1e-12)
            means.append(estimate["mean"])
            by_mat[kind]=dict(mean=estimate["mean"],interval=estimate["interval"],targets=targets,
                documents=obs["documents"],improved=estimate["improved_documents"],worse=estimate["worse_documents"],
                actions=obs["actions"],withdrawals=obs["withdrawals"],transitions=obs["transitions"],
                varying_lengths=obs["heterogeneous_prefix_lengths"],
                expected_bits_change_per_raw_byte=total/math.log(2)/material_files[kind]["utf8_bytes"],
                timing=obs["matched_position_comparisons"]["state_minus_permutation"],
                delay=obs["switch_controls"]["state_minus_delay_one_withdrawal"],full_on=obs["switch_controls"]["state_minus_full_on_same_boundaries"],
                sequential=dict(physical=obs["online"]["results"]["physical_delta"],counts=obs["online"]["counts"]))
        assert math.isclose(sum(means)/len(means),raw["material_equal"]["state"]["mean"],abs_tol=1e-12)
        models[key]=dict(direction=bound,resources=bank_report["resources"],controls=bank_report["controls"],
            material_equal=raw["material_equal"],materials=by_mat,physical_digests=bank_report["physical_digests"],
            raw_report_sha256=sha(report_path))
        if include_transport and key!="source":
            tr=read(directory/"transport.json")
            assert tr["panel_sha256"]==raw["panel_sha256"] and tr["edit_sha256"]==raw["edit_sha256"]
            models[key]["feature_transport"]=dict(material_equal=tr["material_equal"],
                materials={m:stats["mean_summary"]["state"] for m,stats in tr["materials"].items()},
                report_sha256=sha(directory/"transport.json"))
    return dict(controller_file_sha256=sha(policy_path),source=MODELS["source"],checkpoints=MODELS,
                materials=material_files,protocol_sha256=sha(root/"protocol.json"),
                bound=sha(root/"controller-lock.json"),models=models,
                units="paired NLL in natural units vs own physical parent; byte-normalized totals use full raw UTF-8 bytes with first token given")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("policy",type=Path);p.add_argument("evidence",type=Path)
    p.add_argument("--include-transport",action="store_true")
    args=p.parse_args()
    args.evidence.write_text(json.dumps(verify(args.root,args.policy,args.include_transport),indent=2,ensure_ascii=False)+"\n",encoding="utf8")
