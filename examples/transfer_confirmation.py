"""Bind one selected physical candidate to a predeclared protocol, then prepare an Atlas audit."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, obj):
    data=(json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError("a different decision is already frozen at "+str(path))
    else:
        with path.open("xb") as f:
            f.write(data)


def prepare(root, checkpoint, original, candidate, selection_record):
    root=root.resolve()
    protocol=read(root/"protocol.json")
    choice=read(candidate)
    old=read(original)
    arms={"old":dict(axes=old["axes"],candidate_point=old["candidate"],
                     expected_base_digest=old["base_model_digest"],expected_candidate_sha256=old["candidate_edits_sha256"]),
          "selected":{k:choice[k] for k in ("axes","candidate_point","expected_base_digest","expected_candidate_sha256")}}
    if not choice["axes"] or any(arm["expected_base_digest"] != old["base_model_digest"] for arm in arms.values()):
        raise ValueError("audited interventions must share the registered physical parent")
    freeze(root/"candidate-lock.json",dict(protocol_sha256=sha(root/"protocol.json"),arms=arms,
           selection_sha256=sha(selection_record),candidate_source_sha256=sha(candidate),original_sha256=sha(original)))
    make_task(root,checkpoint,protocol,arms,[*protocol["criterion"]["primary"],"other_file"],
              "old","transfer-confirmation",root/"audit-task.json")


def make_task(root, checkpoint, protocol, arms, audit_panels, reference_arm, task_id, output):
    criterion=protocol["criterion"]
    groups=list(protocol["positions"])
    weights={g:1/len(groups) for g in groups}
    directory=output.parent/"audit-requests"
    directory.mkdir(exist_ok=True)
    steps=[dict(id="open",request=dict(op="live",action="open",session="transfer-confirmation",
                model=str(checkpoint.resolve()),input_ids=[0],fingerprint_chunk_bytes=262144))]
    bindings={}
    outputs={}
    for name in audit_panels:
        source=protocol["panels"][name]
        path=root/source["path"]
        if sha(path)!=source["sha256"]:
            raise ValueError("audit input differs from the frozen logical rows")
        by_group={g:[] for g in groups}
        document_set=set(source["documents"])
        for line in path.read_bytes().splitlines():
            item=json.loads(line)
            if item["document"] not in document_set:
                raise ValueError("unregistered document in audit")
            by_group[item["group"]].append(item)
        files={}
        for group,rows in by_group.items():
            if {r["document"] for r in rows}!=document_set or len(rows)!=len(document_set):
                raise ValueError("incomplete registered document-group matrix")
            filepath=directory/(name+"-"+group+".jsonl")
            data=b"".join((json.dumps(row,sort_keys=True,separators=(",",":"))+"\n").encode() for row in rows)
            filepath.write_bytes(data)
            files[group]={"path":str(filepath)}
        for arm, direction in arms.items():
            key=arm+"_"+name
            study=dict(method="paired_shift",groups=files,prior=weights,radii_nats=[0.],tile_elements=64,
                       vocab_chunk=8192,block_key="document",expected_weight_chain=direction["expected_base_digest"],**direction)
            steps.append(dict(id=key,request=dict(op="live",action="research",study=study)))
            outputs[key]=dict(step=key,pointer="/live/research")
            bindings["/arms/"+arm+"/"+name]=dict(step=key,pointer="/live/research/block_changes")
    steps.append(dict(id="close",request=dict(op="live",action="close")))
    steps.append(dict(id="confirmation",request=dict(op="transfer_evaluation",arms={k:{} for k in arms},
           primary=criterion["primary"],group_weights=weights,reference_arm=reference_arm, draws=criterion["bootstrap_draws"],
           level=criterion["bootstrap_level"],seed=criterion["bootstrap_seed"]),bindings=bindings))
    outputs["confirmation"]=dict(step="confirmation",pointer="/output/value")
    program=dict(op="compute_sequence",steps=steps,outputs=outputs,preload_limit=1,projection_storage="disk")
    task=dict(id=task_id,goal="核验事前冻结的参数方向在独立参考文本上的迁移",
              budget=1,steps=[dict(kind="worker",id="study",options={"device":"cpu"},request=program)])
    freeze(output,task)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("directory","checkpoint","old_freeze","candidate","selection_record"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    prepare(a.directory,a.checkpoint,a.old_freeze,a.candidate,a.selection_record)
