"""Bind the same frozen controller to model-native physical directions and independent raw-text panels."""
import argparse
from pathlib import Path

from examples.state_materials import MODELS
from examples.transfer_confirmation import freeze, read, sha


def prepare(root, work, policy_path):
    root,work=root.resolve(),work.resolve()
    protocol=read(root/"protocol.json")
    policy=read(policy_path)
    directions={"source":Path("fixtures/specimen_lab/evidence/transfer-direction-calibration.json"),
                "pythia":root/"mapping"/"pythia-edit.json","smol":root/"mapping"/"smollm-edit.json"}
    files={}
    for key,f in directions.items():
        ed=read(f)
        inv=root/"tokens"/key/"inventory.json"
        files[key]=dict(edit_sha256=ed["expected_candidate_sha256"],edit_file_sha256=sha(f),
                         model_sha256=ed["expected_base_digest"],input_sha256=read(inv)["panel_sha256"],
                         tokenizer_sha256=read(inv)["tokenizer_sha256"])
    freeze(root/"controller-lock.json",dict(protocol_sha256=sha(root/"protocol.json"),policy_file_sha256=sha(policy_path),
           direction_and_input=files,
           control="one source-trained state controller; no target audit losses or words for fitting",
           secondary="marginal observation scales separately calibrated on old unlabeled matched anchor texts; no primary candidate replacement"))
    for key,f in directions.items():
        directory=root/"audit"/key
        directory.mkdir(parents=True,exist_ok=True)
        s=files[key]
        ed=read(f)
        fields=("axes","candidate_point","expected_base_digest","expected_weight_chain","expected_candidate_sha256")
        req=dict(op="state_response_bank",model=str(work/"models"/Path(*MODELS[key])),edit={n:ed[n] for n in fields},
            documents=dict(path=str(root/"tokens"/key/"documents.jsonl"),sha256=s["input_sha256"]),
            amplitudes=policy["policy"]["amplitudes"],sequence_block=96,vocab_block=4096,tile_elements=512,
            fingerprint_chunk_bytes=262144,control_sequences=[[12,8,21,13,7,9],[231,29,85,14,45],[11,5,17,2,13,55,28,12,8,15,10,23]],
            control_max_abs_nll_error=.0003,control_max_abs_feature_error=.0005,
            bank_path=str(directory/"responses.npz"))
        freeze(directory/"bank-task.json",dict(id="native-state-bank-"+key,goal="逐篇测量同一状态策略的实际干预响应",
             budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=req)]))


def audit(root, key, policy_path, mapping=None):
    root=root.resolve()
    lock=read(root/"controller-lock.json")
    protocol=read(root/"protocol.json")
    if sha(policy_path)!=lock["policy_file_sha256"] or sha(root/"protocol.json")!=lock["protocol_sha256"]:
        raise ValueError("audited policy or material protocol differs from the frozen selection")
    directory=root/"audit"/key
    bank=read(directory/"bank.json")
    entry=lock["direction_and_input"][key]
    if bank["parent_sha256"]!=entry["model_sha256"] or bank["direction_sha256"]!=entry["edit_sha256"]:
        raise ValueError("wrong parent or edit for the held-out response bank")
    position_program=read(Path("fixtures/specimen_lab/evidence/transfer-prefix-policy.json"))["policy"]
    position_control=[clause[0]["value"] for clause in position_program["rules"]
                      if len(clause)==1 and clause[0]["kind"]=="length"]
    if len(position_control)!=len(position_program["rules"]):
        raise ValueError("length comparison requires a frozen union of prefix lengths")
    req=dict(op="state_material_audit",bank=bank["bank"],policy=read(policy_path),materials={k:v["ids"] for k,v in protocol["panels"].items()},
             material_weights={k:1/len(protocol["panels"]) for k in protocol["panels"]},
             parent_sha256=entry["model_sha256"],edit_sha256=entry["edit_sha256"],panel_sha256=entry["input_sha256"],
             bootstrap=protocol["interval"],position_control=position_control)
    seq=root/"policy"/"sequential.json"
    freeze(root/"online-rule-lock.json",dict(rule_sha256=sha(seq),primary_policy_file=sha(policy_path),
           experimental_plan_sha256=sha(root/"secondary-protocol.json")))
    req["sequential"]=read(seq)
    flavour="primary"
    if mapping:
        req["feature_map"]=read(mapping)
        if req["feature_map"]["target_parent"]!=req["parent_sha256"] or req["feature_map"]["target_edit"]!=req["edit_sha256"]:
            raise ValueError("feature map and actual target interventions differ")
        flavour="transport"
        import numpy as np
        with np.load(bank["bank"]["path"],allow_pickle=False) as recorded:
            needs_receipt=any(f not in recorded for f in ("prefix_shape","sequence_block","vocab_block","padding_id"))
        if needs_receipt:
            expected=read(directory/"bank-fixed-task.json")["id"]
            for taskfile in (root/"tasks"/"tasks").glob("*/task.json"):
                native=read(taskfile)
                if native["id"]==expected:
                    step=native["steps"][0]
                    attempt=next(a for a in reversed(step["attempts"]) if a["status"]=="ready")
                    req["bank_execution"]=dict(task_file=str(taskfile),task_sha256=sha(taskfile),step=step["id"],
                        attempt=attempt["number"],artifact_sha256=sha(Path(attempt["artifact"])))
                    break
            if "bank_execution" not in req:
                raise ValueError("bank from older writer needs its real execution record")
            flavour="transport-bound"
    freeze(directory/(flavour+"-task.json"),dict(id="state-audit-"+key+"-"+flavour,goal="检查状态、物理剂量和撤回是否迁移",
        budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=req)]))


def fixed_shape_retry(root, key, block):
    directory=root/"audit"/key
    raw=read(directory/"bank-task.json")
    req=raw["steps"][0]["request"]
    req.update(prefix_shape="fixed_blocks",sequence_block=block,padding_id=0)
    if type(block) is not int or block<1:
        raise ValueError("supply the independently validated context block width")
    raw["id"]+="-fixed"
    freeze(directory/"bank-fixed-task.json",raw)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","work","policy"):
        p.add_argument(k,type=Path)
    p.add_argument("--audit",choices=tuple(MODELS))
    p.add_argument("--feature-map",type=Path)
    p.add_argument("--fixed-block",type=int)
    a=p.parse_args()
    if a.fixed_block is not None:
        if not a.audit:
            p.error("supply the target checkpoint using --audit")
        fixed_shape_retry(a.root,a.audit,a.fixed_block)
    elif a.audit:
        audit(a.root,a.audit,a.policy,a.feature_map)
    else:
        prepare(a.root,a.work,a.policy)
