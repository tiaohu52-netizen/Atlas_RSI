"""Preserve a portable research record with counterexamples and independently verifiable bank provenance."""
import argparse
import json
from pathlib import Path

from examples.state_materials import MODELS
from examples.transfer_confirmation import freeze, read, sha


def export(root, evidence):
    report = read(root/"audit-result.json")
    frozen = read(root/"frozen.json")
    fit = read(root/"fit.json")
    if report["selected"]!=fit["selected"] or frozen["fit_sha256"]!=report["development_report_sha256"]:
        raise ValueError("research record does not bind the selected physical controller")
    evidence.mkdir(exist_ok=True,parents=True)
    freeze(evidence/"controller.json",dict(proposed=frozen["policy"],original=frozen["original"],mean_only=frozen["mean_only"],
                                          selected=frozen["policy_id"],development_report_sha256=frozen["fit_sha256"]))
    freeze(evidence/"mixture-math.json",read(root/"mixture-math.json"))
    protocol=read(root/"protocol.json")
    materials={}
    source_by_id={}
    for material,panel in protocol["panels"].items():
        rows=[json.loads(line) for line in (root/panel["path"]).read_bytes().splitlines()]
        if sha(root/panel["path"])!=panel["sha256"]:
            raise ValueError("raw document panel changed")
        materials[material]=dict(raw_panel_sha256=panel["sha256"],sources={r["document"]:r["source"] for r in rows})
        source_by_id.update(materials[material]["sources"])
    models={}
    for model,results in report["models"].items():
        measured=read(root/"audit"/model/"measured.json")
        action_summaries={}
        witnesses={}
        for material,docs in results["documents"].items():
            totals={}
            for d in docs:
                for tr,rec in d["replacements"].items():
                    row=totals.setdefault(tr,dict(targets=0,mean_contribution=0.))
                    row["targets"]+=rec["count"]
                    row["mean_contribution"]+=rec["delta_per_document_target"]/len(docs)
            action_summaries[material]=totals
            worst=max(docs,key=lambda row:row["proposed"])
            best=min(docs,key=lambda row:row["proposed"])
            witnesses[material]={kind:dict(**d,source=source_by_id[d["document"]]) for kind,d in (("worst",worst),("best",best))}
        models[model]=dict(
            checkpoint=MODELS[model],used_in_refit=results["used_in_rule_induction"],
            identity=report["audit_identity"][model],resources=measured["resources"],
            parent_restored=measured["parent_restored"],numerical_shape=measured["prefix_shape"],
            native_control_max_nll_error=max(x["max_abs_nll_error"] for x in measured["controls"]),
            targets=measured["targets"],primary=results["primary"],
            proposed_vs_average_only=results["mean_only_comparison"],action_replacements=action_summaries,
            dose_matched_post_hoc=results["dose_matched_post_hoc"],
            forced_split_post_hoc=results["forced_split_post_hoc"],
            document_witnesses=witnesses,per_doc={g:[{k:d[k] for k in ("document","targets","proposed","original","mean_only","dose_matched_expectation","proposed_doses")}
                                          for d in docs] for g,docs in results["documents"].items()})
    trace=[t for t in fit["traces"] if t["child"]==fit["selected"]]
    payload=dict(protocol=frozen["primary"],interval_method=frozen["uncertainty"],bootstrap=frozen["bootstrap"],
                 collection=materials,raw_snapshots=protocol["sources"],
                 fit=dict(group_order=fit["group_order"],candidates=fit["candidates"],checked=len(fit["challenge"]),
                          selected=fit["selected"],selected_expansion=trace,
                          induction_risks=[t["group_risks"] for t in trace],selection_risks=fit["selection"][fit["selected"]],
                          challenge_risks=fit["challenge"][fit["selected"]],one_step_branches_scored_on_accepted_expansions=sum(t["alternatives"] for t in fit["traces"]),
                          recursive={k:fit["recursive"][k] for k in ("requested_depth","parent_calls","virtual_calls")},
                          development_banks=fit["development_banks"],fit_sha256=sha(root/"fit.json")),
                 frozen_sha256=sha(root/"frozen.json"),audit_sha256=sha(root/"audit-result.json"),models=models)
    freeze(evidence/"independent-audit.json",payload)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("evidence",type=Path)
    args=parser.parse_args()
    export(args.root,args.evidence)
