"""Verify the finite log-loss decomposition and publish the frozen mask and independent encounters."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from atlas_runtime.cooperative_lineage import digest


def verify(initial, followup, previous):
    first, second, historic = [json.loads(p.read_bytes()) for p in (initial,followup,previous)]
    design = first["outputs"]["design"]
    handoff = design["handoff"]
    assert digest(handoff)==design["handoff_digest"]==second["outputs"]["exchange"]["handoff_digest"]
    assert all(r["load_counts"]=={"attempts":1,"loads":1,"hits":0} for r in (first,second))
    assert all(row.get("position")==0 and row["revision"]==0 for r in (first,second) for row in r["steps"])
    arms = second["outputs"]["exchange"]["arms"]
    before = first["outputs"]["exchange"]["arms"]
    for arm,study in before.items():
        for k,v in study["sources"].items():
            assert v["natural_rows"]==arms[arm]["sources"][k]["natural_rows"]
    def close(x,y):
        assert abs(x-y) < 2e-11, (x,y)
    for key in ("development","audit"):
        for k,x in historic["outputs"][key]["changes"].items():
            close(x,arms["original"]["sources"][k]["natural"][key])
    records = {}
    for arm,r in arms.items():
        sources=r["sources"]
        for s in sources.values():
            close(s["max_log_loss_identity_error"],0)
            close(s["gap"],math.fsum(s[k] for k in ("context","target","pairing")))
        within_doc,by_stratum={},{}
        for panel in ("development","audit"):
            rows=defaultdict(set)
            strata=defaultdict(list)
            for source,x in sources.items():
                old={item["document"]:item["loss"] for item in arms["original"]["sources"][source]["natural_rows"][panel]}
                for item in x["natural_rows"][panel]:
                    rows[item["document"]].add(item["loss"]>0)
                    strata["harmed" if old[item["document"]]>0 else "preserved_or_improved"].append(item["loss"])
            within_doc[panel]=dict(documents=len(rows),mixed_sign_documents=sum(len(v)>1 for v in rows.values()))
            by_stratum[panel]={k:dict(rows=len(vals),mean=math.fsum(vals)/len(vals)) for k,vals in strata.items()}
        records[arm]=dict(displacement_norm=r["displacement_norm"],point=r["point"],edits_sha256=r["edits_sha256"],
                          average=r["average"],within_document=within_doc,original_response_strata=by_stratum,
                          sources={k:{f:s[f] for f in ("natural","context_by_target_population","gap","context",
                                     "target","pairing","max_log_loss_identity_error","holdout_prediction","hypotheses")}
                                   for k,s in sources.items()})
    control=second["outputs"]["exchange"]["norm_control"]
    assert control["absolute_error"] <= control["target_norm"]*control["relative_tolerance"]
    return dict(parent_sha256=handoff["parent_sha256"],historical_inputs="resident-learning.json shift",
                fit_calls=design["recursion"]["parent_calls"],virtual_calls=design["recursion"]["virtual_calls"],
                fit_budget=design["recursion"]["parent_budget"],handoff_sha256=digest(handoff),
                selected_blocks=handoff["probed_ranges"],selected_point=handoff["selected_point"],
                original_axes=handoff["axes"],original_edits_sha256=handoff["original_edits_sha256"],
                forecasts_before_parent_measurements=sum("prediction" in row for row in design["recursion"]["rounds"]),
                masks=handoff["masks"],development_response_counts=handoff["partition"]["counts"],
                studies=[dict(loads=r["load_counts"]["loads"],forwards=sum(s["forwards"] for s in r["steps"]),
                              report_sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for r,p in ((first,initial),(second,followup))],
                historical_rows=second["outputs"]["exchange"]["panels"],arms=records,norm_control=control)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("initial","followup","previous","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    a.output.write_text(json.dumps(verify(a.initial,a.followup,a.previous),ensure_ascii=False,indent=2)+"\n",encoding="utf8")
