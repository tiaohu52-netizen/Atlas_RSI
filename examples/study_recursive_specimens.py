"""Compare recursive virtual proposals with spatial coverage on the same physical observation budget."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from atlas_runtime.specimens.recursive import recursive_study


def summary(study):
    nodes=[n for row in study["rounds"] for n in row["virtual_nodes"]]
    held=[r["prediction_error"] for r in study["audit"]]
    return dict(parent_calls=study["parent_calls"], virtual_queries=study["virtual_calls"],
                cone_visits_in_planning=study["analytic_cone_visits"], anchor_points=study.get("fit_points"),
                maximum_virtual_level=max((n["level"] for n in nodes),default=0),
                virtual_predictions_returned_for_parent_checks=sum(len(n["relayed_predictions"]) for n in nodes),
                witnessed_slope_changes=len(study["slope_violations"]), final_slope=study.get("fitted_lipschitz"),
                original_revision=study["revision"], held_out=held, mean_heldout_error=math.fsum(held)/len(held))


def run():
    pool=[(i/8,j/8) for i in range(9) for j in range(9)]
    rng=random.Random(103)
    audit=[(rng.random(),rng.random()) for _ in range(12)]
    shapes=dict(ridge=lambda p:max(p[0],1-p[1]), localized=lambda p:max(0.,1.-4*max(abs(p[0]-.375),abs(p[1]-.625))),
                interaction=lambda p:16*p[0]*(1-p[0])*p[1]*(1-p[1]))
    rows=[]
    for name, fn in shapes.items():
        for seed in (17,61,103):
            for depth in (0,1,3):
                study=recursive_study(fn,pool,trials=26,depth=depth,virtual_trials=8,seed=seed,
                                      tolerance=1e-8,lipschitz=.25,audit_points=audit,axes=["x","y"])
                rows.append(dict(surface=name,seed=seed,depth=depth,**summary(study)))
    return dict(physical_budget=26, virtual_budget_per_proposal=8, pool_grid=[9,9],
                audit_count=len(audit),audit_seed=103,initial_assumed_slope=.25,comparisons=rows)


def native_cases(directory):
    result={}
    for name in ("recursive-parent","recurse-on-child"):
        path=directory/(name+".json")
        root=json.loads(path.read_bytes())
        r=root["recursive_study"]
        result[name]=dict(root_target=root["observation_target"],artifact_sha256=Path(root["specimen_path"]).stem,
                          **summary(r))
        if root["observation_target"]=="model":
            result[name]["source_file_sha256"]=hashlib.sha256(Path(root["model"]).read_bytes()).hexdigest()
    direct = directory / "study-saved-envelope.json"
    if direct.exists():
        replay = json.loads(direct.read_bytes())
        result["research_model_cli"] = dict(root_target=replay["observation_target"],
                                            calls=replay["model_forward_calls"],
                                            input_sha256=hashlib.sha256(Path(replay["model"]).read_bytes()).hexdigest(),
                                            replay_consistent=replay["replay"]["consistent"])
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--native",type=Path)
    args=parser.parse_args()
    report=run()
    if args.native:
        report["native"]=native_cases(args.native)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
