"""Recompute held-out feature alignment independently of any material/quality audit."""
import argparse
from pathlib import Path
import json

import numpy as np

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.state_feature_transport import transform
from examples.transfer_confirmation import read,sha


def verification(directory, targets, controller=None):
    source=read(directory/"source-features.json")
    result=dict(anchor_sha256=source["anchor_sha256"],source_parent=source["parent_sha256"],
        source_edit=source["edit_sha256"],fit_anchors=source["fit_count"],holdout_anchors=len(source["values"])-source["fit_count"],
        interpretation="feature-unit sensitivity control, calculated without next tokens or response labels",targets={})
    profile_check=directory/"source-profile-check.json"
    if profile_check.is_file():
        result["source_observation_profile_control"]=read(profile_check)
    n=source["fit_count"]
    y=np.asarray(source["values"],dtype=np.float64)[n:]
    for name in targets:
        result["targets"][name]={}
        for tag in ("","-fixed"):
            target=read(directory/(name+"-features"+tag+".json"))
            cal=read(directory/(name+"-feature-calibration"+tag+".json"))
            mapping=read(directory/(name+"-feature-map"+tag+".json"))
            assert mapping==cal["mapping"] and digest(mapping)==cal["map_sha256"]
            assert target["parent_sha256"]==mapping["target_parent"] and target["edit_sha256"]==mapping["target_edit"]
            assert target["external_targets_read"]==0 and target["parent_restored"]
            assert mapping["source_parent"]==source["parent_sha256"]
            x=np.asarray(target["values"],dtype=np.float64)[n:]
            m=transform(mapping,target["feature_names"],x)
            order=[source["feature_names"].index(v) for v in target["feature_names"]]
            raw=np.sqrt(np.mean((x-y[:,order])**2,axis=0))
            mapped=np.sqrt(np.mean((m-y[:,order])**2,axis=0))
            for j,k in enumerate(target["feature_names"]):
                assert abs(raw[j]-cal["holdout"][k]["raw_rmse"])<1e-10
                assert abs(mapped[j]-cal["holdout"][k]["mapped_rmse"])<1e-10
            if tag:
                assert not target["projection_history"] and target["prefix_shape"]=="fixed_blocks"
                assert target["sequence_block"]==96 and target["vocab_block"]==4096
                assert len(target["dense_control_errors"])==2 and max(target["dense_control_errors"])<=.01
            result["targets"][name][tag or "natural_prefix"]=dict(
                mapped_features_with_lower_paired_error=int(np.sum(mapped<raw)),feature_count=len(raw),
                parameter_direction=target["edit_sha256"],target_parent=target["parent_sha256"],
                feature_map_sha256=cal["map_sha256"],feature_file_sha256=sha(directory/(name+"-features"+tag+".json")),
                diagnostics=cal["holdout"],root_calls=target["root_calls"],backbone_calls=target["backbone_calls"],
                load_counts=target["load_counts"],projected_positions=target["projected_positions"],
                full_vocabulary_control_errors=target.get("dense_control_errors"),target_profile=mapping.get("target_observation_profile"))
            if controller is not None:
                from atlas_runtime.state_control import actions
                package=read(controller)
                policy=package.get("policy",package)
                a=actions(policy,source["feature_names"],y)
                decisions={}
                for label,values in (("raw",x),("mapped",m)):
                    b=actions(policy,target["feature_names"],values)
                    decisions[label]=dict(equal=int((a==b).sum()),compared=len(a),source_active=int((a!=0).sum()),
                        target_active=int((b!=0).sum()),equal_on_source_active=int(((a!=0)&(a==b)).sum()),
                        confusion={f"{u:g}/{v:g}":int(((a==u)&(b==v)).sum()) for u in policy["amplitudes"]
                                   for v in policy["amplitudes"] if ((a==u)&(b==v)).any()})
                result["targets"][name][tag or "natural_prefix"]["same_text_decision_agreement"]=decisions
                result["controller_file_sha256"]=sha(controller)
    return result


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("directory",type=Path);q.add_argument("evidence",type=Path);q.add_argument("targets",nargs="+")
    q.add_argument("--controller",type=Path)
    a=q.parse_args()
    evidence=verification(a.directory,a.targets,a.controller)
    a.evidence.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
