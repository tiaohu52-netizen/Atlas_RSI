"""Check both mapped parent identities and numerical controls against the measured result files."""
import argparse
import hashlib
import json
from pathlib import Path

from atlas_runtime.cooperative_lineage import digest
from examples.transfer_confirmation import read


def verify(directory, targets):
    anchors=read(directory/"anchors.json")
    signature=read(directory/"source.json")
    stronger=read(directory/"role-source.json")
    protocol=read(directory/"protocol.json")
    assert len({s["document"] for s in anchors["fit"]} & {s["document"] for s in anchors["holdout"]})==0
    assert signature["anchor_sha256"]==digest(anchors)==protocol["anchors_sha256"]
    for key in ("direct","valid","surfaces","source_rows","native_selected_effect","edits_sha256"):
        assert signature[key]==stronger[key]
    result=dict(anchor_sha256=digest(anchors),source_model_sha256=signature["parent"],source_edit_sha256=signature["edits_sha256"],
                protocol=protocol,source_binding=signature["binding"],targets={})
    for name in targets:
        report=read(directory/(name+".json"))
        edit=read(directory/(name+"-edit.json"))
        repeated=read(directory/(name+"-odds.json"))
        assert edit==report["edit"] and repeated["edit_sha256"]==edit["expected_candidate_sha256"]
        assert report["target_restored"] and repeated["target_restored"] and report["model_load_counts"]["loads"]==1
        assert repeated["max_additive_residual"]<1e-8 and report["source_parent"]==signature["parent"]
        assert report["target_parent"]==edit["expected_base_digest"]==edit["expected_weight_chain"]
        result["targets"][name]=dict(edit_sha256=edit["expected_candidate_sha256"],target_parent=report["target_parent"],
            target_binding=report["target_binding"],readouts=report["readouts"],gauge_invariant_replay=repeated,
            fit_anchors=report["fit_anchors"],holdout_anchors=report["holdout_anchors"],
            fit_documents=report["fit_documents"],holdout_documents=report["holdout_documents"],
            root_forwards=report["root_forwards"],physical_calls=report["physical_calls"],
            load_counts=report["model_load_counts"],frozen_edit_file_sha256=hashlib.sha256((directory/(name+"-edit.json")).read_bytes()).hexdigest(),
            mapped_rows=len(report["mappings"]),matched_numeric_ids=sum(m["source"]==m["target"] for m in report["mappings"]),
            correspondence=report["mappings"],excluded=report["excluded"])
    role=read(directory/"pythia-roles.json")
    assert role["input_parameter"] != role["output_parameter"] and role["joint_max_abs_control_error"]<1e-6
    result["independent_input_role"]=role
    return result


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("directory",type=Path)
    q.add_argument("evidence",type=Path);q.add_argument("targets",nargs="+")
    args=q.parse_args()
    args.evidence.write_text(json.dumps(verify(args.directory,args.targets),indent=2,ensure_ascii=False)+"\n",encoding="utf8")
