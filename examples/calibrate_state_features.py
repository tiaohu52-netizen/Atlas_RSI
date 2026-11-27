"""Observe the frozen source/target state coordinates on shared, unlabelled text prefixes."""
import argparse
import os
from pathlib import Path

from examples.fit_transfer_direction import run
from examples.transfer_confirmation import freeze,read
from atlas_runtime.cooperative_lineage import digest


def execute(directory,model,edit,name,fixed_block=None):
    text=read(directory/"anchors.json")
    protocol=read(directory/"protocol.json")
    if digest(text)!=protocol["anchors_sha256"]:raise ValueError("mapping anchors changed")
    fields=("axes","candidate_point","expected_base_digest","expected_candidate_sha256")
    direction=read(edit)
    req=dict(op="state_feature_anchors",phase="observe",model=str(model.resolve()),tokenizer=str((model/"tokenizer.json").resolve()),
             anchors=text,sequence_block=32,vocab_block=4096,projection_history=2,max_feature_error=.0001,
             edit={k:direction[k] for k in fields},
             tile_elements=4096,fingerprint_chunk_bytes=1048576,max_control_error=.01)
    atlas=os.environ.get("ATLAS_BIN","atlas")
    profile="-fixed" if fixed_block is not None else ""
    if fixed_block is not None:
        req.update(prefix_shape="fixed_blocks",sequence_block=fixed_block,padding_id=0,projection_history=None)
    future=directory/(name+"-features"+profile+".json")
    value=read(future) if future.exists() else run(atlas,directory,name+"-features"+profile,req,"cpu")
    if value["anchor_sha256"]!=digest(text) or value["edit_sha256"]!=direction["expected_candidate_sha256"] or value["parent_sha256"]!=direction["expected_base_digest"]:
        raise ValueError("recorded anchor features were computed for another signature")
    if name!="source":
        source=read(directory/"source-features.json")
        cfg=read(directory/"feature-map-protocol.json")
        opts=dict(op="state_feature_anchors",phase="calibrate",source=source,target=value,knots=cfg["knots"])
        result=run(atlas,directory,name+"-feature-calibration"+profile,opts,"cpu")
        freeze(directory/(name+"-feature-map"+profile+".json"),result["mapping"])
        print(name,result["map_sha256"],sum(v["improved"] for v in result["holdout"].values()),"features with lower paired RMSE")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path);p.add_argument("model",type=Path);p.add_argument("edit",type=Path);p.add_argument("name")
    p.add_argument("--fixed-block",type=int)
    a=p.parse_args()
    freeze(a.directory/"feature-map-protocol.json",dict(knots=65,anchors_sha256=read(a.directory/"protocol.json")["anchors_sha256"],
        primary="secondary contrast; all feature maps learnt from 384 unlabelled paired raw prefixes; held-out diagnostics do not select columns or knots",
        scope="map each target-model measured marginal into source units; a new analysis, not retraining a controller"))
    execute(a.directory,a.model,a.edit,a.name,a.fixed_block)
