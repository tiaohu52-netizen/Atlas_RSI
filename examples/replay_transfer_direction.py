"""Prepare a one-load Atlas task which replays a measured direction at a generation boundary."""
import argparse
from pathlib import Path

from examples.transfer_confirmation import freeze, read


def prepare(output, checkpoint, direction, case):
    study={k:direction[k] for k in ("expected_base_digest","expected_candidate_sha256","axes","candidate_point")}
    study.update(expected_weight_chain=direction["expected_base_digest"],method="apply_direction",tile_elements=512)
    def live(key,action,**kwargs):
        return dict(id=key,request=dict(op="live",action=action,**kwargs))
    steps=[live("open","open",session="frozen-direction-replay",model=str(checkpoint.resolve()),
                input_ids=case["prefix"],fingerprint_chunk_bytes=262144),
           live("baseline","peek",reference_token=case["target"],distribution_reference="capture",hash_logits=True),
           live("dry","research",study=dict(study,commit=False)),
           live("dry_read","peek",reference_token=case["target"],hash_logits=True),
           live("write","research",study=dict(study,commit=True)),
           live("read","peek",reference_token=case["target"],distribution_reference="compare",hash_logits=True),
           live("consume","step",reference_token=case["target"],hash_logits=True),live("close","close")]
    program=dict(op="compute_sequence",preload_limit=1,projection_storage="disk",steps=steps,
        outputs={s["id"]:dict(step=s["id"],pointer="/live") for s in steps if s["id"] not in ("open","close")})
    freeze(output,dict(id="replay-confirmed-direction",goal="在同一 token 边界重放已测物理改动",budget=1,
                      steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=program)]))


if __name__=="__main__":
    import json
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("output","checkpoint","direction","case_jsonl"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    with a.case_jsonl.open(encoding="utf8") as f:
        case=json.loads(next(f))
    prepare(a.output,a.checkpoint,read(a.direction),case)
