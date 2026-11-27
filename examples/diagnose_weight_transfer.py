"""Prepare the Atlas study for the previously observed TinyStories document-panel reversal."""
import argparse
import itertools
import json
from pathlib import Path


def prepare(old, model, output, previous_design=None, repaired=None):
    output.mkdir(parents=True, exist_ok=True)
    old, model, output = (x.resolve() for x in (old, model, output))
    frozen = json.loads((old/"freeze.json").read_bytes())
    def panel(label):
        return {k:{"path":str(old/f"{label}-{k}.jsonl")} for k in frozen["positions"]}
    shared = dict(method="transfer_mechanism",parent_sha256=frozen["base_model_digest"],axes=frozen["axes"],
                  candidate_edits_sha256=frozen["candidate_edits_sha256"],point=frozen["candidate"],
                  source_prior=frozen["prior"],tile_elements=4,vocab_chunk=2048)
    axes = shared["axes"]
    if len(axes)!=1 or axes[0]["stop"]-axes[0]["start"]!=16:
        raise ValueError("this replay uses the frozen 16-coordinate study")
    design = dict(shared,phase="design",development=panel("development"),block_widths=[[4]*4],
                  points=list(itertools.product([-2.,0.,2.],repeat=4)),
                  recursion=dict(trials=15,seed=2071,depth=3,virtual_trials=8,tolerance=0.,
                                 directory=str(output/"children")),
                  events_path=str(output/"design-events.ndjson"))
    exchange = dict(shared,phase="exchange",panel_order=["development","audit"],
                    panels={side:panel(side) for side in ["development","audit"]},hypothesis_tolerance_nats=1e-6)
    open_call = dict(op="live",action="open",model=str(model),session="mechanism",
                     input_ids=[json.loads((old/"development-opening.jsonl").read_text().splitlines()[0])["prefix"][0]],
                     fingerprint_chunk_bytes=262144,use_cache=False)
    def ref(step, pointer):
        return dict(step=step,pointer=pointer)
    steps = [dict(id="open",request=open_call),
             dict(id="design",request=dict(op="live",action="research",study=design)),
             dict(id="exchange",request=dict(op="live",action="research",study=exchange),
                  bindings={f"/study/{k}":ref("design",f"/live/research/{k}") for k in ("handoff","handoff_digest")}),
             dict(id="close",request=dict(op="live",action="close"))]
    name="diagnose-frozen-direction"
    outputs=("design","exchange")
    if previous_design is not None or repaired is not None:
        if previous_design is None or repaired is None:
            raise ValueError("provide both the previous design and the frozen repair")
        d=json.loads(previous_design.read_bytes())["outputs"]["design"]
        repair=json.loads(repaired.read_bytes())
        if repair["expected_base_digest"]!=shared["parent_sha256"] or repair["expected_weight_chain"]!=shared["parent_sha256"]:
            raise ValueError("repair and original intervention reference different physical parents")
        exchange.update(handoff=d["handoff"],handoff_digest=d["handoff_digest"],
                        frozen_arms={"repaired":dict(axes=repair["axes"],point=repair["candidate_point"],
                                                     edits_sha256=repair["expected_candidate_sha256"])},
                        norm_control=dict(for_arm="repaired",relative_tolerance=1e-6,maximum_scale=64.,iterations=48))
        steps[2].pop("bindings")
        del steps[1]
        name="diagnose-frozen-repair"
        outputs=("exchange",)
    sequence = dict(op="compute_sequence",steps=steps,projection_storage="disk",preload_limit=1,
                    outputs={k:ref(k,"/live/research") for k in outputs})
    req = dict(id=name,goal="Explain a frozen edit reversal with crossed targets and physical block interventions",
               budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=sequence)])
    (output/"task.json").write_text(json.dumps(req,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("previous","model","output"):
        p.add_argument(field,type=Path)
    p.add_argument("--previous-design",type=Path)
    p.add_argument("--repaired",type=Path)
    args=p.parse_args()
    prepare(args.previous,args.model,args.output,args.previous_design,args.repaired)
