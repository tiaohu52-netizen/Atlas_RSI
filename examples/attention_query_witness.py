"""Transform a finite-rank prediction into real query-weight edits at a Pythia boundary."""
import argparse
import json
from pathlib import Path

from examples.attention_coordinates import checksum, invoke, write


def prepare(coordinates, value_report, output):
    test = json.loads(coordinates.read_bytes())["checkpoints"]["pythia"]
    observed = json.loads(value_report.read_bytes())
    req = test["request"]
    if observed["parent_sha256"] != req["expected_parent"]:
        raise ValueError("different parent in the rank study")
    eligibility = {d["id"]:d["panels"]["24"]["reachable_identifiability"] for d in observed["documents"]}
    if not all(eligibility[d["id"]]=="ambiguous_by_full_score_rank" for d in req["documents"]):
        raise ValueError("the registered follow-up requires full score rank with value ambiguity on every document")
    att = "gpt_neox.layers.0.attention"
    probe = dict(query=dict(module=att+".query_key_value",indices=list(range(32))),
                 writer=dict(module=att+".dense",indices=list(range(32))), layer=0,kv_head=0,
                 attention_module=att,attention_output=1,query_head=0,cache_axes=[0,1,2,3],
                 scaling_attribute="scaling",rotary=dict(argument="position_embeddings",pairs=[[i,i+4] for i in range(4)]),
                 implementation="eager")
    write(output, dict(source_value_rank_sha256=checksum(value_report),model=test["model"],revision=test["revision"],
                       request=dict(expected_parent=req["expected_parent"],documents=req["documents"],query_witness=probe,
                                    fingerprint_chunk_bytes=req["fingerprint_chunk_bytes"])))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd,args in (("prepare",("coordinates","values","output")),("run",("protocol","models","binary","directory"))):
        child=sub.add_parser(cmd)
        for key in args:
            child.add_argument(key,type=Path)
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.coordinates,args.values,args.output)
    else:
        spec=json.loads(args.protocol.read_bytes())
        directory=args.directory.resolve()
        directory.mkdir(parents=True,exist_ok=True)
        q=dict(spec["request"],model=str(args.models.resolve()/spec["model"]/spec["revision"]))
        r=invoke(args.binary.resolve(),directory,"real-query",q)
        print([(v["material"],v.get("target_tv"),v.get("measured_tv"),v.get("attention_l1_error"),
                v.get("parent_vs_actual_head_max_abs")) for v in r["documents"]],flush=True)

