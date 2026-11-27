"""Choose an order-preserving attention symmetry after a nonzero physical roundoff observation."""
import argparse
from itertools import permutations, product
import json
from pathlib import Path

import numpy as np

from examples.attention_coordinates import checksum, write


def propose(first_protocol, discovery, panels, destination):
    spec = json.loads(first_protocol.read_bytes())
    source = json.loads(discovery.read_bytes())
    if source["parent_sha256"] != spec["checkpoints"]["pythia"]["request"]["expected_parent"]:
        raise ValueError("different model in the discovery run")
    arms = [x["transforms"]["joint_quarter_turn"] for x in source["documents"]]
    if (not any(a["parent"]["max_abs_logit_delta"] > 0 for a in arms) or
            not all(a["cache"]["per_cache_max_abs_error"]["0/key"] == 0 and
                    a["cache"]["per_cache_max_abs_error"]["0/value"] == 0 for a in arms)):
        raise ValueError("the proposed order-preserving comparison needs the original measured discrepancy")
    # Enumerate all signed plane permutations; choose a commuting, nonidentity candidate
    # that preserves the sequence of products in each dot product and each channel sum.
    rot = np.array([[0,-1],[1,0]])
    eye = np.eye(2,dtype=int)
    candidates = []
    for perm in permutations(range(2)):
        for signs in product((-1,1),repeat=2):
            a = eye[list(perm)]*np.array(signs)[:,None]
            candidates.append(dict(matrix=a.tolist(),commutes=bool(np.array_equal(rot@a,a@rot)),
                                   order_preserved=perm==(0,1),identity=bool(np.array_equal(a,eye))))
    kept = [row["matrix"] for row in candidates if row["commutes"] and row["order_preserved"] and not row["identity"]]
    if len(kept) != 1:
        raise ValueError("the finite search does not determine a unique candidate")
    result = dict(exact={},checkpoints={},source_protocol_sha256=checksum(first_protocol),
                  discovery_sha256=checksum(discovery), virtual_candidates=candidates,
                  prediction="all full logits and transformed KV slots equal at ordinary precision for the selected candidate",
                  control="the earlier coordinate permutation on the same new documents")
    lock = json.loads((panels/"controller-lock.json").read_bytes())["direction_and_input"]
    for key, row in spec["checkpoints"].items():
        req = dict(row["request"])
        old = {d["id"] for d in req["documents"]}
        docs = []
        all_file = panels/"tokens"/key/"documents.jsonl"
        if checksum(all_file) != lock[key]["input_sha256"]:
            raise ValueError("changed tokenized documents")
        tokens = {d["document"]:d["tokens"] for d in map(json.loads,all_file.read_bytes().splitlines())}
        for kind in ("story","manual","code","poetry"):
            source_rows = map(json.loads,(panels/"tokens"/key/(kind+".jsonl")).read_bytes().splitlines())
            new = min((r for r in source_rows if r["document"] not in old),key=lambda r:r["document"])
            if new["tokens"] != tokens[new["document"]]:
                raise ValueError("changed document")
            docs.append(dict(id=new["document"],tokens=new["tokens"][:16],material=kind,cache_split=12))
        req["documents"] = docs
        req["transforms"] = dict(signs_only=dict(qk=kept[0],ov=kept[0]),
                                 joint_quarter_turn=dict(qk=rot.tolist(),ov=rot.tolist()))
        result["checkpoints"][key] = dict(row,request=req,precision=["native"])
    write(destination,result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("first_protocol","discovery","panels","output"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    propose(args.first_protocol,args.discovery,args.panels,args.output)

