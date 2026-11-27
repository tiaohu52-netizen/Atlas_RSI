"""Independently verify exact ranks and stored null witnesses using integer domain matrices."""
import argparse
import base64
from fractions import Fraction
import hashlib
import json
from math import lcm
from pathlib import Path
import zlib

import numpy as np

from examples.attention_coordinates import checksum, invoke, write


def collect(protocol, original, models, binary, directory, output):
    directory.mkdir(parents=True, exist_ok=True)
    spec, first = map(lambda p: json.loads(p.read_bytes()), (protocol,original))
    if checksum(protocol) != first["protocol_sha256"]:
        raise ValueError("changed rank protocol")
    data = dict(protocol_sha256=checksum(protocol), report_sha256=checksum(original), checkpoints={})
    for key, test in spec["checkpoints"].items():
        req = dict(test["request"], model=str(models/test["model"]/test["revision"]), include_stored_rows=True)
        result = invoke(binary, directory, key, req)
        captures = data["checkpoints"][key] = {}
        for d in result["documents"]:
            captures[d["id"]] = d.pop("stored_rows")
        if result != first["checkpoints"][key]:
            raise ValueError("new model observation disagrees with the original certificates")
        write(output,data)
        print(key, flush=True)


def rank(matrix):
    from sympy import ZZ
    from sympy.polys.matrices import DomainMatrix
    rows = []
    for row in matrix:
        common = lcm(*(v.denominator for v in row))
        rows.append([int(v*common) for v in row])
    return DomainMatrix.from_list(rows,ZZ).rank()


def verify(protocol, original, captured):
    spec, first, raw = [json.loads(p.read_bytes()) for p in (protocol,original,captured)]
    assert checksum(protocol) == first["protocol_sha256"] == raw["protocol_sha256"]
    assert checksum(original) == raw["report_sha256"]
    counts = dict(panels=0, ranks=0, verified_integer_witnesses=0, full_score_rank_ambiguities=0)
    for key,test in spec["checkpoints"].items():
        claim = first["checkpoints"][key]
        assert claim["parent_sha256"] == test["request"]["expected_parent"] and claim["restored_parent"]
        expected_ids = {d["id"] for d in test["request"]["documents"]}
        assert expected_ids == {d["id"] for d in claim["documents"]} == set(raw["checkpoints"][key])
        by_id = {d["id"]:d for d in claim["documents"]}
        for doc in test["request"]["documents"]:
            tensor = {}
            for kind, package in raw["checkpoints"][key][doc["id"]].items():
                assert package["encoding"] == "base64/zlib/float64-le"
                data = zlib.decompress(base64.b64decode(package["data"],validate=True))
                tensor[kind] = np.frombuffer(data,dtype="<f8").reshape(package["shape"])
            for label,selected in doc["visible_positions"].items():
                panel = by_id[doc["id"]]["panels"][label]
                matrices = {}
                for kind in ("key","value"):
                    matrix = tensor[kind][selected].tolist()
                    hashed = hashlib.sha256(json.dumps(matrix, separators=(",",":"), allow_nan=False).encode()).hexdigest()
                    assert panel["stored_"+("keys" if kind=="key" else "values")+"_sha256"] == "sha256:"+hashed
                    matrices[kind] = [list(map(Fraction,row)) for row in matrix]
                k,v = matrices["key"],matrices["value"]
                n = len(v)
                rv = rank([[1,*row] for row in v])
                rk = rank([[1,*row] for row in k])
                rkv = rank([[1,*a,*b] for a,b in zip(k,v,strict=True)])
                assert [n,rv,rk,rkv,n-rv] == [panel[x] for x in ("positions","affine_value_rank","affine_key_rank","combined_rank","simplex_nullity")]
                counts["panels"] += 1
                counts["ranks"] += 3
                if n>rv:
                    witness = panel["simplex_witness"]
                    dep = witness["dependence"]
                    assert len(dep)==n and sum(dep)==0 and max(dep)>0
                    assert all(sum(x*y for x,y in zip(dep,col,strict=True))==0 for col in zip(*v,strict=True))
                    mass = sum(max(x,0) for x in dep)
                    assert mass == witness["positive_mass"]
                    p = [Fraction(1,2*n)+Fraction(max(x,0),2*mass) for x in dep]
                    q = [Fraction(1,2*n)+Fraction(max(-x,0),2*mass) for x in dep]
                    assert min(p+q)>0 and sum(p)==sum(q)==1
                    assert sum(abs(x-y) for x,y in zip(p,q,strict=True))/2==Fraction(witness["tv"])
                    counts["verified_integer_witnesses"] += 1
                expected = ("unique_by_affine_independence" if rv==n else "unique_by_key_mean" if rv==rkv else
                            "ambiguous_by_full_score_rank" if rk==n else "undetermined")
                assert expected == panel["reachable_identifiability"]
                counts["full_score_rank_ambiguities"] += expected == "ambiguous_by_full_score_rank"
    return counts


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    for mode,names in (("collect",("protocol","report","models","binary","directory","capture")),
                       ("verify",("protocol","report","capture","output"))):
        p = sub.add_parser(mode)
        for name in names:
            p.add_argument(name,type=Path)
    args = parser.parse_args()
    if args.command=="collect":
        collect(args.protocol,args.report,args.models.resolve(),args.binary.resolve(),args.directory,args.capture)
    else:
        result = verify(args.protocol,args.report,args.capture)
        print(json.dumps(result))
        write(args.output,dict(**result,source_sha256=checksum(args.capture), report_sha256=checksum(args.report)))

