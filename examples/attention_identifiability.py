"""Reproduce exact fixed-key identifiability and ambiguity certificates on the frozen source panels."""
import argparse
import json
from pathlib import Path

from examples.attention_coordinates import checksum, invoke, write


def prepare(panel, coordinate_protocol, path):
    coordinate = json.loads(coordinate_protocol.read_bytes())
    lock = json.loads((panel/"controller-lock.json").read_bytes())["direction_and_input"]
    spec = dict(coordinate_protocol_sha256=checksum(coordinate_protocol), cases={}, checkpoints={})
    keys = [[-1],[0],[1]]
    queries = [[x] for x in range(-4,5)]
    spec["cases"]["key_is_value"] = dict(keys=keys,values=keys,base_two_queries=queries)
    spec["cases"]["even_value"] = dict(keys=keys,values=[[1],[0],[1]],base_two_queries=queries)
    for key, meta in coordinate["checkpoints"].items():
        docs = []
        all_file = panel/"tokens"/key/"documents.jsonl"
        if checksum(all_file) != lock[key]["input_sha256"]:
            raise ValueError("changed input identities")
        texts = {d["document"]:d["tokens"] for d in map(json.loads,all_file.read_bytes().splitlines())}
        for earlier in meta["request"]["documents"]:
            ids = texts[earlier["id"]]
            if ids[:len(earlier["tokens"])] != earlier["tokens"] or len(ids) < 72:
                raise ValueError("expected the frozen 24-token prefix and at least 72 tokens")
            docs.append(dict(id=earlier["id"],material=earlier["material"],tokens=ids[:72],
                             visible_positions={str(n):list(range(n)) for n in (8,24,72)}))
        spec["checkpoints"][key] = dict(model=meta["model"], revision=meta["revision"],
            request=dict(expected_parent=meta["request"]["expected_parent"],documents=docs,
                         value_observation=dict(layer=0,kv_head=0,axes=[0,1,2,3]),fingerprint_chunk_bytes=1048576))
    write(path,spec)


def run(protocol, models, binary, directory):
    directory.mkdir(parents=True,exist_ok=True)
    data=json.loads(protocol.read_bytes())
    result=dict(protocol_sha256=checksum(protocol),cases={},checkpoints={})
    for label, q in data["cases"].items():
        result["cases"][label]=invoke(binary,directory,label,q)
    for key, meta in data["checkpoints"].items():
        req = dict(meta["request"],model=str(models/meta["model"]/meta["revision"]))
        report = invoke(binary,directory,key,req)
        result["checkpoints"][key] = report
        print(key, [[(label,p["simplex_nullity"],p["reachable_identifiability"]) for label,p in d["panels"].items()]
                    for d in report["documents"]],flush=True)
        write(directory/"value-report.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd,args in (("prepare",("panel","coordinates","output")),("run",("protocol","models","binary","directory"))):
        p=sub.add_parser(cmd)
        for arg in args:
            p.add_argument(arg,type=Path)
    opt=parser.parse_args()
    if opt.command=="prepare":
        prepare(opt.panel,opt.coordinates,opt.output)
    else:
        run(opt.protocol,opt.models.resolve(),opt.binary.resolve(),opt.directory.resolve())

