"""Apply a frozen source signature and material policy to a new, independently supplied checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from examples.material_robust_study import run_worker
from examples.transfer_confirmation import freeze, read, sha
from examples.transfer_panels import doc_key


def prepare(dest, model, map_template, bank_template, reference, count, seed, exclude_protocol=None, reuse_mapping=None):
    dest.mkdir(parents=True,exist_ok=True)
    tokenizer_path=model/"tokenizer.json"
    tok=Tokenizer.from_file(str(tokenizer_path))
    source=read(reference/"protocol.json")
    fit=read(reference/"frozen.json")
    if sha(reference/"fit.json")!=fit["fit_sha256"]:
        raise ValueError("policy and fitted response study differ")
    materials={}
    docs=[]
    excluded=set()
    if exclude_protocol:
        earlier=read(exclude_protocol)
        excluded={doc for part in earlier["materials"].values() for doc in part}
    for name,panel in source["panels"].items():
        raw=reference/panel["path"]
        if sha(raw)!=panel["sha256"]:
            raise ValueError("raw source file differs from registered documents")
        rows=[json.loads(line) for line in raw.read_bytes().splitlines()]
        rows=[r for r in rows if r["document"] not in excluded]
        if not 1<=count<=len(rows):
            raise ValueError("sample count outside source panel")
        rows.sort(key=lambda row:hashlib.sha256(f'{seed}/{row["document"]}'.encode()).digest())
        materials[name]=[]
        for row in rows[:count]:
            ids=tok.encode(row["text"],add_special_tokens=False).ids
            if doc_key(row["text"].encode())!=row["document"] or tok.decode(ids,skip_special_tokens=False)!=row["text"]:
                raise ValueError("extra model must receive a complete round-tripping source text")
            materials[name].append(row["document"])
            docs.append({"material":name,"document":row["document"],"tokens":ids})
    path=dest/"documents.jsonl"
    raw="".join(json.dumps(d,ensure_ascii=False,separators=(",",":"))+"\n" for d in docs).encode()
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError("frozen token panel changed")
    path.write_bytes(raw)
    mapping=dict(read(map_template),model=str(model),tokenizer=str(tokenizer_path))
    if mapping["op"]!="transport_readout" or mapping["phase"]!="target":
        raise ValueError("supply the actual source signature and unlabeled fit/holdout anchor request")
    template=read(bank_template)
    if "steps" in template:
        template=template["steps"][0]["request"]
    if template["op"]!="state_response_bank":
        raise ValueError("supply the previously validated physical response protocol")
    bank={k:v for k,v in template.items() if k not in ("edit","documents","bank_path","model")}
    bank.update(model=str(model),documents=dict(path=str(path),sha256=sha(path)),bank_path=str(dest/"responses.npz"))
    freeze(dest/"mapping-request.json",mapping)
    freeze(dest/"bank-template.json",bank)
    extension={}
    if exclude_protocol:
        extension.update(excluded_protocol_sha256=sha(exclude_protocol),excluded_documents=len(excluded),
                         confirmation="frozen mean-selected rule vs parent on equal-material whole-document delta NLL; upper 95% limit below zero")
    if reuse_mapping:
        extension.update(reused_mapping_path=str(reuse_mapping),reused_mapping_sha256=sha(reuse_mapping))
    freeze(dest/"protocol.json",dict(materials=materials,seed=seed,documents_sha256=sha(path),
        token_targets=sum(len(d["tokens"])-1 for d in docs),model=str(model),tokenizer_sha256=sha(tokenizer_path),
        source_revision=model.name,reference_panels_sha256=sha(reference/"protocol.json"),
        mapping_request_sha256=sha(dest/"mapping-request.json"),bank_template_sha256=sha(dest/"bank-template.json"),
        fit_path=str(reference/"fit.json"),frozen_path=str(reference/"frozen.json"),fit_sha256=fit["fit_sha256"],
        policy_sha256=sha(reference/"frozen.json"),primary=fit["primary"],bootstrap=fit["bootstrap"],
        scope="checkpoint excluded from all policy and source direction fitting; target direction uses unlabeled anchors",**extension))


def execute(dest):
    lock=read(dest/"protocol.json")
    for file,field in [(dest/"documents.jsonl","documents_sha256"),(dest/"mapping-request.json","mapping_request_sha256"),
                       (dest/"bank-template.json","bank_template_sha256"),(Path(lock["fit_path"]),"fit_sha256"),
                       (Path(lock["frozen_path"]),"policy_sha256"),(Path(lock["model"])/"tokenizer.json","tokenizer_sha256")]:
        if sha(file)!=lock[field]:
            raise ValueError("frozen dependency changed: "+str(file))
    if "reused_mapping_path" in lock:
        source=Path(lock["reused_mapping_path"])
        previous=read(source.parent/"protocol.json")
        if (sha(source)!=lock["reused_mapping_sha256"] or previous["mapping_request_sha256"]!=lock["mapping_request_sha256"]
                or previous["model"]!=lock["model"]):
            raise ValueError("frozen physical direction differs from the shared calibration")
        mapping=read(source)
    else:
        mapping=run_worker(dest,"mapping",read(dest/"mapping-request.json"))
    ed=mapping["edit"]
    req=dict(read(dest/"bank-template.json"), edit=ed)
    measured=run_worker(dest,"measured",req)
    if not measured["parent_restored"] or measured["resources"]["emitted_tokens"]!=0:
        raise ValueError("physical response bank lacks required execution evidence")
    ref={**measured["bank"],"parent_sha256":measured["parent_sha256"],"edit_sha256":measured["direction_sha256"],
         "panel_sha256":lock["documents_sha256"]}
    materials=lock["materials"]
    run_worker(dest,"audit",dict(op="material_robust_policy",operation="audit",banks={"additional_checkpoint":ref},
        materials=materials,material_weights={k:1/len(materials) for k in materials},bootstrap=lock["bootstrap"],
        force_splits=True,fit_report=dict(path=lock["fit_path"],sha256=lock["fit_sha256"])))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("prepare")
    for name in ("dest","model","map_template","bank_template","reference"):
        p.add_argument(name,type=Path)
    p.add_argument("--count",type=int,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--exclude-protocol",type=Path);p.add_argument("--reuse-mapping",type=Path)
    p=sub.add_parser("run");p.add_argument("dest",type=Path)
    args=ap.parse_args()
    if args.cmd=="prepare":
        prepare(*(getattr(args,k).resolve() for k in ("dest","model","map_template","bank_template","reference")),
                args.count,args.seed,args.exclude_protocol.resolve() if args.exclude_protocol else None,
                args.reuse_mapping.resolve() if args.reuse_mapping else None)
    else:
        execute(args.dest.resolve())
