"""Freeze unlabelled shared texts and run a portable output-row intervention against local checkpoints."""
import argparse
import json
import os
from pathlib import Path
import random

from atlas_runtime.cooperative_lineage import digest
from examples.fit_transfer_direction import run
from examples.transfer_confirmation import freeze, read, sha


def register(directory, development, source, source_edit):
    from tokenizers import Tokenizer
    directory.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(source/"tokenizer.json"))
    used=set()
    result={}
    for name,file,count in (("fit","fit.jsonl",192),("holdout","selection.jsonl",48)):
        bydoc={}
        for line in (development/file).read_bytes().splitlines():
            row=json.loads(line)
            seq=row["prefix"]
            if len(seq)>len(bydoc.get(row["document"],[])):
                bydoc[row["document"]]=seq
        docs=list(sorted(bydoc))
        rng=random.Random(402183 if name=="fit" else 187421)
        rng.shuffle(docs)
        selected=[]
        for doc in docs:
            seq=bydoc[doc]
            if len(seq)<16:continue
            lengths=sorted((rng.randint(3,min(12,len(seq))),rng.randint(15,len(seq))))
            texts=[tok.decode(seq[:n],skip_special_tokens=False) for n in lengths]
            if len(set(texts))!=2 or any(not text or text in used for text in texts):
                continue
            selected.extend(dict(document=doc,text=t) for t in texts)
            used.update(texts)
            if len(selected)==2*count:break
        if len(selected)!=2*count:raise ValueError("insufficient independent text prefixes")
        result[name]=selected
    freeze(directory/"anchors.json",result)
    freeze(directory/"protocol.json",dict(anchors_sha256=digest(result),source_edit_file_sha256=sha(source_edit),
        earlier_fit=sha(development/"fit.jsonl"),earlier_selection=sha(development/"selection.jsonl"),
        ridge_fraction=.04,min_fit_anchors=24,shuffle_seed=719133,tile_elements=4096,fingerprint_chunk_bytes=1048576,
        max_control_error=.01,proposal="always transport the ridge-fitted response; keep radial, shuffled and zero controls separate",
        material="two disjoint groups of previously registered development stories. Each chosen input is a decoded raw prefix only."))


def execute(directory,phase,model,label,source_edit=None,transport=None):
    anchors=read(directory/"anchors.json"); cfg=read(directory/"protocol.json")
    if digest(anchors)!=cfg["anchors_sha256"]:raise ValueError("mapping anchor digest changed")
    req={k:cfg[k] for k in ("tile_elements","fingerprint_chunk_bytes","max_control_error")}
    req.update(op="transport_readout",phase=phase,model=str(model.resolve()),tokenizer=str((model/"tokenizer.json").resolve()),
               anchors=anchors)
    if phase in ("source","role_source"):
        if sha(source_edit)!=cfg["source_edit_file_sha256"]:raise ValueError("source intervention changed")
        ed=read(source_edit)
        req["edit"]={k:ed[k] for k in ("axes","candidate_point","expected_base_digest","expected_candidate_sha256")}
        if phase=="role_source":
            req.update(phase="source",observe_input_role=True)
    elif phase=="target":
        req["source_signature"]=read(directory/"source.json")
        req.update({k:cfg[k] for k in ("ridge_fraction","min_fit_anchors","shuffle_seed")})
    elif phase=="roles":
        req.update(source_signature=read(directory/"role-source.json"),transport=read(transport),
                   lexical_seed=802189,geometry_fit_rows=72,input_levels=[-1.,-.5,0.,.5,1.],
                   ridge_fraction=cfg["ridge_fraction"])
    elif phase=="replay":
        req.update(source_signature=read(directory/"role-source.json"),transport=read(transport))
    else:raise ValueError("unknown phase")
    value=run(os.environ.get("ATLAS_BIN","atlas"),directory,label,req,"cpu")
    if phase=="target":
        freeze(directory/(label+"-edit.json"),value["edit"])
        print(label,value["target_binding"],len(value["mappings"]),value["readouts"]["learned"]["holdout"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("register","source","target","role_source","roles","replay"))
    parser.add_argument("directory",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("--development",type=Path)
    parser.add_argument("--source-edit",type=Path)
    parser.add_argument("--transport",type=Path)
    parser.add_argument("--name",default="source")
    a=parser.parse_args()
    if a.phase=="register":register(a.directory,a.development,a.model,a.source_edit)
    else:execute(a.directory,a.phase,a.model,a.name,a.source_edit,a.transport)
