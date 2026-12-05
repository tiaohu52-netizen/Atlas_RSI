"""Replay the vocabulary-coordinate controls on frozen prefixes of previously seen development documents."""
import argparse
import json
from pathlib import Path

from examples.state_materials import MODELS
from examples.transfer_confirmation import freeze,read,sha


def prepare(root,work,key,edit_file):
    root=root.resolve()
    from tokenizers import Tokenizer
    source_tokenizer=Tokenizer.from_file(str(work/"models"/Path(*MODELS["source"])/"tokenizer.json"))
    tok=Tokenizer.from_file(str(work/"models"/Path(*MODELS[key])/"tokenizer.json"))
    old=work/"transfer-mechanism-20261122"/"round2"/"panels"/"selection.jsonl"
    seen={}
    for raw in old.read_bytes().splitlines():
        doc=json.loads(raw)
        if doc["group"]=="later":
            seen[doc["document"]]=doc["prefix"]+[doc["target"]]
    panel=[]
    for name in sorted(seen)[:24]:
        ids=seen[name] if key=="source" else tok.encode(source_tokenizer.decode(seen[name],skip_special_tokens=False),add_special_tokens=False).ids
        for pos in (3,4,5,6,13,14,15,23,24,25):
            if len(ids)>pos:
                panel.append(dict(document=name,group=str(pos),prefix=ids[:pos],target=ids[pos]))
    directory=root/"coordinates"/key
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/"panel.jsonl"
    data=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in panel)
    if path.exists() and path.read_bytes()!=data:
        raise ValueError("registered coordinate panel changed")
    path.write_bytes(data)
    ed=read(edit_file)
    req=dict(op="carrier_coordinates",model=str((work/"models"/Path(*MODELS[key])).resolve()),
             edit={n:ed[n] for n in ("axes","candidate_point","expected_base_digest","expected_candidate_sha256")},
             panel={"path":str(path)},row_seed=514193,feature_seed=225493,tile_elements=512,
             fingerprint_chunk_bytes=262144,microbatch=8)
    freeze(directory/"protocol.json",dict(source_sha256=sha(old),panel_sha256=sha(path),direction_file_sha256=sha(edit_file),
          unit="same natural external targets, learned base rows and separate counterfactual increments; positions in model-native tokens"))
    freeze(directory/"task.json",dict(id="coordinate-carrier-"+key,goal="检验参数行、特征对应与原词表含义的因果作用",
           budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=req)]))
    ctrl=dict(req,op="position_translation",position_offsets=[1,7],control_tolerance=1e-6)
    freeze(directory/"positions-task.json",dict(id="position-translation-"+key,goal="固定文本平移其绝对位置坐标",
           budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=ctrl)]))
    if key!="source":
        freeze(directory/"positions-float-task.json",dict(id="position-float-"+key,
            goal="相同原始权重和相同物理写入在FP32计算下的位置效应",
            budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=dict(ctrl,calculation_dtype="float32"))]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","work"):
        p.add_argument(k,type=Path)
    p.add_argument("model",choices=tuple(MODELS))
    p.add_argument("edit",type=Path)
    a=p.parse_args()
    prepare(a.root,a.work,a.model,a.edit)
