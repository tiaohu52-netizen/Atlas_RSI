"""Freeze an additional document panel for equal-length direction controls, independently of confirmation."""
import argparse
import json
import random
from pathlib import Path

from examples.transfer_confirmation import freeze, make_task, read, sha
from examples.transfer_panels import download_slice, doc_key, POSITIONS


def register(root, checkpoint, previous):
    import tokenizers
    root=root.resolve()
    base=read(root/"protocol.json")
    out=root/"ablation"
    out.mkdir(exist_ok=True)
    rawdir=out/"source"
    rawdir.mkdir(exist_ok=True)
    raw,source=download_slice(rawdir,"TinyStoriesV2-GPT4-valid.txt",start=3145728,size=1048576)
    tokenizer=tokenizers.Tokenizer.from_file(str(checkpoint/"tokenizer.json"))
    seen=set()
    prior_heads=set()
    for reg in base["panels"].values():
        seen.update(reg["documents"])
        for line in (root/reg["path"]).read_bytes().splitlines():
            row=json.loads(line)
            if len(row["prefix"])==max(POSITIONS.values()):
                prior_heads.add(tuple([*row["prefix"],row["target"]]))
    for rawdoc in previous.read_bytes().split(b"<|endoftext|>"):
        seen.add(doc_key(rawdoc))
        try:
            prior_heads.add(tuple(tokenizer.encode(rawdoc.strip().decode(),add_special_tokens=False).ids[:65]))
        except UnicodeDecodeError:
            pass
    docs=raw.split(b"<|endoftext|>")[1:-1]
    random.Random(1163381).shuffle(docs)
    records,ids=[],[]
    for d in docs:
        rawdoc=d.strip()
        key=doc_key(rawdoc)
        if not rawdoc or key in seen:
            continue
        seq=tokenizer.encode(rawdoc.decode(),add_special_tokens=False).ids
        head=tuple(seq[:65])
        if len(head)<65 or head in prior_heads:
            continue
        prior_heads.add(head)
        seen.add(key)
        ids.append(key)
        for group,position in POSITIONS.items():
            records.append(dict(document=key,group=group,prefix=seq[:position],target=seq[position]))
        if len(ids)==192:
            break
    if len(ids)!=192:
        raise ValueError("insufficient disjoint documents")
    panel=out/"documents.jsonl"
    encoded=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in records)
    if panel.is_file() and panel.read_bytes()!=encoded:
        raise ValueError("existing diagnostic panel differs")
    if not panel.exists():
        panel.write_bytes(encoded)
    freeze(out/"protocol.json",dict(positions=POSITIONS,source=source,seed=1163381,
           panels={"diagnostic":dict(documents=ids,path=str(panel.relative_to(root)),sha256=sha(panel))},
           criterion=dict(primary=["diagnostic"],bootstrap_level=.95,bootstrap_draws=8192,bootstrap_seed=881531),
           scope="secondary: evaluate fixed equal-norm alternative rules; no direction selection on this panel"))


def prepare(root,checkpoint):
    root=root.resolve()
    files={"selected":"frozen.json","unconditional":"ablation-mean.json","position_only":"ablation-position.json"}
    fields=("axes","candidate_point","expected_base_digest","expected_candidate_sha256")
    arms={name:{k:read(root/"direction"/filename)[k] for k in fields} for name,filename in files.items()}
    directory=root/"ablation"
    protocol=read(directory/"protocol.json")
    freeze(directory/"lock.json",dict(arms=arms,protocol_sha256=sha(directory/"protocol.json")))
    make_task(root,checkpoint,protocol,arms,["diagnostic"],"selected","transfer-controls",directory/"task.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["register","prepare"])
    p.add_argument("directory",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--previous",type=Path)
    a=p.parse_args()
    if a.phase=="register":
        register(a.directory,a.checkpoint,a.previous)
    else:
        prepare(a.directory,a.checkpoint)
