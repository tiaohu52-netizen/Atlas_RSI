"""Fresh, preregistered document frame for a second search following the first transfer failure."""
import argparse
import json
from pathlib import Path
import random

from examples.transfer_confirmation import freeze, read, sha, make_task
from examples.transfer_panels import POSITIONS, doc_key, download_slice


def register(root, checkpoint, previous):
    import tokenizers
    root=root.resolve()
    dest=root/"round2"
    directory=dest/"panels"
    directory.mkdir(parents=True,exist_ok=True)
    seen,heads=set(),set()
    tokenizer=tokenizers.Tokenizer.from_file(str(checkpoint/"tokenizer.json"))
    for protocol in [root/"protocol.json",root/"ablation"/"protocol.json"]:
        for panel in read(protocol)["panels"].values():
            seen.update(panel["documents"])
            for row in (root/panel["path"]).read_bytes().splitlines():
                item=json.loads(row)
                if len(item["prefix"])==64:
                    heads.add(tuple([*item["prefix"],item["target"]]))
    for raw in previous.read_bytes().split(b"<|endoftext|>"):
        seen.add(doc_key(raw))
        try:
            heads.add(tuple(tokenizer.encode(raw.strip().decode(),add_special_tokens=False).ids[:65]))
        except UnicodeDecodeError:
            pass
    descriptions=[
        ("TinyStoriesV2-GPT4-valid.txt",5242880,3145728,{"fit":640,"selection":192},34925),
        ("TinyStoriesV2-GPT4-valid.txt",9437184,3145728,{"audit_a":512,"audit_b":512,"unseen_positions":256},74901),
        ("TinyStories-valid.txt",5242880,2097152,{"other_file":256},99281)]
    panels,sources={},[]
    for name,start,size,counts,seed in descriptions:
        src=dest/"sources"/str(start)
        src.mkdir(parents=True,exist_ok=True)
        raw,source=download_slice(src,name,start,size)
        sources.append(source)
        records=raw.split(b"<|endoftext|>")[1:-1]
        random.Random(seed).shuffle(records)
        it=iter(records)
        for key,count in counts.items():
            positions={"opening":9,"middle":35,"later":53} if key=="unseen_positions" else POSITIONS
            ids,rows=[],[]
            for rawdoc in it:
                document=rawdoc.strip()
                code=doc_key(document)
                if not document or code in seen:
                    continue
                seq=tokenizer.encode(document.decode("utf8"),add_special_tokens=False).ids
                head=tuple(seq[:65])
                if len(head)<65 or head in heads:
                    continue
                seen.add(code)
                heads.add(head)
                ids.append(code)
                rows.extend(dict(prefix=seq[:t],target=seq[t],group=g,document=code) for g,t in positions.items())
                if len(ids)==count:
                    break
            if len(ids)!=count:
                raise ValueError("not enough complete independent documents: "+key)
            path=directory/(key+".jsonl")
            data=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rows)
            if path.exists() and path.read_bytes()!=data:
                raise ValueError("a different panel already exists at "+str(path))
            if not path.exists():
                path.write_bytes(data)
            panels[key]=dict(path=str(path.relative_to(dest)),sha256=sha(path),documents=ids,rows=len(rows),
                             positions=positions,source=name,start=start,seed=seed)
    freeze(dest/"protocol.json",dict(sources=sources,panels=panels,positions=POSITIONS,first_protocol=sha(root/"protocol.json"),
        first_candidate_lock=sha(root/"candidate-lock.json"),criterion=dict(primary=["audit_a","audit_b"],
         each_mean_below=0,pooled_upper_percentile_below=0,bootstrap_level=.95,bootstrap_draws=8192,bootstrap_seed=553109),
        secondary=["unseen_positions","other_file"],decision="one frozen candidate, new documents in all partitions",
        baseline="physical parent; compare first-round candidate separately on same documents",
        interpretation="repeat after a first-round failure; percentile intervals conditional on this protocol and sampled documents"))


def prepare(root, checkpoint, selected, selection_record):
    root=root.resolve()
    directory=root/"round2"
    protocol=read(directory/"protocol.json")
    fields=("axes","candidate_point","expected_base_digest","expected_candidate_sha256")
    arms={k:{f:read(v)[f] for f in fields} for k,v in dict(first=root/"direction"/"frozen.json",selected=selected).items()}
    if len({a["expected_base_digest"] for a in arms.values()})!=1:
        raise ValueError("different model parents")
    freeze(directory/"candidate-lock.json",dict(protocol_sha256=sha(directory/"protocol.json"),arms=arms,
           candidate_sha256=sha(selected),selection_sha256=sha(selection_record)))
    make_task(directory,checkpoint,protocol,arms,[*protocol["criterion"]["primary"],*protocol["secondary"]],
              "first","transfer-followup",directory/"audit-task.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["register","prepare"])
    p.add_argument("directory",type=Path)
    p.add_argument("checkpoint",type=Path)
    for k in ("previous","selected","selection-record"):
        p.add_argument("--"+k,type=Path)
    a=p.parse_args()
    if a.phase=="register":
        register(a.directory,a.checkpoint,a.previous)
    else:
        prepare(a.directory,a.checkpoint,a.selected,a.selection_record)
