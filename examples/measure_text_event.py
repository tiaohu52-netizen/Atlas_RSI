"""Bind finite, canonical token continuations of a supplied text prefix to actual checkpoints."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer

from examples.material_robust_study import run_worker
from examples.transfer_confirmation import freeze,read,sha


def prepare(directory, bindings, prefix, endings):
    directory.mkdir(parents=True,exist_ok=True)
    if not prefix or not endings or len(set(endings))!=len(endings):
        raise ValueError("supply a text prefix and distinct, nonempty continuations")
    records={}
    for binding in bindings:
        label,path=binding.split("=",1)
        if label in records or Path(label).name!=label:
            raise ValueError("use distinct local model labels")
        path=Path(path)
        research=read(path)
        tok_file=Path(research["model"])/"tokenizer.json"
        tok=Tokenizer.from_file(str(tok_file))
        start=tok.encode(prefix,add_special_tokens=False).ids
        routes=[]
        for ending in endings:
            text=prefix+ending
            whole=tok.encode(text,add_special_tokens=False).ids
            if not ending or whole[:len(start)]!=start or tok.decode(whole,skip_special_tokens=False)!=text:
                raise ValueError("canonical extension changed the prefix or text bytes")
            routes.append(tuple(whole[len(start):]))
        lengths=set(map(len,routes))
        if 0 in lengths or len(lengths)!=1 or len(set(routes))!=len(endings):
            raise ValueError("this fixed-length comparison needs distinct canonical continuations of equal positive length")
        horizon=lengths.pop()
        edges={}
        for path_tokens in routes:
            for length in range(len(path_tokens)):
                edge=path_tokens[:length]
                edges.setdefault(edge,set()).add(path_tokens[length])
        states={path_tokens:"s"+str(i) for i,path_tokens in enumerate(sorted(edges))}
        transition={"accept":{"default":"accept","rules":[]},"reject":{"default":"reject","rules":[]}}
        for history,allowed in edges.items():
            groups={}
            for token in sorted(allowed):
                nxt=states.get(history+(token,),"accept")
                groups.setdefault(nxt,[]).append(token)
            transition[states[history]]={"default":"reject","rules":[{"to":nxt,"tokens":tokens} for nxt,tokens in groups.items()]}
        event={"initial":states[()],"accepting":["accept"],"transitions":transition}
        req={k:research[k] for k in ("model","edit","tile_elements","fingerprint_chunk_bytes")}
        req.update(op="continuation_locality",horizon=horizon,node_budget=len(states),event=event,
                   cases=[dict(name="canonical_text_event",prefix=start)])
        freeze(directory/(label+"-request.json"),req)
        records[label]={"anchor_request_sha256":sha(path),"request_sha256":sha(directory/(label+"-request.json")),
                        "tokenizer_sha256":sha(tok_file),"prefix":start,"continuations":[list(p) for p in routes]}
    freeze(directory/"protocol.json",{"prefix_text":prefix,"suffix_texts":endings,
        "scope":"the finite set of canonical token sequences, with exact textual round-trip; other encodings excluded","models":records})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare");p.add_argument("directory",type=Path);p.add_argument("--binding",action="append",required=True)
    p.add_argument("--prefix",required=True);p.add_argument("--suffix",action="append",required=True)
    p=sub.add_parser("run");p.add_argument("directory",type=Path);p.add_argument("model_label")
    a=ap.parse_args()
    if a.action=="prepare":
        prepare(a.directory,a.binding,a.prefix,a.suffix)
    else:
        file=a.directory/(a.model_label+"-request.json")
        record=read(a.directory/"protocol.json")["models"][a.model_label]
        if sha(file)!=record["request_sha256"]:
            raise ValueError("event request differs from frozen definition")
        run_worker(a.directory,a.model_label,read(file))
