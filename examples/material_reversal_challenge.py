"""A fresh SciPy source-file challenge after the SymPy policy reversal was observed."""
import argparse
import hashlib
import importlib.metadata
from importlib.util import find_spec
import json
from pathlib import Path

from examples.material_robust_study import run_worker
from examples.state_materials import MODELS
from examples.transfer_confirmation import freeze, read, sha
from examples.transfer_panels import doc_key


def measure(root, count):
    from tokenizers import Tokenizer
    study = root/"reversal"
    study.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(root.parent/"models"/Path(*MODELS["smol"])/"tokenizer.json"))
    scipy = Path(find_spec("scipy").origin).parent
    version = importlib.metadata.version("scipy")
    prior = {d for g in read(root/"protocol.json")["panels"].values() for d in g["ids"]}
    rows = {}
    for f in sorted(scipy.rglob("*.py")):
        rel = f.relative_to(scipy)
        if (not 350<=f.stat().st_size<=1500 or "tests" in rel.parts or f.name=="__init__.py"
                or f.name.startswith("test")):
            continue
        text=f.read_bytes().decode("utf8")
        key=doc_key(text.encode())
        if key not in prior:
            rows.setdefault(key,dict(document=key,text=text,source="https://github.com/scipy/scipy/blob/v"+version+"/scipy/"+rel.as_posix()))
    selected=sorted(rows,key=lambda d:hashlib.sha256(("atlas-scipy-513/"+d).encode()).hexdigest())[:count]
    if len(selected)!=count:
        raise ValueError("not enough complete independent SciPy files")
    documents=[]
    for key in selected:
        txt=rows[key]["text"]
        ids=tok.encode(txt,add_special_tokens=False).ids
        if tok.decode(ids,skip_special_tokens=False)!=txt: raise ValueError("tokenizer round trip failed")
        documents.append(dict(document=key,tokens=ids,material="code"))
    def jsonlines(name, content):
        path=study/name
        data="".join(json.dumps(d,ensure_ascii=False,separators=(",",":"))+"\n" for d in content).encode()
        if path.exists() and path.read_bytes()!=data: raise ValueError("challenge data changed")
        path.write_bytes(data)
        return path
    panel=jsonlines("scipy-source.jsonl",[rows[k] for k in selected])
    tokens=jsonlines("scipy-tokens.jsonl",documents)
    lock=dict(source_version=version,raw_sha256=sha(panel),tokens_sha256=sha(tokens),
              candidate_pool=len(rows),count=count,eligible_bytes=[350,1500],
              physical_contrast="NLL(mean-only policy) minus NLL(robust policy) at every boundary",
              tests=["unconditional SymPy Smol mean","Smol SymPy conditional on both frozen tree leaves",
                     "TinyStories SymPy conditional on both frozen tree leaves"],
              forecast="From the reference only, estimate each joint leaf's effect. Unseen joint leaf falls back to its dose pair and then the same reference global mean; for identical actions the exact contrast is zero. Report coverage, signed error, and document MAE.",
              success="Smol conditioned prediction improves document MAE versus its unconditioned mean, with paired document resampling; separate observed versus predicted sign",
              interval=dict(seed=18913,draws=8192,level=.95),minimum_support_documents=3,
              roots=dict(frozen_sha256=sha(root/"frozen.json"),sympy_result_sha256=sha(root/"audit-result.json")))
    freeze(study/"forecast-protocol.json",lock)
    req=read(root/"audit/smol/measured-request.json")
    req.update(documents=dict(path=str(tokens),sha256=sha(tokens)),bank_path=str(study/"scipy-bank.npz"))
    run_worker(study,"scipy-measured",req)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--count",type=int,default=16)
    args=parser.parse_args()
    measure(args.root.resolve(),args.count)
