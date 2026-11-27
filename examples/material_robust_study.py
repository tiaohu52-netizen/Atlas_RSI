"""Run a group-robust policy search and freeze an independent four-source audit."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

from examples.state_materials import MODELS, tokenize
from examples.transfer_confirmation import freeze, read, sha
from examples.transfer_panels import doc_key


AESOP = "https://raw.githubusercontent.com/GITenberg/Aesop-s-Fables--13-Translated-by-George-Fyler-Townsend_21/f5217ed19e50e730395c5f14c5a01f7c194ad1ef/21-0.txt"
SHIJING = "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/b8594f81a89752241442f2ce267d6f66f96704ee/" + quote("诗经/shijing.json")


def run_worker(root, label, request):
    path = root / (label + "-request.json")
    freeze(path, request)
    log = root / (label + ".ndjson")
    with log.open("wb") as stream, (root / (label + ".log")).open("wb") as errors:
        subprocess.run([os.environ["ATLAS_BIN"], "worker", "--request-file", str(path), "--device", "cpu"],
                       stdout=stream, stderr=errors, check=True)
    receipt = json.loads(log.read_bytes().splitlines()[-1])["done"]["output"]["value"]
    freeze(root / (label + ".json"), receipt)
    return receipt


def bank_ref(previous, key):
    directory = previous / "audit" / key
    output = read(directory / "bank.json")
    data = read(directory / "primary-task.json")["steps"][0]["request"]
    return {**output["bank"], "path": str((directory/"responses.npz").resolve()),
            **{k: data[k] for k in ("parent_sha256", "edit_sha256", "panel_sha256")}}


def fit(root, previous):
    panels = read(previous / "protocol.json")["panels"]
    old = read(previous / "policy/frozen.json")["policy"]
    request = dict(op="material_robust_policy", operation="fit",
                   materials={k: v["ids"] for k, v in panels.items()},
                   banks={k: bank_ref(previous, k) for k in ("source", "pythia")},
                   original=old, split_counts=[16,8], seed=78129, depth=5, quantiles=[.1,.25,.5,.75,.9],
                   worst_weights=[0.,.5,.9,1.], selection_worst_weight=.95, shortlist=4,
                   recursion=dict(trials=40, depth=3, virtual_trials=8, seed=78133))
    result = run_worker(root, "fit", request)
    freeze(root / "frozen.json", dict(policy=result["policy"], original=old, mean_only=result["mean_only"],
        policy_id=result["selected"], fit_sha256=sha(root/"fit.json"), selection_request_sha256=sha(root/"fit-request.json"),
        primary="paired difference between maxima of material-level mean delta NLL (new policy minus old policy), per checkpoint",
        secondary="equal-material macro vs parent and original; per-material distributions and signed counterexamples; selection on source and Pythia, SmolLM2 held out from refit",
        uncertainty="paired stratified percentile bootstrap; for max, also Bonferroni simultaneous group intervals propagated through the max and absolute worst-group sign",
        bootstrap=dict(seed=551279,draws=8192,level=.95)))


def load_raw(root, name, url, git_blob):
    path = root / "raw" / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with urlopen(Request(url,headers={"User-Agent":"Atlas-material-study"}), timeout=45) as stream:
            path.write_bytes(stream.read())
    data = path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=git_blob:
        raise ValueError("upstream data differs from the pinned Git object: "+name)
    return path


def panels(root, previous, count):
    from pydoc_data.topics import topics
    from importlib.util import find_spec
    raw = load_raw(root, "aesop.txt", AESOP, "42d955a83ee95f4bfb72529a085c88a6ac29f035")
    shijing = load_raw(root, "shijing.json", SHIJING, "78d1eb2638411b2ed0821db21348bd4a727ba8fa")
    parts = re.split(r"\n{4,}", raw.read_text(encoding="utf-8-sig"))
    start = next(i for i,s in enumerate(parts) if s.startswith("The Wolf And The Lamb\n"))
    stop = next(i for i,s in enumerate(parts) if s.startswith("LIFE OF AESOP\n"))
    pool = {"story": [(p, AESOP+"#"+quote(p.splitlines()[0])) for p in parts[start:stop]]}
    pool["poetry"] = [("\n".join([p["title"],p["chapter"],p["section"],*p["content"]]), SHIJING+"#"+str(i))
                      for i,p in enumerate(read(shijing))]
    pyrev = sys.version.split()[0]
    pydoc_url = "https://github.com/python/cpython/blob/v"+pyrev+"/Lib/pydoc_data/topics.py"
    pool["manual"] = [(txt, pydoc_url+"#"+topic) for topic, txt in sorted(topics.items())]
    sym = Path(find_spec("sympy").origin).parent
    symrev = importlib.metadata.version("sympy")
    base = "https://github.com/sympy/sympy/blob/sympy-"+symrev+"/sympy/"
    pool["code"] = [(p.read_bytes().decode("utf8"),base+p.relative_to(sym).as_posix())
                    for p in sorted(sym.rglob("*.py")) if p.name!="__init__.py" and "tests" not in p.relative_to(sym).parts
                    and not p.name.startswith("test") and 350<=p.stat().st_size<=1500]
    previous_ids = set(d for p in read(previous/"protocol.json")["panels"].values() for d in p["ids"])
    protocol = {}
    files = {"story":sha(raw),"poetry":sha(shijing),"code_version":symrev,"manual_version":pyrev}
    directory = root/"panels"
    directory.mkdir(exist_ok=True)
    for material, rows in pool.items():
        valid = {}
        for txt, url in rows:
            encoded = txt.encode()
            document = doc_key(encoded)
            if document not in previous_ids and 240 <= len(encoded) <= 1500:
                valid.setdefault(document, dict(document=document, text=txt, source=url))
        rank = lambda d: hashlib.sha256(("871271/"+d).encode()).hexdigest()
        chosen = [valid[k] for k in sorted(valid,key=rank)[:count]]
        if len(chosen) != count:
            raise ValueError("insufficient complete documents, "+material)
        previous_ids.update(r["document"] for r in chosen)
        path = directory/(material+".jsonl")
        text = "".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in chosen)
        if path.exists() and path.read_bytes()!=text.encode():
            raise ValueError("raw text changed during replay")
        path.write_bytes(text.encode())
        protocol[material] = dict(path=str(path.relative_to(root)), sha256=sha(path), ids=[r["document"] for r in chosen])
    freeze(root/"protocol.json",dict(panels=protocol, sources=files, documents_per_material=count,
           minimum_utf8_bytes=240,maximum_utf8_bytes=1500, seed=871271,
           selection="SHA256 of salt and normalized document digest; complete entries from each new collection"))
    for key in MODELS:
        tokenize(root, previous.parent, key)


def measure(root, previous, key):
    lock = read(root/"frozen.json")
    if lock["fit_sha256"] != sha(root/"fit.json"):
        raise ValueError("induction report changed after freeze")
    source = previous/"audit"/key
    task = source / ("bank-task.json" if key=="source" else "bank-fixed-task.json")
    seed = read(task)["steps"][0]["request"]
    directory = root/"audit"/key
    directory.mkdir(parents=True,exist_ok=True)
    path = root/"tokens"/key/"documents.jsonl"
    req = dict(seed, model=str(previous.parent/"models"/Path(*MODELS[key])),
               bank_path=str(directory/"responses.npz"), documents=dict(path=str(path),sha256=sha(path)))
    freeze(directory/"audit-lock.json", dict(policy_file_sha256=sha(root/"frozen.json"),
           panels_sha256=sha(root/"protocol.json"), tokens_sha256=sha(path), checkpoint=key))
    run_worker(directory,"measured",req)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["fit","panels","measure","audit"])
    parser.add_argument("root",type=Path)
    parser.add_argument("previous",type=Path)
    parser.add_argument("--model",choices=list(MODELS))
    parser.add_argument("--count",type=int,default=16)
    args=parser.parse_args()
    root,previous=args.root.resolve(),args.previous.resolve()
    root.mkdir(parents=True,exist_ok=True)
    if args.action=="fit": fit(root,previous)
    elif args.action=="panels": panels(root,previous,args.count)
    elif args.action=="measure": measure(root,previous,args.model)
    else:
        from examples.material_robust_audit import audit
        audit(root)
