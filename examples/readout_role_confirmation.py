"""Pre-register a physical readout-only confirmation on new complete scientific Python sources."""
import argparse
from hashlib import sha256
from importlib import metadata,util
import json
from pathlib import Path

from examples.material_robust_study import run_worker
from examples.state_materials import MODELS
from examples.transfer_confirmation import freeze,read,sha
from examples.transfer_panels import doc_key


def prepare(root):
    from tokenizers import Tokenizer
    directory=root/"reversal"/"role-confirmation"
    directory.mkdir(exist_ok=True,parents=True)
    old=root.parent/"state-carriers-20261122"
    previous={d for base in (root,old) for group in read(base/"protocol.json")["panels"].values() for d in group["ids"]}
    previous.update(json.loads(line)["document"] for line in (root/"reversal/scipy-source.jsonl").read_bytes().splitlines())
    ignored={"tests","testing","benchmarks","_typing","typing","distutils","_pyinstaller","_examples"}
    tokenizer=Tokenizer.from_file(str(root.parent/"models"/Path(*MODELS["smol"])/"tokenizer.json"))
    materials={}; texts=[]; tokens=[]; inventories={}
    for name in ("numpy","networkx"):
        package=Path(util.find_spec(name).origin).parent; version=metadata.version(name)
        candidates={}
        for f in sorted(package.rglob("*.py")):
            rel=f.relative_to(package)
            if (f.name=="__init__.py" or f.name.startswith("test") or ignored.intersection(rel.parts)
                    or (name=="numpy" and rel.parts[0]=="core") or not 350<=f.stat().st_size<=4000):
                continue
            text=f.read_bytes().decode("utf8")
            key=doc_key(text.encode())
            if key in previous:continue
            candidates.setdefault(key,(rel,text))
        rank=lambda d:sha256(("role-confirmatory-60181/"+d).encode()).digest()
        ids=sorted(candidates,key=rank)[:12]
        if len(ids)!=12:raise ValueError("insufficient independent source files in "+name)
        previous.update(ids)
        materials[name]=ids
        inventories[name]=dict(version=version,population=len(candidates))
        for key in ids:
            rel,text=candidates[key]
            seq=tokenizer.encode(text,add_special_tokens=False).ids
            if tokenizer.decode(seq,skip_special_tokens=False)!=text:raise ValueError("source file failed tokenizer round-trip")
            url=f"https://github.com/{name}/{name}/blob/{'v' if name=='numpy' else 'networkx-'}{version}/{name}/"+rel.as_posix()
            texts.append(dict(document=key,source=url,text=text))
            tokens.append(dict(document=key,material=name,tokens=seq))
    for file,contents in (("sources.jsonl",texts),("tokens.jsonl",tokens)):
        raw=b"".join((json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n").encode() for x in contents)
        p=directory/file
        if p.exists() and p.read_bytes()!=raw:raise ValueError("frozen confirmation documents changed")
        p.write_bytes(raw)
    original=read(root/"frozen.json")
    freeze(directory/"protocol.json",dict(
        datasets=inventories,materials=materials,source_sha256=sha(directory/"sources.jsonl"),
        tokens_sha256=sha(directory/"tokens.jsonl"),source_size_bytes=[350,4000],selection_salt="role-confirmatory-60181",
        policies_sha256=sha(root/"frozen.json"),primary_policy="mean_only",secondary_policy="policy",
        scope="SmolLM2; equal two source packages and equal complete files within package; external next-token mean NLL",
        intervention="replace only the live native affine output module's weight Parameter with independent equal-valued storage, freeze input weight, replay the same sparse dose schedule; restore original Parameter object and aliases afterwards",
        primary_contrasts=["readout-only minus verified original parent","readout-only minus matched-dose tied edit"],
        adoption="adopt for this declared mixture only if both paired upper 95% bounds are below zero; report both source strata and document signs",
        bootstrap=dict(draws=8192,level=.95,seed=82813),parent_state_tolerance=0.,
        controls=["all-token exact zero-dose parent and parent-state identity","retied full parent digest",
                  "every realized amplitude matches original policy on labelled-excluded parent state",
                  "dense causal and future replacement checks on each role topology and individual physical dose"]))
    proto=read(directory/"protocol.json")
    options=read(root/"audit/smol/measured-request.json")
    req=dict(options,op="material_reversal",operation="role_confirmation",documents=dict(path=str(directory/"tokens.jsonl"),
             sha256=proto["tokens_sha256"]),materials=materials,bootstrap=proto["bootstrap"],primary=proto["primary_policy"],
             policies={k:original[k] for k in ("mean_only","policy")},tied_bank_path=str(directory/"tied.npz"),
             independent_bank_path=str(directory/"readout-only.npz"),expected_policy_file_sha256=proto["policies_sha256"],
             protocol_sha256=sha(directory/"protocol.json"))
    req.pop("bank_path",None)
    freeze(directory/"confirmation-request.json",req)
    return directory


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["freeze","run"])
    p.add_argument("root",type=Path)
    args=p.parse_args()
    directory=prepare(args.root.resolve())
    if args.action=="run":
        run_worker(directory,"confirmation",read(directory/"confirmation-request.json"))
