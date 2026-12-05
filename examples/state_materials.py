"""Freeze complete, disjoint documents and retokenize the same raw texts for independently selected checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

from examples.transfer_confirmation import freeze, sha
from examples.transfer_panels import REVISION, doc_key, download_slice

REPOS={
    "manual":("tldr-pages/tldr","0225fffffc10e8f5ea866a042dd8f3e8290dfa39"),
    "code":("TheAlgorithms/Python","30507bbe41397065728167fb09aa820f9fce8dc7"),
    "poetry":("chinese-poetry/chinese-poetry","b8594f81a89752241442f2ce267d6f66f96704ee"),
}
MODELS={
    "source":("TinyStories-1M","77f1b168e219585646439073245fe87e56b3023e"),
    "pythia":("pythia-14m","cf967c0a9a04383db6f7b1108d86b2962634b4ac"),
    "smol":("SmolLM2-135M","93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
}
MANUALS="base32 basenc bc cal cat comm cut date dc expand expr factor figlet fmt fold head hexdump join jq look nl numfmt pandoc paste printf seq shuf sort strings tac tail time tr tsort unexpand uniq units wc wordgrinder yes".split()


def get(url):
    q=Request(url,headers={"User-Agent":"Atlas-pinned-document-study"})
    with urlopen(q,timeout=45) as f:
        return f.read()


def files_at_revision(root, kind):
    repo,rev=REPOS[kind]
    cached=root/"tmp"/({"manual":"tldr","code":"math","poetry":"poems"}[kind]+"-index.json")
    url=f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1"
    index=json.loads(cached.read_bytes() if cached.exists() else get(url))
    if index["sha"]!=rev or index["truncated"]:
        raise ValueError("incomplete upstream document index")
    tree={r["path"]:r for r in index["tree"] if r["type"]=="blob"}
    def fetch(name):
        path=root/"sources"/kind/name
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            raw=path.read_bytes()
        else:
            mirrors=[f"https://raw.githubusercontent.com/{repo}/{rev}/"+quote(name),
                     f"https://cdn.jsdelivr.net/gh/{repo}@{rev}/"+quote(name)]
            for attempt in range(4):
                try:
                    raw=get(mirrors[attempt%len(mirrors)])
                    break
                except OSError:
                    if attempt==3:
                        raise
                    time.sleep(1+attempt)
        blob=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
        if blob!=tree[name]["sha"]:
            raise ValueError("different git object for "+name)
        if not path.exists():
            path.write_bytes(raw)
        return raw,f"https://github.com/{repo}/blob/{rev}/"+quote(name)
    return tree,fetch


def register(root, work, count):
    root=root.resolve()
    source=root/"sources"/"story"
    source.mkdir(parents=True,exist_ok=True)
    raw,story_source=download_slice(source,"TinyStoriesV2-GPT4-valid.txt",start=19922944,size=1048576)
    previous=work/"transfer-mechanism-20261122"
    exclusions=set()
    for proto in [previous/"protocol.json",previous/"ablation/protocol.json",previous/"round2/protocol.json",
                  previous/"full-document/protocol.json",previous/"conditional-confirmation/protocol.json"]:
        p=json.loads(proto.read_bytes())
        for ds in [p] if "documents" in p else p["panels"].values():
            exclusions.update(ds["documents"])
    first=(work/"cache-research-20261122"/"validation-prefix.txt").read_bytes()
    exclusions.update(doc_key(s) for s in first.split(b"<|endoftext|>"))
    # Exclude even verbatim reused initial passages from the source model's prior development and validation stories.
    def lead(s):
        return b" ".join(s.split()[:48])
    seen_heads=set()
    prior=[work/"cache-research-20261122"/"validation-prefix.txt",*(previous/"sources").glob("*.txt"),
           *(previous/"ablation/source").glob("*.txt"),*(previous/"round2/sources").rglob("*.txt"),
           *(previous/"full-document/source").glob("*.txt"),*(previous/"conditional-confirmation/source").glob("*.txt")]
    for p in prior:
        if p.is_file():
            seen_heads.update(lead(s) for s in p.read_bytes().split(b"<|endoftext|>") if s.strip())
    panels={}
    def choose(kind,rows,seed):
        rng=random.Random(seed)
        rng.shuffle(rows)
        panel=[]
        for text,location in rows:
            token=text.encode("utf8")
            key=doc_key(token)
            if key in exclusions or (kind=="story" and lead(token) in seen_heads):
                continue
            exclusions.add(key)
            if kind=="story":
                seen_heads.add(lead(token))
            panel.append(dict(document=key,text=text,source=location))
            if len(panel)==count:
                break
        if len(panel)!=count:
            raise ValueError("insufficient disjoint complete "+kind+" documents")
        panels[kind]=panel
    choose("story",[(b.strip().decode("utf8"),story_source["url"]) for b in raw.split(b"<|endoftext|>")[1:-1]
                    if b.strip() and 48<=len(b.split())<=210],89107)
    for kind in ("manual","code"):
        tree,fetch=files_at_revision(root,kind)
        if kind=="manual":
            pool=["pages/common/"+n+".md" for n in MANUALS]
        else:
            pool=sorted(p for p in tree if p.startswith("maths/") and p.endswith(".py") and 350<=tree[p]["size"]<=1500 and "__init__" not in p)
        random.Random(89111 if kind=="manual" else 89113).shuffle(pool)
        with ThreadPoolExecutor(3) as executor:
            blobs=list(executor.map(fetch,pool[:count+2]))
        choose(kind,[(b.decode("utf8"),u) for b,u in blobs],127 if kind=="manual" else 199)
    _,fetch=files_at_revision(root,"poetry")
    b,u=fetch("全唐诗/poet.tang.0.json")
    poems=json.loads(b)
    choose("poetry",[(r["title"]+"\n"+r["author"]+"\n"+"\n".join(r["paragraphs"]),u+"#"+str(i))
                     for i,r in enumerate(poems) if r.get("paragraphs") and 24<=sum(map(len,r["paragraphs"]))<=160],89117)
    directory=root/"panels"
    directory.mkdir(exist_ok=True)
    manifest={}
    for kind,rows in panels.items():
        filename=directory/(kind+".jsonl")
        data=b"".join((json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n").encode() for r in rows)
        if filename.exists() and filename.read_bytes()!=data:
            raise ValueError("previous panel differs")
        filename.write_bytes(data)
        manifest[kind]=dict(path=str(filename.relative_to(root)),sha256=sha(filename),
                            ids=[r["document"] for r in rows],utf8_bytes=sum(len(r["text"].encode()) for r in rows))
    protocols=dict(models={m:{"model":v[0],"revision":v[1]} for m,v in MODELS.items()},panels=manifest,
        repos=REPOS,story_source=story_source,documents_per_material=count,
        unit="within-model paired next-token NLL, equal documents within each material; no BOS/EOS or truncation",
        primary="target checkpoints separately: material-equal mean; all material means and per-model document-stratified 95% percentile interval",
        scope="one frozen source-trained controller; separately calibrated target weight direction without audit targets",
        controls=["parent","fixed nonzero amplitudes","source length policy","state policy","trajectory ablation"],
        interval={"level":.95,"draws":8192,"seed":127081},decision="per-checkpoint improvement if upper interval is below zero")
    freeze(root/"protocol.json",protocols)


def tokenize(root, work, key):
    from tokenizers import Tokenizer
    root=root.resolve()
    spec=json.loads((root/"protocol.json").read_bytes())
    path=work/"models"/Path(*MODELS[key])
    tok=Tokenizer.from_file(str(path/"tokenizer.json"))
    fn=root/"tokens"/key
    fn.mkdir(parents=True,exist_ok=True)
    all_rows=[]
    stats={}
    for kind,panel in spec["panels"].items():
        p=root/panel["path"]
        if sha(p)!=panel["sha256"]:
            raise ValueError("different raw material")
        rows=[]
        for raw in p.read_bytes().splitlines():
            doc=json.loads(raw)
            ids=tok.encode(doc["text"],add_special_tokens=False).ids
            if len(ids)<2:
                raise ValueError("no next token in document")
            rows.append(dict(document=doc["document"],tokens=ids,material=kind))
        def write(p,rows):
            raw=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in rows)
            if p.exists() and p.read_bytes()!=raw:
                raise ValueError("token coordinates changed")
            p.write_bytes(raw)
        write(fn/(kind+".jsonl"),rows)
        all_rows.extend(rows)
        stats[kind]={"documents":len(rows),"targets":sum(len(r["tokens"])-1 for r in rows),"maximum_tokens":max(len(r["tokens"]) for r in rows)}
    write(fn/"documents.jsonl",all_rows)
    freeze(fn/"inventory.json",dict(model=MODELS[key],tokenizer_sha256=sha(path/"tokenizer.json"),
                                  panel_sha256=sha(fn/"documents.jsonl"),materials=stats))
    print(key,stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["register","tokenize"])
    parser.add_argument("root",type=Path)
    parser.add_argument("work",type=Path)
    parser.add_argument("--model",choices=tuple(MODELS))
    parser.add_argument("--count",type=int,default=32)
    args=parser.parse_args()
    if args.action=="register":
        register(args.root,args.work,args.count)
    else:
        tokenize(args.root,args.work,args.model)
