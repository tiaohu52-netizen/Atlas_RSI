"""Freeze fresh disjoint TinyStories documents before measuring a weight direction."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import urllib.request

from examples.resident_learning import _write

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
POSITIONS = {"opening": 4, "middle": 24, "later": 64}
COUNTS = {"fit": 96, "selection": 48, "audit_a": 128, "audit_b": 128, "other_file": 128}
SEED = 2197773
REFERENCE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/" + REVISION + "/"


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def download_slice(directory, filename, start=262144, size=2097152):
    path = directory / filename
    uri = REFERENCE + filename
    if not path.is_file():
        url = uri + "?atlas_range=" + str(start) + "-" + str(start+size-1)
        q = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start+size-1}", "Accept-Encoding":"identity"})
        with urllib.request.urlopen(q,timeout=75) as response:
            if response.status == 206:
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",response.headers.get("Content-Range",""))
                if not match or int(match[1])!=start or int(match[2])!=start+size-1:
                    raise ValueError("download did not return the requested byte range")
            elif response.status == 200:
                if len(response.read(start)) != start:
                    raise ValueError("remote corpus too short")
            else:
                raise ValueError("unexpected corpus HTTP status")
            raw = response.read(size)
        if len(raw)!=size:
            raise ValueError("incomplete corpus slice")
        path.write_bytes(raw)
    raw = path.read_bytes()
    if len(raw)!=size:
        raise ValueError("unexpected corpus slice length")
    return raw, dict(url=uri,start_byte=start,bytes=size,sha256=fingerprint(raw))


def doc_key(raw):
    return fingerprint(b" ".join(raw.split()))


def prepare(root, checkpoint, previous):
    import tokenizers
    root = root.resolve()
    source, panels = root/"sources", root/"panels"
    source.mkdir(parents=True, exist_ok=True)
    panels.mkdir(parents=True, exist_ok=True)
    freeze = root/"protocol.json"
    if freeze.exists():
        raise FileExistsError(freeze)
    raw_old = previous.read_bytes()
    if fingerprint(raw_old) != "4e5d937c4892ef7223004156b391bb8c7dfb556d5c536f5bc4afb7bd7950df03":
        raise ValueError("old document exclusion set differs from the registered slice")
    # Include both partial boundaries in the exclusion set; never select an incomplete fresh story.
    old = raw_old.split(b"<|endoftext|>")
    seen = {doc_key(b) for b in old}
    tok = tokenizers.Tokenizer.from_file(str(checkpoint/"tokenizer.json"))
    prior_heads = set()
    def head(ids):
        return tuple(ids[:max(POSITIONS.values())+1])
    for old_doc in old:
        try:
            prior_heads.add(head(tok.encode(old_doc.strip().decode(),add_special_tokens=False).ids))
        except UnicodeDecodeError:
            pass
    sources, registered = {}, {}
    sourcespecs = [("TinyStoriesV2-GPT4-valid.txt",["fit","selection","audit_a","audit_b"]),
                   ("TinyStories-valid.txt",["other_file"])]
    for index,(filename,names) in enumerate(sourcespecs):
        raw, sources[filename] = download_slice(source,filename)
        docs = [b.strip() for b in raw.split(b"<|endoftext|>")[1:-1] if b.strip()]
        random.Random(SEED+index).shuffle(docs)
        it = iter(docs)
        for name in names:
            rows, identities = [], []
            for doc in it:
                k = doc_key(doc)
                if k in seen:
                    continue
                ids = tok.encode(doc.decode("utf8"),add_special_tokens=False).ids
                if len(ids)<=max(POSITIONS.values()) or head(ids) in prior_heads:
                    continue
                seen.add(k)
                prior_heads.add(head(ids))
                identities.append(k)
                for g,t in POSITIONS.items():
                    rows.append(dict(prefix=ids[:t],target=ids[t],document=k,group=g))
                if len(identities)==COUNTS[name]:
                    break
            if len(identities)!=COUNTS[name]:
                raise ValueError("insufficient eligible documents: "+name)
            path = panels/(name+".jsonl")
            path.write_bytes(b"".join((json.dumps(row,separators=(",",":"))+"\n").encode() for row in rows))
            registered[name] = dict(path=str(path.relative_to(root)),documents=identities,rows=len(rows),
                                    sha256=fingerprint(path.read_bytes()),source=filename)
    _write(freeze,dict(dataset_revision=REVISION,sources=sources,seed=SEED,positions=POSITIONS,panels=registered,
          exclusions="canonical whitespace document identity and identical first 65 tokens, including prior slice",
          unit="mean of three observed target NLL changes per document, all documents equally weighted",
          selection="one candidate locked with exact stored-byte receipts on fit + selection before evaluating audit panels",
          criterion=dict(primary=["audit_a","audit_b"],each_mean_below=0,pooled_upper_percentile_below=0,
                         bootstrap_level=.95,bootstrap_draws=8192,bootstrap_seed=553109,
                         bootstrap_unit="document, stratified by primary panel, two-sided percentile interval"),
          secondary="other_file kept separate; evaluate without adapting; positive evidence if upper end below zero",
          baseline="physical parent at the frozen digest; also evaluate previous fixed 16-coefficient direction"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("directory","checkpoint","previous"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    prepare(args.directory,args.checkpoint,args.previous)
