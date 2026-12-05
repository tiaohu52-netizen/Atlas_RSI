"""Preregister independent complete documents, then bind a frozen direction for an all-token audit."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from examples.transfer_confirmation import freeze, sha
from examples.transfer_panels import REVISION, doc_key, download_slice


def preregister(root, checkpoint, previous, research, *, offset=14680064, count=128,
                seed=9921683, extra_sources=()):
    from tokenizers import Tokenizer
    root=root.resolve()
    sources=root/"source"
    sources.mkdir(parents=True,exist_ok=True)
    if (root/"protocol.json").exists():
        raise FileExistsError(root/"protocol.json")
    tok_file=checkpoint/"tokenizer.json"
    tok=Tokenizer.from_file(str(tok_file))
    old=[previous,*sorted((research/"sources").glob("*.txt")),
         *sorted((research/"round2"/"sources").rglob("*.txt")),
         *sorted((research/"ablation"/"source").glob("*.txt")), *extra_sources]
    if any(not p.is_file() for p in old) or len(old)<7:
        raise ValueError("missing earlier complete-document sources")
    ids=set()
    heads=set()
    prior_sources=[]
    separator=b"<|endoftext|>"
    for path in old:
        raw=path.read_bytes()
        prior_sources.append(dict(name=path.name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        for block in raw.split(separator):
            text=block.strip()
            if not text:
                continue
            ids.add(doc_key(text))
            try:
                tokens=tok.encode(text.decode("utf8"),add_special_tokens=False).ids
            except UnicodeDecodeError:
                continue
            heads.add(tuple(tokens[:65]))
    prior_count=dict(source_canonical_documents=len(ids),source_heads=len(heads))
    raw,source=download_slice(sources,"TinyStoriesV2-GPT4-valid.txt",offset,1048576)
    candidates=[v.strip() for v in raw.split(separator)[1:-1] if v.strip()]
    random.Random(seed).shuffle(candidates)
    docs=[]
    for text in candidates:
        key=doc_key(text)
        if key in ids:continue
        tokens=tok.encode(text.decode("utf8"),add_special_tokens=False).ids
        head=tuple(tokens[:65])
        if len(tokens)<2 or head in heads:continue
        docs.append(dict(document=key,tokens=tokens))
        ids.add(key)
        heads.add(head)
        if len(docs)==count:break
    if len(docs)!=count:raise ValueError("insufficient complete eligible documents")
    path=root/"documents.jsonl"
    data=b"".join((json.dumps(v,separators=(",",":"))+"\n").encode() for v in docs)
    with path.open("xb") as out:out.write(data)
    protocol=dict(dataset_revision=REVISION,source=source,seed=seed,excluded_sources=prior_sources,
        exclusion=prior_count,eligibility="complete UTF-8 story between separators, at least two tokens; disjoint canonical text and first 65 tokenizer IDs",
        documents=[v["document"] for v in docs],document_file=path.name,document_file_sha256=sha(path),
        tokenizer_sha256=sha(tok_file),max_document_tokens=max(len(v["tokens"]) for v in docs),
        targets=sum(len(v["tokens"])-1 for v in docs),base_model_id=checkpoint.name,
        measure="Every next token in each complete story, no BOS, EOS or text generation. Target at zero-based position t >= 1 is scored on all earlier tokens.",
        segments=dict(opening=[1,65],later=[65,None]),primary="document-equally-weighted mean of paired candidate minus parent all-token NLL (nats)",
        secondary="token-weighted paired difference; document-equal and token-weighted changes at positions 1..64 and 65..end; omit absent segments only in that segment",
        interval=dict(unit="paired document, with replacement, two-sided percentile; fixed eligible set per segment",
                      draws=8192,level=.95,seed=2941867),
        decision="supports improvement on whole stories if upper endpoint of primary interval is below zero",
        resource=dict(sequence_block=64,vocab_block=2048,control_max_abs_nll_error=.00015,
                      control_sequences=[[3,4,5,6],[42,7,91,180,29,15],[376,9,10,17,7,12,34,5,312]],
                      cache_mode="prefix_replay",native_context="full observed history for each target; fail if not executable"))
    freeze(root/"protocol.json",protocol)
    print("frozen",sha(root/"protocol.json"),len(docs),protocol["targets"],protocol["max_document_tokens"],flush=True)


def task(root,checkpoint,candidate, *, task_id="all-token-transfer", per_position=False):
    root=root.resolve()
    p=json.loads((root/"protocol.json").read_bytes())
    choice=json.loads(candidate.read_bytes())
    source=root/p["document_file"]
    if p["document_file_sha256"]!=sha(source):raise ValueError("frozen tokens changed")
    freeze(root/"candidate-lock.json",dict(protocol_sha256=sha(root/"protocol.json"),candidate_file_sha256=sha(candidate),
        candidate_edits_sha256=choice["expected_candidate_sha256"]))
    request=dict(op="full_document_likelihood",model=str(checkpoint.resolve()),panel={"path":str(source),"sha256":sha(source)},
                 segments=p["segments"],interval=p["interval"],tile_elements=64,**p["resource"],
                 **{k:choice[k] for k in ("axes","candidate_point","expected_base_digest","expected_candidate_sha256")})
    if per_position:
        request["per_position"]=True
    freeze(root/"task.json",dict(id=task_id,goal="检查一次冻结编辑对完整自然文档每个下一词的影响",budget=1,
          steps=[dict(id="study",kind="worker",request=request,options={"device":"cpu"})]))


if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    subs=q.add_subparsers(dest="action",required=True)
    for name,keys in (("preregister",("directory","checkpoint","previous","research")),("task",("directory","checkpoint","candidate"))):
        s=subs.add_parser(name)
        for key in keys:s.add_argument(key,type=Path)
    a=q.parse_args()
    if a.action=="preregister":preregister(a.directory,a.checkpoint,a.previous,a.research)
    else:task(a.directory,a.checkpoint,a.candidate)
