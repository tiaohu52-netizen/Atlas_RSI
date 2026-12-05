"""Freeze a previously observed weight direction and test it on two further disjoint document panels."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from examples.resident_learning import _write, examples


def prepare(root, checkpoint, corpus, search):
    from atlas_runtime.cooperative_lineage import digest
    from transformers import AutoTokenizer
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    run = json.loads(search.read_bytes())["outputs"]["search"]
    candidate = run["research"]
    seen, prompt = examples("pretrained", checkpoint, corpus)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    documents = list(dict.fromkeys(s.strip() for s in corpus.read_bytes()[:131072].split(b"<|endoftext|>")[:-1]
                                   if s.strip()))
    random.Random(721391).shuffle(documents)
    names = {"opening": 4, "middle": 24, "later": 64}
    selected = []
    for document in documents:
        ids = tokenizer.encode(document.decode("utf8"), add_special_tokens=False)
        if len(ids) > max(names.values()) and ids[3:15] not in seen and ids[3:9] != prompt:
            selected.append((hashlib.sha256(document).hexdigest(), ids))
        if len(selected) == 24:
            break
    if len(selected) != 24:
        raise ValueError("insufficient independent complete stories")
    panels = {}
    for index, name in enumerate(("development", "audit")):
        group = selected[12*index:12*(index+1)]
        files = {}
        for label, position in names.items():
            path = root / f"{name}-{label}.jsonl"
            with path.open("w", encoding="utf8") as f:
                for doc_id, ids in group:
                    f.write(json.dumps(dict(prefix=ids[:position], target=ids[position],document=doc_id))+"\n")
            files[label] = {"path": str(path)}
        panels[name] = files
    frozen = dict(candidate=candidate["point"], axes=candidate["axes"], base_model_digest=run["base_model_digest"],
                  candidate_edits_sha256=digest(candidate["edits"]),
                  reference_search_sha256=hashlib.sha256(search.read_bytes()).hexdigest(),
                  corpus_sha256=hashlib.sha256(corpus.read_bytes()[:131072]).hexdigest(),
                  documents={name:[sha for sha,_ in selected[i*12:(i+1)*12]]
                             for i,name in enumerate(panels)}, positions=names,
                  prior={"opening":1/3,"middle":1/3,"later":1/3}, radii_nats=[0.,.02,.25,2.])
    _write(root/"freeze.json", frozen)
    steps = [dict(id="open",request=dict(op="live",action="open",session="paired-shift",input_ids=prompt,
                                         model=str(checkpoint.resolve()),fingerprint_chunk_bytes=262144))]
    for name, group in panels.items():
        study = dict(method="paired_shift", groups=group, axes=frozen["axes"], candidate_point=frozen["candidate"],
                     expected_base_digest=frozen["base_model_digest"], expected_weight_chain=frozen["base_model_digest"],
                     expected_candidate_sha256=frozen["candidate_edits_sha256"], prior=frozen["prior"],
                     radii_nats=frozen["radii_nats"],tile_elements=4,vocab_chunk=1024,block_key="document")
        steps.append(dict(id=name,request=dict(op="live",action="research",study=study)))
    steps.append(dict(id="close",request=dict(op="live",action="close")))
    steps.append(dict(id="documents",request=dict(op="document_shift", prior=frozen["prior"],max_half_subsets=8192),
                      bindings={"/"+k:dict(step=k,pointer="/live/research/block_changes") for k in panels}))
    outputs = {k:dict(step=k,pointer="/live/research") for k in panels}
    outputs["documents"] = dict(step="documents",pointer="/output/value")
    program = dict(op="compute_sequence", steps=steps, outputs=outputs, preload_limit=1, projection_storage="disk")
    _write(root/"task.json", dict(id="resident-shift",goal="冻结一次编辑并测量参考文本位置分布变化的影响",
                                  budget=1,steps=[dict(kind="worker",id="study",options={"device":"cpu"},request=program)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "checkpoint", "corpus", "search"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.directory,args.checkpoint,args.corpus,args.search)
