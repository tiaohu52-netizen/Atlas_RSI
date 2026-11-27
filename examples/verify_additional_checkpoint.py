"""Re-evaluate every frozen rule on every position of an additional physical response bank."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from examples.measure_edit_locality import checksum,save
from examples.transfer_panels import doc_key


def check(directory):
    def read(name):
        return json.loads((directory/name).read_bytes())
    lock=read("protocol.json")
    model=Path(lock["model"])
    sources=json.loads((model/"atlas-source.json").read_bytes())
    if sources["revision"]!=lock["source_revision"]:
        raise ValueError("external checkpoint revision changed")
    for row in sources["files"]:
        path=model/row["name"]
        with path.open("rb") as f:
            if file_digest(f,"sha256").hexdigest()!=row["sha256"] or path.stat().st_size!=row["size"]:
                raise ValueError("stored checkpoint file differs from upstream identity")
    tok=Tokenizer.from_file(str(model/"tokenizer.json"))
    tokens=directory/"documents.jsonl"
    frozen=json.loads(Path(lock["frozen_path"]).read_bytes())
    if (checksum(tokens)!=lock["documents_sha256"] or checksum(Path(lock["fit_path"]))!=lock["fit_sha256"]
            or checksum(Path(lock["frozen_path"]))!=lock["policy_sha256"]):
        raise ValueError("changed material or frozen rule")
    audit=read("audit.json")
    target=audit["models"]["additional_checkpoint"]
    bank=read("measured.json")
    ref=bank["bank"]
    if ref["sha256"]!=checksum(Path(ref["path"])):
        raise ValueError("physical dose bank changed")
    texts=[json.loads(line) for line in tokens.read_bytes().splitlines()]
    for row in texts:
        text=tok.decode(row["tokens"],skip_special_tokens=False)
        if (doc_key(text.encode())!=row["document"] or
                tok.encode(text,add_special_tokens=False).ids!=row["tokens"]):
            raise ValueError("tokenizer lost the registered whole text or canonical tokens")
    expected={item["document"]:item for rows in target["documents"].values() for item in rows}
    maximum_error=0.
    decisions=Counter()
    with np.load(ref["path"],allow_pickle=False) as archive:
        if set(archive["document_ids"])!=set(expected) or list(archive["document_ids"])!=[r["document"] for r in texts]:
            raise ValueError("different document partition")
        offsets=archive["offsets"]
        X,L=archive["features"],archive["losses"]
        levels=archive["amplitudes"].tolist()
        names=list(archive["feature_names"])
        parent=levels.index(0.)
        for r,start,end in zip(texts,offsets[:-1],offsets[1:],strict=True):
            if end-start!=len(r["tokens"])-1:
                raise ValueError("partial document")
            for source,key in (("original","original"),("policy","proposed"),("mean_only","mean_only")):
                policy=frozen[source]
                losses=[]
                for x,l in zip(X[start:end],L[start:end],strict=True):
                    support=policy.get("support",{})
                    if all(lo<=float(x[names.index(n)])<=hi for n,(lo,hi) in support.items()):
                        node=policy["tree"]
                        while "action" not in node:
                            node=node["low"] if float(x[names.index(node["feature"])])<=node["threshold"] else node["high"]
                        a=node["action"]
                    else:
                        a=0.
                    decisions[f"{key}/{a}"]+=1
                    losses.append(l[levels.index(a)]-l[parent])
                difference=abs(float(np.mean(losses))-expected[r["document"]][key])
                maximum_error=max(maximum_error,difference)
    if maximum_error>1e-12:
        raise ValueError(f"independent document-loss replay differs: {maximum_error}")
    mapping_file=Path(lock.get("reused_mapping_path",directory/"mapping.json"))
    if "reused_mapping_sha256" in lock and checksum(mapping_file)!=lock["reused_mapping_sha256"]:
        raise ValueError("frozen source mapping changed")
    m=json.loads(mapping_file.read_bytes())
    primary=target["primary"]
    return {"source":sources,"documents":lock["materials"],"targets":lock["token_targets"],
            "max_abs_document_replay":maximum_error,"dose_counts":dict(decisions),"bank_sha256":ref["sha256"],
            "physical_parent":bank["parent_sha256"],"edit_sha256":bank["direction_sha256"],"bank_resources":bank["resources"],
            "fit_anchors":m["fit_anchors"],"holdout_anchors":m["holdout_anchors"],"mapped_rows":len(m["mappings"]),
            "learned_row_transfer":m["readouts"]["learned"],"matched_dense_head_controls":m["target_binding"]["control_errors"],
            "primary":primary, "mean_only_vs_proposed":target["mean_only_comparison"],"audit_result_sha256":checksum(directory/"audit.json"),
            "full_direction_sha256":checksum(mapping_file),"policy_sha256":lock["policy_sha256"]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path);p.add_argument("result",type=Path)
    args=p.parse_args()
    save(args.result,check(args.directory))
