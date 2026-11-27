"""Verify all independent raw texts, their tokenization and frozen selection before assessing transfer."""
from pathlib import Path
import json

from examples.material_robust_study import run_worker
from examples.state_materials import MODELS
from examples.transfer_confirmation import freeze, read, sha
from examples.transfer_panels import doc_key


def audit(root):
    from tokenizers import Tokenizer
    fit = root/"fit.json"
    frozen = read(root/"frozen.json")
    proto = read(root/"protocol.json")
    if sha(fit) != frozen["fit_sha256"] or sha(root/"fit-request.json") != frozen["selection_request_sha256"]:
        raise ValueError("selection differs from frozen experiment")
    refs = {}
    for key, model in MODELS.items():
        directory = root/"audit"/key
        bound = read(directory/"audit-lock.json")
        if bound["policy_file_sha256"]!=sha(root/"frozen.json") or bound["panels_sha256"]!=sha(root/"protocol.json"):
            raise ValueError("model bank was not bound before measurement")
        tok_file = root/"tokens"/key/"documents.jsonl"
        if sha(tok_file)!=bound["tokens_sha256"]:
            raise ValueError("different input tokens")
        tok = Tokenizer.from_file(str(root.parent/"models"/Path(*model)/"tokenizer.json"))
        rows = [json.loads(line) for line in tok_file.read_bytes().splitlines()]
        raw = {}
        for material,panel in proto["panels"].items():
            file=root/panel["path"]
            if sha(file)!=panel["sha256"]:
                raise ValueError("audit raw text bytes changed")
            for line in file.read_bytes().splitlines():
                item = json.loads(line)
                if doc_key(item["text"].encode())!=item["document"]:
                    raise ValueError("mismatched external document identity")
                raw[material,item["document"]] = item["text"]
        if len(rows)!=len(raw):
            raise ValueError("raw and token document counts diverge")
        for row in rows:
            txt = raw.pop((row["material"],row["document"]))
            if (tok.encode(txt,add_special_tokens=False).ids!=row["tokens"] or
                    tok.decode(row["tokens"],skip_special_tokens=False)!=txt):
                raise ValueError("complete text does not round-trip")
        measured=read(directory/"measured.json")
        if not measured["parent_restored"] or measured["resources"]["emitted_tokens"]!=0:
            raise ValueError("bank restoration or external scoring control failed")
        refs[key]=dict(**measured["bank"],parent_sha256=measured["parent_sha256"],
                       edit_sha256=measured["direction_sha256"],panel_sha256=bound["tokens_sha256"])
    materials={k:v["ids"] for k,v in proto["panels"].items()}
    run_worker(root,"audit-result",dict(op="material_robust_policy",operation="audit",banks=refs,
               materials=materials,material_weights={m:1/len(materials) for m in materials},
               bootstrap=frozen["bootstrap"],force_splits=True,fit_report=dict(path=str(fit),sha256=sha(fit))))
