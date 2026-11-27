"""Prepare disjoint query panels and ordinary Atlas Agent tasks. No model generates text."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def specimen_panels(recipe, destination):
    from .cache_query_model import specimen

    model = specimen(recipe["seed"], vocab_size=recipe["vocab_size"], width=recipe["width"])
    model.config.register_for_auto_class()
    model.register_for_auto_class("AutoModelForCausalLM")
    checkpoint = destination/"checkpoint"
    model.save_pretrained(checkpoint)
    panels = {}
    seen = set()
    vocab = recipe["vocab_size"]
    for name, panel in recipe["panels"].items():
        rng = random.Random(panel["seed"])
        rows = []
        for i in range(panel["prefixes"]):
            prefix = tuple(rng.randrange(vocab-3) for _ in range(recipe["prefix_length"]))
            if prefix in seen:
                raise ValueError("two specimen panels drew the same prefix")
            seen.add(prefix)
            queries = [dict(id="a", source="first", tokens=[vocab-3]), dict(id="b", source="second", tokens=[vocab-2])]
            if name not in ("fit", "confirmation_frame"):
                queries.append(dict(id="a-minus-b", source="contrast", tokens=[vocab-1]))
            rows.append(dict(id=f"{name}-{i}", prefix=prefix, queries=queries))
        panels[name] = rows
    return checkpoint, panels


def language_panels(recipe, checkpoint, corpus):
    from transformers import AutoTokenizer

    source = recipe["corpus"]
    with corpus.open("rb") as f:
        raw = f.read(source["bytes"])
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("validation bytes do not match the recipe")
    # The specified byte range can end midway through a story or a UTF-8 character.
    parts = raw.split(source["separator"].encode("utf8"))[:-1]
    documents = list(dict.fromkeys(story.strip() for story in parts if story.strip()))
    random.Random(recipe["seed"]).shuffle(documents)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    panels = {}
    n = recipe["suffix_length"]
    seen = set()
    for name, panel in recipe["panels"].items():
        rows = []
        length = panel["prefix_length"]
        while len(rows) < panel["prefixes"]:
            if not documents:
                raise ValueError("the supplied corpus ran out of distinct sufficiently long documents")
            text = documents.pop()
            ids = tokenizer.encode(text.decode("utf8"), add_special_tokens=False)
            prefix = tuple(ids[:length])
            if len(ids) < length+n or prefix in seen:
                continue
            seen.add(prefix)
            doc = hashlib.sha256(text).hexdigest()
            queries = [dict(id="original", source="continuation", tokens=ids[length:length+n]),
                       dict(id="echo", source="prefix_echo", tokens=ids[:n])]
            rows.append(dict(id=doc, prefix=prefix, queries=queries))
        panels[name] = rows
    # Allocate donors after all prefix documents. Each donor contributes to a single unit.
    for name, rows in panels.items():
        if name in ("fit", "confirmation_frame"):
            continue
        offset = recipe["panels"][name]["prefix_length"]
        for row in rows:
            while documents:
                donor = documents.pop()
                ids = tokenizer.encode(donor.decode("utf8"), add_special_tokens=False)
                if len(ids) >= offset+n:
                    break
            else:
                raise ValueError("the corpus ran out of independent suffix donors")
            donor_id = hashlib.sha256(donor).hexdigest()
            row["queries"].append(dict(id="foreign", source="other_document", tokens=ids[offset:offset+n],
                                       suffix_document=donor_id, units=[row["id"], donor_id]))
    return panels


def prepare(recipe, kind, destination, checkpoint=None, corpus=None):
    from atlas_runtime.finite_policy_confirmation import frame_entry, sample_ids

    destination.mkdir(parents=True, exist_ok=False)
    section = recipe[kind]
    if kind == "specimen":
        checkpoint, panels = specimen_panels(section, destination)
    else:
        if checkpoint is None or corpus is None:
            raise ValueError("language study needs a pretrained checkpoint and the specified validation bytes")
        panels = language_panels(section, checkpoint, corpus)
    study = dict(section["study"])
    if "confirmation_frame" in panels:
        frame = panels.pop("confirmation_frame")
        cfg = dict(section["confirmation"], frame={r["id"]:frame_entry(r) for r in frame})
        sample = sample_ids(cfg["frame"], cfg["sample_prefixes"], cfg["seed"])
        panels["sample"] = [r for r in frame if r["id"] in sample]
        panels["complement"] = [r for r in frame if r["id"] not in sample]
        study["confirmation"] = cfg
    task = task_for_panels(study, kind, destination, checkpoint, panels)
    _write(destination/"task.json", task)
    return task


def task_for_panels(study, kind, destination, checkpoint, panels):
    def bind(step, pointer):
        return dict(kind="step", step=step, schema="application/json", pointer=pointer)
    steps, panel_refs = [], {}
    for name, rows in panels.items():
        path = destination/(name+"-inputs.json")
        _write(path, rows)
        panel = dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        panel_refs[name] = panel
        step = dict(id=name, kind="worker", options={"device": "cpu"},
                    request=dict(op="cache_policy_study", model=str(checkpoint.resolve()), panel=panel, study=study))
        if name != "fit":
            step["bindings"] = {"frozen": bind("fit", "/frozen")}
        if name in ("sample", "complement"):
            step["request"]["selected_only"] = True
            step["request"]["frame_partition"] = name
        if name == "complement":
            step["bindings"].update(decision=bind("decision","/decision"), sample_report=bind("sample",""))
            step["request"]["sample_panel"] = panel_refs["sample"]
        steps.append(step)
        if name in ("sample", "complement"):
            bindings = dict(frozen=bind("fit", "/frozen"), report=bind(name, ""))
            operation = dict(op="finite_policy_confirmation", study=study, panel=panel)
            if name == "complement":
                bindings["decision"] = bind("decision", "/decision")
                bindings["sample_report"] = bind("sample", "")
                operation["sample_panel"] = panel_refs["sample"]
            steps.append(dict(id="decision" if name == "sample" else "verify", kind="worker", options={"device":"cpu"},
                              request=operation, bindings=bindings))
    task = dict(id="cache-queries-"+kind, goal="对同一前缀的不同后续查询实测缓存精度，冻结选择后换前缀复核",
                budget=len(steps), steps=steps)
    return task


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("kind", choices=("specimen", "language"))
    parser.add_argument("destination", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.recipe.read_bytes()), args.kind, args.destination, args.checkpoint, args.corpus)
    print(args.destination/"task.json")
