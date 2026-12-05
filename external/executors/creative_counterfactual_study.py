"""Freeze executable source-withdrawal models before measuring the withheld parent state."""
import argparse
from collections import defaultdict
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from statistics import fmean
import tempfile

import torch

from atlas_runtime.adapters import load as load_parent
from atlas_runtime.loop_reference import reference_logits
from . import creative_counterfactual_operator as operator


KNOWN = ("00", "01", "11")
FULL = (*KNOWN, "10")
UNIT = "odds@1"


def get(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, obj):
    """Publish immutable named evidence without exposing a partial receipt."""
    data = (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    try:
        try:
            os.link(temp.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Another frozen result already exists at {path}")
    finally:
        Path(temp.name).unlink(missing_ok=True)


def distribution_hash(logp):
    return hashlib.sha256(logp.contiguous().numpy().astype("<f4", copy=False).tobytes()).hexdigest()


def load_model(document):
    checkpoint = document["checkpoint"]
    path = Path(checkpoint["path"])
    if sha(path / "model.safetensors") != checkpoint["files_sha256"]["model.safetensors"]:
        raise ValueError("Parent checkpoint changed")
    return load_parent(str(path.resolve()), device="cpu", dtype=torch.bfloat16,
                       local_files_only=True, trust_remote_code=False).model.eval()


def observe(model, row, cells):
    if not set(cells) <= set(row["conditions"]):
        raise ValueError("Requested an undisclosed source cell")
    target = row["reference_token_ids"]
    labels = torch.tensor(target)[:, None]
    keep_tail = "logits_to_keep" in inspect.signature(model.forward).parameters
    logs = {}
    for cell in cells:
        src = row["conditions"][cell]
        if hashlib.sha256(src["input_text"].encode()).hexdigest() != src["input_sha256"]:
            raise ValueError("Prompt fingerprint mismatch")
        logits = reference_logits(model, "cpu", src["input_token_ids"], target, keep_tail)
        logs[cell] = logits.float().log_softmax(-1)
        difference = (logs[cell].gather(1, labels).flatten() - torch.tensor(src["token_log_probs"])).abs().max()
        if difference.item() > 2e-5:
            raise ValueError(f"Parent coordinate replay differs for {row['id']} {cell}: {difference}")
    return logs


def summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["book"]].append(row)
    versions = rows[0]["scores"]
    output = {}
    for name in versions:
        by_book = {b: {k: fmean(r["scores"][name][k] for r in values)
                       for k in values[0]["scores"][name]} for b, values in groups.items()}
        output[name] = {"by_book": by_book}
        output[name].update({k: fmean(entry[k] for entry in by_book.values())
                             for k in next(iter(by_book.values()))})
    return output


def select(train, dev, protocol):
    finalists = [UNIT, "keep_joint"]
    for family in protocol["operators"]:
        options = [name for name in train if name.startswith(family + "@")]
        finalists.append(min(options, key=lambda n: (train[n]["kl"], train[n]["tv"], float(n.split("@")[1]))))
    finalists = list(dict.fromkeys(finalists))
    def order(name):
        dose = 0 if name == "keep_joint" else float(name.split("@")[1])
        return dev[name]["kl"], dev[name]["tv"], dose, name
    baseline = dev["keep_joint"]
    eligible = [n for n in finalists if n != "keep_joint" and dev[n]["kl"] < baseline["kl"]
                and all(dev[n]["by_book"][b][k] <= v[k] for b, v in baseline["by_book"].items()
                        for k in ("kl", "tv"))]
    return {"train_finalists": finalists, "eligible_on_dev": eligible,
            "selected": min(eligible, key=order) if eligible else "keep_joint",
            "challenger": min((n for n in finalists if n != "keep_joint"), key=order)}


def versions_for(freeze):
    return list(dict.fromkeys(["keep_joint", UNIT, freeze["choice"]["selected"],
                               freeze["choice"]["challenger"], "unconditioned"]))


def source_table(row):
    return {cell: r["mean_log_prob_32"] for cell, r in row["conditions"].items()}


def development(args, protocol, ident):
    data = get(args.observations)
    model = load_model(data)
    versions = ["keep_joint", "unconditioned",
                *(f"{f}@{s:g}" for f in protocol["operators"] for s in protocol["strengths"])]
    rows = []
    for row in data["rows"]:
        logs = observe(model, row, FULL)
        target = torch.tensor(row["reference_token_ids"])
        scores = {name: operator.scores_against_parent(pred, logs["10"], target)
                  for name, pred in operator.named_predictions(logs, versions)}
        rows.append({"id": row["id"], "book": row["book"], "split": row["split"],
                     "observed_factorial": operator.factorial(source_table(row)), "scores": scores})
        print("development", row["id"], flush=True)
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    if {r["book"] for r in train_rows} & {r["book"] for r in dev_rows} or len(train_rows) + len(dev_rows) != len(rows):
        raise ValueError("Overlapping or undeclared selection split")
    train, dev = summaries(train_rows), summaries(dev_rows)
    archive = args.out / "development_scores.json"
    publish(archive, {"rows": rows, "train": train, "dev": dev, "target": "p10", "versions": versions})
    frozen = {"identity": ident, "parent_checkpoint": data["checkpoint"]["files_sha256"],
              "source_development_sha256": sha(args.observations), "development_scores_sha256": sha(archive),
              "fit_books": sorted({r["book"] for r in rows}), "choice": select(train, dev, protocol)}
    publish(args.out / "freeze.json", frozen)
    print("frozen:", frozen["choice"], flush=True)


def virtual_outputs(logs, versions, row):
    target = torch.tensor(row["reference_token_ids"])
    index = target[:, None]
    unit = next(operator.named_predictions(logs, [UNIT]))[1]
    gap = (unit.exp() - logs["11"].exp()).abs()
    priority = .5 * gap.sum(-1, dtype=torch.float64).mean().item()
    pos, vocab_id = divmod(int(gap.argmax()), gap.shape[1])
    def read(logp):
        gold = logp.gather(1, index).flatten().tolist()
        return {"gold_mean_logp_32": fmean(gold), "witness_token_probability": float(logp[pos, vocab_id].exp())}
    known = {c: read(logs[c]) for c in KNOWN}
    commits = {}
    for name, pred in operator.named_predictions(logs, versions):
        commits[name] = {"sha256_f32le_log_probs": distribution_hash(pred), "coordinates": read(pred),
                         "gold_token_logp": pred.gather(1, index).flatten().tolist()}
    return priority, {"position": pos, "vocabulary_id": vocab_id, "shape": list(gap.shape)}, known, commits


def check_freeze(args, data, ident):
    frozen = get(args.out / "freeze.json")
    if (frozen["identity"] != ident or frozen["parent_checkpoint"] != data["checkpoint"]["files_sha256"]
            or sha(args.out / "development_scores.json") != frozen["development_scores_sha256"]):
        raise ValueError("Mismatch with the frozen predictor")
    if {r["book"] for r in data["rows"]} & set(frozen["fit_books"]):
        raise ValueError("Fresh book used during selection")
    if any(set(r["conditions"]) != set(KNOWN) for r in data["rows"]):
        raise ValueError("A prediction must receive exactly the three disclosed cells")
    return frozen


def predict(args, ident):
    data = get(args.observations)
    frozen = check_freeze(args, data, ident)
    versions = versions_for(frozen)
    model = load_model(data)
    records = {}
    model_dir = args.out / "real-before-reveal"
    for row in data["rows"]:
        logs = observe(model, row, KNOWN)
        priority, witness, known, commits = virtual_outputs(logs, versions, row)
        models = {}
        for name, value in commits.items():
            source = {"model": data["checkpoint"]["revision"], "row_id": row["id"], "visibility": list(KNOWN),
                      "hypothesis": name, "predicted_cell": "10", "token_coordinate": witness,
                      "disclosure_sha256": sha(args.observations)}
            models[name] = operator.save_source_model(model_dir, dict(known, **{"10": value["coordinates"]}), source)
        records[row["id"]] = {"book": row["book"], "priority_tv": priority, "witness_coordinate": witness,
                              "seen_inputs": {c: row["conditions"][c]["input_sha256"] for c in KNOWN},
                              "reference_token_ids": row["reference_token_ids"], "known_coordinates": known,
                              "predictions": commits, "atlas_model_paths": models}
        print("virtual", row["id"], flush=True)
    order = sorted(records, key=lambda key: (-records[key]["priority_tv"], key))
    chosen = records[order[0]]
    paths = chosen["atlas_model_paths"]
    request = {"op": "linear_equivalence", "left": {"path": paths["keep_joint"]},
               "right": {"path": paths[UNIT]},
               "probes": [{"start": "joint", "word": word} for word in
                          ([], ["hide_history"], ["hide_history", "hide_outline"])]}
    publish(model_dir / "compare.json", request)
    publish(args.out / "predictions.json",
            {"freeze_sha256": sha(args.out / "freeze.json"), "disclosed_sha256": sha(args.observations),
             "priority_order": order, "native_witness_id": order[0], "versions": versions, "rows": records})
    print("predictions", sha(args.out / "predictions.json"), "first:", order[0], flush=True)


def budget_curve(rows, order, name):
    losses = {r["id"]: r["scores"][name]["kl"] for r in rows}
    n = len(rows)
    return [{"parent_queries": k, "priority_residual_kl": math.fsum(losses[i] for i in order[k:]) / n,
             "random_expected_residual_kl": (1 - k / n) * fmean(losses.values())} for k in range(n + 1)]


def audit(args, ident):
    disclosed = get(args.observations)
    frozen = check_freeze(args, disclosed, ident)
    pred = get(args.out / "predictions.json")
    truth = get(args.reveal)
    if (pred["freeze_sha256"] != sha(args.out / "freeze.json") or pred["disclosed_sha256"] != sha(args.observations)
            or truth["checkpoint"]["files_sha256"] != frozen["parent_checkpoint"]):
        raise ValueError("Prediction or audit provenance mismatch")
    by_id = {r["id"]: r for r in disclosed["rows"]}
    order = pred["priority_order"]
    if (set(by_id) != set(order) or [r["id"] for r in truth["rows"]] != order or
            len(by_id) != len(order) or any(set(r["conditions"]) != {"10"} for r in truth["rows"])):
        raise ValueError("Parent audit must follow the frozen order and contain only H-alone")
    model = load_model(disclosed)
    rows = []
    for reveal in truth["rows"]:
        row = by_id[reveal["id"]]
        committed = pred["rows"][reveal["id"]]
        if row["reference_token_ids"] != reveal["reference_token_ids"] or row["book"] != reveal["book"]:
            raise ValueError("Physical target or book changed at the reveal")
        logs = observe(model, row, KNOWN)
        # Reconstruct and attest each full-vocabulary prediction before reading the hidden distribution.
        for name, estimate in operator.named_predictions(logs, pred["versions"]):
            if distribution_hash(estimate) != committed["predictions"][name]["sha256_f32le_log_probs"]:
                raise ValueError(f"Virtual prediction did not replay: {row['id']} {name}")
        actual = observe(model, reveal, ("10",))["10"]
        labels = torch.tensor(row["reference_token_ids"])
        scores = {name: operator.scores_against_parent(estimate, actual, labels)
                  for name, estimate in operator.named_predictions(logs, pred["versions"])}
        cells = {**source_table(row), **source_table(reveal)}
        rows.append({"id": row["id"], "book": row["book"], "author_logps": cells,
                     "observed_factorial": operator.factorial(cells), "scores": scores})
        if row["id"] == pred["native_witness_id"]:
            w = committed["witness_coordinate"]
            actual_read = {"gold_mean_logp_32": fmean(actual.gather(1, labels[:, None]).flatten().tolist()),
                           "witness_token_probability": float(actual[w["position"], w["vocabulary_id"]].exp())}
            observed_path = operator.save_source_model(args.out / "real-after-reveal",
                dict(committed["known_coordinates"], **{"10": actual_read}),
                {"row_id": row["id"], "kind": "all four cells observed at the parent", "audit_sha256": sha(args.reveal)})
            witness = {"row_id": row["id"], "position": w, "actual": actual_read,
                       "atlas_observed_path": observed_path, "predicted": {
                           name: p["coordinates"] for name, p in committed["predictions"].items()}}
        print("audited", row["id"], flush=True)
    aggregate = summaries(rows)
    publish(args.out / "audit.json", {"freeze_sha256": pred["freeze_sha256"],
            "predictions_sha256": sha(args.out / "predictions.json"), "parent_reveal_sha256": sha(args.reveal),
            "rows": rows, "metrics": aggregate, "native_witness": witness,
            "query_budget": {name: budget_curve(rows, order, name) for name in pred["versions"]},
            "blinded_choice": frozen["choice"]})
    print("metrics", {k: (v["kl"], v["tv"]) for k, v in aggregate.items()}, flush=True)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    protocol_file = args.out / "protocol.json"
    ident = {"protocol_sha256": sha(protocol_file), "operator_sha256": sha(Path(operator.__file__)),
             "runner_sha256": sha(Path(__file__)), "torch": torch.__version__, "threads": args.threads}
    if args.phase == "development":
        development(args, get(protocol_file), ident)
    elif args.phase == "predict":
        predict(args, ident)
    else:
        if args.reveal is None:
            raise ValueError("Audit requires a separately published parent reveal")
        audit(args, ident)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("development", "predict", "audit"))
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reveal", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
