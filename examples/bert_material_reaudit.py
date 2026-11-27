"""Measure paired masked-token losses on a local encoder checkpoint."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean

from atlas_runtime.group_shift import GROUP_SHIFT_SCHEMA
from atlas_runtime.loss_panel import CONTRAST_SCHEMA, PANEL_SCHEMA
from atlas_runtime.prequential import REPORT_SCHEMA

from .shared_forward_research import invoke, read, save


MATERIALS = ("story", "manual", "code")
DOCUMENTS_PER_MATERIAL = 4
LENGTH = 32
MASK_ORDINALS = (5, 13)
TEMPERATURES = {"cold": 0.75, "parent": 1.0, "warm": 1.25}
RADIUS_NATS = 0.075
TOLERANCE = 1e-6


def checkpoint_files(model):
    weights = next((model / name for name in ("model.safetensors", "pytorch_model.bin")
                    if (model / name).is_file()), None)
    if weights is None:
        raise ValueError("an unsharded model.safetensors or pytorch_model.bin is required")
    vocab = (model / "vocab.txt").read_bytes()
    return {"name": model.parent.name, "id": model.name, "weight_file": weights.name,
            "weight_sha256": sha256(weights.read_bytes()).hexdigest(),
            "config_sha256": sha256((model / "config.json").read_bytes()).hexdigest(),
            "vocab_sha256": sha256(vocab).hexdigest(),
            "vocab_sequence_sha256": sha256(b"\n".join(vocab.splitlines())).hexdigest()}


def freeze(model, materials):
    from transformers import AutoConfig, AutoTokenizer, BertTokenizer

    checkpoint = checkpoint_files(model)
    if (model / "tokenizer.json").is_file():
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    else:
        tokenizer = BertTokenizer(str(model / "vocab.txt"), do_lower_case=True)
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("the WordPiece vocabulary differs from the model class axis")
    ordered_vocab = tokenizer.convert_ids_to_tokens(list(range(config.vocab_size)))
    vocab_id_digest = sha256("\n".join(ordered_vocab).encode()).hexdigest()
    if vocab_id_digest != checkpoint["vocab_sequence_sha256"]:
        raise ValueError("the tokenizer class IDs differ from the checkpoint WordPiece list")
    ids, masks, events, documents = [], [], [], []
    corpora = {}
    for material in MATERIALS:
        filepath = materials / f"{material}.jsonl"
        raw = filepath.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()][:DOCUMENTS_PER_MATERIAL]
        if len(rows) != DOCUMENTS_PER_MATERIAL:
            raise ValueError(f"{material} has too few documents for the declared panel")
        corpora[material] = {"file": filepath.name, "sha256": sha256(raw).hexdigest()}
        for row in rows:
            text = row["text"]
            encoded = tokenizer(text, padding="max_length", truncation=True, max_length=LENGTH)
            original, mask = encoded["input_ids"], encoded["attention_mask"]
            candidates = [i for i, (token, active) in enumerate(zip(original, mask, strict=True))
                          if active and token not in tokenizer.all_special_ids]
            if len(candidates) < max(MASK_ORDINALS):
                raise ValueError(f"{row['document']} has too few known non-special WordPieces")
            masked_positions = [candidates[ordinal - 1] for ordinal in MASK_ORDINALS]
            observed = original.copy()
            batch = len(ids)
            for position in masked_positions:
                observed[position] = tokenizer.mask_token_id
                events.append({"index": [batch, position], "target": original[position],
                               "document": row["document"], "material": material})
            ids.append(observed)
            masks.append(mask)
            documents.append({"document": row["document"], "material": material, "source": row["source"],
                              "text_sha256": sha256(text.encode()).hexdigest(), "positions": masked_positions})
    if len({doc["document"] for doc in documents}) != len(documents):
        raise ValueError("the frozen documents must have distinct identities")
    return {
        "checkpoint": checkpoint,
        "tokenizer": {"class": type(tokenizer).__name__, "vocab_id_sequence_sha256": vocab_id_digest,
                      "assets": {name: sha256((model / name).read_bytes()).hexdigest()
                                 for name in ("vocab.txt", "tokenizer.json", "tokenizer_config.json")
                                 if (model / name).is_file()}},
        "corpora": corpora, "documents": documents, "input_ids": ids, "attention_mask": masks,
        "observations": events, "shape": [len(ids), LENGTH, config.vocab_size], "temperatures": TEMPERATURES,
        "design": {"selection": "first four records per material in archived file order",
                   "masking": "ordinal positions among known non-special WordPieces, jointly masked within each row",
                   "mask_ordinals": list(MASK_ORDINALS), "wordpiece_length_with_padding": LENGTH,
                   "expert_prior": {name: 1 / len(TEMPERATURES) for name in TEMPERATURES},
                   "material_prior": {name: 1 / len(MATERIALS) for name in MATERIALS},
                   "contrast": {"parent": "parent", "alternative": "warm"},
                   "radius_nats": RADIUS_NATS, "absolute_agreement_tolerance": TOLERANCE},
    }


def research(model, lock, tag):
    size = len(lock["observations"]) * len(lock["temperatures"]) * 8
    view = {"schema": PANEL_SCHEMA, "retained_bytes": size, "consumer": {
        "source": "output", "shape": lock["shape"],
        "project": {"name": "categorical_log_scores", "options": {
            "observations": lock["observations"], "temperatures": lock["temperatures"],
        }},
    }}
    request = {"model": str(model), "max_projection_bytes": size, "kwargs": {
        name: {"$tensor": {"dtype": "int64", "values": lock[name]}}
        for name in ("input_ids", "attention_mask")
    }}
    design = lock["design"]
    return {"id": tag, "goal": "Measure paired masked-token temperatures and the material mixture sensitivity",
            "budget": 6, "derive": {
                "inputs": {},
                "sources": {"masked_batch": {"request": request, "options": {"device": "cpu"},
                                             "views": {"expert_losses": view}}},
                "methods": {
                    "contrast": {"operation": "worker:material_loss_contrast", "request": design["contrast"]},
                    "shift": {"operation": "worker:group_shift", "request": {
                        "prior": design["material_prior"], "radius_nats": design["radius_nats"],
                    }},
                },
                "targets": [PANEL_SCHEMA, REPORT_SCHEMA, CONTRAST_SCHEMA, GROUP_SHIFT_SCHEMA],
                "limits": {"source_calls": 1, "retained_bytes": size},
            }}


def reference_logits(model, lock, reference_class=None):
    from collections.abc import Mapping
    import numpy as np
    import scipy
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForPreTraining, PreTrainedModel

    def matching_tensors(value, pointer=()):
        if isinstance(value, torch.Tensor):
            if list(value.shape) == lock["shape"]:
                yield pointer, value
        elif isinstance(value, Mapping):
            for key, child in value.items():
                yield from matching_tensors(child, (*pointer, key))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                yield from matching_tensors(child, (*pointer, index))

    declared = AutoConfig.from_pretrained(model, local_files_only=True).architectures or []
    loader = AutoModelForPreTraining
    if reference_class is not None:
        if reference_class not in declared:
            raise ValueError(f"{reference_class} is absent from the checkpoint's architecture declaration {declared}")
        loader = getattr(transformers, reference_class)
        if not issubclass(loader, PreTrainedModel):
            raise ValueError(f"{reference_class} must be a Transformers checkpoint class")
    checkpoint, loading = loader.from_pretrained(
        model, local_files_only=True, output_loading_info=True,
    )
    nonempty = {key: list(value) for key, value in loading.items() if value}
    if nonempty:
        raise ValueError(f"the reference checkpoint did not load exactly: {nonempty}")
    checkpoint.eval()
    with torch.inference_mode():
        output = checkpoint(input_ids=torch.tensor(lock["input_ids"]),
                            attention_mask=torch.tensor(lock["attention_mask"]))
    matches = list(matching_tensors(output))
    if len(matches) != 1:
        raise ValueError("independent forward tensor shape must identify a single output")
    pointer, tensor = matches[0]
    scores = tensor.detach().cpu().numpy()
    return scores, {"class": type(checkpoint).__name__, "loader": loader.__name__,
                    "declared_architectures": declared, "matching_pointer": pointer,
                    "shape": list(scores.shape), "dtype": str(scores.dtype), "forwards": 1,
                    "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                                 "numpy": np.__version__, "scipy": scipy.__version__}}


def independent_bound(values, prior, radius):
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import logsumexp, xlogy

    largest = np.max(values)
    best = values == largest
    if radius >= -math.log(float(np.sum(prior[best]))):
        return float(largest)
    if not radius:
        return float(prior @ values)
    scaled = (values - largest) / np.ptp(values)
    log_prior = np.log(prior)

    def tilted(beta):
        weighted = log_prior + beta * scaled
        return np.exp(weighted - logsumexp(weighted))

    def residual(beta):
        q = tilted(beta)
        return float(np.sum(xlogy(q, q / prior))) - radius

    upper = 1.0
    while residual(upper) < 0:
        upper *= 2
    return float(tilted(brentq(residual, 0, upper, xtol=1e-13)) @ values)


def verified_forward_attempt(task, lock):
    attempt, = (latest for step in task["steps"] if (latest := step["attempts"][-1])["request"]["kind"] == "worker"
                and latest["request"]["request"]["op"] == "forward_observe")
    kwargs = attempt["request"]["request"]["kwargs"]
    if set(kwargs) != {"input_ids", "attention_mask"}:
        raise ValueError("the executed forward has unexpected model inputs")
    for name, value in kwargs.items():
        if value != {"$tensor": {"dtype": "int64", "values": lock[name]}}:
            raise ValueError(f"the executed {name} differs from the frozen tokenizer output")
    return attempt, sha256(json.dumps(kwargs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify(directory, model, lock, reference_class=None):
    import numpy as np
    from scipy.special import logsumexp, xlogy

    results = read(directory / "result.json")
    attempt_report = read(directory / "attempts.json")
    attempts = attempt_report["steps"]
    observations = [step for step in attempts.values() if step["op"] == "forward_observe"]
    if len(observations) != 1 or observations[0]["n_forward"] != 1 or any(
            step["n_forward"] != 0 for step in attempts.values() if step["op"] != "forward_observe"):
        raise ValueError("only the single source step may call the model")
    task = read(attempt_report["task"])
    source, input_digest = verified_forward_attempt(task, lock)
    forward = json.loads(Path(source["artifact"]).read_bytes().splitlines()[-1])["done"]["output"]["value"]
    tensor_receipt, = forward["consumers"].values()
    if tensor_receipt["address"]["path"] or tensor_receipt["origin"] != "forward" or tensor_receipt["shape"] != lock["shape"]:
        raise ValueError("the real forward must discover the selected tensor by shape")
    panel, mixed, contrast, shifted = (results["values"][key] for key in
                                      (PANEL_SCHEMA, REPORT_SCHEMA, CONTRAST_SCHEMA, GROUP_SHIFT_SCHEMA))
    if panel["temperatures"] != lock["temperatures"] or panel["class_count"] != lock["shape"][-1]:
        raise ValueError("the emitted panel changed its temperature or class domain")
    reference, facts = reference_logits(model, lock, reference_class)
    if tensor_receipt["matched_path"] != list(facts["matching_pointer"]):
        raise ValueError("shape selection found different outputs")
    names = list(lock["temperatures"])
    independent, measured = [], []
    for locked, actual in zip(lock["observations"], panel["observations"], strict=True):
        if {key: actual[key] for key in locked} != locked:
            raise ValueError("the measured coordinates differ from the frozen request")
        logits = reference[tuple(locked["index"])].astype(np.float64)
        target = locked["target"]
        scaled = [(logits - np.max(logits)) / lock["temperatures"][name] for name in names]
        independent.append([logsumexp(row) - row[target] for row in scaled])
        measured.append([actual["losses"][name] for name in names])
    independent = np.asarray(independent)
    evidence = {"max_event_nll_abs_difference": float(np.max(np.abs(independent - measured)))}
    design = lock["design"]
    if mixed["state"]["prior"] != design["expert_prior"]:
        raise ValueError("the prequential prior differs from the frozen study")
    expert_prior = np.array([design["expert_prior"][name] for name in names])
    expected_experts = independent.sum(axis=0)
    expected_mixed = -logsumexp(np.log(expert_prior) - expected_experts)
    expected_previous = -logsumexp(np.log(expert_prior) - independent[:-1].sum(axis=0))
    evidence.update(mixed_nll_abs_difference=abs(mixed["state"]["mixed_nll"] - expected_mixed),
                    final_event_abs_difference=abs(mixed["next_token_nll"] - (expected_mixed - expected_previous)),
                    expert_bound_abs_difference=abs(mixed["mixture_nll_upper"]
                                                    - np.min(expected_experts - np.log(expert_prior))),
                    expert_totals_max_abs_difference=max(abs(mixed["state"]["cumulative"][name] - total)
                                                       for name, total in zip(names, expected_experts, strict=True)))
    if mixed["state"]["events"] != len(lock["observations"]):
        raise ValueError("prequential computation did not consume the whole loss panel")

    first = names.index(design["contrast"]["parent"])
    second = names.index(design["contrast"]["alternative"])
    grouped = {name: {} for name in MATERIALS}
    for row, change in zip(lock["observations"], independent[:, second] - independent[:, first], strict=True):
        grouped[row["material"]].setdefault(row["document"], []).append(change)
    means = {material: {doc: fmean(values) for doc, values in docs.items()} for material, docs in grouped.items()}
    changes = {material: fmean(docs.values()) for material, docs in means.items()}
    evidence["document_max_abs_difference"] = max(abs(mean - contrast["document_changes"][material][doc])
                                                 for material in MATERIALS for doc, mean in means[material].items())
    evidence["material_max_abs_difference"] = max(abs(changes[name] - contrast["changes"][name]) for name in MATERIALS)
    prior = np.array([design["material_prior"][name] for name in MATERIALS])
    prior /= prior.sum()
    material_values = np.array([changes[name] for name in MATERIALS])
    radius = design["radius_nats"]
    expected_bound = independent_bound(material_values, prior, radius)
    witness = np.array([shifted["witness"][name] for name in MATERIALS])
    witness /= witness.sum()
    witness_kl = float(np.sum(xlogy(witness, witness / prior)))
    witness_mean = float(witness @ material_values)
    evidence.update(nominal_abs_difference=abs(shifted["nominal"] - float(prior @ material_values)),
                    upper_abs_difference=abs(shifted["upper"] - expected_bound),
                    witness_mean_abs_difference=abs(shifted["witness_mean"] - witness_mean),
                    witness_kl_abs_difference=abs(shifted["witness_kl_nats"] - witness_kl),
                    upper_minus_independent=shifted["upper"] - expected_bound)
    tolerance = design["absolute_agreement_tolerance"]
    if (not all(math.isfinite(error) and abs(error) <= tolerance for error in evidence.values())
            or witness_kl > radius + tolerance or witness_mean > shifted["upper"] + tolerance):
        raise ValueError(f"independent reference failed the frozen tolerance: {evidence}")
    return {
        "panel_lock": lock, "checks": evidence, "independent_reference": facts,
        "atlas": {"forwards": 1, "steps": attempts, "declared_cost": results["plan"]["declared_cost"],
                  "tensor": {key: tensor_receipt[key] for key in ("matched_path", "shape", "dtype", "origin", "selection_bytes")},
                  "forward_kwargs_sha256": input_digest,
                  "retained_projection_bytes": forward["projected_payload_bytes"],
                  "adapter": forward["model"]["adapter"],
                  "events": mixed["state"]["events"], "mixed_nll": mixed["state"]["mixed_nll"],
                  "expert_nll": mixed["state"]["cumulative"], "document_changes": contrast["document_changes"],
                  "material_changes": contrast["changes"], "group_shift": shifted, "observations": panel["observations"]},
        "scipy": {"mixed_nll": float(expected_mixed), "worst_mean": expected_bound, "witness_kl_nats": witness_kl,
                  "witness_mean": witness_mean},
        "scope": "Paired conditional masked-token events in these 12 rows. The KL ball varies the three material weights.",
    }


def shared_panel(current, previous):
    a, b = current["checkpoint"], previous["checkpoint"]
    same_raw_vocab = a["vocab_sha256"] == b["vocab_sha256"]
    same_vocab_ids = same_raw_vocab or (
        a.get("vocab_sequence_sha256") is not None and a.get("vocab_sequence_sha256") == b.get("vocab_sequence_sha256")
    )
    for field in ("corpora", "documents", "input_ids", "attention_mask", "observations", "shape", "temperatures", "design"):
        if current[field] != previous[field]:
            raise ValueError(f"the checkpoint does not reproduce the frozen {field}")
    if not same_vocab_ids:
        raise ValueError("the checkpoint vocabularies map classes to different WordPiece dictionaries")
    previous_tokenizer = previous.get("tokenizer")
    current_tokenizer = current["tokenizer"]
    if (previous_tokenizer is not None
            and current_tokenizer["vocab_id_sequence_sha256"] != previous_tokenizer["vocab_id_sequence_sha256"]):
        raise ValueError("the actual tokenizer dictionaries assign different class IDs")
    return {"vocabulary_sha256": {"current": a["vocab_sha256"], "previous": b["vocab_sha256"]},
            "same_vocab_file_bytes": same_raw_vocab, "same_vocabulary_id_sequence": same_vocab_ids,
            "tokenizers": {"current": current_tokenizer, "previous": previous_tokenizer},
            "same_token_ids_and_masks": True, "same_events_and_temperatures": True}


def compare_models(current, previous, shared):
    a, b = current["atlas"]["material_changes"], previous["atlas"]["material_changes"]
    return {"checkpoints": {"current": current["panel_lock"]["checkpoint"],
                            "previous": previous["panel_lock"]["checkpoint"]}, "panel": shared,
            "unit": "nats per observed event, averaged within document then material",
            "change": {material: {"current": a[material], "previous": b[material],
                                  "current_minus_previous": a[material] - b[material]}
                       for material in MATERIALS},
            "material_order_low_to_high": {"current": sorted(a, key=a.get), "previous": sorted(b, key=b.get)},
            "scope": "Compare the same measured masks and temperatures on the two checkpoint revisions."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("panels", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--reference-class", help="Use a model class declared by the checkpoint config")
    parser.add_argument("--compare-evidence", type=Path, help="Check the frozen panel against an earlier checkpoint")
    args = parser.parse_args()
    directory, model = args.directory.resolve(), args.model.resolve()
    lock = freeze(model, args.panels.resolve())
    earlier = read(args.compare_evidence) if args.compare_evidence else None
    shared = shared_panel(lock, earlier["panel_lock"]) if earlier is not None else None
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / "panel-lock.json", lock)
    save(directory / "research.json", research(model, lock, args.tag))
    invoke(directory, native=True)
    report = verify(directory, model, lock, args.reference_class)
    if earlier is not None:
        report["cross_model_comparison"] = compare_models(report, earlier, shared)
    save(directory / "evidence.json", report)
    print(json.dumps({"mixed_nll": report["atlas"]["mixed_nll"], "material_changes": report["atlas"]["material_changes"],
                      "worst_mean": report["scipy"]["worst_mean"], "maximum_check_difference": max(
                          map(abs, report["checks"].values()))}, ensure_ascii=False))
