"""Audit a shared-forward research run with one independent dense CPU forward per checkpoint."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def difference(expected, measured):
    expected, measured = np.asarray(expected), np.asarray(measured)
    if expected.shape != measured.shape:
        raise ValueError(f"different comparison shapes {expected.shape} and {measured.shape}")
    return float(np.max(np.abs(expected - measured)))


def worker_receipt(steps, step_id):
    attempt = steps[step_id]["attempts"][-1]
    if attempt["status"] != "ready" or attempt["request"]["kind"] != "worker":
        raise ValueError(f"step {step_id} has no successful Worker receipt")
    return json.loads(Path(attempt["artifact"]).read_bytes().splitlines()[-1])["done"]


def dense_forward(model_path, head_path, tokens):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype="auto", local_files_only=True).to("cpu").eval()
    head = model.get_submodule(head_path)
    activations, completed_calls = [], []

    def record_head(module, args):
        value = args[0].detach()
        activations.append((value.to(dtype=torch.float64, copy=True).numpy(), str(value.dtype), value.nbytes))

    def record_forward(module, args, output):
        completed_calls.append(True)

    with ExitStack() as scope, torch.no_grad():
        scope.callback(head.register_forward_pre_hook(record_head).remove)
        scope.callback(model.register_forward_hook(record_forward).remove)
        logits = model(input_ids=torch.tensor([tokens], dtype=torch.int64), use_cache=False).logits
    if len(activations) != 1 or len(completed_calls) != 1:
        raise ValueError("the independent forward must return one root output and visit the declared head once")
    hidden, feature_dtype, feature_bytes = activations[0]
    metadata = {"architecture": type(model).__name__, "device": str(logits.device), "dtype": str(logits.dtype),
                "logit_bytes": logits.nbytes, "head_input_dtype": feature_dtype, "head_input_bytes": feature_bytes,
                "torch": torch.__version__, "numpy": np.__version__, "forward_calls": len(completed_calls)}
    return logits.detach().to(dtype=torch.float64).numpy(), hidden, metadata


def log_softmax(matrix):
    offset = matrix.max(axis=1, keepdims=True)
    centered = matrix - offset
    reduction = np.log(np.exp(centered).sum(axis=1, keepdims=True))
    return centered - reduction, (offset + reduction)[:, 0]


def partition_check(logits, definition, goal, odds, law, shift, response, answers):
    width = logits.shape[-1]
    requested = definition["groups"]
    labels = sorted(requested)
    if definition.get("remainder") is not None:
        labels.append(definition["remainder"])
    if labels != odds["labels"] or labels != law["labels"] or labels != response["labels"]:
        raise ValueError("partition products disagree with the requested outcome labels")
    membership = np.full(width, -1, dtype=int)
    for group, ids in requested.items():
        index = np.asarray(ids, dtype=int)
        if np.unique(index).size != index.size or np.any((index < 0) | (index >= width)) or np.any(membership[index] != -1):
            raise ValueError("the token groups must be disjoint subsets of the actual vocabulary")
        membership[index] = labels.index(group)
    if definition.get("remainder") is not None:
        membership[membership == -1] = labels.index(definition["remainder"])
    if np.any(membership == -1):
        raise ValueError("the supplied partition does not cover the vocabulary")

    matrix = logits.reshape(-1, width)
    logp, base_normalizer = log_softmax(matrix)
    biases = np.array([shift["shifts"].get(group, -np.inf) for group in labels])
    logq, shift_normalizer = log_softmax(matrix + biases[membership])
    p, q = np.exp(logp), np.exp(logq)

    def grouped(probabilities):
        return np.stack([probabilities[:, membership == i].sum(axis=1) for i in range(len(labels))], axis=1)

    base, edited = grouped(p), grouped(q)
    log_base = np.log(base)
    active_tokens = np.isfinite(biases[membership])
    log_change = logq[:, active_tokens] - logp[:, active_tokens]
    kl = (q[:, active_tokens] * log_change).sum(axis=1)
    tv = np.abs(p - q).sum(axis=1) / 2
    weights = np.array(goal.get("row_weights", np.ones(len(matrix))), dtype=np.float64)
    weights /= weights.sum()
    target = np.array([goal["probabilities"][name] for name in labels], dtype=np.float64)
    mean = weights @ edited
    residual = difference(mean, target)
    active_groups = np.isfinite(biases)
    dual = float(target[active_groups] @ biases[active_groups] - weights @ (shift_normalizer - base_normalizer))
    fit = shift["fit"]
    errors = {"group_log_odds": difference(log_base[:, :-1] - log_base[:, -1:], odds["log_odds"]),
              "base_group_log_probabilities": difference(log_base, law["log_probabilities"]),
              "edited_group_probabilities": difference(edited, response["probabilities"]),
              "tv_per_row": difference(tv, response["tv"]),
              "kl_edited_to_parent_per_row": difference(kl, response["kl_edited_to_parent"]),
              "mean_tv": difference(tv.mean(), answers["atlas.partition_mean_tv/1"]["value"]),
              "max_tv": difference(tv.max(), answers["atlas.partition_max_tv/1"]["value"]),
              "mean_kl": difference(kl.mean(), answers["atlas.partition_mean_kl/1"]["value"]),
              "mean_constraint_residual": difference(residual, fit["max_mass_error"]),
              "dual_objective": difference(dual, fit["dual_lower_nats"])}
    if active_tokens.all():
        reverse = -(p * log_change).sum(axis=1)
        if response["reverse_infinite"]:
            raise ValueError("positive full-vocabulary support has finite reverse KL")
        errors["kl_parent_to_edited_per_row"] = difference(reverse, response["kl_parent_to_edited"])
    elif not response["reverse_infinite"] or any(value is not None for value in response["kl_parent_to_edited"]):
        raise ValueError("removing a positive parent group must report infinite reverse KL")
    rows = [{"row": i, "base_mass": base[i].tolist(), "edited_mass": edited[i].tolist(),
             "tv": float(tv[i]), "kl_edited_to_parent": float(kl[i])} for i in range(len(matrix))]
    return {"labels": labels, "rows": rows, "max_absolute_errors": errors,
            "edited_mean_mass": dict(zip(labels, mean.tolist(), strict=True)),
            "target_mean_mass": dict(zip(labels, target.tolist(), strict=True)),
            "max_mean_mass_residual": residual, "target_tolerance": goal["tolerance"],
            "dense_dual_nats": dual, "dense_mean_tv": float(tv.mean()), "dense_max_tv": float(tv.max()),
            "dense_mean_kl": float(kl.mean()), "fit_status": fit["status"]}


def spectral_check(hidden, spectrum, lowrank_spec, randomized_spec, answers):
    matrix = hidden.reshape(-1, hidden.shape[-1])
    if spectrum["feature_centered_across_rows"]:
        matrix = matrix - matrix.mean(axis=0)
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    rank = lowrank_spec["template"]["rank_budget"]
    k = randomized_spec["template"]["k"]
    oversampling = randomized_spec["template"]["oversampling"]
    approximation = (left[:, :rank] * singular[:rank]) @ right[:rank]
    residual = float(np.linalg.norm(matrix - approximation, ord="fro"))
    deterministic = float(np.linalg.norm(singular[k:]))
    factor = (1 + k / (oversampling - 1)) ** 0.5
    expected_hmt = factor * deterministic
    lowrank, randomized = (answers[schema] for schema in ("atlas.lowrank_bound/1", "atlas.randnla_bound/1"))
    if lowrank["status"] != "ready" or randomized["status"] != "ready" or lowrank["norm"] != "frobenius":
        raise ValueError("the two native estimators must report ready Frobenius results")
    errors = {"singular_values": difference(singular, spectrum["singular_values"]),
              "lowrank_tail": difference(residual, lowrank["tail_error"]),
              "randomized_deterministic_bound": difference(deterministic, randomized["deterministic_bound"]),
              "randomized_hmt_bound": difference(expected_hmt, randomized["hmt_bound"]),
              "randomized_price": difference(factor, randomized["price_of_randomness"])}
    return {"matrix_shape": list(matrix.shape), "centered": spectrum["feature_centered_across_rows"],
            "rank_budget": rank, "randomized_k": k, "oversampling": oversampling,
            "singular_values": singular.tolist(), "dense_rank_approximation_frobenius_error": residual,
            "derived_hmt_expectation_upper": expected_hmt, "max_absolute_errors": errors}


def verify(directory):
    provenance = read(directory / "provenance.json")
    research = read(directory / "research.json")
    compiled = read(directory / "result.json")
    audit = read(directory / "attempts.json")
    task = read(Path(audit["task"]))
    steps = {step["id"]: step for step in task["steps"]}
    source, = research["derive"]["sources"].values()
    request = source["request"]
    kwargs = request["kwargs"]
    tokens = provenance["prefix"]
    if kwargs != {"input_ids": {"$tensor": {"dtype": "int64", "values": [tokens]}}, "use_cache": False}:
        raise ValueError("the research request differs from the independently supported evaluation frame")
    query = research["derive"]
    goal, definition = (query["inputs"][schema]["value"] for schema in
                        ("atlas.partition_goal/1", "atlas.partition_definition/1"))
    graph = {record["product"]: record["step"] for record in compiled["plan"]["graph"]}
    observed = worker_receipt(steps, graph["atlas.partition_odds/1"])["output"]["value"]
    products = {item["projection"]["schema"]: item for item in observed["consumers"].values()}
    odds = products["atlas.partition_odds/1"]["projection"]
    spectrum = products["atlas.activation_spectrum/1"]["projection"]
    law, response = (worker_receipt(steps, graph[schema])["output"]["value"] for schema in
                     ("atlas.partition_law/1", "atlas.partition_response/1"))
    answers = compiled["values"]

    model_path = Path(provenance["model"]).resolve()
    if model_path != Path(request["model"]).resolve() or model_path != Path(observed["model"]["spec"]).resolve():
        raise ValueError("the native source, research request and independent checkpoint must agree")
    logits, hidden, metadata = dense_forward(model_path, provenance["head"], tokens)
    odds_entry = products["atlas.partition_odds/1"]
    spectrum_entry = products["atlas.activation_spectrum/1"]
    if (list(logits.shape) != odds_entry["shape"] or list(hidden.shape) != spectrum_entry["shape"]
        or metadata["dtype"] != odds_entry["dtype"] or metadata["head_input_dtype"] != spectrum_entry["dtype"]
        or spectrum_entry["address"]["module"] != provenance["head"]):
        raise ValueError("the independent loader, hook and logits must match the observed native shapes and dtypes")

    partition = partition_check(logits, definition, goal, odds, law, answers["atlas.partition_shift/1"], response, answers)
    spectral = spectral_check(hidden, spectrum, query["assemblies"]["approximation"], query["assemblies"]["randomized"], answers)
    projected = odds["numeric_payload_bytes"] + spectrum["numeric_payload_bytes"]
    declared = compiled["plan"]["declared_cost"]["retained_bytes"]
    worker_calls = {name: item["n_forward"] for name, item in audit["steps"].items()}
    native_calls = sum(worker_calls.values())
    probability_tolerance = 2e-12
    spectral_tolerance = 1e-11 * max(spectral["singular_values"])
    verified = (max(partition["max_absolute_errors"].values()) <= probability_tolerance
                and partition["fit_status"] == "converged"
                and partition["max_mean_mass_residual"] <= goal["tolerance"] + probability_tolerance
                and max(spectral["max_absolute_errors"].values()) <= spectral_tolerance
                and projected == declared and observed["retained_tensor_bytes"] == 0
                and native_calls == observed["model_forward_calls"] == metadata["forward_calls"] == 1)
    report = {"verified": verified, "research_id": research["id"], "model": observed["model"],
              "config_sha256": sha256((model_path / "config.json").read_bytes()).hexdigest(),
              "document": provenance["document"], "prefix": tokens, "head": provenance["head"],
              "independent_forward": metadata, "native_forward_calls": native_calls, "worker_forwards": worker_calls,
              "native_task_steps": len(steps), "partition": partition, "spectrum": spectral,
              "numerical_payload_bytes": {"partition_odds": odds["numeric_payload_bytes"],
                                          "singular_values": spectrum["numeric_payload_bytes"], "total": projected,
                                          "planner_declared": declared, "original_logits": metadata["logit_bytes"],
                                          "original_head_input": metadata["head_input_bytes"],
                                          "runtime_retained_tensor_bytes": observed["retained_tensor_bytes"]},
              "comparison_tolerances": {"absolute_probability_and_information": probability_tolerance,
                                        "absolute_spectral": spectral_tolerance},
              "claim_scope": {"partition": "one fixed prefix per checkpoint, group-constant vocabulary shifts, dense binary64 softmax",
                              "spectrum": "measured head-input matrix, optimal rank residual and HMT expectation bound",
                              "storage": "numerical sufficient statistics only, excludes wire metadata, model state and scratch memory"}}
    destination = directory / "independent-verification.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if not verified:
        raise ValueError(f"independent comparison failed; see {destination}")
    print(f"{research['id']}: {native_calls} native + {metadata['forward_calls']} independent forward, {projected} numerical bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+", help="completed shared-forward research run directories")
    for argument in parser.parse_args().directory:
        verify(argument.resolve())
