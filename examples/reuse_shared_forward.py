"""Recompute a new counterfactual using one archived partition-law object."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess

from .shared_forward_research import invoke, read, save


LAW = "atlas.partition_law/1"
GOAL = "atlas.partition_goal/1"
SHIFT = "atlas.partition_shift/1"
RESPONSE = "atlas.partition_response/1"
NATIVE = {
    "atlas.partition_mean_tv/1": "math.partition_mean_tv",
    "atlas.partition_max_tv/1": "math.partition_max_tv",
    "atlas.partition_mean_kl/1": "math.partition_mean_kl",
}


def archive_law(archive):
    history = read(archive / "attempts.json")
    task = read(history["task"])
    bindings = [
        item for item in history["bindings"].values()
        if item and item["kind"] == "artifact" and item["schema"] == LAW
    ]
    if len(bindings) != 1:
        raise ValueError("archive must identify exactly one persisted partition law")
    binding = bindings[0]
    digest = binding["object"].removeprefix("sha256:")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("archive partition law needs a full lowercase SHA-256 digest")
    source = Path(task["store"]) / "objects" / digest[:2] / digest
    payload = source.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError("archived partition law differs from its content address")
    law = json.loads(payload)
    if law["schema"] != LAW:
        raise ValueError("archived object has a different schema")
    return binding, source, law, task["id"]


def prepare(archive, directory, tag, probabilities, tolerance, iterations):
    binding, source, law, source_task = archive_law(archive)
    if tag == source_task:
        raise ValueError("choose a new replay task id")
    if (set(probabilities) != set(law["labels"])
            or not all(math.isfinite(v) and v >= 0 for v in probabilities.values())
            or abs(math.fsum(probabilities.values()) - 1.0) > 1e-12):
        raise ValueError("supply a finite probability for every archived group, summing to one")
    if not math.isfinite(tolerance) or tolerance <= 0 or type(iterations) is not int or iterations < 1:
        raise ValueError("supply a positive tolerance and iteration budget")
    prior_goal = read(archive / "research.json")["derive"]["inputs"][GOAL]["value"]["probabilities"]
    if probabilities == prior_goal:
        raise ValueError("choose a new probability target for the archived law")
    directory.mkdir(parents=True, exist_ok=False)
    store = directory / "store"
    subprocess.run([os.environ["ATLAS_BIN"], "store", "put", str(source), "--store", str(store)],
                   check=True, capture_output=True)
    digest = binding["object"].removeprefix("sha256:")
    imported = store / "objects" / digest[:2] / digest
    if sha256(imported.read_bytes()).hexdigest() != digest:
        raise ValueError("isolated store did not retain the exact archived value")
    query = {
        "id": tag,
        "goal": "Compute the response to new target group masses from the archived partition law",
        "budget": 7,
        "store": str(store),
        "derive": {
            "inputs": {
                LAW: binding,
                GOAL: {"schema": GOAL, "value": {
                    "schema": GOAL, "probabilities": probabilities,
                    "tolerance": tolerance, "max_iterations": iterations,
                }},
            },
            "targets": [SHIFT, RESPONSE, *NATIVE],
            "limits": {"source_calls": 0, "retained_bytes": 0},
        },
    }
    save(directory / "research.json", query)
    save(directory / "archive.json", {
        "directory": str(archive), "source_task": source_task, "law": binding,
        "subject": law["subject"], "old_probabilities": prior_goal,
    })


def verify(directory):
    request = read(directory / "research.json")
    result = read(directory / "result.json")
    archive = read(directory / "archive.json")
    attempts = read(directory / "attempts.json")
    worker_attempts = list(attempts["steps"].values())
    if ("sources" in request["derive"] or not worker_attempts
            or any(type(step["n_forward"]) is not int or step["n_forward"] != 0 for step in worker_attempts)
            or result["plan"]["declared_cost"]["source_calls"] != 0):
        raise ValueError("archived evaluation must complete without a model forward")
    nodes = {node["product"]: node for node in result["plan"]["graph"]}
    if LAW in nodes or sum(node["product"] == RESPONSE for node in result["plan"]["graph"]) != 1:
        raise ValueError("one archived law and one shared response computation are required")
    values = result["values"]
    response = values[RESPONSE]
    shift = values[SHIFT]
    if shift["fit"]["status"] != "converged" or shift["subject"] != archive["subject"] or response["subject"] != archive["subject"]:
        raise ValueError("recomputed shift and response must retain the archived subject")
    means = {label: fmean(column) for label, column in zip(
        response["labels"], zip(*response["probabilities"], strict=True), strict=True
    )}
    goal = request["derive"]["inputs"][GOAL]["value"]
    error = max(abs(means[label] - target) for label, target in goal["probabilities"].items())
    if error > goal["tolerance"]:
        raise ValueError(f"recomputed mass error {error} exceeds the requested tolerance")
    expected = {
        "atlas.partition_mean_tv/1": fmean(response["tv"]),
        "atlas.partition_max_tv/1": max(response["tv"]),
        "atlas.partition_mean_kl/1": fmean(response["kl_edited_to_parent"]),
    }
    task = read(attempts["task"])
    completed = {
        attempt["request"]["invocation"]["operation"]: attempt
        for step in task["steps"]
        if (attempt := step["attempts"][-1])["request"]["kind"] == "invoke"
    }
    results = {}
    for product, operation in NATIVE.items():
        node = nodes[product]
        value = values[product]
        receipt = completed[operation]
        if (receipt["status"] != "ready" or receipt["binding"]["schema"] != product
                or node["producer"] != f"operation:{operation}" or node["dependencies"] != [RESPONSE]
                or not math.isclose(value["value"], expected[product], abs_tol=goal["tolerance"], rel_tol=0)):
            raise ValueError(f"native result {product} does not reproduce the shared response")
        results[product] = {"operation": operation, "value": value["value"]}
    evidence = {
        "task": request["id"], "archived_law": archive["law"], "source_task": archive["source_task"],
        "model_forwards": 0, "requested_probabilities": goal["probabilities"],
        "observed_probabilities": means, "max_mass_error": error, "tolerance": goal["tolerance"],
        "native_results": results,
    }
    save(directory / "verification.json", evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--probabilities", type=json.loads, required=True)
    parser.add_argument("--tolerance", type=float, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--native", action="store_true")
    arguments = parser.parse_args()
    output = arguments.directory.resolve()
    prepare(arguments.archive.resolve(), output, arguments.tag, arguments.probabilities,
            arguments.tolerance, arguments.iterations)
    invoke(output, arguments.native)
    print(json.dumps(verify(output), ensure_ascii=False))
