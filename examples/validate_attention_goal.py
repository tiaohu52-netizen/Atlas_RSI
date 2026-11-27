"""Check an Alias goal run against independent SDPA operands and NumPy cache replays."""

import argparse
from base64 import b64decode
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .alias_attention_reference import digest, save


OBSERVATION = "atlas.attention_observation/1"
BOUND = "atlas.attention_cache_bound/1"
SUMMARY = "atlas.attention_cache_bound_summary/1"


def read(path):
    return json.loads(path.read_bytes())


def outputs(task):
    result, counters = {}, {}
    for step in task["steps"]:
        attempt = step["attempts"][-1]
        if attempt["status"] != "ready" or not attempt.get("artifact"):
            raise ValueError(f"unfinished goal step {step['id']}")
        receipt = json.loads(Path(attempt["artifact"]).read_bytes().splitlines()[-1])["done"]
        item = receipt["output"]
        result[item["schema"]] = item["value"]
        counters[step["id"]] = {"operation": attempt["request"]["request"]["op"],
                                "n_forward": receipt.get("n_forward", 0),
                                "emitted_tokens": receipt.get("emitted_tokens", 0)}
    return result, counters


def tensor(record):
    import numpy as np

    payload = record["bytes"]
    raw = b64decode(payload["data_base64"], validate=True)
    if payload["sha256"] != "sha256:" + sha256(raw).hexdigest() or payload["byte_order"] != "little":
        raise ValueError("captured tensor storage no longer matches its digest")
    return np.frombuffer(raw, dtype=np.dtype(record["dtype"]).newbyteorder("<")).reshape(record["shape"])


def quantize(grid, bits, group=None):
    import numpy as np

    source = grid.astype(np.float32)
    width = min(grid.shape[-1], group or grid.shape[-1])
    limit = np.float32((1 << (bits - 1)) - 1)
    rounded = np.empty_like(source)
    for first in range(0, grid.shape[-1], width):
        section = source[..., first:first + width]
        scale = np.max(np.abs(section), axis=-1, keepdims=True) / limit
        scale = np.where(scale == 0, np.float32(1), scale)
        rounded[..., first:first + width] = np.rint(section / scale).clip(-limit, limit) * scale
    return rounded.astype(grid.dtype).astype(np.float64)


def replay(q, k, v, scale, bits, group):
    import numpy as np

    k2, v2 = quantize(k, bits, group), quantize(v, bits, group)
    q, k, v = (x.astype(np.float64) for x in (q, k, v))
    positions = np.arange(q.shape[-2])
    visible = positions[None, :] <= positions[:, None]

    def probabilities(scores):
        selected = np.where(visible, scores, -np.inf)
        terms = np.exp(selected - selected.max(axis=-1, keepdims=True))
        return terms / terms.sum(axis=-1, keepdims=True)

    scores = scale * (q @ k.swapaxes(-1, -2))
    changed = scale * (q @ k2.swapaxes(-1, -2))
    p, new = probabilities(scores), probabilities(changed)
    delta = changed - scores
    oscillation = np.max(np.where(visible, delta, -np.inf), axis=-1) - np.min(np.where(visible, delta, np.inf), axis=-1)
    diameter = np.linalg.norm(np.maximum.accumulate(v, axis=-2) - np.minimum.accumulate(v, axis=-2), axis=-1)
    value_error = np.maximum.accumulate(np.linalg.norm(v2 - v, axis=-1), axis=-1)
    tv_bound = np.tanh(oscillation / 4)
    return {"tv": np.abs(p - new).sum(axis=-1) / 2,
            "context_l2": np.linalg.norm(new @ v2 - p @ v, axis=-1),
            "tv_upper": tv_bound, "context_l2_upper": diameter * tv_bound + value_error,
            "score_oscillation_upper": oscillation, "value_box_diameter_upper": diameter,
            "max_value_error_upper": value_error}


def compare(task, reference):
    import numpy as np

    lock, ref = read(reference / "panel-lock.json"), read(reference / "reference.json")
    args = read(reference / "atlas-context.json")["frame"]
    arrays_path = reference / "reference-arrays.npz"
    if digest(arrays_path) != ref["attention"]["numpy_arrays_sha256"]:
        raise ValueError("independent reference arrays changed")
    values, counters = outputs(task)
    observation, bound, summary = (values[key] for key in (OBSERVATION, BOUND, SUMMARY))
    frames = [step["attempts"][-1]["request"]["request"]["frame"] for step in task["steps"]
              if step["attempts"][-1]["request"]["request"]["op"] == "attention_observe"]
    if frames != [args] or args["kwargs"]["input_ids"]["$tensor"]["values"] != lock["input_ids"]:
        raise ValueError("Atlas forwarded coordinates different from the frozen documents")
    if sum(c["n_forward"] for c in counters.values()) != 1 or any(c["emitted_tokens"] for c in counters.values()):
        raise ValueError("a cold goal must have one root model forward and zero generation")
    if any(result.get("subject") != observation["subject"] for result in (bound, summary)):
        raise ValueError("bound and summary must retain the observed subject identity")
    events = {item["event_id"]: item for item in observation["events"]}
    precision = ref["execution"]["precision"].removeprefix("torch.")
    checked, errors, maxima = [], {}, {}
    material_max = {doc["material"]: 0.0 for doc in lock["documents"]}
    rows_checked = 0
    with np.load(arrays_path) as arrays:
        for entry in bound["events"]:
            if entry["status"] != "defined":
                continue
            event = events[entry["event_id"]]
            index = event["ordinal"]
            expected = [arrays[f"{name}_{index}"] for name in ("q", "k", "v")]
            if event["boundary"] != "torch.nn.functional.scaled_dot_product_attention" or not event["is_causal"]:
                raise ValueError("the recorded call differs from the dedicated GPT-2 SDPA reference")
            if event["mask"]["kind"] != "none" or event["scale"] != ref["attention"]["scales"][index]:
                raise ValueError("observed attention score semantics differ from the independent model")
            for role, array in zip(("query", "key", "value"), expected, strict=True):
                captured = tensor(event["tensors"][role])
                if captured.dtype.name != precision or not np.array_equal(captured, array):
                    raise ValueError(f"SDPA layer {index} uses different {role} values or precision")
            control = entry["comparison"]
            if control["kind"] != "reference_counterfactual":
                raise ValueError("expected the deterministic independent cache grid condition")
            policy = control["representation"]
            answer = replay(*expected, event["scale"], policy["bits"], policy.get("group"))
            query_shape = answer["tv"].shape
            for coordinate, row in zip(product(*(range(n) for n in query_shape)), entry["result"]["rows"], strict=True):
                if tuple(row["coordinates"]) != coordinate or row["visible_keys"] != coordinate[-1] + 1:
                    raise ValueError("the row is out of its observed causal support")
                for name, matrix in answer.items():
                    observed = row["observed"] if name in ("tv", "context_l2") else row["bound"]
                    expected_value = float(matrix[coordinate])
                    errors[name] = max(errors.get(name, 0.0), abs(expected_value - observed[name]))
                    maxima[name] = max(maxima.get(name, 0.0), expected_value)
                if row["observed"]["tv_excess"] or row["observed"]["context_l2_excess"]:
                    raise ValueError("a replay exceeded the recorded upper bound")
                material = lock["documents"][coordinate[0]]["material"]
                material_max[material] = max(material_max[material], float(answer["context_l2"][coordinate]))
                rows_checked += 1
            checked.append(index)
    if not checked or max(errors.values()) > 1e-9 or summary["defined_rows"] != rows_checked:
        raise ValueError(f"independent attention validation failed: {errors}")
    comparison = summary["comparisons"]["reference_counterfactual"]
    for key, group in (("tv", "replay_maxima"), ("context_l2", "replay_maxima"), ("context_l2_upper", "upper_maxima")):
        if abs(comparison[group][key]["value"] - maxima[key]) > 1e-9:
            raise ValueError(f"the summary {key} differs from the independent maximum")
    return {"steps": counters, "model": observation["subject"], "checkpoint_revision": ref["revision"],
            "precision": precision, "checked_kernel_ordinals": checked, "checked_rows": rows_checked,
            "visible_pairs": summary["visible_pairs"], "maximum_absolute_differences": errors, "maxima": maxima,
            "context_error_maxima_by_material": material_max, "retained_bytes": observation["retained_bytes"],
            "independent_reference": ref["execution"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, compare(read(args.task), args.reference))
