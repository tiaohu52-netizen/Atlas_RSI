"""Research the experimental architectures through the native Agent, then compare the fitted models.

Run from the repository root after building the artifacts:
    python -m examples.study_experimental_architectures --atlas target/debug/atlas.exe --out "$ATLAS_WORK/experimental-architectures-20261125"
Every measurement is submitted with `atlas agent research`. The fitted model of each case is then compared with
its TorchScript source at every measured input through an independent forward.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import torch

CASES = (("architecture", "switchable.artifact", 270), ("training", "training.artifact", 270),
         ("edit-no-value", "switchable_no_value.artifact", 270), ("trained-150", "switchable_trained_150.artifact", 270),
         ("trained-600", "switchable_trained_600.artifact", 270), ("loop-only", "loop.artifact", 40),
         ("state-only", "state.artifact", 40))


def agent(executable, tasks, env, *args):
    process = subprocess.run([str(executable), "agent", *map(str, args), "--root", str(tasks), "--json"],
                             env=env, capture_output=True, text=True, encoding="utf8", timeout=300)
    if process.returncode:
        raise RuntimeError(process.stderr + process.stdout)
    return json.loads(process.stdout)


def research(executable, target, name, tasks, env, trials, settings=None):
    if settings is None:
        agent(executable, tasks, env, "research", "--model", target, "--id", name, "--trials", trials, "--device", "cpu")
    else:
        request = tasks.parent / (name + ".request.json")
        request.write_text(json.dumps(dict(model=str(target), id=name, trials=trials, device="cpu", experiment=settings)))
        agent(executable, tasks, env, "research", request)
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        attempt = agent(executable, tasks, env, "show", name)["steps"][0]["attempts"][-1]
        if attempt.get("ended_ms"):
            if attempt["status"] != "ready":
                raise RuntimeError(attempt)
            time.sleep(.2)
            result = agent(executable, tasks, env, "result", name, "explore", "--value")
            return result.get("value", result), attempt["elapsed_ms"]
        time.sleep(.5)
    raise TimeoutError(name)


def tensor(description):
    if "values" not in description:
        raise ValueError("this study bundles its inputs as values")
    return torch.tensor(description["values"], dtype=getattr(torch, description["dtype"].split(".")[-1]))


def source_at(module, reference, changed):
    args = {k: tensor(v).clone() for k, v in reference["inputs"].items()}
    for name in changed:
        key, _, index = name.rpartition("[")
        position = int(index[:-1])
        args[key].reshape(-1)[position] = tensor(reference["alternatives"][key]).reshape(-1)[position]
    with torch.inference_mode():
        return module(**args)


def readout(raw, leaves):
    values = []
    for leaf in leaves:
        values.extend(raw.reshape(-1)[leaf["indices"]].double().tolist())
    return values


def fitted_at(declaration, changed):
    values = [0.] * len(declaration["terms"][0]["coefficient"])
    for term in declaration["terms"]:
        if set(term["axes"]) <= set(changed):
            values = [a + b for a, b in zip(values, term["coefficient"])]
    return values


def check(source, report):
    """Compare the fitted model with its source at every vertex of the declared surface."""
    declaration = report["experiment"]["specimen"]
    axes, leaves = declaration["axes"], declaration["readout"]["leaves"]
    reference = declaration["reference"]
    module = torch.jit.load(str(source)).eval()
    worst = 0.
    for mask in range(1 << len(axes)):
        changed = [axes[i] for i in range(len(axes)) if mask >> i & 1]
        measured = readout(source_at(module, reference, changed), leaves)
        fitted = fitted_at(declaration, changed)
        worst = max(worst, max(abs(a - b) for a, b in zip(measured, fitted)))
    return dict(vertices=1 << len(axes), readouts=len(fitted), max_abs_error=worst)


def coefficients(declaration):
    return {tuple(sorted(t["axes"])): t["coefficient"] for t in declaration["terms"]}


def energy(declaration):
    """Sum of squared coefficients per interaction order."""
    orders = {}
    for axes, vector in coefficients(declaration).items():
        orders[len(axes)] = orders.get(len(axes), 0.) + sum(c * c for c in vector)
    return orders


def compare(before, after, tolerance):
    """How an operator moved the fitted model, term by term."""
    left, right = coefficients(before), coefficients(after)
    changed = 0
    by_order = {}
    for axes in set(left) | set(right):
        delta = [b - a for a, b in zip(left.get(axes, [0.] * 16), right.get(axes, [0.] * 16))]
        by_order[len(axes)] = by_order.get(len(axes), 0.) + sum(c * c for c in delta)
        changed += max(map(abs, delta)) > tolerance
    total = sum(by_order.values())
    base = sum(energy(before).values())
    return dict(terms_changed=changed, moved_energy=total, relative_moved=(total / base if base else None),
                max_abs_change=max((max(map(abs, [b - a for a, b in zip(left.get(axes, [0.] * 16), right.get(axes, [0.] * 16))]))
                                    for axes in set(left) | set(right)), default=0.),
                moved_by_order=by_order, sign="after minus before")


def shapley(report):
    return {str(row["output"]): {axis: round(value, 4) for axis, value in row["shapley"].items()} for row in report["explanation"]["outputs"]}


def roles(report):
    return {str(row["output"]): {axis: role for axis, role in row["axis_roles"].items() if role != "inactive"}
            for row in report["explanation"]["outputs"]}


def study(executable, out):
    models = out / "models"
    index = json.loads((models / "index.json").read_text(encoding="utf-8"))
    evidence = dict(device="cpu", torch=torch.__version__, atlas=str(executable), source=index, cases={})
    reports = {}
    with tempfile.TemporaryDirectory(dir=out, prefix="scratch-") as temp:
        env = dict(os.environ, ATLAS_TMPDIR=temp, TMPDIR=temp, TMP=temp, TEMP=temp, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        for name, artifact, trials in CASES:
            # Each case gets an empty task root, so no earlier study supplies hints.
            raw, elapsed = research(executable, models / artifact, name, out / (name + "-tasks"), env, trials)
            data = json.dumps(raw, ensure_ascii=False, indent=2).encode("utf8")
            (out / (name + ".json")).write_bytes(data)
            experiment = raw["experiment"]
            declaration = experiment["specimen"]
            path = Path(raw["specimen_path"])
            entry = dict(artifact=artifact, artifact_bytes=(models / artifact).stat().st_size,
                         adapter=raw["access"].get("adapter"), axes=experiment["axes"],
                         vertices_measured=experiment["observed_inputs"], vertices_possible=experiment["possible_inputs"],
                         exhaustive=experiment["exhaustive"], forwards=raw["model_forward_calls"], elapsed_ms=elapsed,
                         terms=len(declaration["terms"]), readouts=len(declaration["terms"][0]["coefficient"]),
                         specimen_bytes=path.stat().st_size, specimen=str(path), specimen_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         replay=raw["replay"], commit_chain=experiment.get("commit_chain"),
                         energy_by_order=energy(declaration), verification=check(models / artifact, raw),
                         report_sha256=hashlib.sha256(data).hexdigest())
            if raw.get("explanation"):
                entry["shapley"] = shapley(raw)
                entry["active_axes"] = roles(raw)
                entry["order_variance_share"] = {str(row["output"]): {k: round(v, 4) for k, v in row["order_variance_share"].items() if v}
                                                 for row in raw["explanation"]["outputs"]}
            evidence["cases"][name] = entry
            reports[name] = raw
    base = reports["architecture"]["experiment"]["specimen"]
    evidence["operators"] = {name: compare(base, reports[name]["experiment"]["specimen"], reports[name]["experiment"]["tolerance"])
                             for name in ("edit-no-value", "trained-150", "trained-600")}
    # Research the fitted model itself. The recursion is charged to the fitted model, not to the TorchScript source.
    fitted = reports["architecture"]["specimen_path"]
    try:
        evidence["recursion"] = recursion(executable, fitted, out, env)
    except Exception as exc:  # The remaining evidence stays usable when this one request is rejected.
        evidence["recursion"] = dict(error=f"{type(exc).__name__}: {exc}")
    (out / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    return evidence


def recursion(executable, fitted, out, env):
    raw, elapsed = research(executable, fitted, "recursion", out / "recursion-tasks", env, 60,
                            settings={"recursion": {"depth": 3, "virtual_trials": 8}})
    data = json.dumps(raw, ensure_ascii=False, indent=2).encode("utf8")
    (out / "recursion.json").write_bytes(data)
    study_report = raw["recursive_study"]
    return dict(model=fitted, elapsed_ms=elapsed, status=study_report["status"],
                observation_target=raw.get("observation_target"),
                calls_to_fitted_model=study_report["parent_calls"], virtual_calls=study_report["virtual_calls"],
                virtual_queries_per_proposal=study_report["virtual_budget_per_proposal"], requested_depth=study_report["requested_depth"],
                fit_points=study_report["fit_points"], audit_points=len(study_report["audit"]),
                audit_max_error=max((row.get("prediction_error", 0.) for row in study_report["audit"]), default=None),
                child_models=sum(len(row["virtual_nodes"]) for row in study_report["rounds"]),
                original_model_calls=study_report.get("independent_original_model_calls"),
                child_specimen=study_report.get("specimen_path"),
                child_specimen_bytes=Path(study_report["specimen_path"]).stat().st_size if study_report.get("specimen_path") else None,
                envelope_scope=study_report.get("envelope_scope"), report_sha256=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(study(args.atlas.resolve(), args.out.resolve())["operators"], ensure_ascii=False))
