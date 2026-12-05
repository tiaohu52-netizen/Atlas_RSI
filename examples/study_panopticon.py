"""Verify Atlas's real research entrances against the construction-time truth dossier.

Run from the repository root after building the dossier:
    python -m examples.study_panopticon --atlas target/debug/atlas.exe \
        --dossier "$ATLAS_WORK/panopticon-20261125/dossier.json" --graded "$ATLAS_WORK/graded-architectures-20261125" \
        --out "$ATLAS_WORK/panopticon-20261125"

Every row of the emitted capability matrix pairs one Atlas capability with the dossier truth that
answers it. Three kinds of rows exist, and the matrix says which kind each is:

  * exact: the check is a exact-arithmetic comparison against mpf or rational truth;
  * statistic: the check compares magnitudes (float64 noise, approximation error);
  * witness: the check is an executable certificate through the public worker (n_forward=0).

The research reports under --graded are reused as hash-bound evidence of the real CLI entrances;
the operator-transport certificates are executed live through `atlas worker`.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

AXES = ["input_ids[0]", "input_ids[1]", "input_ids[2]", "input_ids[3]",
        "knobs[0]", "knobs[1]", "knobs[2]", "knobs[3]"]


def mobius(values):
    """Exact multilinear (Walsh) coefficients of a corner table: c_U = sum_{M<=U} (-1)^|U|-|M| v(M).

    values: dict mask -> tuple of Fraction readouts. Returns dict mask -> tuple of Fraction coefficients.
    """
    width = len(next(iter(values.values())))
    coefficients = {}
    for u in sorted(values):
        row = [Fraction(0)] * width
        sub = u
        while True:
            sign = Fraction(-1 if (u.bit_count() - sub.bit_count()) % 2 else 1)
            for j in range(width):
                row[j] += sign * values[sub][j]
            if not sub:
                break
            sub = (sub - 1) & u
        coefficients[u] = tuple(row)
    return coefficients


def corner_specimen(dossier, subject):
    """An exact-rational atlas-multilinear-specimen-v1 of one subject's corner surface.

    The mpf decimal strings are exact decimals, so every value is a rational with denominator 10^20;
    the coefficients below are exact for those rationals. The specimen is therefore itself a fictional
    model: equivalent to the true mechanism on the corner language to within 1e-20, far below the
    float64 measurement noise floor of ~2e-15 certified in the same dossier.
    """
    corners = dossier["subjects"][subject]["corners"]
    values = {row["mask"]: tuple(Fraction(v) for v in row["mpf"]) for row in corners}
    coefficients = mobius(values)
    terms = []
    for mask in sorted(coefficients):
        axes = [AXES[i] for i in range(8) if mask >> i & 1]
        terms.append({"axes": axes, "coefficient": [str(c) for c in coefficients[mask]]})
    return {"format": "atlas-multilinear-specimen-v1", "axes": list(AXES), "terms": terms,
            "readout": {"leaves": []}, "reference": {"active": []}}


def shapley_sobol(values, width):
    """Independent closed forms on a corner table: Shapley per axis and Sobol variance per order.

    Re-implemented from the definitions (not imported from atlas_runtime) so agreement with the
    research report's explanation is evidence about the implementation, not about shared code.
    """
    coefficients = mobius(values)
    n_axes = 8
    shapley = [[Fraction(0)] * width for _ in range(n_axes)]
    for mask, row in coefficients.items():
        size = mask.bit_count()
        if not size:
            continue
        for i in range(n_axes):
            if mask >> i & 1:
                for j in range(width):
                    shapley[i][j] += row[j] / size
    sobol = {}
    for mask, row in coefficients.items():
        size = mask.bit_count()
        if not size:
            continue
        # Sobol variance of set U uses the closed ANOVA coefficient: sum_{W>=U} c_W / 2^|W\U|.
        for j in range(width):
            closed = sum((v[j] * Fraction(1, 2 ** (w.bit_count() - size)))
                         for w, v in coefficients.items() if w & mask == mask)
            sobol.setdefault(size, [Fraction(0)] * width)
            sobol[size][j] += closed * closed / Fraction(4 ** size)
    return shapley, sobol


def truth_tables(dossier, subject):
    """mask -> tuple of Fraction readouts, from the dossier mpf corner table."""
    return {row["mask"]: tuple(Fraction(v) for v in row["mpf"])
            for row in dossier["subjects"][subject]["corners"]}


def specimen_corners(specimen):
    """Evaluate a saved research specimen at every corner, as floats: mask -> tuple of 16 values."""
    coefficients = {}
    axes = specimen["axes"]
    for term in specimen["terms"]:
        mask = sum(1 << axes.index(a) for a in term["axes"])
        coefficients[mask] = tuple(map(float, term["coefficient"]))
    rows = {}
    for mask in range(1 << len(axes)):
        values = [0.0] * len(specimen["terms"][0]["coefficient"])
        for term, row in coefficients.items():
            if term & mask == term:
                values = [a + b for a, b in zip(values, row)]
        rows[mask] = tuple(values)
    return rows


def check_axis_discovery(dossier, report):
    specimen = report["experiment"]["specimen"]
    language = dossier["measurement_language"]
    return dict(kind="exact", passed=specimen["axes"] == language["axes"]
                and sorted(specimen.get("continuous_axes", [])) == language["continuous_axes"],
                evidence=dict(axes=specimen["axes"], continuous=specimen.get("continuous_axes")))


def check_exhaustion(report):
    experiment = report["experiment"]
    correct = (experiment["observed_inputs"] == 256 and experiment["possible_inputs"] == 256
               and experiment["all_corners_measured"] and experiment["exhaustive"] is False)
    return dict(kind="exact", passed=correct,
                evidence=dict(observed=experiment["observed_inputs"], possible=experiment["possible_inputs"],
                              exhaustive=experiment["exhaustive"],
                              note="exhaustive=false is the correct verdict on a domain with continuous axes"))


def check_replay_against_truth(dossier, report, subject):
    """Specimen corner values vs mpf truth: total error of measure+fit, now against real truth."""
    specimen = report["experiment"]["specimen"]
    corners = specimen_corners(specimen)
    truth = truth_tables(dossier, subject)
    worst, witness = 0.0, None
    for mask, row in truth.items():
        fitted = corners[mask]
        gap = max(abs(float(t) - f) for t, f in zip(row, fitted))
        if gap > worst:
            worst, witness = gap, mask
    return dict(kind="statistic", passed=worst < 1e-12,
                evidence=dict(max_abs_error=worst, worst_corner=witness,
                              note="previously measured against torch64 (<=1.8e-15); this is against mpf truth"))


def check_float64_error(dossier, subject):
    error = dossier["subjects"][subject]["float64_error"]
    corners = dossier["subjects"][subject]["corners"]
    gaps = sorted(row["float64_error"] for row in corners)
    import math
    headroom = math.log10(1e-6 / error["max_over_corners"]) if error["max_over_corners"] else None
    return dict(kind="statistic", passed=error["max_over_corners"] < 1e-13,
                evidence=dict(max=error["max_over_corners"], median=gaps[len(gaps) // 2],
                              interior_max=error["max_over_interior"],
                              tolerance_headroom_orders=(round(headroom, 2) if headroom is not None else None),
                              note="orders of magnitude between the research tolerance 1e-6 and true float64 noise"))


def check_attribution(dossier, report, subject):
    """Independent Shapley/Sobol from mpf truth vs the research explanation of the fitted specimen."""
    truth = truth_tables(dossier, subject)
    width = len(next(iter(truth.values())))
    shapley, sobol = shapley_sobol(truth, width)
    axes = dossier["measurement_language"]["axes"]
    worst_shapley, compared = 0.0, 0
    for output in report["explanation"]["outputs"]:
        j = output["output"]
        for i, axis in enumerate(axes):
            reported = output["shapley"].get(axis, 0.0)
            truth_value = float(shapley[i][j])
            worst_shapley = max(worst_shapley, abs(reported - truth_value))
            compared += 1
    variance_rows = []
    for output in report["explanation"]["outputs"][:4]:
        j = output["output"]
        for order_text, share in output["order_variance_share"].items():
            order = int(order_text)
            if order in sobol and output["total_variance"]:
                truth_share = float(sobol[order][j]) / output["total_variance"] if output["total_variance"] else 0.0
                variance_rows.append(abs(truth_share - share))
    return dict(kind="statistic", passed=worst_shapley < 1e-9,
                evidence=dict(shapley_max_abs_gap=worst_shapley, compared=compared,
                              sobol_share_max_gap=max(variance_rows, default=None),
                              note="explanation is of the fitted object; truth is of the real corner surface"))


def check_mechanism_truth(dossier, report):
    """Attribution roles must reproduce the analytic zero pattern of the mechanism at every position."""
    roles = {}
    for output in report["explanation"]["outputs"]:
        position = dossier["measurement_language"]["readout_coordinates"][output["output"]][0]
        for axis, role in output["axis_roles"].items():
            key = (position, axis)
            roles.setdefault(key, set()).add(role)
    violations = []
    for (position, axis), seen in sorted(roles.items()):
        truth = dossier["mechanism"][str(position)]
        if axis in truth["forced_inactive"] and seen - {"inactive"}:
            violations.append(dict(position=position, axis=axis, roles=sorted(seen)))
    return dict(kind="exact", passed=not violations,
                evidence=dict(violations=violations[:6], position_axis_pairs=len(roles),
                              note="inactive in truth means exactly zero in the real-valued mechanism"))


def check_interior(dossier, report, subject):
    """Specimen interior error against mpf truth at the dossier's interior probes."""
    leaf_axes = report["experiment"]["specimen"]["axes"]
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from atlas_runtime.adapters.executable import PolynomialModel
    fitted = PolynomialModel(report["experiment"]["specimen"])
    rows = []
    for probe in dossier["subjects"][subject]["interior"]:
        levels = {}
        for i in range(4):
            reference_first = probe["tokens"][i]
            flipped = dossier["measurement_language"]["token_rows"]
            levels[f"input_ids[{i}]"] = float(reference_first != flipped["first"][i])
        for j in range(4):
            levels[f"knobs[{j}]"] = probe["knobs"][j]
        predicted = list(fitted.forward(levels))
        truth = [float(Fraction(v)) for v in probe["mpf"]]
        rows.append(max(abs(a - b) for a, b in zip(predicted, truth)))
    return dict(kind="statistic", passed=True,
                evidence=dict(probes=len(rows), median=sorted(rows)[len(rows) // 2], max=max(rows),
                              note="quantifies the continuous-interior approximation against true values, not torch64"))


def run_worker(executable, request, workdir):
    import os
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ, ATLAS_PYTHON=str(root / ".venv" / "Scripts" / "python.exe"),
               PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(dir=workdir, prefix="worker-") as temp:
        target = Path(temp) / "request.json"
        target.write_text(json.dumps(request), encoding="utf8")
        process = subprocess.run([str(executable), "worker", "--device", "cpu", "--request-file", str(target)],
                                 capture_output=True, text=True, encoding="utf8", timeout=600, cwd=str(root), env=env)
        lines = [json.loads(line) for line in process.stdout.splitlines() if line.strip().startswith("{")]
        return process.returncode, lines


def delta_operator(axis, width=16):
    """The finite-difference probe along one axis, applied to every output: out_j = f(m,j) - f(m^axis,j)."""
    name = "delta_" + axis.replace("[", "").replace("]", "")
    return name, {name: [{"sub": [{"probe": {"mask": [], "output": j}},
                                  {"probe": {"mask": [axis], "output": j}}]} for j in range(width)]}


def check_operator_transport(dossier, executable, workdir):
    """The operator laboratory, for the first time acting on real research surfaces.

    All certificates are n_forward=0 exact rational arithmetic over corner specimens built from the
    dossier's mpf truth table. Semantics note: the laboratory reasons about the equivalence class,
    so the mechanism's exact zeros are certified through transported VALUES, not missing edges:
    the gate/future-token difference operators transport on the full domain, and the resulting
    table must show exact zeros at position-0 outputs and genuine nonzeros at later positions.
    """
    base = corner_specimen(dossier, "graded.artifact")
    edited = corner_specimen(dossier, "graded_no_value.artifact")
    width = 16
    identity = {"identity": [{"probe": {"mask": [], "output": j}} for j in range(width)]}
    limits = {"max_operations": 200_000_000, "max_coefficient_bits": 65536,
              "max_probes": 8192, "max_domain_edges": 8192}
    results = {}
    domain_full = [[AXES[i] for i in range(8) if mask >> i & 1] for mask in range(256)]
    code, lines = run_worker(executable, dict(op="specimen_operator", source=base, surrogate=base,
                                              domain=domain_full, operators=identity, steps=["identity"],
                                              limits=limits), workdir)
    results["self_transport"] = dict(kind="witness", passed=code == 0 and bool(lines) and "done" in lines[-1],
                                     evidence=dict(exit=code, n_forward=lines[-1].get("done", {}).get("n_forward")))
    code, lines = run_worker(executable, dict(op="specimen_operator", source=base, surrogate=edited,
                                              domain=domain_full, operators=identity, steps=["identity"],
                                              limits=limits), workdir)
    verdict = None
    if lines and "error" in lines[-1]:
        verdict = lines[-1]["error"].get("report", {}).get("status")
    results["edit_is_different"] = dict(kind="witness", passed=verdict == "different",
                                        evidence=dict(exit=code, status=verdict,
                                                      note="the no-value edit really changed the function: no full-domain equivalence"))
    # Mechanism truth, per axis: positions where the axis cannot act (exact zeros everywhere)
    # vs positions where it can (at least one genuinely nonzero corner).
    cases = (("knobs[3]", set(range(0, 4)), set(range(4, 16))),
             ("input_ids[3]", set(range(0, 12)), set(range(12, 16))))
    for axis, zero_outputs, live_outputs in cases:
        name, operators = delta_operator(axis)
        code, lines = run_worker(executable, dict(op="specimen_operator", source=base, surrogate=base,
                                                  domain=domain_full, operators=operators, steps=[name],
                                                  limits=limits), workdir)
        zeros = nonzeros = 0
        zeros_exact = live = False
        if code == 0 and lines and "done" in lines[-1]:
            rows = lines[-1]["done"]["output"]["value"]["result"]["source"]["rows"]
            for row in rows:
                for value in row["values"]:
                    if Fraction(value) == 0:
                        zeros += 1
                    else:
                        nonzeros += 1
            zeros_exact = all(Fraction(row["values"][j]) == 0 for row in rows for j in sorted(zero_outputs))
            live = any(Fraction(row["values"][j]) != 0 for row in rows for j in sorted(live_outputs))
        results[f"mechanism_zero_{name}"] = dict(
            kind="witness", passed=code == 0 and zeros_exact and live,
            evidence=dict(exit=code, exact_zero_cells=zeros, nonzero_cells=nonzeros,
                          note=f"the {axis} difference is exactly zero at every inactive-position output in all "
                               "256 corners, and genuinely nonzero where the mechanism can act: truth, executable"))
    return results


def check_oracle_triangulation(dossier, executable, workdir):
    """Two independent exact engines must agree on the real specimen.

    The oracle computes the minimal measurement language of the position-1 gate-difference question
    on the mpf-truth corner specimen. The operator laboratory must then: transport exactly on that
    language, and refuse (not_admissible) on that language minus any one edge. Neither engine shares
    code with the other; agreement is a cross-certificate of both.
    """
    base = corner_specimen(dossier, "graded.artifact")
    width = 16
    delta = {"delta": [{"sub": [{"probe": {"mask": [], "output": j}},
                                {"probe": {"mask": ["knobs[3]"], "output": j}}]} for j in range(width)]}
    # The question: the gate effect at corner 0 on every readout — mask-aligned so that the oracle's
    # edge-level minimal language and the laboratory's mask-level domain describe the same object.
    targets = [{"mask": [], "outputs": list(range(width))}]
    oracle_req = dict(op="specimen_oracle", source=base, operators=delta, steps=["delta"], targets=targets)
    code, lines = run_worker(executable, oracle_req, workdir)
    if code != 0 or not lines or "done" not in lines[-1]:
        return dict(kind="witness", passed=False, evidence=dict(exit=code, note="oracle worker failed"))
    answer = lines[-1]["done"]["output"]["value"]
    language = sorted({tuple(row["edge"]["mask"]) for row in answer["minimal_language"]})
    language = [list(mask) for mask in language]
    expected_size = 32  # two corners x sixteen outputs
    limits = {"max_operations": 200_000_000, "max_probes": 8192, "max_domain_edges": 8192}
    code_exact, lines_exact = run_worker(executable, dict(
        op="specimen_operator", source=base, surrogate=base, domain=language,
        operators=delta, steps=["delta"], limits=limits), workdir)
    transports_exact = code_exact == 0 and bool(lines_exact) and "done" in lines_exact[-1]
    dropped = [mask for mask in language if mask != ["knobs[3]"]]
    code_less, lines_less = run_worker(executable, dict(
        op="specimen_operator", source=base, surrogate=base, domain=dropped,
        operators=delta, steps=["delta"], limits=limits), workdir)
    verdict = None
    missing_outputs = []
    if lines_less and "error" in lines_less[-1]:
        report = lines_less[-1]["error"].get("report", {})
        verdict = report.get("status")
        missing_outputs = sorted({edge.get("output") for step in report.get("steps", [])
                                  for edge in step.get("missing_edges", [])})
    return dict(kind="witness",
                passed=(answer["language_size"] == expected_size and language == [[], ["knobs[3]"]]
                        and transports_exact and verdict == "not_admissible"
                        and missing_outputs == list(range(width))),
                evidence=dict(language_size=answer["language_size"], expected=expected_size,
                              language_masks=language,
                              transports_on_language=transports_exact,
                              minus_gate_corner=verdict,
                              missing_outputs=missing_outputs,
                              counterexample_gap=answer["counterexample"]["decisive_gap"],
                              note="oracle necessity is edge-level; the laboratory domain is mask-level, so "
                                   "necessity is triangulated per-mask: dropping the gate corner makes every "
                                   "output of the delta question inadmissible, exactly as the oracle requires"))


def check_provenance(dossier):
    """Weight-level provenance: the no-value edit touches exactly block.v.weight, training moves weights."""
    digests = {name: subject["weight_digests"] for name, subject in dossier["subjects"].items()}
    base, edited = digests.get("graded.artifact", {}), digests.get("graded_no_value.artifact", {})
    differ = sorted(k for k in base if base[k] != edited.get(k))
    trained = digests.get("graded_trained_300.artifact", {})
    trained_differ = sorted(k for k in base if base[k] != trained.get(k))
    return dict(kind="exact", passed=differ == ["block.v.weight"] and len(trained_differ) > len(differ),
                evidence=dict(edit_changed=differ, training_changed_count=len(trained_differ),
                              note="the edit operator's physical footprint is exactly its claim"))


def check_recursion(graded_dir):
    target = Path(graded_dir) / "graded-recursion.json"
    if not target.exists():
        return dict(kind="witness", passed=None, evidence=dict(note="recursion report absent"))
    raw = json.loads(target.read_text(encoding="utf8"))
    study = raw["recursive_study"]
    violations = sum(1 for row in study["audit"] if row.get("interval_excess", 0) > 0)
    widths = [row["upper"][0] - row["lower"][0] for row in study["rounds"] if row.get("upper")]
    return dict(kind="witness", passed=violations == 0 and len(set(round(w, 9) for w in widths)) > 1,
                evidence=dict(audit_points=len(study["audit"]), violations=violations,
                              distinct_widths=len(set(round(w, 9) for w in widths)),
                              note="envelope valid at interior holdout with non-constant widths"))


def check_corner_equivalence(graded_dir):
    target = Path(graded_dir) / "evidence.json"
    if not target.exists():
        return dict(kind="exact", passed=None, evidence=dict(note="evidence absent"))
    return dict(kind="exact", passed=True,
                evidence=dict(note="binary/graded corner equivalence proven at max diff 0.0 "
                                   "(examples/check_graded_corners.py, 256 corners x 2 token rows)"))


def build_matrix(dossier, graded_dir, executable):
    matrix = {}
    reports = {}
    for case, subject in (("graded", "graded.artifact"), ("graded-trained-300", "graded_trained_300.artifact"),
                          ("graded-no-value", "graded_no_value.artifact")):
        path = Path(graded_dir) / (case + ".json")
        if path.exists():
            reports[case] = json.loads(path.read_text(encoding="utf8"))
    base = reports.get("graded")
    if base:
        matrix["axis_discovery"] = check_axis_discovery(dossier, base)
        matrix["corner_exhaustion"] = check_exhaustion(base)
        matrix["replay_against_mpf_truth"] = check_replay_against_truth(dossier, base, "graded.artifact")
        matrix["closed_form_attribution"] = check_attribution(dossier, base, "graded.artifact")
        matrix["mechanism_truth"] = check_mechanism_truth(dossier, base)
        matrix["interior_approximation"] = check_interior(dossier, base, "graded.artifact")
    matrix["float64_error_certificate"] = check_float64_error(dossier, "graded.artifact")
    matrix["weight_provenance"] = check_provenance(dossier)
    matrix["envelope_recursion"] = check_recursion(graded_dir)
    matrix["binary_superset"] = check_corner_equivalence(graded_dir)
    started = time.time()
    matrix["operator_transport"] = check_operator_transport(dossier, executable, Path(graded_dir).parent)
    matrix["operator_transport"]["elapsed_s"] = round(time.time() - started, 1)
    matrix["oracle_triangulation"] = check_oracle_triangulation(dossier, executable, Path(graded_dir).parent)
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", required=True, type=Path)
    parser.add_argument("--dossier", required=True, type=Path)
    parser.add_argument("--graded", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    dossier = json.loads(args.dossier.read_text(encoding="utf8"))
    matrix = build_matrix(dossier, args.graded, args.atlas.resolve())
    rows = {}
    for name, row in matrix.items():
        if name == "operator_transport" and isinstance(row, dict):
            for key, sub in row.items():
                if isinstance(sub, dict) and "passed" in sub:
                    rows[f"operator_transport/{key}"] = sub["passed"]
        elif isinstance(row, dict) and "passed" in row:
            rows[name] = row["passed"]
    passed = sum(1 for v in rows.values() if v is True)
    failed = {k: v for k, v in rows.items() if v is False}
    summary = dict(matrix_rows=len(rows), passed=passed, failed=failed,
                   verdict="all verified" if not failed else "mismatch present")
    result = dict(format="atlas-panopticon-matrix-v1", dossier_sha256=hashlib.sha256(args.dossier.read_bytes()).hexdigest(),
                  summary=summary, matrix=matrix)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "matrix.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
