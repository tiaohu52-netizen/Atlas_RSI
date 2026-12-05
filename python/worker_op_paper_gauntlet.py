"""Paper reproduction Worker for benchmark triplets, reusable methods, and pipelines."""

from __future__ import annotations

from typing import Any, Dict, Mapping

from atlas_runtime.native_context import AtlasContext
from atlas_runtime.specimens.papers.bias_variance import evaluate as bias_variance
from atlas_runtime.specimens.papers.engine import assess_ridge_sampling, ridge_family
from atlas_runtime.specimens.papers.pipelines import (
    METHOD_DISPATCH,
    TRIPLET_DISPATCH,
    call_paper_method,
    compose_pipeline,
    run_all_papers,
    run_paper,
)
from atlas_runtime.specimens.papers.registry import paper_registry
from atlas_runtime.specimens.papers.spec import PaperBenchmarkSpec
from worker_contracts import typed_output
from worker_protocol import schema_id

_REPORT_SCHEMA = schema_id("specimen_operator_report")
operation_description = "跑论文复现的三联体与可复用方法：Ridge 拟合、偏差方差分解、注册表查询、方法调用、组合流水线，以及与编译公式的一致性核对。"
operation_when_not = "全部是解析式计算，不读真实模型；native_parity 要求宿主里有编译好的 atlas-formula，否则报公式失败；run_paper 不合格时状态是 failed 而不是可用结论。"

operation_effect = "pure"
operation_readout = False
operation_ports = {"inputs": {}, "output": _REPORT_SCHEMA}
operation_request = {"output_contract": _REPORT_SCHEMA}
operation_required = []
operation_goals = [
    "run paper positive, assumption-violation, and placebo cases against analytic truth",
    "fit request-supplied data with Ridge and execute any of the 25 paper reproduction methods",
    "query the twenty-three paper group / twenty-five claim registry, run composed pipelines, and verify Rust formula parity",
]
operation_port_gap = "Supply a paper action (run_triplet, fit, bias_variance, registry, call, run_paper, run_all, compose, native_parity) and its inputs."
operation_modes = {
    "run_triplet": {
        "request": {"action": "run_triplet"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "pure",
        "goals": ["score the Ridge positive, violated-rank, and placebo cases"],
    },
    "fit": {
        "request": {"action": "fit"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["X", "y"],
        "effect": "pure",
        "goals": ["fit request-supplied design matrices with Ridge"],
    },
    "bias_variance": {
        "request": {"action": "bias_variance"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["X", "beta"],
        "effect": "pure",
        "goals": ["decompose sampling bias, variance, irreducible noise, and source correlation"],
    },
    "registry": {
        "request": {"action": "registry"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "pure",
        "goals": ["query the twenty-three paper groups and twenty-five separated claim specs"],
    },
    "call": {
        "request": {"action": "call"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["method"],
        "effect": "pure",
        "goals": ["execute any registered paper method on caller-supplied inputs"],
    },
    "run_paper": {
        "request": {"action": "run_paper"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["paper_id"],
        "effect": "pure",
        "goals": ["run Pos, Neg-Assumption, Placebo, and Reuse tests for a specific paper claim id"],
    },
    "run_all": {
        "request": {"action": "run_all"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "pure",
        "goals": ["run all twenty-five paper claim triplets in dependency order and aggregate scores"],
    },
    "compose": {
        "request": {"action": "compose"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": ["pipeline"],
        "effect": "pure",
        "goals": ["run a cross-task multi-paper composition pipeline where paper A output feeds paper B"],
    },
    "native_parity": {
        "request": {"action": "native_parity"},
        "ports": {"inputs": {}, "output": _REPORT_SCHEMA},
        "required": [],
        "effect": "read",
        "goals": ["cross-check Python paper formulas against compiled Rust atlas-formula evaluations over persistent stream"],
    },
}

_PROTOCOL_META_KEYS = {
    "op", "version", "interface", "operation", "channel", "evidence_refs", "caliber_ref",
    "provenance_ref", "output_contract", "action", "persist_to_store",
}
_RIDGE_COMMON_KEYS = _PROTOCOL_META_KEYS | {
    "spec", "X", "y", "beta", "noise_sigma", "source_correlation", "ridge_lambda",
    "ridge_lambdas", "lambdas", "noise", "tol",
}
_GAUNTLET_META_KEYS = _PROTOCOL_META_KEYS | {"method", "params", "paper_id", "pipeline"}
_SPEC_KEYS = {"spec_id", "claim", "samples", "features", "sigma", "seed", "recovery_tolerance"}
_DEFAULT_NOISE = {"sigma": 0.05, "seed": 7, "repeats": 16}


def _spec_from(raw: Any) -> PaperBenchmarkSpec:
    if raw is None:
        return PaperBenchmarkSpec()
    if not isinstance(raw, dict):
        raise ValueError("spec must be an object")
    extra = set(raw) - _SPEC_KEYS
    if extra:
        raise ValueError(f"unsupported paper spec fields: {sorted(extra)}")
    return PaperBenchmarkSpec(**raw)


def _fit_request(req: Mapping[str, Any], design: Any, labels: Any, origin: Dict[str, Any]) -> Dict[str, Any]:
    request = {
        "X": design,
        "y": labels,
        "ridge_lambdas": req.get("ridge_lambdas", req.get("lambdas", [0.0, 0.1, 1.0])),
        "noise": req.get("noise", dict(_DEFAULT_NOISE)),
        "provenance": origin,
    }
    if "tol" in req:
        request["tol"] = req["tol"]
    return ridge_family(request)


def _context(worker: Any) -> AtlasContext:
    return worker.atlas_context() if worker is not None and hasattr(worker, "atlas_context") else AtlasContext()


def op_paper_gauntlet(worker: Any, req: Dict[str, Any]) -> Any:
    action = str(req.get("action") or "run_triplet")
    if action not in operation_modes:
        raise ValueError(f"unsupported paper_gauntlet action {action!r}")

    if action in {"run_triplet", "fit", "bias_variance", "registry"}:
        extra = set(req) - _RIDGE_COMMON_KEYS
        if extra:
            raise ValueError(f"unsupported paper_gauntlet fields: {sorted(extra)}")

    if action == "registry":
        core = {
            "action": action,
            "registry": paper_registry(),
            "methods": sorted(METHOD_DISPATCH),
            "papers": list(TRIPLET_DISPATCH),
            "provenance": {"source": "Atlas method registry"},
        }
        status = "ready"
    elif action == "call":
        method = req.get("method")
        if not isinstance(method, str) or not method:
            raise ValueError("call action requires non-empty method name")
        params = dict(req.get("params") or {})
        if not params:
            params = {k: v for k, v in req.items() if k not in _GAUNTLET_META_KEYS}
        reading = call_paper_method(method, params)
        core = {
            "action": action,
            "method": method,
            "reading": reading,
            "provenance": reading.get("provenance", {"source": "request"}),
        }
        status = reading.get("status", "ready")
    elif action == "run_paper":
        paper_id = str(req.get("paper_id") or "")
        if not paper_id:
            raise ValueError("run_paper requires paper_id")
        result = run_paper(paper_id)
        core = {
            "action": action,
            "paper_id": paper_id,
            "precision": result["scores"].get("precision", "P1"),
            "result": result,
            "scores": result["scores"],
            "provenance": {"paper_id": paper_id},
        }
        status = "scored" if result["scores"]["qualified"] else "failed"
    elif action == "run_all":
        suite = run_all_papers()
        core = {
            "action": action,
            "precision": "P1",
            "suite": suite,
            "provenance": {"truth_construction": "analytic"},
        }
        status = suite["status"]
    elif action == "native_parity":
        import math
        from atlas_runtime.specimens.papers.dl_theory import analytic_isotropic_double_descent_risk
        from atlas_runtime.specimens.papers.llm_posttrain_norm_erasure import welch_coherence_bound
        from atlas_runtime.specimens.papers.llm_scaling_lora_attn import chinchilla_loss

        ctx = _context(worker)
        try:
            checks = [
                (
                    "paper_scaling_power_term",
                    {"coeff": 406.4, "x": 1.0e8, "exponent": 0.34},
                    chinchilla_loss(1.0e8, 1.0, E=0.0, A=406.4, B=0.0, alpha=0.34, beta=0.28),
                ),
                (
                    "paper_double_descent_underparam_risk",
                    {"gamma": 0.6, "noise_sigma": 0.5},
                    float(analytic_isotropic_double_descent_risk(0.6, 0.5, 1.0)),
                ),
                (
                    "paper_eos_critical_curvature",
                    {"eta": 0.65},
                    2.0 / 0.65,
                ),
                (
                    "paper_rdp_gaussian_divergence",
                    {"order_alpha": 4.0, "sigma": 1.3},
                    4.0 / (2.0 * 1.3 * 1.3),
                ),
                (
                    "paper_sae_welch_coherence_bound",
                    {"n_features": 10.0, "dim": 6.0},
                    welch_coherence_bound(10, 6),
                ),
                (
                    "paper_gd_contraction_factor",
                    {"cond": 45.0},
                    (45.0 - 1.0) / (45.0 + 1.0),
                ),
                (
                    "paper_dpo_bradley_terry_prob",
                    {"margin": 1.4},
                    1.0 / (1.0 + math.exp(-1.4)),
                ),
            ]
            comparisons = []
            max_diff = 0.0
            for formula_id, bindings, py_val in checks:
                res = ctx.evaluate_formula(formula_id, bindings, unit="scalar")
                if res.get("status") != "ready":
                    raise RuntimeError(f"native formula {formula_id} failed: {res}")
                rust_val = float(res["output"]["value"]["outputs"][0]["value"])
                diff = abs(rust_val - py_val)
                max_diff = max(max_diff, diff)
                comparisons.append({"formula": formula_id, "rust": rust_val, "python": py_val, "abs_diff": diff})
        finally:
            ctx.close()
        core = {
            "action": action,
            "precision": "P0",
            "comparisons": comparisons,
            "max_abs_diff": max_diff,
            "provenance": {"source": "atlas-formula native parity"},
        }
        status = "ready" if max_diff < 1e-10 else "rejected"
    elif action == "compose":
        pipeline = str(req.get("pipeline") or "")
        if not pipeline:
            raise ValueError("compose requires pipeline name")
        params = dict(req.get("params") or {})
        if not params:
            params = {k: v for k, v in req.items() if k not in _GAUNTLET_META_KEYS}
        composed = compose_pipeline(pipeline, params)
        core = {
            "action": action,
            "pipeline": pipeline,
            "composed": composed,
            "provenance": composed.get("provenance", {"source": "compose"}),
        }
        status = composed["status"]
    elif action == "bias_variance":
        core = {
            "action": action,
            "reading": bias_variance(req),
            "provenance": {"source": "request"},
        }
        status = core["reading"]["status"]
    elif action == "run_triplet":
        if "X" in req or "y" in req or "beta" in req:
            raise ValueError("triplet truth and design are generated by the benchmark")
        spec = _spec_from(req.get("spec"))
        fits: Dict[str, Any] = {}
        cases = []
        for case in spec.cases():
            dataset = spec.dataset(case.case_id)
            fit = _fit_request(
                req,
                dataset["design"],
                dataset["labels"],
                {"source": "paper_benchmark_spec", "case_id": case.case_id, "spec_id": spec.spec_id},
            )
            if fit["ols"]["status"] == "ready":
                fit["ols"]["bias_variance"] = assess_ridge_sampling(
                    dataset["design"],
                    dataset["truth"]["beta"],
                    ridge_lambda=0.0,
                    noise_sigma=float(req.get("noise", {}).get("sigma", spec.sigma)),
                )
            fits[case.case_id] = fit
            cases.append(
                {
                    "case_id": case.case_id,
                    "role": case.role,
                    "claim": case.claim,
                    "assumption": dict(case.assumption),
                    "expected": case.expected,
                    "dataset_provenance": dataset["provenance"],
                    "scoring_truth": dataset["truth"],
                }
            )
        core = {
            "action": action,
            "paper_registry": paper_registry(),
            "spec": spec.describe(),
            "cases": cases,
            "fits": fits,
            "scores": spec.score(fits),
            "provenance": {"truth_construction": "analytic", "operator_family": "ridge"},
        }
        status = "scored"
    else:
        if "X" not in req or "y" not in req:
            raise ValueError("fit requires X and y")
        if "beta" in req:
            raise ValueError("fit cannot receive scoring truth; use action=bias_variance for an explicit truth reference")
        core = {
            "action": action,
            "fit": _fit_request(req, req["X"], req["y"], {"source": "worker_request", "action": "fit"}),
            "scores": None,
            "provenance": {"operator_family": "ridge"},
        }
        status = core["fit"]["status"]

    done_req = dict(req)
    explicit_persist = "persist_to_store" in done_req
    want_persist = bool(done_req.get("persist_to_store")) if explicit_persist else None
    envelope_precision = str(core.get("precision", "P1"))
    payload = dict(core)
    if worker is not None and want_persist is not False:
        context = _context(worker)
        if want_persist is True or bool(context.store_root):
            core_digest = context.put_json(core)
            core_ref = context.artifact_ref(
                schema=_REPORT_SCHEMA, kind="paper_gauntlet", level="L2", precision=envelope_precision, digest=core_digest
            )
            receipt_payload = {"action": action, "core": core_ref, "provenance": core.get("provenance", {})}
            receipt_digest = context.put_json(receipt_payload)
            payload["receipt"] = context.artifact_ref(
                schema=_REPORT_SCHEMA, kind="paper_gauntlet_receipt", level="L2", precision=envelope_precision, digest=receipt_digest
            )
            payload["artifact_ref"] = core_ref
    envelope = {
        "schema": _REPORT_SCHEMA,
        "family": "paper",
        "action": action,
        "status": str(status),
        "precision": envelope_precision,
        **payload,
    }
    output = typed_output(done_req, envelope, _REPORT_SCHEMA) if "output_contract" in done_req else {"schema": "application/json", "value": envelope}
    return [{"done": {"output": output, "device": "cpu", "n_forward": 0}}]


def hint_of(req: Dict[str, Any]) -> str:
    return "Use run_triplet, fit, bias_variance, registry, call, run_paper, run_all, compose, or native_parity."
