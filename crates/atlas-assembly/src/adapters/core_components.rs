//! Core compute, space, exploration, measurement, token, backend and check operations.
//! These are operation implementations, not a second set of arithmetic rules.

use crate::adapters::adapter::{
    failed as failure, operation, operation_with_optional, parse, serialize, ComponentAdapter,
};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_recursion::rsi::closed_loop;
use atlas_recursion::rsi::dynamic_feedback;
use atlas_recursion::rsi::cooperative_edit;
use atlas_recursion::rsi::specimen_lab;
use atlas_recursion::rsi::specimen_lab::retrieval::feedback;
use atlas_recursion::rsi::specimen_round;
use atlas_compute::{Computation, Query};
use atlas_approxratio::{evaluate_approxratio, ApproxRatioRequest};
use atlas_streaming::{evaluate_streaming, StreamingRequest};
use atlas_oracle::{evaluate_oracle, OracleRequest};
use atlas_amortized::{evaluate_amortized, AmortizedRequest};
use atlas_netflow::{evaluate_netflow, NetflowRequest};
use atlas_appcount::{evaluate_appcount, AppCountRequest};
use atlas_lpcomplex::{evaluate_lpcomplex, LpComplexRequest};
use atlas_odestab::{evaluate_odestab, OdeStabRequest};
use atlas_pdestab::{evaluate_pdestab, PdeStabRequest};
use atlas_space::diagnose::diagnose;
use atlas_space::ModelSpace;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use super::core_errors::*;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Core computational families behind one adapter.
pub struct CoreComponents;

impl ComponentAdapter for CoreComponents {
    fn component(&self) -> Component {
        Component {
            id: "core".into(),
            version: "1".into(),
            operations: vec![
                operation("recursion", "joint_step",
                    &[("request", cooperative_edit::JOINT_REQUEST, "measured objective and protection Gram matrices on a named perturbation basis")],
                    ("proposal", cooperative_edit::JOINT_RESULT, "bounded joint coefficients and independently optimized single-coordinate control"), true, None),
                operation("recursion", "edit_direction",
                    &[("request", cooperative_edit::SCHEMA_DIRECTION_REQUEST, "local fit gradient, retained activation rows and rank budget")],
                    ("direction", cooperative_edit::SCHEMA_DIRECTION, "factorized descent in the declared block"), true, None),
                operation("recursion", "edit_decision",
                    &[("request", cooperative_edit::SCHEMA_DECISION_REQUEST, "paired baseline and candidate losses on one declared panel")],
                    ("decision", cooperative_edit::SCHEMA_DECISION, "per-case and group gates, four-arm contrasts and selected candidate"), true, None),
                operation("compute", "evaluate", &[("computation", atlas_compute::SCHEMA_COMPUTATION, "typed computation DAG")], ("result", atlas_compute::SCHEMA_COMPUTATION_RESULT, "computed result with missing/needs_backend preserved"), true, None),
                operation("compute", "solve", &[("query", atlas_compute::SCHEMA_QUERY, "partial binding query")], ("result", atlas_compute::SCHEMA_QUERY_RESULT, "solution or unknown/needs_backend"), true, None),
                operation("compute", "compare", &[("comparison", atlas_compute::SCHEMA_COMPARISON, "comparison declaration")], ("comparison", atlas_compute::SCHEMA_COMPARISON, "validated relation verdict"), true, None),
                operation("compute", "dispatch", &[("computation", atlas_compute::SCHEMA_COMPUTATION, "typed computation DAG")], ("dispatch", atlas_compute::SCHEMA_COMPUTATION_DISPATCH, "external dispatch packet; no execution"), true, None),
                operation("compute", "instantiate_bound", &[("request", atlas_compute::SCHEMA_NLA_CERTIFICATE_REQUEST, "NLA certificate request: problem class + method row + structure declaration + dimensions + dtype + kappa/rho; no payload read")], ("certificate", atlas_compute::SCHEMA_NLA_STABILITY_CERTIFICATE, "backward bound / forward bound / flops / status / theorem conditions / citation"), true, None),
                // K18 接入（裁决 `schema`）：混合精度迭代精化的收敛条件与精度选择。
                #[cfg(feature = "mixprec_components")]
                operation("compute", "iterative_refinement", &[("request", atlas_mixprec::SCHEMA_MIXPREC_BOUND_REQUEST, "condition number kappa + unit roundoffs u_lu/u_r (+u_x) + optional available precision set and targets; no payload read")], ("bound", atlas_mixprec::SCHEMA_MIXPREC_BOUND, "convergence factor / fixed point / converges / iterations to tolerance / selected coarsest LU precision / status"), true, None),
                // K10 接入（裁决 `边`）：迭代线性系统求解器的收敛谱理论。
                #[cfg(feature = "iterconv_components")]
                operation("compute", "iterative_convergence", &[("request", atlas_iterconv::SCHEMA_ITERCONV_REQUEST, "method + spectral radius / kappa / rho_jacobi / iterations / e0; no payload read")], ("convergence", atlas_iterconv::SCHEMA_ITERCONV, "stationary spectral radius / SOR optimal omega / CG-Chebyshev rate and error bound / GMRES honestly undetermined"), true, None),
                operation("space", "diagnose", &[("space", atlas_space::SCHEMA_MODEL_SPACE, "open model space declaration")], ("diagnosis", atlas_space::SCHEMA_SPACE_DIAGNOSIS, "declaration gaps and grounded references"), true, None),
                operation("explore", "delta", &[("a", "atlas.explore_readout/1", "first readout"), ("b", "atlas.explore_readout/1", "second readout")], ("delta", "atlas.explore_delta/1", "caliber-compatible first-order difference"), true, None),
                operation("explore", "delta_delta", &[("first", "atlas.explore_delta/1", "first difference"), ("second", "atlas.explore_delta/1", "second difference")], ("delta", "atlas.explore_delta/1", "interaction difference"), true, None),
                operation("explore", "relative", &[("base", "atlas.explore_readout/1", "baseline readout"), ("other", "atlas.explore_readout/1", "compared readout")], ("relative", "atlas.explore_relative/1", "relative change"), true, None),
                operation("explore", "sign", &[("delta", "atlas.explore_delta/1", "one paired difference")], ("consistency", "atlas.explore_sign_consistency/1", "sign consistency and unanimity"), true, None),
                operation("explore", "sign_set", &[("deltas", "atlas.explore_delta_set/1", "array of atlas.explore_delta/1 values")], ("consistency", "atlas.explore_sign_consistency/1", "sign consistency and unanimity across positions"), true, None),
                operation("selfmeasure", "plan", &[("declaration", atlas_selfmeasure::SCHEMA_DECLARATION_V4, "self-measurement declaration v4"), ("budget", "atlas.selfmeasure_plan_budget/1", "explicit observation budget")], ("plan", atlas_selfmeasure::SCHEMA_OBSERVATION_PLAN, "observation plan with dropped/missing preserved"), true, None),
                operation("selfmeasure", "inspect", &[("declaration", atlas_selfmeasure::SCHEMA_DECLARATION_V4, "self-measurement declaration v4")], ("inspection", "atlas.declaration_inspection/1", "grouped declaration facts and reference gaps"), true, None),
                operation("selfmeasure", "instrument", &[("faces", atlas_recursion::SCHEMA_INSTRUMENT_FACES, "collected instrument faces: catalog / formulas / rules / laws / compositions + kernel/code version; no model execution")], ("instrument_state", atlas_recursion::SCHEMA_INSTRUMENT_STATE, "seven-face instrument self-description (five content digests + two versions)"), true, None),
                operation_with_optional(
                    "recursion",
                    "next",
                    &[("request", atlas_recursion::SCHEMA_RECURSION_REQUEST_2, "current cross-layer state")],
                    &[("prior", atlas_recursion::SCHEMA_RECURSION_REPORT_2, "previous report, required after round one")],
                    ("report", atlas_recursion::SCHEMA_RECURSION_REPORT_2, "replayable cross-layer round with linked prior and decidability gain"),
                    true,
                    None,
                ),
                operation("recursion", "gate_proposal", &[("request", atlas_recursion::SCHEMA_GATE_PROPOSAL_REQUEST, "improvement proposal + per-requirement evidence (satisfied/refuted/missing) + optional judge false-accept bound; action half-loop stays external")], ("verdict", atlas_recursion::SCHEMA_IMPROVEMENT_VERDICT, "four-tuple gate verdict (value/reference/uncertainty/provenance); authority always proposal, recomputed from evidence"), true, None),
                operation("recursion", "invalidate_instrument", &[("request", atlas_recursion::SCHEMA_INVALIDATION_REQUEST, "before/after instrument snapshots + caller-declared artifact face dependencies; data-driven invalidation cascade")], ("invalidation", atlas_recursion::SCHEMA_INSTRUMENT_INVALIDATION, "changed faces + invalidated/retained artifacts (recomputed from embedded inputs; no hardcoded face-to-artifact table)"), true, None),
                operation("recursion", "improve_kernel", &[("request", atlas_recursion::SCHEMA_KERNEL_IMPROVE_REQUEST, "kernel improvement proposal + current instrument state + caller-supplied per-stage evidence + optional user ratification; accounting only, no stage is executed")], ("plan", atlas_recursion::SCHEMA_KERNEL_IMPROVEMENT_PLAN, "eight-stage loop with declared/effective status, next_stage, complete and action_boundary; authority always proposal, no stage skipping, missing evidence stays missing"), true, None),
                operation("recursion", "collect_gate_evidence", &[("request", atlas_recursion::SCHEMA_GATE_EVIDENCE_REQUEST, "improvement proposal + embedded upstream artifacts (foundry.axis_twins / equivalence.divergence / envelope.assess) with evidence pointers; each artifact is re-checked by its owning crate before it may count")], ("collection", atlas_recursion::SCHEMA_GATE_EVIDENCE_COLLECTION, "per-requirement gate evidence (satisfied/refuted/missing) + uncollected reasons + conserved counts + verdict_preview; authority always proposal, collecting evidence is neither execution nor approval"), true, None),
                operation(
                    "recursion", "specimen_lab",
                    &[("request", specimen_lab::SCHEMA_SPECIMEN_LAB_REQUEST, "specimens, splits, arena and optional predeclared predictions with supplied observations")],
                    ("report", specimen_lab::SCHEMA_SPECIMEN_LAB_REPORT, "replayable specimen readings, arena results and optional prediction comparisons; no external model execution"),
                    true, None,
                ),
                operation(
                    "recursion", "routing_factors",
                    &[("case", specimen_lab::routing::SCHEMA_ROUTING_CASE,
                       "public recurrence inputs, weight edit and routing threshold (no observed arm)")],
                    ("factors", specimen_lab::routing::SCHEMA_ROUTING_FACTORS,
                        "pre-intervention algebraic state and expert weights bound to a physical condition"), true, None,
                ),
                operation(
                    "recursion", "retrieval_feedback",
                    &[("request", feedback::SCHEMA_PROBE_REQUEST, "development retrieval probes for identifying failures; no sealed data")],
                    ("proposal", feedback::SCHEMA_SELECTION_PROPOSAL, "sample selection proposed from development failures for an external trainer; does not train or evaluate sealed data"),
                    true, None,
                ),
                operation(
                    "recursion", "readout_step",
                    &[("request", dynamic_feedback::readout::SCHEMA_READOUT_STEP_REQUEST, "frozen features, logits, old-task references and declared finite-step budget")],
                    ("proposal", dynamic_feedback::readout::SCHEMA_READOUT_STEP, "projected affine readout direction, feasible step bracket, limiting anchors and forecast; no training"),
                    true, None,
                ),
                operation(
                    "recursion", "dynamic_feedback",
                    &[
                        ("proposal", dynamic_feedback::readout::SCHEMA_READOUT_STEP, "prior readout step proposal bound to the parent checkpoint"),
                        ("request", dynamic_feedback::SCHEMA_DYNAMIC_FEEDBACK_REQUEST, "child logits, evaluated proposal identity and additional anchor budget"),
                    ],
                    ("feedback", dynamic_feedback::SCHEMA_DYNAMIC_FEEDBACK, "measured forecast residuals and a follow-up proposal from the child; no training"),
                    true, None,
                ),
                operation_with_optional(
                    "recursion", "specimen_round",
                    &[("request", specimen_round::SCHEMA_ROUND_REQUEST, "ordered forecasts, declared candidate budgets, current policy and parent checkpoint")],
                    &[("prior", specimen_round::feedback::SCHEMA_ROUND_FEEDBACK, "verified prior policy and measured child for continued development")],
                    ("proposal", specimen_round::SCHEMA_ROUND, "committed development challenge and probes before child observations"),
                    true, None,
                ),
                operation(
                    "recursion", "specimen_round_feedback",
                    &[
                        ("proposal", specimen_round::SCHEMA_ROUND, "committed parent, challenge and candidate probe for each strategy"),
                        ("observation", specimen_round::feedback::SCHEMA_ROUND_OBSERVATION, "independent paired observations of baseline, trial and repair children"),
                    ],
                    ("feedback", specimen_round::feedback::SCHEMA_ROUND_FEEDBACK, "observed criteria, missing observations and proposed next policy"),
                    true, None,
                ),
                operation(
                    "recursion", "closed_loop",
                    &[("request", closed_loop::SCHEMA_RSI_CLOSED_LOOP_REQUEST, "multi-round closed-loop RSI request unifying catalog debts, adaptive virtual-model challenges, specimen_round selection, coevolution, discovery/jump and paired feedback")],
                    ("report", closed_loop::SCHEMA_RSI_CLOSED_LOOP, "replayable closed-loop RSI report with per-round P0-P4 epistemic strata and stage evidence; authority remains proposal"),
                    true, None,
                ),
                operation("tokens", "coverage", &[("request", "atlas.tokens.coverage_input/1", "train/holdout streams, vocab size and top-k")], ("coverage", atlas_tokens::SCHEMA_COVERAGE, "token coverage and unseen statistics"), true, None),
                operation("flow", "validate", &[("plan", atlas_flow::SCHEMA_PLAN, "atlas.plan/1 DAG")], ("receipt", atlas_flow::SCHEMA_RECEIPT, "strict plan validation receipt"), true, None),
                operation("backend", "resolve", &[("manifests", "atlas.backend_manifest_set/1", "backend declarations"), ("request", atlas_backend::SCHEMA_BACKEND_REQUEST, "backend computation request")], ("selection", atlas_backend::SCHEMA_BACKEND_SELECTION, "matched/missing capability; no execution"), true, None),
                operation("backend", "validate_result", &[("request", atlas_backend::SCHEMA_BACKEND_REQUEST, "original request"), ("result", atlas_backend::SCHEMA_BACKEND_RESULT, "external result with provenance")], ("validation", "atlas.backend_result_validation/1", "external result semantic violations"), true, None),
                operation("check", "artifact", &[("artifact", atlas_assembly_contract::SCHEMA_VALUE_JSON, "artifact JSON with declared schema")], ("report", atlas_assembly_contract::SCHEMA_CHECK_REPORT, "contract, semantic and re-derivation checks"), true, None),                // compute.lp_complexity 接入。
                operation("check", "measure_killrate", &[("request", atlas_foundry::SCHEMA_RULE_KILLRATE_REQUEST, "baseline artifact + caller-declared rule ids + caller-declared mutation set; the baseline must already be accepted by those rules, and one request covers one baseline")], ("killrate", atlas_foundry::SCHEMA_KILLRATE, "per-mutation killed/vacuous/skipped ledger with vacuous identifiers named; dirty baselines, unknown rule ids and empty declarations are refused, not patched"), true, None),
                operation(
                    "compute",
                    "lp_complexity",
                    &[(
                        "request",
                        atlas_lpcomplex::SCHEMA_LPCOMPLEX_REQUEST,
                        "variable count n + L bits + optional declared Renegar condition / duality data; no payload read",
                    )],
                    (
                        "bound",
                        atlas_lpcomplex::SCHEMA_LPCOMPLEX,
                        "Klee-Minty worst case / interior-point complexity / duality gap / ill-conditioned verdict",
                    ),
                    true,
                    None,
                ),
                // K24 接入。
                operation(
                    "compute",
                    "ode_stability",
                    &[(
                        "request",
                        atlas_odestab::SCHEMA_ODESTAB_REQUEST,
                        "stability coefficients / z / eigenvalues / step constant; no payload read",
                    )],
                    (
                        "bound",
                        atlas_odestab::SCHEMA_ODESTAB,
                        "Dahlquist barrier / |R(z)| / A-stability at point / stiffness ratio / step limit",
                    ),
                    true,
                    None,
                ),
                // K25 接入。
                operation(
                    "compute",
                    "pde_stability",
                    &[(
                        "request",
                        atlas_pdestab::SCHEMA_PDESTAB_REQUEST,
                        "max amplification / wave speed / dt / dx / CFL limit / consistency; no payload read",
                    )],
                    (
                        "bound",
                        atlas_pdestab::SCHEMA_PDESTAB,
                        "von Neumann verdict / CFL number and satisfaction / Lax-equivalence convergence",
                    ),
                    true,
                    None,
                ),
                // K42 接入。
                operation(
                    "compute",
                    "approximation_ratio",
                    &[(
                        "request",
                        atlas_approxratio::SCHEMA_APPROXRATIO_REQUEST,
                        "approx/opt + optional ip/lp optima; no payload read",
                    )],
                    (
                        "bound",
                        atlas_approxratio::SCHEMA_APPROXRATIO,
                        "approximation ratio / integrality gap / dual-certificate honestly undetermined",
                    ),
                    true,
                    None,
                ),
                // K43 接入。
                operation(
                    "compute",
                    "streaming_bound",
                    &[(
                        "request",
                        atlas_streaming::SCHEMA_STREAMING_REQUEST,
                        "n + epsilon + optional alg/opt; no payload read",
                    )],
                    (
                        "bound",
                        atlas_streaming::SCHEMA_STREAMING,
                        "heavy-hitter space lower bound / competitive ratio",
                    ),
                    true,
                    None,
                ),
                // K46 接入。
                operation(
                    "compute",
                    "oracle_complexity",
                    &[(
                        "request",
                        atlas_oracle::SCHEMA_ORACLE_REQUEST,
                        "n + epsilon + optional kappa; no payload read",
                    )],
                    (
                        "bound",
                        atlas_oracle::SCHEMA_ORACLE,
                        "nonsmooth / smooth-strongly-convex oracle lower bounds",
                    ),
                    true,
                    None,
                ),
                // K47 接入。
                operation(
                    "compute",
                    "amortized_analysis",
                    &[(
                        "request",
                        atlas_amortized::SCHEMA_AMORTIZED_REQUEST,
                        "n + costs_sum; no payload read",
                    )],
                    (
                        "bound",
                        atlas_amortized::SCHEMA_AMORTIZED,
                        "aggregate amortized cost",
                    ),
                    true,
                    None,
                ),
                // K49 接入。
                operation(
                    "compute",
                    "network_flow_duality",
                    &[(
                        "request",
                        atlas_netflow::SCHEMA_NETFLOW_REQUEST,
                        "n + maxflow + mincut; no payload read",
                    )],
                    (
                        "bound",
                        atlas_netflow::SCHEMA_NETFLOW,
                        "max-flow min-cut duality gap and verdict",
                    ),
                    true,
                    None,
                ),
                // K51 接入。
                operation(
                    "compute",
                    "approximate_counting",
                    &[(
                        "request",
                        atlas_appcount::SCHEMA_APPCOUNT_REQUEST,
                        "n + epsilon + delta; no payload read",
                    )],
                    (
                        "bound",
                        atlas_appcount::SCHEMA_APPCOUNT,
                        "approximate counting sample-size leading order",
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec!["model execution", "backend process launch", "training", "intervention", "automatic query budget expansion"].into_iter().map(Into::into).collect(),
        }
    }

    #[cfg(feature = "capability_components")]
    fn invoke_in(&self, catalog: &crate::Catalog, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        self.invoke_with_store(catalog, op, inputs, None)
    }

    #[cfg(feature = "capability_components")]
    fn invoke_with_store(&self, catalog: &crate::Catalog, op: &Operation,
        inputs: &BTreeMap<String, TypedValue>, store: Option<&atlas_store::Store>) -> OperationResult {
        if op.id == "recursion.specimen_lab" {
            // Replay imported method receipts before the arena can learn from them. Typed
            // source binding comes first: held-out answers must never become catalog inputs.
            if inputs.get("request").is_some_and(|v| !v.value["cooperation"].is_null()) {
                let req = match parse::<specimen_lab::LabRequest>(op, inputs, "request") {
                    Ok(v) => v, Err(result) => return result,
                };
                if let Some(panel) = req.cooperation.as_ref() {
                    if let Err(msg) = specimen_lab::cooperative::validate_panel(&req, panel) { return failure(op, msg); }
                    for case in &panel.cases {
                        match crate::cooperate::run_with_store(catalog, &case.report.request, store) {
                            Ok(r) if r == case.report => (),
                            Ok(_) => return failure(op, format!("case {}: live cooperation replay differs", case.case_id)),
                            Err(msg) => return failure(op, msg),
                        }
                    }
                }
            }
        }
        if op.id == "recursion.closed_loop" {
            let req = match parse::<closed_loop::RsiClosedLoopRequest>(op, inputs, "request") {
                Ok(v) => v,
                Err(result) => return result,
            };
            if req.auto_dispatch_lab {
                if let Some(executor) = catalog.worker_bridge().cloned() {
                    let has_store = store.is_some();
                    let dispatcher: closed_loop::LabDispatcher = Arc::new(move |dispatch| {
                        let base = json!({
                            "format": "atlas-multilinear-specimen-v1",
                            "axes": ["x", "y"],
                            "terms": [
                                {"axes": [], "coefficient": [2]},
                                {"axes": ["x"], "coefficient": [1]},
                                {"axes": ["y"], "coefficient": [3]},
                                {"axes": ["x", "y"], "coefficient": [5]},
                            ],
                            "readout": {"leaves": []},
                            "reference": {"active": []},
                        });
                        let req_payload = json!({
                            "source": base,
                            "surrogate": base,
                            "domain": [[], ["x"]],
                            "operators": {"id": [{"probe": {"mask": [], "output": 0}}]},
                            "steps": ["id"],
                            "persist_to_store": has_store,
                        });
                        let call = crate::WorkerCall {
                            op: "specimen_operator".into(),
                            inputs: BTreeMap::from([(
                                "request".into(),
                                TypedValue {
                                    schema: crate::SCHEMA_VALUE_JSON.into(),
                                    value: req_payload,
                                },
                            )]),
                            output_schema: "atlas.specimen_operator_report/1".into(),
                        };
                        let typed = executor(&call)?;
                        let artifact_ref = if let Some(raw_ref) = typed.value.get("artifact_ref") {
                            serde_json::from_value::<atlas_capability::ArtifactRef>(raw_ref.clone())
                                .map_err(|e| format!("invalid lab artifact_ref: {e}"))?
                        } else {
                            let bytes = serde_json::to_vec(&typed.value).map_err(|e| e.to_string())?;
                            let digest = format!("sha256:{}", hex::encode(Sha256::digest(&bytes)));
                            atlas_capability::ArtifactRef {
                                schema: typed.schema,
                                kind: "specimen_operator_report".into(),
                                level: "L2".into(),
                                precision: Some(dispatch.epistemic_level.clone()),
                                digest,
                                id: format!("lab:specimen:r{}:{}", dispatch.round, dispatch.seed),
                            }
                        };
                        Ok(vec![artifact_ref])
                    });
                    return match closed_loop::run_closed_loop_with_lab(&req, &[], Some(&dispatcher))
                        .and_then(|report| serde_json::to_value(report).map_err(|e| atlas_recursion::rsi::RsiError::Invalid(e.to_string())))
                    {
                        Ok(value) => crate::adapters::adapter::ready(op, value, inputs),
                        Err(err) => failure(op, err.reason()),
                    };
                }
            }
        }
        self.invoke(op, inputs)
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// Invoke a core-family operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    let result: Result<Value, OperationResult> = match operation.id.as_str() {
        "compute.evaluate" => (|| {
            let computation = parse::<Computation>(operation, inputs, "computation")?;
            serialize(atlas_compute::evaluate(&computation).map_err(|error| failure(operation, error))?)
        })(),
        "compute.solve" => (|| {
            let query = parse::<Query>(operation, inputs, "query")?;
            serialize(atlas_compute::solve(&query).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "compute.compare" => (|| {
            let mut comparison = parse::<atlas_compute::Comparison>(operation, inputs, "comparison")?;
            // 调用方声明的缺口是输入证据的一部分：复算只替换 verdict 自己的缺口，
            // 声明的缺口追加在后（与 `atlas compute compare` 同一口径）。
            let declared_gaps = std::mem::take(&mut comparison.unexplained);
            let verdict = atlas_compute::verdict(&comparison.left, &comparison.right, &comparison.relation);
            // 只有 Atlas 能复算的关系才由 Atlas 改写结论；统计/外部关系由声明方判定，
            // 这里只检查证据是否齐全，不把 `empirical_equivalence_supported` 静默降级。
            if atlas_compute::RECOMPUTABLE_RELATIONS.contains(&comparison.relation.relation.as_str()) {
                comparison.execution_status = match verdict.outcome {
                    atlas_compute::ComparisonOutcome::Undetermined => atlas_backend::BackendStatus::Undetermined,
                    _ => atlas_backend::BackendStatus::Ok,
                };
                comparison.relation_outcome = verdict.outcome;
                comparison.difference = verdict.difference;
                comparison.relative_difference = verdict.relative_difference;
                comparison.reason = verdict.reason;
            }
            comparison.unexplained = verdict.unexplained;
            comparison.unexplained.extend(declared_gaps);
            // 装配层不设更松的闸：产物必须过与 CLI / 闸门相同的自检。
            let violations = comparison.violations();
            if !violations.is_empty() {
                return Err(crate::adapters::adapter::failure(
                    operation,
                    ResultStatus::Error,
                    "comparison_self_check",
                    "comparison",
                    violations.join("；"),
                    "supply the missing evidence or drop the unsupported claim",
                ));
            }
            serialize(comparison)
        })(),
        "compute.dispatch" => (|| {
            let computation = parse::<Computation>(operation, inputs, "computation")?;
            let evaluation = atlas_compute::evaluate_with_values(&computation).map_err(|error| failure(operation, error.to_string()))?;
            serialize(atlas_compute::dispatch::build(&computation, &evaluation))
        })(),
        "compute.instantiate_bound" => (|| {
            let request = parse::<atlas_compute::CertificateRequest>(operation, inputs, "request")?;
            serialize(
                atlas_compute::evaluate_certificate_request(&request)
                    .map_err(|error| nla_failure(operation, error))?,
            )
        })(),
        #[cfg(feature = "iterconv_components")]
        "compute.iterative_convergence" => (|| {
            let request = parse::<atlas_iterconv::IterConvRequest>(operation, inputs, "request")?;
            serialize(
                atlas_iterconv::evaluate_iterconv(&request)
                    .map_err(|error| iterconv_failure(operation, error))?,
            )
        })(),
        #[cfg(feature = "mixprec_components")]
        "compute.iterative_refinement" => (|| {
            let request = parse::<atlas_mixprec::MixprecRequest>(operation, inputs, "request")?;
            serialize(
                atlas_mixprec::evaluate_mixprec(&request)
                    .map_err(|error| mixprec_failure(operation, error))?,
            )
        })(),
        "space.diagnose" => (|| {
            let space = parse::<ModelSpace>(operation, inputs, "space")?;
            serialize(diagnose(&space))
        })(),
        "selfmeasure.plan" => (|| {
            let declaration = parse::<atlas_selfmeasure::DeclarationV4>(operation, inputs, "declaration")?;
            let budget = parse::<BudgetInput>(operation, inputs, "budget")?;
            serialize(atlas_selfmeasure::plan_v4(&declaration, &atlas_selfmeasure::PlanBudget {
                max_items: budget.max_items,
                max_per_quantity: budget.max_per_quantity,
            }))
        })(),
        "selfmeasure.inspect" => (|| {
            let declaration = parse::<atlas_selfmeasure::DeclarationV4>(operation, inputs, "declaration")?;
            serialize(atlas_selfmeasure::DeclarationInspection::of(&declaration))
        })(),
        "selfmeasure.instrument" => (|| {
            let faces = parse::<atlas_recursion::InstrumentFaces>(operation, inputs, "faces")?;
            serialize(atlas_recursion::compute_instrument_state(&faces))
        })(),
        atlas_recursion::OP_NEXT_ROUND_2 => (|| {
            let request = parse::<atlas_recursion::RecursionRequest2>(operation, inputs, "request")?;
            let prior = inputs
                .get("prior")
                .map(|_| parse::<atlas_recursion::RecursionReport2>(operation, inputs, "prior"))
                .transpose()?;
            let report = atlas_recursion::next_verified_round_2(prior.as_ref(), &request)
                .map_err(|violations| failure(operation, violations.join("；")))?;
            serialize(report)
        })(),
        "recursion.gate_proposal" => (|| {
            let request = parse::<atlas_recursion::GateProposalRequest>(operation, inputs, "request")?;
            serialize(atlas_recursion::gate_proposal(request).map_err(|error| failure(operation, error.reason()))?)
        })(),
        "recursion.invalidate_instrument" => (|| {
            let request = parse::<atlas_recursion::InvalidationRequest>(operation, inputs, "request")?;
            serialize(atlas_recursion::invalidate_instrument(request).map_err(|error| failure(operation, error.reason()))?)
        })(),
        "recursion.improve_kernel" => (|| {
            let request = parse::<atlas_recursion::KernelImproveRequest>(operation, inputs, "request")?;
            serialize(atlas_recursion::improve_kernel(request).map_err(|error| failure(operation, error.reason()))?)
        })(),
        "recursion.collect_gate_evidence" => (|| {
            let request = parse::<atlas_recursion::GateEvidenceRequest>(operation, inputs, "request")?;
            serialize(atlas_recursion::collect_gate_evidence(request).map_err(|error| failure(operation, error.reason()))?)
        })(),
        "recursion.specimen_lab" => (|| {
            let request = parse::<specimen_lab::LabRequest>(operation, inputs, "request")?;
            serialize(specimen_lab::run(&request).map_err(|reason| failure(operation, reason))?)
        })(),
        "recursion.routing_factors" => (|| {
            let case = parse::<specimen_lab::routing::RoutingCase>(operation, inputs, "case")?;
            serialize(specimen_lab::routing::routing_factors(&case).map_err(|e| failure(operation, e))?)
        })(),
        "recursion.retrieval_feedback" => (|| {
            let request = parse::<feedback::ProbeRequest>(operation, inputs, "request")?;
            serialize(feedback::propose(&request).map_err(|reason| failure(operation, reason))?)
        })(),
        "recursion.joint_step" => (|| {
            let request = parse::<cooperative_edit::JointRequest>(operation, inputs, "request")?;
            serialize(cooperative_edit::joint_step(&request).map_err(|reason| failure(operation, reason))?)
        })(),
        "recursion.edit_direction" => (|| {
            let request = parse::<cooperative_edit::DirectionRequest>(operation, inputs, "request")?;
            serialize(cooperative_edit::direction(&request).map_err(|reason| failure(operation, reason))?)
        })(),
        "recursion.edit_decision" => (|| {
            let request = parse::<cooperative_edit::DecisionRequest>(operation, inputs, "request")?;
            serialize(cooperative_edit::decide(&request).map_err(|reason| failure(operation, reason))?)
        })(),
        dynamic_feedback::readout::OP_READOUT_STEP => (|| {
            let request = parse::<dynamic_feedback::readout::ReadoutStepRequest>(operation, inputs, "request")?;
            serialize(dynamic_feedback::readout::propose(&request)
                .map_err(|reason| failure(operation, reason))?)
        })(),
        dynamic_feedback::OP_DYNAMIC_FEEDBACK => (|| {
            let proposal = parse::<dynamic_feedback::readout::ReadoutStep>(operation, inputs, "proposal")?;
            let request = parse::<dynamic_feedback::DynamicFeedbackRequest>(operation, inputs, "request")?;
            serialize(dynamic_feedback::evaluate_dynamic_feedback(&proposal, &request)
                .map_err(|reason| failure(operation, reason))?)
        })(),
        "recursion.specimen_round" => (|| {
            let request = parse::<specimen_round::RoundRequest>(operation, inputs, "request")?;
            let prior = inputs.get("prior")
                .map(|_| parse::<specimen_round::feedback::RoundFeedback>(operation, inputs, "prior"))
                .transpose()?;
            serialize(specimen_round::propose(&request, prior.as_ref())
                .map_err(|reason| failure(operation, reason))?)
        })(),
        "recursion.specimen_round_feedback" => (|| {
            let proposal = parse::<specimen_round::SpecimenRound>(operation, inputs, "proposal")?;
            let observation = parse::<specimen_round::feedback::RoundObservation>(operation, inputs, "observation")?;
            serialize(specimen_round::feedback::evaluate_round_feedback(&proposal, &observation)
                .map_err(|reason| failure(operation, reason))?)
        })(),
        "recursion.closed_loop" => (|| {
            let request = parse::<closed_loop::RsiClosedLoopRequest>(operation, inputs, "request")?;
            serialize(closed_loop::run_closed_loop(&request)
                .map_err(|error| failure(operation, error.reason()))?)
        })(),
        "flow.validate" => (|| {
            let plan = parse::<Value>(operation, inputs, "plan")?;
            let bytes = serde_json::to_vec(&plan).map_err(|error| failure(operation, error.to_string()))?;
            serialize(atlas_flow::validate_json(&bytes))
        })(),
        "tokens.coverage" => (|| {
            let request = parse::<TokenCoverageRequest>(operation, inputs, "request")?;
            serialize(atlas_tokens::coverage(&request.train, &request.holdout, request.vocab_size, request.top_k)
                .map_err(|error| failure(operation, error.to_string()))?)
        })(),

        "explore.delta" => (|| {
            let a = parse::<atlas_explore::Readout>(operation, inputs, "a")?;
            let b = parse::<atlas_explore::Readout>(operation, inputs, "b")?;
            serialize(atlas_explore::evaluate_delta(&a, &b).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "explore.delta_delta" => (|| {
            let first = parse::<atlas_explore::Delta>(operation, inputs, "first")?;
            let second = parse::<atlas_explore::Delta>(operation, inputs, "second")?;
            serialize(atlas_explore::delta_delta(&first, &second).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "explore.relative" => (|| {
            let base = parse::<atlas_explore::Readout>(operation, inputs, "base")?;
            let other = parse::<atlas_explore::Readout>(operation, inputs, "other")?;
            serialize(atlas_explore::relative_change(&base, &other).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "explore.sign" => (|| {
            let delta = parse::<atlas_explore::Delta>(operation, inputs, "delta")?;
            serialize(atlas_explore::sign_consistency(&[&delta]).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "explore.sign_set" => (|| {
            let deltas = parse::<Vec<atlas_explore::Delta>>(operation, inputs, "deltas")?;
            let refs: Vec<&atlas_explore::Delta> = deltas.iter().collect();
            serialize(atlas_explore::sign_consistency(&refs).map_err(|error| failure(operation, error.to_string()))?)
        })(),
        "backend.resolve" => (|| {
            let manifests = parse::<Vec<atlas_backend::BackendManifest>>(operation, inputs, "manifests")?;
            let request = parse::<atlas_backend::BackendRequest>(operation, inputs, "request")?;
            let registry = atlas_backend::BackendRegistry::from_manifests(manifests).map_err(|error| failure(operation, error.to_string()))?;
            serialize(registry.resolve(&request))
        })(),
        "backend.validate_result" => (|| {
            let _request = parse::<atlas_backend::BackendRequest>(operation, inputs, "request")?;
            let result = parse::<atlas_backend::BackendResult>(operation, inputs, "result")?;
            serialize(result.violations())
        })(),
        "check.artifact" => (|| {
            let artifact = parse::<Value>(operation, inputs, "artifact")?;
            serialize(atlas_check::check_artifact_auto(&artifact))
        })(),
        "check.measure_killrate" => (|| {
            let request = parse::<atlas_foundry::RuleKillrateRequest>(operation, inputs, "request")?;
            serialize(atlas_check::measure_rule_killrate(request).map_err(|reason| failure(operation, reason))?)
        })(),
        "compute.lp_complexity" => (|| {
            let request = parse::<LpComplexRequest>(operation, inputs, "request")?;
            match evaluate_lpcomplex(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(lpcomplex_failure_of(operation, error)),
            }
        })(),
        "compute.ode_stability" => (|| {
            let request = parse::<OdeStabRequest>(operation, inputs, "request")?;
            match evaluate_odestab(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(odestab_failure_of(operation, error)),
            }
        })(),
        "compute.pde_stability" => (|| {
            let request = parse::<PdeStabRequest>(operation, inputs, "request")?;
            match evaluate_pdestab(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(pdestab_failure_of(operation, error)),
            }
        })(),
        "compute.approximation_ratio" => (|| {
            let request = parse::<ApproxRatioRequest>(operation, inputs, "request")?;
            match evaluate_approxratio(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(approxratio_failure_of(operation, error)),
            }
        })(),
        "compute.streaming_bound" => (|| {
            let request = parse::<StreamingRequest>(operation, inputs, "request")?;
            match evaluate_streaming(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(streaming_failure_of(operation, error)),
            }
        })(),
        "compute.oracle_complexity" => (|| {
            let request = parse::<OracleRequest>(operation, inputs, "request")?;
            match evaluate_oracle(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(oracle_failure_of(operation, error)),
            }
        })(),
        "compute.amortized_analysis" => (|| {
            let request = parse::<AmortizedRequest>(operation, inputs, "request")?;
            match evaluate_amortized(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(amortized_failure_of(operation, error)),
            }
        })(),
        "compute.network_flow_duality" => (|| {
            let request = parse::<NetflowRequest>(operation, inputs, "request")?;
            match evaluate_netflow(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(netflow_failure_of(operation, error)),
            }
        })(),
        "compute.approximate_counting" => (|| {
            let request = parse::<AppCountRequest>(operation, inputs, "request")?;
            match evaluate_appcount(&request) {
                Ok(value) => Ok(json!(value)),
                Err(error) => Err(appcount_failure_of(operation, error)),
            }
        })(),
        _ => return failure(operation, "unknown core operation"),
    };
    match result {
        Ok(value) => crate::adapters::adapter::ready(operation, value, inputs),
        Err(result) => result,
    }
}

#[derive(Debug, serde::Deserialize)]
struct TokenCoverageRequest {
    train: Vec<Vec<u32>>,
    holdout: Vec<Vec<u32>>,
    vocab_size: usize,
    top_k: usize,
}

#[derive(Debug, serde::Deserialize)]
struct BudgetInput {
    max_items: Option<usize>,
    max_per_quantity: Option<usize>,
}
