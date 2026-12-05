//! Auxiliary component adapters for four formerly orphan crates.
//!
//! These crates are pure arithmetic over caller-supplied facts:
//! `atlas-budget` (0/1 knapsack), `atlas-capcurve` (monotone curve fit),
//! `atlas-routestat` (expert-load statistics) and `atlas-capability-ledger`
//! (NLL delta between ledger entries). They do not read weights, run models or
//! invent thresholds. Exposing them as components keeps the single CLI entry:
//! `atlas component invoke budget.plan ...` and siblings.
//!
//! Boundary: thresholds, budgets and benefits are inputs; these adapters do not
//! choose them and do not turn a statistical quantity into a verdict.

use crate::adapters::adapter::{
    failure, operation, operation_with_optional, parse, serialize, with_constraints,
    ComponentAdapter,
};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use serde_json::Value;
use std::collections::BTreeMap;

fn finish(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
    result: Result<Value, OperationResult>,
) -> OperationResult {
    match result {
        Ok(value) => crate::adapters::adapter::ready(operation, value, inputs),
        Err(result) => result,
    }
}

/// `budget.plan`: maximize declared benefit under a declared byte budget.
pub struct BudgetComponents;

impl ComponentAdapter for BudgetComponents {
    fn component(&self) -> Component {
        Component {
            id: "budget".into(),
            version: "1".into(),
            operations: vec![operation(
                "budget",
                "plan",
                &[(
                    "problem",
                    atlas_budget::SCHEMA_PROBLEM,
                    "items (id, cost_bytes, benefit) and the byte budget; no defaults",
                )],
                (
                    "solution",
                    atlas_budget::SCHEMA_SOLUTION,
                    "selected items, greedy lower bound, LP upper bound and exact/DP status",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "choosing a budget".into(),
                "interpreting benefit as a user preference".into(),
                "turning a gap into a purchase decision".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "budget.plan" => (|| {
                let problem =
                    parse::<atlas_budget::BudgetProblem>(operation, inputs, "problem")?;
                let solution = atlas_budget::solve(&problem).map_err(|error| {
                    failure(
                        operation,
                        ResultStatus::Error,
                        "budget_error",
                        "problem",
                        error.to_string(),
                        "supply a valid problem; costs, benefits and budget are inputs",
                    )
                })?;
                serialize(solution)
            })(),
            _ => {
                return failure(
                    operation,
                    ResultStatus::Error,
                    "unknown_operation",
                    "operation",
                    "unknown budget operation",
                    "use a declared operation",
                )
            }
        };
        finish(operation, inputs, result)
    }
}

/// `capcurve.fit`: fit a declared monotone family to (bpw, delta) points.
pub struct CapcurveComponents;

impl ComponentAdapter for CapcurveComponents {
    fn component(&self) -> Component {
        Component {
            id: "capcurve".into(),
            version: "1".into(),
            // E12 接线：extract 产出 `atlas.capcurve_points/1`，与 fit 的 points
            // 端口同 schema——真实 eval 日志 → 曲线点的生产边在目录里成立，
            // plan 可以把 extract → fit 链起来（此前这条链只在库层）。
            operations: vec![
                operation(
                    "capcurve",
                    "extract",
                    &[
                        (
                            "extract",
                            atlas_capcurve::SCHEMA_EVAL_EXTRACT,
                            "parsed eval-log chunks（文本由入口层读入；组件保持纯函数）",
                        ),
                        (
                            "meta",
                            atlas_capcurve::SCHEMA_CAPCURVE_EXTRACT_META,
                            "caller-declared model / baseline / axis / unit for the produced points",
                        ),
                    ],
                    (
                        "points",
                        atlas_capcurve::SCHEMA_POINTS,
                        "one curve point per quantization档（delta = 逐 chunk 均值，权重 = chunk 数）",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capcurve",
                    "fit",
                    &[(
                        "points",
                        atlas_capcurve::SCHEMA_POINTS,
                        "observed (bits_per_weight, delta_nll) points and the declared family",
                    )],
                    (
                        "fit",
                        atlas_capcurve::SCHEMA_FIT,
                        "family, coefficients, R², LOO error, monotone violations and target status",
                    ),
                    true,
                    None,
                ),
            ],

            non_authorities: vec![
                "measuring weights".into(),
                "choosing the bits-per-weight grid".into(),
                "declaring extrapolation as interpolation".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "capcurve.extract" => (|| {
                let extract =
                    parse::<atlas_capcurve::EvalExtract>(operation, inputs, "extract")?;
                let meta = parse::<atlas_capcurve::ExtractMeta>(operation, inputs, "meta")?;
                let points = atlas_capcurve::extract_to_points(&extract, &meta).map_err(|error| {
                    failure(
                        operation,
                        ResultStatus::Error,
                        "curve_error",
                        "extract",
                        error,
                        "bind a non-empty eval-log extract with positive declared bpw",
                    )
                })?;
                serialize(points)
            })(),
            "capcurve.fit" => (|| {
                let points =
                    parse::<atlas_capcurve::CurvePoints>(operation, inputs, "points")?;
                let fit = atlas_capcurve::fit(&points).map_err(|error| {
                    failure(
                        operation,
                        ResultStatus::Error,
                        "curve_error",
                        "points",
                        error.to_string(),
                        "supply at least three distinct, finite, positive-bpw points",
                    )
                })?;
                serialize(fit)
            })(),
            _ => {
                return failure(
                    operation,
                    ResultStatus::Error,
                    "unknown_operation",
                    "operation",
                    "unknown capcurve operation",
                    "use a declared operation",
                )
            }
        };
        finish(operation, inputs, result)
    }
}

/// `routestat.report`: expert-load entropy / effective experts / CV per layer.
pub struct RoutestatComponents;

impl ComponentAdapter for RoutestatComponents {
    fn component(&self) -> Component {
        Component {
            id: "routestat".into(),
            version: "1".into(),
            // E8 接线：moe_load 的 routestat_projection 逐字段兼容 snapshot——
            // 注册成可选端口后，capability plan 能把 moe_load → report 链起来，
            // 调用方不再需要手工把投影抄进 snapshot。
            // 两条路（moe_load 投影 / 显式 snapshot）二选一：两个端口全部可选 +
            // 非空约束；把 moe_load 标成必填会让 snapshot 兼容路径在 catalog 层被拒。
            operations: vec![with_constraints(
                operation_with_optional(
                    "routestat",
                    "report",
                    &[],
                    &[
                        (
                            "moe_load",
                            atlas_moe::SCHEMA_MOE_LOAD,
                            "moe_load artifact; its routestat_projection is field-compatible with snapshot (E8 wired path)",
                        ),
                        (
                            "snapshot",
                            atlas_routestat::SCHEMA_SNAPSHOT,
                            "per-layer expert usage histograms (compat path, not plan-wired)",
                        ),
                    ],
                    (
                        "report",
                        atlas_routestat::SCHEMA_REPORT,
                        "entropy, effective experts, dead-expert share and load CV per layer",
                    ),
                    true,
                    None,
                ),
                &[("at_least_one", &["moe_load", "snapshot"])],
            ),
            // K69 接入（裁决 `边`）：本组件内新增 MoE 负载生产侧 operation，
            // 把 `atlas.moe_load/1` 喂给上面那份 `routestat.report` 的投影。
            operation(
                "routestat",
                "moe_load",
                &[(
                    "request",
                    atlas_moe::SCHEMA_MOE_LOAD_REQUEST,
                    "explicit router logits / loads / (T,E,k,c) declaration; no payload read",
                )],
                (
                    "load",
                    atlas_moe::SCHEMA_MOE_LOAD,
                    "load vector + statistics + capacity/drop readings + iid-null reference + routestat projection",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "declaring a drift threshold".into(),
                "turning load statistics into a routing verdict".into(),
                "reading expert weights".into(),
                "reading router logits from a real model forward".into(),
                "defaulting the capacity convention or the load weighting".into(),
                "claiming a token-level drop rate from a load vector alone".into(),
                "claiming alpha*k as a lower bound on the aux-loss".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "routestat.moe_load" => (|| {
                let request = parse::<atlas_moe::MoeRequest>(operation, inputs, "request")?;
                serialize(
                    atlas_moe::evaluate_moe_load(&request)
                        .map_err(|error| moe_failure(operation, error))?,
                )
            })(),
            "routestat.report" => (|| {
                // 两个可选端口二选一：显式 snapshot 优先；moe_load 绑定时取它的
                // routestat_projection（字段级兼容由 atlas-moe 的测试锁定）。
                let snapshot = if let Some(value) = inputs.get("snapshot") {
                    match serde_json::from_value::<atlas_routestat::RouteSnapshot>(value.value.clone())
                    {
                        Ok(snapshot) => Some(snapshot),
                        Err(error) => {
                            return Err(failure(
                                operation,
                                ResultStatus::Error,
                                "invalid_input",
                                "snapshot",
                                error.to_string(),
                                "supply evidence matching the port schema",
                            ))
                        }
                    }
                } else {
                    None
                };
                let snapshot = match snapshot {
                    Some(snapshot) => snapshot,
                    None => match inputs.get("moe_load") {
                        Some(moe_value) => {
                            let projection = match moe_value.value.get("routestat_projection") {
                                Some(projection) => projection,
                                None => {
                                    return Err(failure(
                                        operation,
                                        ResultStatus::Error,
                                        "invalid_input",
                                        "moe_load.routestat_projection",
                                        "moe_load artifact 没有 routestat_projection 字段",
                                        "bind a routestat.moe_load output",
                                    ))
                                }
                            };
                            match serde_json::from_value::<atlas_routestat::RouteSnapshot>(
                                projection.clone(),
                            ) {
                                Ok(snapshot) => snapshot,
                                Err(error) => {
                                    return Err(failure(
                                        operation,
                                        ResultStatus::Error,
                                        "invalid_input",
                                        "moe_load.routestat_projection",
                                        error.to_string(),
                                        "bind a routestat.moe_load output (projection is field-compatible)",
                                    ))
                                }
                            }
                        }
                        None => {
                            return Err(failure(
                                operation,
                                ResultStatus::NeedsInput,
                                "needs_input",
                                "snapshot",
                                "missing `snapshot`（也没有可提取投影的 `moe_load`）",
                                "bind `snapshot` 或链上 `routestat.moe_load` 的产物",
                            ))
                        }
                    },
                };
                atlas_routestat::evaluate_report(&snapshot)
                    .map_err(|error| {
                        failure(
                            operation,
                            ResultStatus::Error,
                            "route_error",
                            "snapshot",
                            error.to_string(),
                            "supply non-empty, finite, normalized-compatible per-layer usage",
                        )
                    })
                    .and_then(|report| serialize(report))
            })(),
            _ => {
                return failure(
                    operation,
                    ResultStatus::Error,
                    "unknown_operation",
                    "operation",
                    "unknown routestat operation",
                    "use a declared operation",
                )
            }
        };
        finish(operation, inputs, result)
    }
}

/// 把 K69 的三态语义映射到组件协议状态（负载是组合算术对象，不是执行体）。
fn moe_failure(operation: &Operation, error: atlas_moe::MoeError) -> OperationResult {
    let (status, code) = match &error {
        atlas_moe::MoeError::Missing(_) => (ResultStatus::NeedsInput, "moe_input_missing"),
        atlas_moe::MoeError::Undetermined(_) => (ResultStatus::Undetermined, "moe_undetermined"),
        atlas_moe::MoeError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "moe_backend_required"),
    };
    failure(
        operation,
        status,
        code,
        "request",
        error.reason(),
        "supply the declared field or complete the named backend",
    )
}

/// `capability-ledger.delta`: NLL delta between two declared ledger entries.
pub struct CapabilityLedgerComponents;

impl ComponentAdapter for CapabilityLedgerComponents {
    fn component(&self) -> Component {
        Component {
            id: "capability-ledger".into(),
            version: "1".into(),
            operations: vec![operation(
                "capability-ledger",
                "delta",
                &[
                    (
                        "from",
                        atlas_capability_ledger::SCHEMA_ENTRY,
                        "baseline ledger entry (NLL axis, measured value)",
                    ),
                    (
                        "to",
                        atlas_capability_ledger::SCHEMA_ENTRY,
                        "after ledger entry on the same axis and comparable scope",
                    ),
                ],
                (
                    "delta",
                    atlas_capability_ledger::SCHEMA_DELTA,
                    "after−baseline delta with units, estimator and provenance retained",
                ),
                true,
                None,
            )],
            non_authorities: vec![
                "re-estimating effects".into(),
                "inventing evidence grades".into(),
                "reading model or corpus files".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let result = match operation.id.as_str() {
            "capability-ledger.delta" => (|| {
                let from = parse::<atlas_capability_ledger::LedgerEntry>(
                    operation, inputs, "from",
                )?;
                let to =
                    parse::<atlas_capability_ledger::LedgerEntry>(operation, inputs, "to")?;
                let delta = atlas_capability_ledger::delta_nll(&from, &to).map_err(|error| {
                    failure(
                        operation,
                        ResultStatus::Error,
                        "ledger_error",
                        "from",
                        error.to_string(),
                        "bind two measured NLL entries with comparable scope and units",
                    )
                })?;
                serialize(delta)
            })(),
            _ => {
                return failure(
                    operation,
                    ResultStatus::Error,
                    "unknown_operation",
                    "operation",
                    "unknown capability-ledger operation",
                    "use a declared operation",
                )
            }
        };
        finish(operation, inputs, result)
    }
}
