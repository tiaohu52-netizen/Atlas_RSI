//! 学习理论界的可算化（K 系列 K8 裁决接入）。
//!
//! K8 的裁决是 `schema`：12 个界公式 + 可算性三级分级 + 界 vs 实测差距登记。
//! 本 adapter 把三份产物 kind 接成可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型，不执行前向/反向/训练，
//! 也不**执行**任何学习算法（执行是 `needs_backend`）。
//! 界是 L2、测量是 L1、差距是 L3，三分槽登记；界空泛时如实标 `vacuous`，不丢弃读数。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_learning::learning::{BoundGapRequest, BoundRequest, ComputabilityGradeRequest};
use atlas_online::{evaluate_online, OnlineError, OnlineRequest};
use atlas_learning::{
    evaluate_bound, evaluate_gap_request, evaluate_grade, LearningError,
};
use atlas_localrad::localrad::{
    evaluate_fast_rate, evaluate_local_rademacher, complexity_profile, FastRateRequest,
    LocalRademacherRequest,
};
use serde_json::json;
use std::collections::BTreeMap;
use atlas_distill::{evaluate_distill, DistillError, DistillRequest};
use atlas_ntk::{evaluate_ntk, NtkError, NtkRequest};
use atlas_regret::{evaluate_regret, RegretError, RegretRequest};
use atlas_rlsample::{evaluate_rlsample, RlSampleError, RlSampleRequest};
use atlas_bayes::{evaluate_bayes, BayesError, BayesRequest};
use atlas_dp::{evaluate_dp, DpError, DpRequest};
use atlas_causal::{evaluate_causal, CausalError, CausalRequest};
use atlas_game::{evaluate_game, GameError, GameRequest};
use atlas_query::{evaluate_query, QueryError, QueryRequest};
use atlas_gnn::{evaluate_gnn, GnnError, GnnRequest};
use atlas_mi::{evaluate_mi, MiError, MiRequest};
use atlas_labelnoise::{evaluate_labelnoise, LabelNoiseError, LabelNoiseRequest};

/// 学习理论界组件（K8 接入；纯算术，不加载模型、不执行算法）。
pub struct LearningComponents;

impl ComponentAdapter for LearningComponents {
    fn component(&self) -> Component {
        Component {
            id: "learning".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "learning",
                    "bound",
                    &[(
                        "request",
                        atlas_learning::SCHEMA_BOUND_REQUEST,
                        "界族 + 族所需参数（n/d_vc/N/c/B/X_max/kl/L/λ/L_max/δ/M/I/W/L/C）；不读 payload",
                    )],
                    (
                        "bound",
                        atlas_learning::SCHEMA_GENERALIZATION_BOUND,
                        "界值 + 空泛标记 + 成立条件 + 状态",
                    ),
                    true,
                    None,
                ),
                operation(
                    "learning",
                    "grade",
                    &[(
                        "request",
                        atlas_learning::SCHEMA_COMPUTABILITY_GRADE_REQUEST,
                        "被分级的项（如 empirical_rademacher）",
                    )],
                    (
                        "grade",
                        atlas_learning::SCHEMA_COMPUTABILITY_GRADE,
                        "computable_from_KA0_KA1 / needs_backend / undetermined + 所需级别与理由",
                    ),
                    true,
                    None,
                ),
                operation(
                    "learning",
                    "gap",
                    &[(
                        "request",
                        atlas_learning::SCHEMA_BOUND_GAP_REQUEST,
                        "界值（L2）+ 实测泛化差（L1）+ 空泛标记",
                    )],
                    (
                        "gap",
                        atlas_learning::SCHEMA_BOUND_GAP,
                        "差距（L3）+ 界是否成立 + 状态",
                    ),
                    true,
                    None,
                ),
                operation(
                    "learning",
                    "local_rademacher",
                    &[(
                        "request",
                        atlas_localrad::SCHEMA_LOCAL_RADEMACHER_REQUEST,
                        "explicit function values / coverage declaration / parameters; no payload read",
                    )],
                    (
                        "reading",
                        atlas_localrad::SCHEMA_LOCAL_RADEMACHER,
                        "exact enumeration / local Massart / Dudley / Khintchine value + vacuity + conditions",
                    ),
                    true,
                    None,
                ),
                operation(
                    "learning",
                    "fast_rate",
                    &[(
                        "request",
                        atlas_localrad::SCHEMA_FAST_RATE_REQUEST,
                        "n / delta / beta / K / C_beta (+ optional Pf, Pf^2); no payload read",
                    )],
                    (
                        "bound",
                        atlas_localrad::SCHEMA_FAST_RATE_BOUND,
                        "fast-rate bound + exponent + Bernstein predicate + vacuity",
                    ),
                    true,
                    None,
                ),
                operation(
                    "learning",
                    "complexity_profile",
                    &[(
                        "request",
                        "atlas.value.string/1",
                        "term name (empirical_local_rademacher / exact_local_rademacher / ...)",
                    )],
                    (
                        "profile",
                        atlas_localrad::SCHEMA_COMPLEXITY_PROFILE,
                        "computability grade + required level + reason + already-computed part",
                    ),
                    true,
                    None,
                ),                // K48 接入。
                operation(
                    "learning",
                    "online_regret",
                    &[(
                        "request",
                        atlas_online::SCHEMA_ONLINE_REQUEST,
                        "n + t + n_experts; no payload read",
                    )],
                    (
                        "bound",
                        atlas_online::SCHEMA_ONLINE,
                        "Hedge / FTRL regret leading orders",
                    ),
                    true,
                    None,
                ),
                // K78 接入。
                operation(
                    "learning",
                    "distillation_error",
                    &[(
                        "request",
                        atlas_distill::SCHEMA_DISTILL_REQUEST,
                        "teacher/student error + optional temperature; no payload read",
                    )],
                    (
                        "bound",
                        atlas_distill::SCHEMA_DISTILL,
                        "total error / temperature scaling"
                    ),
                    true,
                    None,
                ),
                // K80 接入。
                operation(
                    "learning",
                    "ntk_gradient_flow",
                    &[(
                        "request",
                        atlas_ntk::SCHEMA_NTK_REQUEST,
                        "lambda_min + t; no payload read",
                    )],
                    (
                        "bound",
                        atlas_ntk::SCHEMA_NTK,
                        "convergence factor"
                    ),
                    true,
                    None,
                ),
                // K84 接入。
                operation(
                    "learning",
                    "regret_bound",
                    &[(
                        "request",
                        atlas_regret::SCHEMA_REGRET_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_regret::SCHEMA_REGRET,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K85 接入。
                operation(
                    "learning",
                    "rl_sample_complexity",
                    &[(
                        "request",
                        atlas_rlsample::SCHEMA_RLSAMPLE_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_rlsample::SCHEMA_RLSAMPLE,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K86 接入。
                operation(
                    "learning",
                    "posterior_contraction",
                    &[(
                        "request",
                        atlas_bayes::SCHEMA_BAYES_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_bayes::SCHEMA_BAYES,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K88 接入。
                operation(
                    "learning",
                    "dp_composition",
                    &[(
                        "request",
                        atlas_dp::SCHEMA_DP_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_dp::SCHEMA_DP,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K89 接入。
                operation(
                    "learning",
                    "causal_identifiability",
                    &[(
                        "request",
                        atlas_causal::SCHEMA_CAUSAL_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_causal::SCHEMA_CAUSAL,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K90 接入。
                operation(
                    "learning",
                    "game_complexity",
                    &[(
                        "request",
                        atlas_game::SCHEMA_GAME_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_game::SCHEMA_GAME,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K91 接入。
                operation(
                    "learning",
                    "communication_query_lower_bounds",
                    &[(
                        "request",
                        atlas_query::SCHEMA_QUERY_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_query::SCHEMA_QUERY_COMPLEXITY,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K94 接入。
                operation(
                    "learning",
                    "gnn_expressivity",
                    &[(
                        "request",
                        atlas_gnn::SCHEMA_GNN_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_gnn::SCHEMA_GNN,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K95 接入。
                operation(
                    "learning",
                    "mutual_information",
                    &[(
                        "request",
                        atlas_mi::SCHEMA_MI_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_mi::SCHEMA_MI,
                        "reading"
                    ),
                    true,
                    None,
                ),
                // K96 接入。
                operation(
                    "learning",
                    "label_noise",
                    &[(
                        "request",
                        atlas_labelnoise::SCHEMA_LABELNOISE_REQUEST,
                        "declared parameters; no payload read",
                    )],
                    (
                        "bound",
                        atlas_labelnoise::SCHEMA_LABELNOISE,
                        "reading"
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "forward execution".into(),
                "backward execution".into(),
                "training or executing a learning algorithm".into(),
                "choosing n / d_vc / δ / KL / λ / M / β_TV on the caller's behalf".into(),
                "declaring an acceptable generalization gap".into(),
                "substituting a bound for a measurement".into(),
            ],
        }
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 把 K83 的三态语义映射到组件协议状态。
fn localrad_failure(operation: &Operation, error: atlas_localrad::LocalradError) -> OperationResult {
    let (status, code) = match &error {
        atlas_localrad::LocalradError::Missing(_) => (ResultStatus::NeedsInput, "learning_input_missing"),
        atlas_localrad::LocalradError::Undetermined(_) => (ResultStatus::Undetermined, "learning_undetermined"),
        atlas_localrad::LocalradError::NeedsBackend(_) => (ResultStatus::NeedsComponent, "learning_backend_required"),
    };
    failure(
        operation,
        status,
        code,
        "request",
        error.reason(),
        "supply the declared parameter or complete the named backend",
    )
}

#[derive(Debug, serde::Deserialize)]
struct ProfileRequest {
    term: String,
}

mod failures;
use failures::*;

/// Invoke one learning operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "learning.bound" => {
            let request = match parse::<BoundRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_bound(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "learning.grade" => {
            let request = match parse::<ComputabilityGradeRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            let value = evaluate_grade(&request.term);
            crate::adapters::adapter::ready(operation, json!(value), inputs)
        }
        "learning.gap" => {
            let request = match parse::<BoundGapRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_gap_request(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "learning.local_rademacher" => {
            let request = match parse::<LocalRademacherRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_local_rademacher(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => localrad_failure(operation, error),
            }
        }
        "learning.fast_rate" => {
            let request = match parse::<FastRateRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_fast_rate(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => localrad_failure(operation, error),
            }
        }
        "learning.complexity_profile" => {
            let request = match parse::<ProfileRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match complexity_profile(&request.term) {
                Some(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                None => failure(
                    operation,
                    ResultStatus::NeedsInput,
                    "learning_input_missing",
                    "request",
                    format!("unknown complexity term: {}", request.term),
                    "use a declared complexity term",
                ),
            }
        }
        "learning.online_regret" => {
            let request = match parse::<OnlineRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_online(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => online_failure_of(operation, error),
            }
        }
        "learning.distillation_error" => {
            let request = match parse::<DistillRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_distill(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => distill_failure_of(operation, error),
            }
        }
        "learning.ntk_gradient_flow" => {
            let request = match parse::<NtkRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_ntk(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => ntk_failure_of(operation, error),
            }
        }
        "learning.regret_bound" => {
            let request = match parse::<RegretRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_regret(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => regret_failure_of(operation, error),
            }
        }
        "learning.rl_sample_complexity" => {
            let request = match parse::<RlSampleRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_rlsample(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => rlsample_failure_of(operation, error),
            }
        }
        "learning.posterior_contraction" => {
            let request = match parse::<BayesRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_bayes(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => bayes_failure_of(operation, error),
            }
        }
        "learning.dp_composition" => {
            let request = match parse::<DpRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_dp(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => dp_failure_of(operation, error),
            }
        }
        "learning.causal_identifiability" => {
            let request = match parse::<CausalRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_causal(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => causal_failure_of(operation, error),
            }
        }
        "learning.game_complexity" => {
            let request = match parse::<GameRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_game(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => game_failure_of(operation, error),
            }
        }
        "learning.communication_query_lower_bounds" => {
            let request = match parse::<QueryRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_query(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => query_failure_of(operation, error),
            }
        }
        "learning.gnn_expressivity" => {
            let request = match parse::<GnnRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_gnn(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => gnn_failure_of(operation, error),
            }
        }
        "learning.mutual_information" => {
            let request = match parse::<MiRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_mi(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => mi_failure_of(operation, error),
            }
        }
        "learning.label_noise" => {
            let request = match parse::<LabelNoiseRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_labelnoise(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => labelnoise_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown learning operation {}", operation.id),
            "use a declared learning operation",
        ),
    }
}
