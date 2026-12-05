//! 注意力与位置编码闭式机理（K 系列 K3 裁决接入）。
//!
//! K3 的裁决是 `schema`：全部内容 = 架构声明 → 闭式解析量的公式数据 + 一份尚不存在的
//! 架构声明 kind。本 adapter 把六份 kind 接成可调用端口，并把三态语义如实映射到组件协议状态。
//!
//! 边界：本组件不读任何矩阵 payload，不加载任何模型，不执行前向。
//! 输入是 `config.json` 式的静态声明；**实测**现有 `model_declaration.json` 的
//! `heads/kv_heads/context_length=0` 且无 `head_dim/rope_theta` ⇒ 从该产物消费时一律 `missing`
//! （E-K3a 生产侧缺失，本组件不补那一步）。
//! 真实模型某层的实际注意力熵 / 波长响应 ⇒ `needs_backend`（需 L1 权重或 L2 激活）。

use crate::adapters::adapter::{failure, operation, parse, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_attention::archmech::{
    evaluate_attention_output_gate, evaluate_hybrid_rope_spectrum, ArchDeclaration,
};
use atlas_attention::{
    evaluate_attention_saturation, evaluate_gqa_quotient, evaluate_linear_attention_state,
    evaluate_position_resolution, evaluate_rope_spectrum, AttentionError,
};
use atlas_circuit::{evaluate_circuit, CircuitError, CircuitRequest};
use atlas_extrap::extrap::{
    evaluate_alibi_decay, evaluate_length_shift, evaluate_rope_extrapolation, LengthExtrapolation,
};
use atlas_lipschitz::{evaluate_lipschitz, LipschitzError, LipschitzRequest};
use atlas_online_softmax::{evaluate_onlinesoftmax, OnlineSoftmaxError, OnlineSoftmaxRequest};
use atlas_posenc::{evaluate_posenc, PosEncError, PosEncRequest};
use atlas_qtrain::{evaluate_qtrain, QTrainError, QTrainRequest};
use atlas_rff::{evaluate_rff, RffError, RffRequest};
use atlas_sparseatt::{evaluate_sparseatt, SparseAttError, SparseAttRequest};
use atlas_ssm::{evaluate_ssm, SsmError, SsmRequest};
use serde_json::json;
use std::collections::BTreeMap;

/// 注意力闭式机理组件（K3 接入；纯算术，不加载模型、不执行前向）。
pub struct AttentionComponents;

impl ComponentAdapter for AttentionComponents {
    fn component(&self) -> Component {
        Component {
            id: "attention".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "attention",
                    "rope",
                    &[(
                        "declaration",
                        atlas_attention::SCHEMA_ARCH_DECLARATION,
                        "架构声明（rope_theta / rope_dim / YaRN / ...）；不读 payload",
                    )],
                    (
                        "spectrum",
                        atlas_attention::SCHEMA_ROPE_SPECTRUM,
                        "RoPE 波长 / 相邻波长比 / 最大角频率 / Nyquist",
                    ),
                    true,
                    None,
                ),
                operation(
                    "attention",
                    "resolution",
                    &[(
                        "declaration",
                        atlas_attention::SCHEMA_ARCH_DECLARATION,
                        "架构声明；不读 payload",
                    )],
                    (
                        "resolution",
                        atlas_attention::SCHEMA_POSITION_RESOLUTION,
                        "精确混叠集（标准约定为空）/ cycles 周期 / 分辨率极限",
                    ),
                    true,
                    None,
                ),
                // G1：混合 RoPE 谱（每种 layer_type 独立读数，不压单值）。
                operation(
                    "attention",
                    "hybrid_rope",
                    &[(
                        "declaration",
                        atlas_attention::SCHEMA_ARCH_DECLARATION,
                        "混合架构声明（hybrid_rope: 逐类型 θ / d_r / partial_rotary_factor + layer_types 序列）；不读 payload",
                    )],
                    (
                        "spectrum",
                        atlas_attention::SCHEMA_HYBRID_ROPE_SPECTRUM,
                        "逐类型 RoPE 波长 / ratio / θ_max + 逐层加权波长范围",
                    ),
                    true,
                    None,
                ),
                // G2：注意力输出门控容量（调用方声明门存在性与粒度，不按架构名推断）。
                operation(
                    "attention",
                    "output_gate",
                    &[
                        (
                            "declaration",
                            atlas_attention::SCHEMA_ARCH_DECLARATION,
                            "架构声明（头数 / 头维 / 隐藏维）；不读 payload",
                        ),
                        (
                            "gate_declared",
                            "atlas.value.bool/1",
                            "是否声明 head-wise 输出门控（true/false；Atlas 不按架构名推断）",
                        ),
                        (
                            "gate_granularity",
                            "atlas.value.string/1",
                            "门粒度：per_head_scalar（每头一个标量门）或 per_head_vector（每头一个向量门）",
                        ),
                    ],
                    (
                        "gate",
                        atlas_attention::SCHEMA_ATTENTION_OUTPUT_GATE,
                        "门控参数量 / 参数占比 / 有效头数上界（结构容量；实测需前向）",
                    ),
                    true,
                    None,
                ),
                operation(
                    "attention",
                    "saturation",
                    &[(
                        "declaration",
                        atlas_attention::SCHEMA_ARCH_DECLARATION,
                        "架构声明 + (n, δ) / (n, R) 参数；不读 payload",
                    )],
                    (
                        "saturation",
                        atlas_attention::SCHEMA_ATTENTION_SATURATION,
                        "饱和阈值 / p_max 界 / 熵下界 / logit 方差",
                    ),
                    true,
                    None,
                ),
                operation(
                    "attention",
                    "linear_state",
                    &[(
                        "declaration",
                        atlas_attention::SCHEMA_ARCH_DECLARATION,
                        "架构声明（linear 参数）；不读 payload",
                    )],
                    (
                        "state",
                        atlas_attention::SCHEMA_LINEAR_ATTENTION_STATE,
                        "状态维数 / 秩界 / 对偶界 / 注意力矩阵秩界",
                    ),
                    true,
                    None,
                ),
                operation(
                    "attention",
                    "gqa",
                    &[(
                        "declaration",
                        atlas_attention::SCHEMA_ARCH_DECLARATION,
                        "架构声明（头数 / 头维 / 字节数）；不读 payload",
                    )],
                    (
                        "quotient",
                        atlas_attention::SCHEMA_GQA_QUOTIENT,
                        "组大小 / 商大小 / KV cache 字节 / 压缩比",
                    ),
                    true,
                    None,
                ),
                // K71 接入（裁决 `边`）：长度外推的三份产物，共用一份外推声明输入。
                operation(
                    "attention",
                    "alibi_decay",
                    &[(
                        "declaration",
                        atlas_extrap::SCHEMA_LENGTH_EXTRAPOLATION,
                        "extrapolation declaration: method / l_train / l_test / eps_sat / window / n_heads",
                    )],
                    (
                        "decay",
                        atlas_extrap::SCHEMA_ALIBI_DECAY,
                        "per-head slope ladder / half-mass distance / saturation length / entropy / mass / TV shift",
                    ),
                    true,
                    None,
                ),
                operation(
                    "attention",
                    "rope_extrapolation",
                    &[(
                        "declaration",
                        atlas_extrap::SCHEMA_LENGTH_EXTRAPOLATION,
                        "extrapolation declaration: method / l_train / l_test / rope_theta / rope_dim",
                    )],
                    (
                        "extrapolation",
                        atlas_extrap::SCHEMA_ROPE_EXTRAPOLATION,
                        "scaled spectrum / stretch ratios / geometric mean / discriminability grid",
                    ),
                    true,
                    None,
                ),
                operation(
                    "attention",
                    "length_shift",
                    &[(
                        "declaration",
                        atlas_extrap::SCHEMA_LENGTH_EXTRAPOLATION,
                        "extrapolation declaration: method / l_train / l_test / eps_sat / window / n_heads",
                    )],
                    (
                        "shift",
                        atlas_extrap::SCHEMA_ATTENTION_LENGTH_SHIFT,
                        "per-head TV shift + uniform-null reference + saturation verdict",
                    ),
                    true,
                    None,
                ),                // K67 接入。
                operation(
                    "attention",
                    "circuit_complexity",
                    &[(
                        "request",
                        atlas_circuit::SCHEMA_CIRCUIT_REQUEST,
                        "depth/width/heads; no payload read",
                    )],
                    (
                        "bound",
                        atlas_circuit::SCHEMA_CIRCUIT,
                        "circuit size bound"
                    ),
                    true,
                    None,
                ),
                // K68 接入。
                operation(
                    "attention",
                    "state_space_model",
                    &[(
                        "request",
                        atlas_ssm::SCHEMA_SSM_REQUEST,
                        "d/k/dt; no payload read",
                    )],
                    (
                        "bound",
                        atlas_ssm::SCHEMA_SSM,
                        "state dimension / stability verdict"
                    ),
                    true,
                    None,
                ),
                // K70 接入。
                operation(
                    "attention",
                    "positional_algebra",
                    &[(
                        "request",
                        atlas_posenc::SCHEMA_POSENC_REQUEST,
                        "dimensions/frequencies; no payload read",
                    )],
                    (
                        "bound",
                        atlas_posenc::SCHEMA_POSENC,
                        "independent frequencies / aliasing verdict"
                    ),
                    true,
                    None,
                ),
                // K72 接入。
                operation(
                    "attention",
                    "online_softmax_error",
                    &[(
                        "request",
                        atlas_online_softmax::SCHEMA_ONLINESOFTMAX_REQUEST,
                        "updates + unit roundoff; no payload read",
                    )],
                    (
                        "bound",
                        atlas_online_softmax::SCHEMA_ONLINESOFTMAX,
                        "roundoff growth"
                    ),
                    true,
                    None,
                ),
                // K74 接入。
                operation(
                    "attention",
                    "lipschitz_constant",
                    &[(
                        "request",
                        atlas_lipschitz::SCHEMA_LIPSCHITZ_REQUEST,
                        "layer-norm product + optional temperature; no payload read",
                    )],
                    (
                        "bound",
                        atlas_lipschitz::SCHEMA_LIPSCHITZ,
                        "Lipschitz bound / temperature scaling"
                    ),
                    true,
                    None,
                ),
                // K76 接入。
                operation(
                    "attention",
                    "random_feature_attention",
                    &[(
                        "request",
                        atlas_rff::SCHEMA_RFF_REQUEST,
                        "features; no payload read",
                    )],
                    (
                        "bound",
                        atlas_rff::SCHEMA_RFF,
                        "random-feature error bound"
                    ),
                    true,
                    None,
                ),
                // K77 接入。
                operation(
                    "attention",
                    "sparse_attention_expressivity",
                    &[(
                        "request",
                        atlas_sparseatt::SCHEMA_SPARSEATT_REQUEST,
                        "n + sparsity; no payload read",
                    )],
                    (
                        "bound",
                        atlas_sparseatt::SCHEMA_SPARSEATT,
                        "pattern count bound"
                    ),
                    true,
                    None,
                ),
                // K79 接入。
                operation(
                    "attention",
                    "quantized_training",
                    &[(
                        "request",
                        atlas_qtrain::SCHEMA_QTRAIN_REQUEST,
                        "step + variance; no payload read",
                    )],
                    (
                        "bound",
                        atlas_qtrain::SCHEMA_QTRAIN,
                        "gradient bias / error propagation"
                    ),
                    true,
                    None,
                ),

            ],
            non_authorities: vec![
                "model execution".into(),
                "loading tensor payloads".into(),
                "forward execution".into(),
                "choosing d_r / n_kv / rope_theta on the caller's behalf".into(),
                "writing an L2 bound as an L1 measurement".into(),
                "reading router weights or attention activations".into(),
                "choosing method / l_train / l_test / eps_sat on the caller's behalf".into(),
                "claiming a distance decay from an encoding under the iid null model".into(),
            ],
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        invoke(operation, inputs)
    }
}

/// 解析架构声明（五个 operation 共用）。
fn parse_declaration(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<ArchDeclaration, OperationResult> {
    parse::<ArchDeclaration>(operation, inputs, "declaration")
}

/// 把 K71 的三态语义映射到组件协议状态。
fn extrap_failure(operation: &Operation, error: atlas_extrap::ExtrapError) -> OperationResult {
    let (status, code) = match &error {
        atlas_extrap::ExtrapError::Missing(_) => {
            (ResultStatus::NeedsInput, "attention_declaration_missing")
        }
        atlas_extrap::ExtrapError::Undetermined(_) => {
            (ResultStatus::Undetermined, "attention_undetermined")
        }
        atlas_extrap::ExtrapError::NeedsBackend(_) => {
            (ResultStatus::NeedsComponent, "attention_backend_required")
        }
    };
    failure(
        operation,
        status,
        code,
        "declaration",
        error.reason(),
        "supply the declared extrapolation field or complete the named backend",
    )
}

/// 解析外推声明（K71 的三个 operation 共用）。
fn parse_extrapolation(
    operation: &Operation,
    inputs: &BTreeMap<String, TypedValue>,
) -> Result<LengthExtrapolation, OperationResult> {
    parse::<LengthExtrapolation>(operation, inputs, "declaration")
}

/// Invoke one attention operation.
pub fn invoke(operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
    match operation.id.as_str() {
        "attention.rope" => {
            let declaration = match parse_declaration(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_rope_spectrum(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "attention.output_gate" => {
            let declaration = match parse_declaration(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            let gate_declared = match parse::<bool>(operation, inputs, "gate_declared") {
                Ok(value) => value,
                Err(result) => return result,
            };
            let gate_granularity = match parse::<String>(operation, inputs, "gate_granularity") {
                Ok(value) => value,
                Err(result) => return result,
            };
            match evaluate_attention_output_gate(&declaration, gate_declared, &gate_granularity) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "attention.hybrid_rope" => {
            let declaration = match parse_declaration(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_hybrid_rope_spectrum(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "attention.resolution" => {
            let declaration = match parse_declaration(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_position_resolution(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "attention.saturation" => {
            let declaration = match parse_declaration(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_attention_saturation(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "attention.linear_state" => {
            let declaration = match parse_declaration(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_linear_attention_state(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "attention.gqa" => {
            let declaration = match parse_declaration(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_gqa_quotient(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => failure_of(operation, error),
            }
        }
        "attention.alibi_decay" => {
            let declaration = match parse_extrapolation(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_alibi_decay(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => extrap_failure(operation, error),
            }
        }
        "attention.rope_extrapolation" => {
            let declaration = match parse_extrapolation(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_rope_extrapolation(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => extrap_failure(operation, error),
            }
        }
        "attention.length_shift" => {
            let declaration = match parse_extrapolation(operation, inputs) {
                Ok(declaration) => declaration,
                Err(result) => return result,
            };
            match evaluate_length_shift(&declaration) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => extrap_failure(operation, error),
            }
        }
        "attention.circuit_complexity" => {
            let request = match parse::<CircuitRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_circuit(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => circuit_failure_of(operation, error),
            }
        }
        "attention.state_space_model" => {
            let request = match parse::<SsmRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_ssm(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => ssm_failure_of(operation, error),
            }
        }
        "attention.positional_algebra" => {
            let request = match parse::<PosEncRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_posenc(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => posenc_failure_of(operation, error),
            }
        }
        "attention.online_softmax_error" => {
            let request = match parse::<OnlineSoftmaxRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_onlinesoftmax(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => onlinesoftmax_failure_of(operation, error),
            }
        }
        "attention.lipschitz_constant" => {
            let request = match parse::<LipschitzRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_lipschitz(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => lipschitz_failure_of(operation, error),
            }
        }
        "attention.random_feature_attention" => {
            let request = match parse::<RffRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_rff(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => rff_failure_of(operation, error),
            }
        }
        "attention.sparse_attention_expressivity" => {
            let request = match parse::<SparseAttRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_sparseatt(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => sparseatt_failure_of(operation, error),
            }
        }
        "attention.quantized_training" => {
            let request = match parse::<QTrainRequest>(operation, inputs, "request") {
                Ok(request) => request,
                Err(result) => return result,
            };
            match evaluate_qtrain(&request) {
                Ok(value) => crate::adapters::adapter::ready(operation, json!(value), inputs),
                Err(error) => qtrain_failure_of(operation, error),
            }
        }
        _ => failure(
            operation,
            ResultStatus::Error,
            "unknown_operation",
            "operation",
            format!("unknown attention operation {}", operation.id),
            "use a declared attention operation",
        ),
    }
}

mod errors;
use errors::*;
