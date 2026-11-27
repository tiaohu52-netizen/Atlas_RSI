//! 自动微分的算术与复杂度（K 系列 K29 裁决接入）。
//!
//! K29 的裁决是 `边`：对象是「给定显式计算图，前向/反向模式 AD 的乘法代价、内存与
//! checkpointing 权衡能否闭式给出，并判定梯度计算的最优模式」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的图拓扑规模（算子数、逐算子乘法代价、输入/输出个数、层数）与
//! checkpointing 策略声明。本模块不读 safetensors/GGUF payload，不加载任何模型，不执行前向/反向，
//! 也不实现具体的 checkpoint 调度（Revolve 等）。真实模型计算图与激活 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 反向模式 `≤ 4×` 函数代价是 **Griewank 界**；`O(√n)` checkpointing 内存律是
//! **Griewank–Walther** 的最优调度律（`2√n` 字数），本模块**不实现**具体调度，只登记律。
//! `op_costs` 长度与 `n_ops` 不一致 ⇒ `undetermined(op_count_mismatch)`；
//! `n_inputs = 0` / `n_outputs = 0` / `n_ops = 0` ⇒ `undetermined`；
//! `n_levels = 0` 且请求 checkpointing 律 ⇒ `undetermined`；未知 checkpointing 策略 ⇒
//! `undetermined(unknown_checkpointing)`；负代价 ⇒ `undetermined(negative_op_cost)`。
//! 与 **K5**（单算子 FLOPs/字节）不混：本模块是 **AD 整体模式**的代价与内存律。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ADCOST, SCHEMA_ADCOST_REQUEST};

/// 反向模式相对前向模式的乘法代价上界因子（Griewank）。
pub const GRIEWANK_REVERSE_FACTOR: f64 = 4.0;
/// 最优 checkpointing 的时间开销上界因子（Griewank–Walther）。
pub const CHECKPOINT_TIME_FACTOR: f64 = 2.0;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AdCostError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L4 的激活与梯度实测。
    NeedsBackend(String),
}

impl AdCostError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        AdCostError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        AdCostError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        AdCostError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            AdCostError::Missing(reason)
            | AdCostError::Undetermined(reason)
            | AdCostError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.adcost_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AdCostRequest {
    /// 计算图里的初等算子数。
    pub n_ops: u32,
    /// 逐算子乘法代价（长度必须等于 `n_ops`）。
    pub op_costs: Vec<f64>,
    /// 输入个数。
    pub n_inputs: u32,
    /// 输出个数。
    pub n_outputs: u32,
    /// 用于 checkpointing 律的层数（缺省取 `n_ops`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_levels: Option<u32>,
    /// checkpointing 策略：`"none"` / `"optimal"`（缺省 `"none"`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpointing: Option<String>,
    /// 字长（字节），缺省 8。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub word_size_bytes: Option<f64>,
}

/// 读数（产物 `atlas.adcost/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AdCost {
    /// 产物 schema 标识。
    pub schema: String,
    /// 算子数。
    pub n_ops: u32,
    /// 输入个数。
    pub n_inputs: u32,
    /// 输出个数。
    pub n_outputs: u32,
    /// 前向模式乘法代价 `Σ op_costs`。
    pub forward_flops: f64,
    /// 反向模式乘法代价上界（Griewank `≤ 4×`）。
    pub reverse_flops_bound: f64,
    /// 反向/前向因子（4）。
    pub reverse_over_forward_factor: f64,
    /// 完整 Jacobian 的前向模式代价 `n_inputs × forward_flops`。
    pub full_jacobian_forward_flops: f64,
    /// 完整 Jacobian 的反向模式代价 `4 × n_outputs × forward_flops`。
    pub full_jacobian_reverse_flops: f64,
    /// 最优模式（`forward` / `reverse`）。
    pub optimal_mode: String,
    /// checkpointing 策略。
    pub checkpointing: String,
    /// 无 checkpointing 的内存（字）。
    pub memory_words_no_checkpoint: f64,
    /// 最优 checkpointing 的内存（字，`2√n_levels`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_words_optimal_checkpoint: Option<f64>,
    /// 最优 checkpointing 的时间开销因子（2）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_time_factor: Option<f64>,
    /// 反向模式 tape 的 I/O 字数下界（每中间量写一次、读一次）。
    pub reverse_tape_io_words: f64,
    /// 反向模式 tape 的 I/O 字节下界。
    pub reverse_tape_io_bytes: f64,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AdCostError> {
    atlas_compute::eval_scalar(name, args).map_err(AdCostError::from)
}

impl From<atlas_compute::ExecFailure> for AdCostError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        AdCostError::Undetermined(failure.reason().to_string())
    }
}

/// 前向模式乘法代价 `Σ op_costs`（数组归约，不是标量闭式；公式语言不登记累加，见 formulas/adcost.atlas 分工）。
pub fn forward_flops(op_costs: &[f64]) -> f64 {
    op_costs.iter().sum()
}

/// 反向模式乘法代价上界（Griewank `≤ 4×`）：数学定义唯一来源是公式 `ad_reverse_flops_bound`，生产路径经求值器取值。
pub fn reverse_flops_bound(op_costs: &[f64]) -> Result<f64, AdCostError> {
    eval_scalar(
        "ad_reverse_flops_bound",
        &[atlas_formula::Value::Scalar(forward_flops(op_costs))],
    )
}

/// 完整 Jacobian 的前向模式代价：数学定义唯一来源是公式 `ad_full_jacobian_forward`，生产路径经求值器取值。
pub fn full_jacobian_forward(n_inputs: u32, op_costs: &[f64]) -> Result<f64, AdCostError> {
    eval_scalar(
        "ad_full_jacobian_forward",
        &[
            atlas_formula::Value::Scalar(n_inputs as f64),
            atlas_formula::Value::Scalar(forward_flops(op_costs)),
        ],
    )
}

/// 完整 Jacobian 的反向模式代价上界：数学定义唯一来源是公式 `ad_full_jacobian_reverse`，生产路径经求值器取值。
pub fn full_jacobian_reverse(n_outputs: u32, op_costs: &[f64]) -> Result<f64, AdCostError> {
    eval_scalar(
        "ad_full_jacobian_reverse",
        &[
            atlas_formula::Value::Scalar(n_outputs as f64),
            atlas_formula::Value::Scalar(forward_flops(op_costs)),
        ],
    )
}

/// 最优 Jacobian 模式：`4·n_outputs < n_inputs` 时前向更廉，否则反向（模式选择是比较判定，见 formulas/adcost.atlas 分工）。
pub fn optimal_mode(n_inputs: u32, n_outputs: u32) -> &'static str {
    if GRIEWANK_REVERSE_FACTOR * (n_outputs as f64) < (n_inputs as f64) {
        "forward"
    } else {
        "reverse"
    }
}

/// 最优 checkpointing 的内存律 `2√n_levels`（Griewank–Walther，字数）：数学定义唯一来源是公式 `ad_checkpoint_memory`，生产路径经求值器取值。
pub fn checkpoint_memory_words(n_levels: u32) -> Result<f64, AdCostError> {
    if n_levels == 0 {
        return Err(AdCostError::undetermined(
            "checkpoint_levels_zero: n_levels = 0 ⇒ 内存律无定义",
        ));
    }
    eval_scalar(
        "ad_checkpoint_memory",
        &[atlas_formula::Value::Scalar(n_levels as f64)],
    )
}

fn validate(request: &AdCostRequest) -> Result<(), AdCostError> {
    if request.n_ops == 0 {
        return Err(AdCostError::undetermined("n_ops_zero: 空图 ⇒ AD 代价无定义"));
    }
    if request.op_costs.len() != request.n_ops as usize {
        return Err(AdCostError::undetermined(format!(
            "op_count_mismatch: n_ops = {} 但 op_costs 长度 = {}",
            request.n_ops,
            request.op_costs.len()
        )));
    }
    for &cost in &request.op_costs {
        if !cost.is_finite() || cost < 0.0 {
            return Err(AdCostError::undetermined(format!(
                "negative_op_cost: 算子代价必须非负有限，收到 {cost}"
            )));
        }
    }
    if request.n_inputs == 0 {
        return Err(AdCostError::undetermined(
            "n_inputs_zero: 无输入 ⇒ 模式选择无定义",
        ));
    }
    if request.n_outputs == 0 {
        return Err(AdCostError::undetermined(
            "n_outputs_zero: 无输出 ⇒ 模式选择无定义",
        ));
    }
    if let Some(word_size) = request.word_size_bytes {
        if !(word_size > 0.0) || !word_size.is_finite() {
            return Err(AdCostError::undetermined(format!(
                "word_size_invalid: 字长必须为正有限，收到 {word_size}"
            )));
        }
    }
    Ok(())
}

/// 由请求产出 AD 代价读数。
pub fn evaluate_adcost(request: &AdCostRequest) -> Result<AdCost, AdCostError> {
    validate(request)?;
    let checkpointing = request
        .checkpointing
        .clone()
        .unwrap_or_else(|| "none".into());
    if checkpointing != "none" && checkpointing != "optimal" {
        return Err(AdCostError::undetermined(format!(
            "unknown_checkpointing: 策略 {checkpointing:?} 未登记（只有 none / optimal）"
        )));
    }
    let n_levels = request.n_levels.unwrap_or(request.n_ops);
    let (memory_optimal, time_factor) = if checkpointing == "optimal" {
        (
            Some(checkpoint_memory_words(n_levels)?),
            Some(CHECKPOINT_TIME_FACTOR),
        )
    } else {
        (None, None)
    };
    let word_size = request.word_size_bytes.unwrap_or(8.0);
    let tape_words = eval_scalar(
        "ad_tape_io_words",
        &[atlas_formula::Value::Scalar(request.n_ops as f64)],
    )?;
    let tape_bytes = eval_scalar(
        "ad_tape_io_bytes",
        &[
            atlas_formula::Value::Scalar(tape_words),
            atlas_formula::Value::Scalar(word_size),
        ],
    )?;
    Ok(AdCost {
        schema: SCHEMA_ADCOST.into(),
        n_ops: request.n_ops,
        n_inputs: request.n_inputs,
        n_outputs: request.n_outputs,
        forward_flops: forward_flops(&request.op_costs),
        reverse_flops_bound: reverse_flops_bound(&request.op_costs)?,
        reverse_over_forward_factor: GRIEWANK_REVERSE_FACTOR,
        full_jacobian_forward_flops: full_jacobian_forward(request.n_inputs, &request.op_costs)?,
        full_jacobian_reverse_flops: full_jacobian_reverse(request.n_outputs, &request.op_costs)?,
        optimal_mode: optimal_mode(request.n_inputs, request.n_outputs).into(),
        checkpointing,
        memory_words_no_checkpoint: request.n_ops as f64,
        memory_words_optimal_checkpoint: memory_optimal,
        checkpoint_time_factor: time_factor,
        reverse_tape_io_words: tape_words,
        reverse_tape_io_bytes: tape_bytes,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "ad_mode_cost",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "reverse_flops_bound": "ad_reverse_flops_bound",
                "full_jacobian_forward_flops": "ad_full_jacobian_forward",
                "full_jacobian_reverse_flops": "ad_full_jacobian_reverse",
                "memory_words_optimal_checkpoint": "ad_checkpoint_memory",
                "reverse_tape_io_words": "ad_tape_io_words",
                "reverse_tape_io_bytes": "ad_tape_io_bytes",
            },
            "note": "显式图规模上的 AD 代价/内存律；不执行前向/反向、不实现调度；forward_flops 是 Σ 归约、optimal_mode 是比较判定、因子读数是常量回显（Rust）",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn adcost_request_schema() -> &'static str {
    SCHEMA_ADCOST_REQUEST
}

