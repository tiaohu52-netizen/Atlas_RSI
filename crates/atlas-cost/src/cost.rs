//! 算子代价、I/O 下界、融合合法性与 checkpoint 对偶。
//!
//! 数学定义来自 K5 报告（`research/kseries_20261107/K5/`，文献见该报告 §1）：
//! Hong & Kung (1981)、Chen et al. (2016, training with recompute)、
//! Williams et al. (2009, roofline)。f64 闭式量的唯一数学定义是公式语言
//! （`formulas/cost.atlas`），生产路径经 `atlas_formula` 求值器取值；
//! 逐算子 FLOPs/字节与分块/朴素乘 I/O 是 u64 精确整数记账（Rust，见各函数注释）。
//!
//! 本模块只做纯算术与图谓词，不读任何矩阵 payload，不选择执行后端。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::{
    CostError, SCHEMA_CHECKPOINT_PLAN, SCHEMA_COST_REQUEST, SCHEMA_FUSION_CERTIFICATE,
    SCHEMA_IO_BOUND, SCHEMA_OP_COST,
};

/// 硬件参数（**输入，不是常量**）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct HardwareParams {
    /// 固定为 [`crate::SCHEMA_HARDWARE_PARAMS`]。
    pub schema: String,
    /// 峰值算力 `P_peak`（flops/s）。
    pub p_peak: f64,
    /// 快速内存带宽 `B_fast`（byte/s）。
    pub b_fast: f64,
    /// 快速内存容量 `S_fast`（word）。
    pub s_fast: u64,
    /// I/O 并行度 `P_io`。
    pub p_io: u64,
}

/// 算子语义（数学族，不是算子名白名单）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OpSemantics {
    /// 矩阵乘 `C[m,n] = A[m,k] · B[k,n]`。
    Matmul {
        /// m。
        m: u64,
        /// k。
        k: u64,
        /// n。
        n: u64,
    },
    /// 一元逐元素。
    ElementwiseUnary {
        /// 元素数。
        n_elem: u64,
    },
    /// 二元逐元素。
    ElementwiseBinary {
        /// 元素数。
        n_elem: u64,
    },
    /// 求和归约。
    ReductionSum {
        /// 元素数。
        n_elem: u64,
    },
    /// LayerNorm。
    LayerNorm {
        /// 行数。
        rows: u64,
        /// 维数。
        dims: u64,
    },
    /// Softmax。
    Softmax {
        /// 行数。
        rows: u64,
        /// 维数。
        dims: u64,
        /// 每元素 exp 代价系数。
        c_exp: u64,
    },
    /// 注意力（单头 batch=1）。
    Attention {
        /// 序列长。
        seq: u64,
        /// 头数。
        heads: u64,
        /// 头维。
        head_dim: u64,
    },
}

/// 图边（`from → to`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct FusionEdge {
    /// 起点张量名。
    pub from: String,
    /// 终点张量名。
    pub to: String,
}

/// 代价请求（`atlas.cost_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct CostRequest {
    /// 算子语义。
    pub op: OpSemantics,
    /// dtype 名（`f64` / `f32` / `f16` / `bf16`）；缺失 ⇒ `missing`。
    pub dtype: String,
    /// 硬件参数（内嵌声明）。
    pub hardware: HardwareParams,
    /// 图边（融合判定时用）。
    #[serde(default)]
    pub graph: Vec<FusionEdge>,
    /// 候选融合组（张量名列表）。
    #[serde(default)]
    pub fusion_group: Vec<String>,
    /// 融合组内各张量的元素数（C2 常驻字节 = Σ elements × dtype 字节；缺项 ⇒ C2 不可判）。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tensor_elements: BTreeMap<String, u64>,
    /// checkpoint 参数 `(L, a, c)`（问 checkpoint 计划时用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<CheckpointParams>,
    /// I/O 问题参数 `(n, s)`（问 Hong–Kung 下界时用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io: Option<IoParams>,
}

/// checkpoint 参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct CheckpointParams {
    /// 层数 `L`。
    pub layers: f64,
    /// 每层字节 `a`。
    pub per_layer_bytes: f64,
    /// 每 checkpoint 字节 `c`。
    pub per_ckpt_bytes: f64,
    /// 每层前向 FLOPs（重计算量的量纲来源；缺省 ⇒ `recompute_flops = null`，不填层数冒充）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_layer_flops: Option<f64>,
}

/// I/O 问题参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct IoParams {
    /// 矩阵维数 `n`。
    pub n: u64,
    /// 快速内存容量 `S`。
    pub s: u64,
    /// 分块大小 `b`（分块乘上界用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<u64>,
}

/// 算子代价产物（`atlas.op_cost/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct OpCost {
    /// 固定为 [`crate::SCHEMA_OP_COST`]。
    pub schema: String,
    /// FLOPs。
    pub flops: u64,
    /// compulsory 流量（字节）。
    pub bytes: u64,
    /// 算术强度（flops/byte）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arithmetic_intensity: Option<f64>,
    /// roofline 分类。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roofline_class: Option<RooflineClass>,
    /// 可达 flops/s。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attainable_flops: Option<f64>,
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// roofline 分类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RooflineClass {
    /// 内存受限。
    MemoryBound,
    /// 算力受限。
    ComputeBound,
    /// 脊点。
    Ridge,
}

/// I/O 下界产物（`atlas.io_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct IoBound {
    /// 固定为 [`crate::SCHEMA_IO_BOUND`]。
    pub schema: String,
    /// Hong–Kung 下界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_min: Option<f64>,
    /// 具体算法的 I/O 上界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q_upper: Option<f64>,
    /// 上界/下界比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap_ratio: Option<f64>,
    /// `matmul_classical` / `general_dag_estimate`。
    pub model: String,
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 融合合法性产物（`atlas.fusion_certificate/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct FusionCertificate {
    /// 固定为 [`crate::SCHEMA_FUSION_CERTIFICATE`]。
    pub schema: String,
    /// `legal` / `illegal` / `missing` / `undetermined`。
    pub verdict: String,
    /// 未通过的条件（C1a/C1b/C1c/C2/C3/C4）。
    #[serde(default)]
    pub failed_conditions: Vec<String>,
    /// 最大常驻字节。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_live_bytes: Option<u64>,
    /// 边界张量。
    #[serde(default)]
    pub boundary_tensors: Vec<String>,
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// checkpoint 计划产物（`atlas.checkpoint_plan/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct CheckpointPlan {
    /// 固定为 [`crate::SCHEMA_CHECKPOINT_PLAN`]。
    pub schema: String,
    /// 最优 checkpoint 数 `k* = sqrt(a·L/c)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_star: Option<f64>,
    /// `k*` 处的内存。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_at_k_star: Option<f64>,
    /// 一次前向的重计算 FLOPs。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recompute_flops: Option<f64>,
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// dtype 元素字节数（IEEE 754 定义换算）。**输入字段**，调用方必须显式传入。
pub fn dtype_bytes(dtype: &str) -> Result<u64, CostError> {
    match dtype {
        "f64" => Ok(8),
        "f32" => Ok(4),
        "f16" => Ok(2),
        "bf16" => Ok(2),
        other => Err(CostError::missing(format!(
            "dtype_unknown: `{other}` 不在声明表内（字节数不得猜）"
        ))),
    }
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, CostError> {
    atlas_compute::eval_scalar(name, args).map_err(CostError::from)
}

impl From<atlas_compute::ExecFailure> for CostError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        CostError::Undetermined(failure.reason().to_string())
    }
}

/// 机器平衡点 `β = P_peak / B_fast`（flops/byte）：数学定义唯一来源是公式 `cost_machine_balance`，生产路径经求值器取值。
pub fn machine_balance(hardware: &HardwareParams) -> Result<f64, CostError> {
    if hardware.b_fast <= 0.0 {
        return Err(CostError::undetermined(format!(
            "b_fast_non_positive: B_fast={} ≤ 0 ⇒ 机器平衡点无定义",
            hardware.b_fast
        )));
    }
    eval_scalar(
        "cost_machine_balance",
        &[
            atlas_formula::Value::Scalar(hardware.p_peak),
            atlas_formula::Value::Scalar(hardware.b_fast),
        ],
    )
}

/// 算子 FLOPs 与 compulsory 字节。
///
/// 逐算子语义的记账是 **u64 精确整数算术**（数学族匹配，不是算子名白名单）：
/// 公式语言里的 `cost_matmul_flops` / `cost_matmul_bytes` 是 f64 闭式登记，
/// 对超过 2^53 的维数会舍入，不能替代整数精确计数（分工见 `formulas/cost.atlas` 头注）。
pub fn op_cost(op: &OpSemantics, dtype: &str) -> Result<OpCost, CostError> {
    let b = dtype_bytes(dtype)?;
    let (flops, bytes) = match op {
        OpSemantics::Matmul { m, k, n } => (2 * m * k * n, (m * k + k * n + m * n) * b),
        OpSemantics::ElementwiseUnary { n_elem } => (*n_elem, 2 * n_elem * b),
        OpSemantics::ElementwiseBinary { n_elem } => (2 * n_elem, 3 * n_elem * b),
        OpSemantics::ReductionSum { n_elem } => (n_elem.saturating_sub(1), (n_elem + 1) * b),
        OpSemantics::LayerNorm { rows, dims } => {
            (rows * (5 * dims + 2), (2 * rows * dims + 2 * dims) * b)
        }
        OpSemantics::Softmax {
            rows,
            dims,
            c_exp,
        } => (
            rows * (2 * dims - 1 + dims * c_exp),
            2 * rows * dims * b,
        ),
        OpSemantics::Attention {
            seq,
            heads,
            head_dim,
        } => {
            let s = *seq;
            let h = *heads;
            let dh = *head_dim;
            let flops = 4 * h * s * s * dh;
            let qk = (h * s * dh + h * s * dh + h * s * s) * b;
            let pv = (h * s * s + h * s * dh + h * s * dh) * b;
            (flops, qk + pv)
        }
    };
    Ok(OpCost {
        schema: SCHEMA_OP_COST.into(),
        flops,
        bytes,
        arithmetic_intensity: None,
        roofline_class: None,
        attainable_flops: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "cost.flop_formula",
            "source": "integer_accounting",
            "inputs": "declared",
            "note": "逐算子数学族 FLOPs/字节是 u64 精确记账（Rust）；f64 闭式登记见 formulas/cost.atlas（cost_matmul_flops / cost_matmul_bytes）",
        }),
    })
}

/// 算术强度 `AI = flops / bytes`（bytes = 0 ⇒ undetermined）：数学定义唯一来源是公式 `cost_arithmetic_intensity`，生产路径经求值器取值。
pub fn arithmetic_intensity(flops: u64, bytes: u64) -> Result<f64, CostError> {
    if bytes == 0 {
        return Err(CostError::undetermined(
            "zero_bytes: bytes=0 ⇒ 算术强度无定义",
        ));
    }
    eval_scalar(
        "cost_arithmetic_intensity",
        &[
            atlas_formula::Value::Scalar(flops as f64),
            atlas_formula::Value::Scalar(bytes as f64),
        ],
    )
}

/// roofline 分类。
pub fn roofline_class(ai: f64, hardware: &HardwareParams) -> Result<RooflineClass, CostError> {
    let beta = machine_balance(hardware)?;
    if ai < beta {
        Ok(RooflineClass::MemoryBound)
    } else if ai > beta {
        Ok(RooflineClass::ComputeBound)
    } else {
        Ok(RooflineClass::Ridge)
    }
}

/// 可达 flops/s `min(P_peak, AI·B_fast)`：数学定义唯一来源是公式 `cost_attainable_flops`，生产路径经求值器取值。
pub fn attainable_flops(ai: f64, hardware: &HardwareParams) -> Result<f64, CostError> {
    machine_balance(hardware)?;
    eval_scalar(
        "cost_attainable_flops",
        &[
            atlas_formula::Value::Scalar(ai),
            atlas_formula::Value::Scalar(hardware.p_peak),
            atlas_formula::Value::Scalar(hardware.b_fast),
        ],
    )
}

/// Hong–Kung 下界 `Q_min = n³/√S`（`S ≥ 3`；否则模型不适用）：数学定义唯一来源是公式 `io_hk_bound`，生产路径经求值器取值。
pub fn hk_lower_bound(n: u64, s: u64) -> Result<f64, CostError> {
    if s < 3 {
        return Err(CostError::undetermined(format!(
            "io_model_inapplicable: S={s} < 3 ⇒ Hong–Kung I/O 模型不成立"
        )));
    }
    eval_scalar(
        "io_hk_bound",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(s as f64),
        ],
    )
}

/// 分块矩阵乘 I/O 上界 `Q = 2n² + 2n³/b`（`b > 0` 且 `b | n`）。
///
/// u64 精确整数计数（整除语义）：f64 公式 `io_blocked_matmul_q` 对超过 2^53 的 n³ 会舍入，
/// 不能替代整数精确计数（分工见 `formulas/cost.atlas` 头注）。
pub fn blocked_matmul_io(n: u64, b: u64) -> Result<u64, CostError> {
    if b == 0 {
        return Err(CostError::missing("block_zero: 分块大小 b = 0"));
    }
    if n % b != 0 {
        return Err(CostError::missing(format!(
            "block_not_divide: b={b} 不整除 n={n}"
        )));
    }
    Ok(2 * n * n + 2 * n * n * n / b)
}

/// 行优先朴素乘 I/O 上界 `Q = n³ + 2n²`。
///
/// u64 精确整数计数：f64 公式 `io_naive_matmul_q` 对超过 2^53 的 n³ 会舍入，
/// 不能替代整数精确计数（分工见 `formulas/cost.atlas` 头注）。
pub fn naive_matmul_io(n: u64) -> u64 {
    n * n * n + 2 * n * n
}

/// 最优 checkpoint 数 `k* = sqrt(a·L/c)`：数学定义唯一来源是公式 `ckpt_k_star`，生产路径经求值器取值。
pub fn checkpoint_k_star(layers: f64, per_layer_bytes: f64, per_ckpt_bytes: f64) -> Result<f64, CostError> {
    if layers <= 0.0 || per_layer_bytes <= 0.0 || per_ckpt_bytes <= 0.0 {
        return Err(CostError::missing(
            "nonpositive_checkpoint_parameter: L / a / c 必须为正",
        ));
    }
    eval_scalar(
        "ckpt_k_star",
        &[
            atlas_formula::Value::Scalar(layers),
            atlas_formula::Value::Scalar(per_layer_bytes),
            atlas_formula::Value::Scalar(per_ckpt_bytes),
        ],
    )
}

/// checkpoint 内存闭式 `M(k) = a·L/k + c·k`（`k > 0`）：数学定义唯一来源是公式 `ckpt_memory`，生产路径经求值器取值。
pub fn checkpoint_memory(
    layers: f64,
    per_layer_bytes: f64,
    per_ckpt_bytes: f64,
    k: f64,
) -> Result<f64, CostError> {
    if k <= 0.0 {
        return Err(CostError::missing("k_non_positive: k ≤ 0 ⇒ 内存无定义（不猜）"));
    }
    eval_scalar(
        "ckpt_memory",
        &[
            atlas_formula::Value::Scalar(layers),
            atlas_formula::Value::Scalar(per_layer_bytes),
            atlas_formula::Value::Scalar(per_ckpt_bytes),
            atlas_formula::Value::Scalar(k),
        ],
    )
}

/// 递归版 checkpoint 内存 `g(L) = k·ln L / ln(k+1)`：数学定义唯一来源是公式 `ckpt_memory_recursive`，生产路径经求值器取值。
pub fn checkpoint_memory_recursive(layers: f64, k: f64) -> Result<f64, CostError> {
    if layers <= 0.0 || k <= 0.0 {
        return Err(CostError::missing(
            "nonpositive_recursive_parameter: L / k 必须为正",
        ));
    }
    eval_scalar(
        "ckpt_memory_recursive",
        &[
            atlas_formula::Value::Scalar(layers),
            atlas_formula::Value::Scalar(k),
        ],
    )
}

mod evaluate;
pub use evaluate::*;


#[cfg(test)]
mod tests;
