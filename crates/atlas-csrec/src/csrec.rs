//! 压缩感知与稀疏恢复的精确恢复条件（K 系列 K32 裁决接入）。
//!
//! K32 的裁决是 `schema`：对象是「给定显式感知矩阵，互相干、RIP 常数与 `ℓ1` 精确恢复条件
//! 能否闭式/可算给出，并判定 Donoho–Tanner 相变位置」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的感知矩阵（或已声明的 RIP 常数）。本模块不读 safetensors/GGUF payload，
//! 不加载任何模型，不执行 `ℓ1` 最小化；真实感知矩阵来自模型 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 互相干 `μ`、spark 界 `k < (1+1/μ)/2`（Elad–Bruckstein）、RIP 充分条件
//! `δ_2k < √2−1`（Candès）都闭式可算。**δ_2k 的一般计算是组合问题（NP-hard）**：
//! 本模块对「请求计算 RIP 常数」一律产出 `undetermined(rip_combinatorial)`，**不**用互相干
//! 冒充 RIP。**Donoho–Tanner 相变曲线是渐近经验结果，未登记为公式**：请求相变位置 ⇒
//! `undetermined(dt_phase_transition_not_registered)`。列数 < 2 ⇒ `undetermined(too_few_columns)`；
//! 零列 ⇒ `undetermined(zero_column)`；`μ = 0`（正交列）⇒ 唯一性界无穷，产物置 `None` 并点名。
//!
//! # 公式单一实现
//!
//! 两个标量闭式量（唯一性界 / RIP 阈值）的数学定义唯一来源是公式
//! `csrec_l0_uniqueness_bound` / `csrec_rip_l1_threshold`，生产路径经公共执行切片 `atlas_compute::eval_scalar` 取值，
//! 失败如实 `undetermined`，不回退手写算式。互相干是**矩阵归约**（列归一化 + 两两内积），
//! 公式语言未登记（`csrec_mutual_coherence` 刻意不存在），由本 crate 单一实现。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_CSREC, SCHEMA_CSREC_REQUEST};

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, CsRecError> {
    atlas_compute::eval_scalar(name, args).map_err(CsRecError::from)
}

impl From<atlas_compute::ExecFailure> for CsRecError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        CsRecError::Undetermined(failure.reason().to_string())
    }
}

/// RIP 的 `ℓ1` 恢复充分条件阈值 `√2−1`（Candès）：数学定义唯一来源是公式
/// `csrec_rip_l1_threshold`，生产路径经求值器取值。
pub fn rip_l1_threshold() -> Result<f64, CsRecError> {
    eval_scalar("csrec_rip_l1_threshold", &[])
}

/// spark 型唯一性界 `k < (1 + 1/μ)/2`（Elad–Bruckstein）：数学定义唯一来源是公式
/// `csrec_l0_uniqueness_bound`，生产路径经求值器取值。
pub fn l0_uniqueness_bound(mutual_coherence: f64) -> Result<f64, CsRecError> {
    if !mutual_coherence.is_finite() || mutual_coherence < 0.0 {
        return Err(CsRecError::undetermined(format!(
            "coherence_invalid: μ = {mutual_coherence} 必须非负有限"
        )));
    }
    if mutual_coherence == 0.0 {
        return Err(CsRecError::undetermined(
            "mutual_coherence_zero: 正交列 ⇒ 唯一性界为无穷，不可表示",
        ));
    }
    eval_scalar(
        "csrec_l0_uniqueness_bound",
        &[atlas_formula::Value::Scalar(mutual_coherence)],
    )
}

/// 互相干 `μ = max_{i≠j} |a_iᵀa_j| / (‖a_i‖·‖a_j‖)`（列已单位化后即最大非对角内积）。
///
/// **不是公式语言里的量**：需要列归一化与两两内积（矩阵归约），公式 `csrec_mutual_coherence`
/// 刻意未登记；本函数是它的唯一实现，闭式派生量（唯一性界 / RIP 阈值）仍走求值器。
pub fn mutual_coherence(matrix: &[Vec<f64>]) -> Result<f64, CsRecError> {
    if matrix.is_empty() {
        return Err(CsRecError::undetermined("empty_matrix: 感知矩阵为空"));
    }
    let m = matrix.len();
    let n = matrix[0].len();
    if n < 2 {
        return Err(CsRecError::undetermined(
            "too_few_columns: 互相干需要 ≥ 2 列",
        ));
    }
    let mut columns = Vec::with_capacity(n);
    for j in 0..n {
        let mut column = Vec::with_capacity(m);
        for row in matrix {
            if row.len() != n {
                return Err(CsRecError::undetermined(
                    "ragged_matrix: 感知矩阵行宽不一致",
                ));
            }
            column.push(row[j]);
        }
        let norm = column.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(norm > 0.0) || !norm.is_finite() {
            return Err(CsRecError::undetermined(
                "zero_column: 零列或非法列 ⇒ 互相干无定义",
            ));
        }
        columns.push(column.into_iter().map(|v| v / norm).collect::<Vec<_>>());
    }
    let mut mu = 0.0f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let dot = columns[i]
                .iter()
                .zip(columns[j].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .abs();
            if dot > mu {
                mu = dot;
            }
        }
    }
    Ok(mu)
}

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum CsRecError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1/L2 的实测感知矩阵。
    NeedsBackend(String),
}

impl CsRecError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        CsRecError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        CsRecError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        CsRecError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            CsRecError::Missing(reason)
            | CsRecError::Undetermined(reason)
            | CsRecError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.csrec_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CsRecRequest {
    /// 感知矩阵（`m` 行 × `n` 列）。
    pub matrix: Vec<Vec<f64>>,
    /// 稀疏度 `k`（用于唯一性判定）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<u32>,
    /// 已声明的 RIP 常数 `δ_2k`（缺省不报 RIP 读数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_2k: Option<f64>,
    /// 是否要求**计算** RIP 常数（组合问题，会 `undetermined`）。
    #[serde(default)]
    pub compute_rip: bool,
    /// 是否要求 Donoho–Tanner 相变位置（未登记，会 `undetermined`）。
    #[serde(default)]
    pub request_dt: bool,
}

/// 读数（产物 `atlas.csrec/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CsRec {
    /// 产物 schema 标识。
    pub schema: String,
    /// 互相干 `μ`。
    pub mutual_coherence: f64,
    /// spark 型唯一性界 `(1+1/μ)/2`（`μ = 0` 时为 `None`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l0_uniqueness_bound: Option<f64>,
    /// `k < bound` 是否成立（需 `k`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l0_recoverable: Option<bool>,
    /// RIP 的 `ℓ1` 充分阈值 `√2−1`。
    pub rip_l1_threshold: f64,
    /// 声明的 `δ_2k` 是否满足 `δ_2k < √2−1`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rip_l1_sufficient: Option<bool>,
    /// RIP 常数来源：`declared` / `not_requested` / `undetermined_combinatorial`。
    pub rip_source: String,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 由请求产出稀疏恢复读数。
pub fn evaluate_csrec(request: &CsRecRequest) -> Result<CsRec, CsRecError> {
    let mu = mutual_coherence(&request.matrix)?;
    // μ = 0（正交列）⇒ 唯一性界为无穷、不可表示：这是登记过的诚实边界，置 None 并点名；
    // 其余任何公式失败都如实上抛 undetermined，不吞成 None。
    let bound = if mu == 0.0 {
        None
    } else {
        Some(l0_uniqueness_bound(mu)?)
    };
    let l0_recoverable = match (request.k, bound) {
        (Some(k), Some(b)) => Some((k as f64) < b),
        _ => None,
    };
    let threshold = rip_l1_threshold()?;
    let rip_sufficient = match request.delta_2k {
        Some(delta) => {
            if !(delta >= 0.0) || !delta.is_finite() {
                return Err(CsRecError::undetermined(format!(
                    "delta_invalid: δ_2k = {delta} 必须非负有限"
                )));
            }
            Some(delta < threshold)
        }
        None => None,
    };
    let mut reading = CsRec {
        schema: SCHEMA_CSREC.into(),
        mutual_coherence: mu,
        l0_uniqueness_bound: bound,
        l0_recoverable,
        rip_l1_threshold: threshold,
        rip_l1_sufficient: rip_sufficient,
        rip_source: if request.delta_2k.is_some() {
            "declared".into()
        } else {
            "not_requested".into()
        },
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "sparse_recovery_condition",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "l0_uniqueness_bound": "csrec_l0_uniqueness_bound",
                "rip_l1_threshold": "csrec_rip_l1_threshold",
            },
            "note": "显式感知矩阵上的互相干/唯一性界/RIP 充分条件；不执行 l1 最小化。\
                     互相干是矩阵归约（列归一化 + 两两内积），公式语言未登记，由本 crate 单一实现",
        }),
    };
    if request.compute_rip && request.delta_2k.is_none() {
        reading.status = "undetermined".into();
        reading.reason = Some(
            "rip_combinatorial: δ_2k 的一般计算是组合问题（NP-hard），需显式声明 δ_2k".into(),
        );
        reading.rip_source = "undetermined_combinatorial".into();
    }
    if request.request_dt {
        reading.status = "undetermined".into();
        reading.reason = Some(
            "dt_phase_transition_not_registered: Donoho–Tanner 相变是渐近经验结果，未登记为公式".into(),
        );
    }
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn csrec_request_schema() -> &'static str {
    SCHEMA_CSREC_REQUEST
}

