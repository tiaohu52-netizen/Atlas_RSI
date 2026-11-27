//! 张量分解的可辨识性与秩（ML 理论轴）（K 系列 K93 裁决接入）。
//!
//! K93 的裁决是 `schema`：对象是「给定显式张量维度，CP 分解的可辨识性与秩上界能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Kruskal 型可辨识性条件 `Σ k_i ≥ 2R + (N−1)` 与 CP 秩上界 `min_i prod_{j≠i} d_j` 是标准结果；
//! 条件不满足只说明充分条件未过，不据此断言不可辨识（保持 `undetermined`）。**精确秩的 NP-hard 性见 K15**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_TENSORID_REQUEST, SCHEMA_TENSORID};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum TensorIdError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl TensorIdError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { TensorIdError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { TensorIdError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { TensorIdError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            TensorIdError::Missing(r) | TensorIdError::Undetermined(r) | TensorIdError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.tensorid_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与 Kruskal 判据派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TensorIdRequest {
    /// 规模参数。
    pub n: u32,

    /// 各模维数。
    pub dims: Vec<u32>,

    /// CP 秩 `R`（Kruskal 条件的必要输入；缺省 ⇒ 可辨识性不可判）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cp_rank: Option<u32>,

    /// k-rank 之和 `Σ k_i`（缺省不报可辨识性）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub krank_sum: Option<u32>,
}

/// 读数（产物 `atlas.tensorid/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TensorId {
    /// 产物 schema 标识。
    pub schema: String,
    /// CP 秩上界。
    pub cp_rank_upper_bound: u64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 可辨识性判定（若给 k-rank 和）。
    pub identifiable: Option<bool>,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// CP 秩上界 `min_i prod_{j≠i} d_j`。
///
/// **本轮不迁公式**：这是对任意模数 `dims` 的向量归约（先全体乘积、再逐模商取最小），
/// 不是标量闭式量；公式库 `tensorid_cp_bound` 只覆盖 3 模标量签名，替换会把可表达的
/// 模数收窄到 3，违反「只能扩充不能缩窄」。Kruskal 判据（见 `evaluate_tensorid`）
/// 刚在 T1-12 重写过，本轮同样不动。
pub fn cp_rank_upper_bound(dims: &[u32]) -> Result<u64, TensorIdError> {
    if dims.len() < 2 || dims.iter().any(|&d| d == 0) {
        return Err(TensorIdError::undetermined("dims_invalid: 至少 2 个非零维"));
    }
    let total: u64 = dims.iter().map(|&d| d as u64).product();
    Ok(dims.iter().map(|&d| total / d as u64).min().unwrap_or(0))
}
fn validate(request: &TensorIdRequest) -> Result<(), TensorIdError> {
    if request.n == 0 {
        return Err(TensorIdError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_tensorid(request: &TensorIdRequest) -> Result<TensorId, TensorIdError> {
    validate(request)?;
    let mut reading = TensorId {
        schema: SCHEMA_TENSORID.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "tensor_identifiability",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式维度上的秩上界与可辨识性判据；不计算秩",
        }),
        cp_rank_upper_bound: cp_rank_upper_bound(&request.dims)?,
        identifiable: None,
    };
    // Kruskal 充分条件：Σ k_i ≥ 2R + (N−1)。只做「满足 ⇒ 可辨识」的断定；
    // 条件不满足只说明充分条件未过，**不能**据此断言不可辨识 ⇒ 保持 undetermined。
    if let Some(krank_sum) = request.krank_sum {
        let modes = request.dims.len() as u32;
        let dims_sum: u32 = request.dims.iter().sum();
        if krank_sum < modes {
            reading.status = "undetermined".into();
            reading.reason = Some("krank_sum_below_modes: 每个模的 k-rank 至少为 1".into());
        } else if krank_sum > dims_sum {
            reading.status = "undetermined".into();
            reading.reason = Some(format!(
                "krank_sum_exceeds_dims: Σk={krank_sum} 超过 Σd={dims_sum}"
            ));
        } else {
            match request.cp_rank {
                None => {
                    reading.status = "undetermined".into();
                    reading.reason = Some("cp_rank_absent: 缺 CP 秩 R，Kruskal 条件不可判".into());
                }
                Some(0) => {
                    reading.status = "undetermined".into();
                    reading.reason = Some("cp_rank_zero: CP 秩必须 ≥ 1".into());
                }
                Some(rank) if rank as u64 > reading.cp_rank_upper_bound => {
                    reading.status = "undetermined".into();
                    reading.reason = Some(format!(
                        "cp_rank_above_bound: R={rank} 超过秩上界 {}",
                        reading.cp_rank_upper_bound
                    ));
                }
                Some(rank) => {
                    let kruskal_bound = 2 * rank + (modes - 1);
                    if krank_sum >= kruskal_bound {
                        reading.identifiable = Some(true);
                    } else {
                        reading.status = "undetermined".into();
                        reading.reason = Some(format!(
                            "kruskal_condition_not_met: Σk={krank_sum} < 2R+(N−1)={kruskal_bound}；充分条件未过不等于不可辨识"
                        ));
                    }
                }
            }
        }
    }
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn tensorid_request_schema() -> &'static str { SCHEMA_TENSORID_REQUEST }
