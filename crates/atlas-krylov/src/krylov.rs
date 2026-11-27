//! Krylov 子空间迭代的谱收敛界（K 系列 K39 裁决接入）。
//!
//! K39 的裁决是 `边`：对象是「给定显式条件数 `κ` 与迭代数 `k`，CG 的 A-范数误差界
//! 能否闭式给出；GMRES 无通用闭式界时能否诚实 `undetermined`」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的条件数 `κ`、迭代数 `k` 与方法名。本模块不读 safetensors/GGUF
//! payload，不加载任何模型，不执行迭代或矩阵-向量乘；真实矩阵谱 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! CG 的 A-范数误差界 `‖e_k‖_A/‖e_0‖_A ≤ 2·((√κ−1)/(√κ+1))^k` 是 Hestenes–Stiefel /
//! Krylov 界；`k = 0` 时上界为 2（定义）。**GMRES 的收敛率不能由 κ 单独闭式给出**
//! （Greenbaum）：本模块对 GMRES 一律产出 `undetermined(gmres_needs_spectrum)`，
//! **不**用 CG 率冒充。`κ ≤ 1` ⇒ `undetermined`；缺字段 ⇒ `missing`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_KRYLOV_CONVERGENCE, SCHEMA_KRYLOV_CONVERGENCE_REQUEST};

/// 支持的迭代法。
pub const METHODS: [&str; 2] = ["cg", "gmres"];

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum KrylovError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 payload 侧的矩阵谱。
    NeedsBackend(String),
}

impl KrylovError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        KrylovError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        KrylovError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        KrylovError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            KrylovError::Missing(reason)
            | KrylovError::Undetermined(reason)
            | KrylovError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.krylov_convergence_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct KrylovRequest {
    /// 迭代法名（见 [`METHODS`]）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
    /// SPD 条件数 `κ`（必须 > 1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa: Option<f64>,
    /// 迭代数 `k`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<u32>,
}

/// 读数（产物 `atlas.krylov_convergence/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Krylov {
    /// 产物 schema 标识。
    pub schema: String,
    /// 迭代法名。
    pub method: String,
    /// SPD 条件数。
    pub kappa: f64,
    /// 迭代数。
    pub k: u32,
    /// CG 收敛因子 `(√κ−1)/(√κ+1)`。
    pub convergence_factor: f64,
    /// A-范数相对误差上界 `2·factor^k`。
    pub error_bound: f64,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// CG 收敛因子 `(√κ−1)/(√κ+1)`（要求 `κ > 1`）。
pub fn cg_convergence_factor(kappa: f64) -> Result<f64, KrylovError> {
    if !kappa.is_finite() || kappa <= 1.0 {
        return Err(KrylovError::undetermined(format!(
            "kappa_invalid: CG 界要求 κ > 1，收到 {kappa}"
        )));
    }
    let sqrt_kappa = kappa.sqrt();
    Ok((sqrt_kappa - 1.0) / (sqrt_kappa + 1.0))
}

/// CG 的 A-范数相对误差上界 `2·((√κ−1)/(√κ+1))^k`；`k = 0` 时为 2。
pub fn cg_error_bound(kappa: f64, k: u32) -> Result<f64, KrylovError> {
    let factor = cg_convergence_factor(kappa)?;
    Ok(2.0 * factor.powf(k as f64))
}

/// 由请求产出 Krylov 收敛读数。
pub fn evaluate_krylov(request: &KrylovRequest) -> Result<Krylov, KrylovError> {
    let method = request
        .method
        .clone()
        .ok_or_else(|| KrylovError::missing("method_missing: 未提供迭代法名"))?;
    if method == "gmres" {
        return Err(KrylovError::undetermined(
            "gmres_needs_spectrum: GMRES 无通用闭式收敛界（Greenbaum），需完整谱",
        ));
    }
    if method != "cg" {
        return Err(KrylovError::undetermined(format!(
            "unknown_method: 方法 {method:?} 未登记（只有 cg / gmres）"
        )));
    }
    let kappa = request
        .kappa
        .ok_or_else(|| KrylovError::missing("kappa_missing: 未提供条件数"))?;
    let k = request
        .k
        .ok_or_else(|| KrylovError::missing("k_missing: 未提供迭代数"))?;
    let factor = cg_convergence_factor(kappa)?;
    let bound = cg_error_bound(kappa, k)?;
    Ok(Krylov {
        schema: SCHEMA_KRYLOV_CONVERGENCE.into(),
        method,
        kappa,
        k,
        convergence_factor: factor,
        error_bound: bound,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "krylov_spectral_convergence",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式 κ/k 上的 CG A-范数误差界；不执行迭代、不读 payload",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn krylov_request_schema() -> &'static str {
    SCHEMA_KRYLOV_CONVERGENCE_REQUEST
}
