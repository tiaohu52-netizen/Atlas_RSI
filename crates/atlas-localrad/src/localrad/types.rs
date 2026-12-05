//! 局部 Rademacher / 快速率的请求与读数契约，以及可算性分级类型。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 局部 Rademacher 请求（输入端口 `atlas.local_rademacher_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default, JsonSchema)]
pub struct LocalRademacherRequest {
    /// 估计量选择（数据字段，不是算子分支）。
    pub method: String,
    /// 样本量。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// 函数类一致上界 `|f| ≤ c`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c: Option<f64>,
    /// 显式函数值 `f_j(Z_i)`（精确枚举用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub values: Option<Vec<Vec<f64>>>,
    /// 每个函数的 `Pf_j²`（局部化用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pf2: Option<Vec<f64>>,
    /// 局部半径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r: Option<f64>,
    /// Dudley 常数（**输入**，代表值 12）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_d: Option<f64>,
    /// 线性类参数 `B`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<f64>,
    /// 线性类参数 `X_max`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_max: Option<f64>,
    /// 输入维数 `d`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d: Option<u32>,
    /// 幂律覆盖参数 `ε0`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps0: Option<f64>,
    /// 幂律覆盖指数 `p`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p: Option<f64>,
    /// 熵积分直径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diam: Option<f64>,
}

/// 局部 Rademacher 读数（产物 `atlas.local_rademacher/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LocalRademacher {
    /// 产物 schema 标识。
    pub schema: String,
    /// 实际使用的估计量。
    pub method: String,
    /// 复杂度值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rademacher_value: Option<f64>,
    /// 局部集大小。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_set_size: Option<u32>,
    /// 空泛标记（界 `> c` 或 `> 1`）。
    pub vacuous: bool,
    /// 成立条件合取。
    pub conditions: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 表行 id + 文献 + 输入来源。
    pub provenance: Value,
}

/// 快速率请求（输入端口 `atlas.fast_rate_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default, JsonSchema)]
pub struct FastRateRequest {
    /// 样本量。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// 置信参数 `δ`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// Bernstein 指数 `β`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// Bernstein 常数 `K`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<f64>,
    /// 快速率常数 `C_β`（**输入**，不主张逐字唯一）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_beta: Option<f64>,
    /// 单个函数的 `Pf`（Bernstein 谓词用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pf: Option<f64>,
    /// 单个函数的 `Pf²`（Bernstein 谓词用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pf2: Option<f64>,
}

/// 快速率界读数（产物 `atlas.fast_rate_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FastRateBound {
    /// 产物 schema 标识。
    pub schema: String,
    /// 界值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_value: Option<f64>,
    /// 指数 `1/(2−β)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exponent: Option<f64>,
    /// Bernstein 条件是否成立。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bernstein_holds: Option<bool>,
    /// 空泛标记。
    pub vacuous: bool,
    /// 成立条件合取。
    pub conditions: Value,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 表行 id + 文献 + 输入来源。
    pub provenance: Value,
}

/// 可算性分级（产物 `atlas.complexity_profile/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComplexityProfile {
    /// 产物 schema 标识。
    pub schema: String,
    /// 被分级的项。
    pub term: String,
    /// `computable_from_KA0_KA1` / `needs_backend` / `undetermined`。
    pub grade: String,
    /// `needs_backend` 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_level: Option<String>,
    /// 分级理由。
    pub reason: String,
    /// 只到 KA0/KA1 时已算出的部分。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub already_computed: Option<String>,
}

