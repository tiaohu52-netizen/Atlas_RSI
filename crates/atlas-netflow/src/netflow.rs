//! 网络流与匹配的对偶性（K 系列 K49 裁决接入）。
//!
//! K49 的裁决是 `边`：对象是「给定显式最大流与最小割容量，max-flow min-cut 对偶与匹配的对偶性能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! max-flow min-cut 等式 `maxflow = mincut`（Ford–Fulkerson）与匹配的 Kőnig 对偶 `最大匹配 = 最小点覆盖`（二分图）是标准结果；**算法的具体增广路径未登记** ⇒ 只接受显式容量。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_NETFLOW_REQUEST, SCHEMA_NETFLOW};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum NetflowError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl NetflowError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { NetflowError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { NetflowError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { NetflowError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            NetflowError::Missing(r) | NetflowError::Undetermined(r) | NetflowError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.netflow_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NetflowRequest {
    /// 规模参数。
    pub n: u32,

    /// 最大流值。
    pub maxflow: f64,

    /// 最小割容量。
    pub mincut: f64,
}

/// 读数（产物 `atlas.netflow/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Netflow {
    /// 产物 schema 标识。
    pub schema: String,
    /// max-flow min-cut 间隙。
    pub duality_gap: f64,

    /// 对偶是否成立。
    pub duality_holds: bool,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// max-flow min-cut 间隙：数学定义唯一来源是公式 `netflow_duality_gap`，生产路径经求值器取值。
pub fn duality_gap(maxflow: f64, mincut: f64) -> Result<f64, NetflowError> {
    if !maxflow.is_finite() || !mincut.is_finite() {
        return Err(NetflowError::undetermined("capacity_invalid: 容量必须有限"));
    }
    eval_scalar(
        "netflow_duality_gap",
        &[
            atlas_formula::Value::Scalar(maxflow),
            atlas_formula::Value::Scalar(mincut),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, NetflowError> {
    atlas_compute::eval_scalar(name, args).map_err(NetflowError::from)
}

impl From<atlas_compute::ExecFailure> for NetflowError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        NetflowError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &NetflowRequest) -> Result<(), NetflowError> {
    if request.n == 0 {
        return Err(NetflowError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_netflow(request: &NetflowRequest) -> Result<Netflow, NetflowError> {
    validate(request)?;
    let gap = duality_gap(request.maxflow, request.mincut)?;
    let holds = gap.abs() < 1e-12;
    let reading = Netflow {
        schema: SCHEMA_NETFLOW.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "maxflow_mincut_duality",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "duality_gap": "netflow_duality_gap",
            },
            "note": "显式流/割容量上的对偶读数；不执行最大流算法",
        }),
        duality_gap: gap,
        duality_holds: holds,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn netflow_request_schema() -> &'static str { SCHEMA_NETFLOW_REQUEST }
