//! 博弈论与机制设计的计算（K 系列 K90 裁决接入）。
//!
//! K90 的裁决是 `schema`：对象是「给定显式策略数与支付矩阵维度，纳什均衡的计算复杂度能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 纳什均衡的 PPAD 完全性与两人零和博弈的线性规划对偶是标准结果；**一般均衡的精确求解未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_GAME_REQUEST, SCHEMA_GAME};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum GameError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl GameError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { GameError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { GameError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { GameError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            GameError::Missing(r) | GameError::Undetermined(r) | GameError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.game_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GameRequest {
    /// 规模参数。
    pub n: u32,

    /// 行策略数。
    pub m: u32,

    /// 列策略数。
    pub n_cols: u32,
}

/// 读数（产物 `atlas.game/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Game {
    /// 产物 schema 标识。
    pub schema: String,
    /// 支付矩阵规模。
    pub matrix_size: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 支付矩阵规模 `m·n`：数学定义唯一来源是公式 `game_matrix_size`，生产路径经求值器取值。
pub fn matrix_size(m: u32, n: u32) -> Result<f64, GameError> {
    if m == 0 || n == 0 {
        return Err(GameError::undetermined("strategy_zero: 策略数必须 ≥ 1"));
    }
    eval_scalar(
        "game_matrix_size",
        &[
            atlas_formula::Value::Scalar(m as f64),
            atlas_formula::Value::Scalar(n as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, GameError> {
    atlas_compute::eval_scalar(name, args).map_err(GameError::from)
}

impl From<atlas_compute::ExecFailure> for GameError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        GameError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &GameRequest) -> Result<(), GameError> {
    if request.n == 0 {
        return Err(GameError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_game(request: &GameRequest) -> Result<Game, GameError> {
    validate(request)?;
    let reading = Game {
        schema: SCHEMA_GAME.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "game_theory_complexity",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "matrix_size": "game_matrix_size",
            },
            "note": "显式策略数上的均衡复杂度；不求解博弈",
        }),
        matrix_size: matrix_size(request.m, request.n_cols)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn game_request_schema() -> &'static str { SCHEMA_GAME_REQUEST }
