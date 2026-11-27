//! atlas-game —— 博弈论与机制设计的计算（K 系列 K90 裁决的接入）。
//!
//! K90 的裁决是 `schema`：对象是「给定显式策略数与支付矩阵维度，纳什均衡的计算复杂度能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! 纳什均衡的 PPAD 完全性与两人零和博弈的线性规划对偶是标准结果；**一般均衡的精确求解未登记**。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod game;
pub mod schema;

pub use game::{
    GameError, GameRequest, Game, matrix_size, evaluate_game, game_request_schema,
};

/// 请求端口的载荷标识（`/2`：删除调用方自报的 undetermined_flag，状态由事实派生）。
pub const SCHEMA_GAME_REQUEST: &str = "atlas.game_request/2";
/// 读数的 schema 标识。
pub const SCHEMA_GAME: &str = "atlas.game/1";

#[cfg(test)]
mod tests;
