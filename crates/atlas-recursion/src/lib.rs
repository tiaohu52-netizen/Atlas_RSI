//! 从已有的观测与结果提出下一轮研究问题。
//!
//! 报告列明仍缺的输入或测量、可补充它们的操作，以及声明范围内是否还有未解决事项。
//! 内容摘要绑定原始请求和前一轮报告，便于逐轮复算。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod chain;
pub mod evidence;
pub mod improve;
pub mod instrument;
pub mod proposal;
pub mod registry;
pub mod request2;
pub mod round;
pub mod rsi;
pub mod schema;
pub mod transition;
pub mod transition2;

mod contract;

pub use chain::*;
pub use contract::*;
pub use evidence::*;
pub use improve::*;
pub use instrument::*;
pub use proposal::*;
pub use registry::*;
pub use request2::*;
pub use round::*;
pub use rsi::*;
pub use transition::*;
pub use transition2::*;

#[cfg(test)]
mod tests;
