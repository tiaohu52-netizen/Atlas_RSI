//! 检查模型观测声明并生成观测计划。
//!
//! 支持 v3 声明及 v4 的附加绑定。模型通路和所需读数决定计划项，
//! 缺少的输入记录在对应项。加载模型和实际测量由 worker 执行。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod declaration;
mod error;
mod generate;
mod plan;

pub mod inspect;
pub mod schema;
pub mod v4;

#[cfg(test)]
mod tests;

pub use declaration::*;
pub use error::*;
pub use generate::*;
pub use inspect::*;
pub use plan::*;
pub use v4::*;
