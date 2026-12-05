//! 载体对照实验：公式链 / 全参数 / 随机基座，在同一份虚构任务上的能力-比特-转向曲线。
//!
//! 背景：用户的命题是「训练公式而非参数」——公式长度受不受 token 分布复杂度限制，
//! 取决于目标函数是否落在公式族的表达力内；而「利用效率」是训练制度的性质，不是分布的
//! 性质。本模块把这个命题做成可证伪的对照实验，不靠叙述：
//!
//! - **真值分两层**：`in_grammar` 使用 [`crate::rsi::tasks`] 既有种植任务（真值由构造给出，
//!   且**在 Atlas 程序空间内**），`out_of_grammar` 使用随机二次型 `xᵀAx/d²`
//!   （程序空间解不出——`baseline_program_solved` 为证）；
//! - **三个载体**：公式链（[`atlas_programs`](crate::rsi::tasks::atlas_programs) 枚举，零系数存储）、全参数 MLP（手写
//!   Adam 训练，bf16 存储口径）、随机基座（种子冻结随机特征，岭回归只训读出——「存储 =
//!   种子 + 少量比特」）；
//! - **比特记账是声明的**：公式每 op 8 bit、权重每字 16 bit（bf16）、随机基座 64 bit 种子；
//!   记账口径写在常量里，报告里给出逐项推导；
//! - **转向成本**：同一族内换目标（top→bottom、二次型 A→B），测量公式的编辑比特、
//!   参数需要改写的 bf16 字比例与微调后的 sealed 读数、随机基座重拟合的读出改写比例。
//!
//! 边界：本实验只在虚构模型上做。它回答的是「在公式族表达力内/外，各载体的比特-能力-
//! 转向曲线长什么样」，不回答真实 LLM 的压缩率；真实侧只能由 §2 的证伪路线去碰。

mod basis;
mod contract;
mod examples;
mod formula;
mod parameter;
mod placebo;
mod report;

pub use contract::*;
pub use placebo::*;
pub use report::*;

pub(crate) use examples::examples_from_family;
pub(crate) use report::in_grammar_parameter_carrier;
// Example was a pub(crate) type of the substrate module; the split keeps
// that crate-visible path so the published surface is unchanged.
#[allow(unused_imports)]
pub(crate) use examples::Example;

#[cfg(test)]
mod tests;