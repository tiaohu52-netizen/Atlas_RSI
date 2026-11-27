//! Atlas 证据范围、更新有效性、可执行见证与方法敏感性：契约与纯函数。
//!
//! 本 crate 只做**声明级检查**：读调用方声明出来的要求、证据、界、容差与结论标签，
//! 不执行模型、不测量、不证明统计充分性、不发明阈值，也不按模型名或量化名猜什么能算。
//!
//! 声明不足一律落到规格里的显式状态（`insufficient` / `undetermined` / `invalid` /
//! `no_witness` / `untested` / `must_remeasure`）并带可读原因，绝不把缺失折叠成默认值
//! 冒充成功；`undetermined` 与 `untested` 是延迟状态，保留已经算出来的部分。
//!
//! 四个入口：[`assess_answerability`]、[`assess_validity`]、[`search_witness`]、
//! [`assess_sensitivity`]。见证的候选是公式数据，求值复用 `atlas-formula` 的通用编译器
//! 与求值器，本 crate 里没有逐算子分支。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod answerable;
pub mod contract;
pub mod schema;
mod sensitivity;
mod validity;
mod witness;

#[cfg(test)]
mod tests;

pub use answerable::assess as assess_answerability;
pub use contract::*;
pub use sensitivity::assess as assess_sensitivity;
pub use validity::assess as assess_validity;
pub use witness::search as search_witness;
