//! atlas-inquiry —— 问题编译器：开放问题 → 可执行计划 → 部分答案或不可识别边界。
//!
//! Atlas 的测量层已经能回答「这个已定义的值是多少、能不能比较、证据够不够」；
//! 本组件补的是它前面一段：把**一个开放问题**（`question_kind` + 绑定 + 未知量 +
//! 预算 + 要求的证据等级）编译成引用**已注册 operation** 的 DAG，再把执行回执
//! 合成**部分答案**，同时点名缺的边。
//!
//! 问题定义、计划与结果各自保留以下信息。
//! - **定义与执行分离**：`inquiry.define` 不执行任何东西；没有后端时问题定义照旧
//!   保留，答案写 `needs_backend`，绝不因为「跑不了」把问题删掉。
//! - **计划只引用已注册 operation**：operation 目录是**输入数据**（真实目录快照），
//!   本 crate 不含任何组件名清单；目录里没有的 operation 被点名并留在原位，
//!   不静默替换、不改成别的步骤。
//! - **预算截断返回部分答案 + 未执行边**：被预算挡掉的步骤记 `deferred`，
//!   成本未知记 `missing`，不补 0、不假设免费。
//! - **计划里的预测不是证据**：`predicted` 值只进 `predictions`，永远不满足
//!   任何要求的证据等级。
//!
//! 本 crate 不执行模型、不做决策代理、也不把多个问题折成一个标量总分。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
mod answer;
mod contract;
mod plan;

pub use answer::*;
pub use contract::*;
pub use plan::*;

#[cfg(test)]
mod tests;

/// 问题定义契约。
pub const SCHEMA_INQUIRY: &str = "atlas.inquiry/1";
/// 跨组件计划契约：引用已注册 operation 的 DAG。
pub const SCHEMA_PLAN: &str = "atlas.inquiry_plan/1";
/// 答案 / 部分答案契约。
pub const SCHEMA_ANSWER: &str = "atlas.inquiry_answer/1";
/// 三个执行入口（plan / answer / refine）共用的请求信封。
pub const SCHEMA_REQUEST: &str = "atlas.inquiry_request/1";
/// operation 目录快照：计划所引用的**真实已注册目录**（数据，不是本 crate 的名单）。
pub const SCHEMA_OPERATION_CATALOG: &str = "atlas.operation_catalog/1";
