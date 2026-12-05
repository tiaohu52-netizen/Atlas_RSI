//! atlas-capability —— 访问模式与能力协商。
//!
//! 「任意模型能进入」不等于「任意问题对任意模型都可答」。本组件把**具体问题/目标量**
//! 与**调用方声明的访问面**（权重、激活、梯度、原生接口、状态、黑盒……这些都是数据，
//! 不是本 crate 的枚举）以及**可用 adapter/backend 声明**协商成一份契约：每个目标量
//! 是 `answerable` / `partial` / `needs_backend` / `undetermined`，缺哪条边、需要
//! 什么访问面、有什么替代路径、成本多少，全部点名。
//!
//! 能力协商保留以下限制。
//! - 声明里的阻塞状态如实传播：任何 `status` 字段不是 `ready`/`ok`，或任何布尔声明为
//!   `false`，都作为一条**具名阻塞**（带 JSON 路径）留在契约里；因此
//!   「参数面可读」永远不会变成「前向可执行」的证据。
//! - 缺能力必须点名缺哪条边 / 需要什么访问面，绝不返回笼统 `unsupported`。
//! - 不因能力不足删除问题定义；`question` 字段原样回显。
//! - 不硬编码模型格式名：crate 里没有 `gguf` / `hf` / `safetensors` 这类字面量，
//!   通路、格式、访问面一律来自输入声明。真实 manifest（`backends/*.json`）
//!   作为数据源由调用方喂进来。
//!
//! 本组件不执行模型、不选模型、不授予权限，也不做静默替换。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod alternatives;
pub mod artifacts;
pub mod cooperation;
pub mod audit;
pub mod backend;
pub mod basis;
pub mod basis_cost;
pub mod basis_select;
pub mod closure;
pub mod crystallize;
pub mod discover;
pub mod hypothesis;
pub mod plan;
pub mod plan_cache;
pub mod receipts;
pub mod schema;
mod contract;
mod execution;
mod negotiate;
mod route;

pub use artifacts::*;
pub use audit::*;
pub use backend::*;
pub use basis::*;
pub use basis_cost::*;
pub use basis_select::*;
pub use closure::*;
pub use contract::*;
pub use crystallize::*;
pub use discover::*;
pub use execution::*;
pub use hypothesis::*;
pub use negotiate::*;
pub use plan::*;
pub use plan_cache::*;
pub use receipts::*;
pub use route::*;

#[cfg(test)]
mod tests;

/// 协商结果契约。
pub const SCHEMA_CONTRACT: &str = "atlas.capability_contract/1";
/// 协商/路由请求契约。
pub const SCHEMA_REQUEST: &str = "atlas.capability_request/1";
/// 路由候选契约。
pub const SCHEMA_ROUTE: &str = "atlas.capability_route/1";
/// 解释产物契约。
pub const SCHEMA_EXPLANATION: &str = "atlas.capability_explanation/1";
