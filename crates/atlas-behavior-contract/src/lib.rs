//! atlas-behavior-contract —— 黑盒 / 有状态模型的行为契约（LP1 研究线的接入）。
//!
//! LP1 的裁决是 `语言片段 + schema`：黑盒 API 模型、有状态服务**没有内部坐标**，
//! 无法以 IR（白盒计算图）进入；它们以**输入—输出关系 + 访问面 + 状态操作承诺 +
//! 行为断言 + 有限探针**进入。本 crate 把这份表示落成 canonical JSON kind
//! `atlas.behavior_contract/1`，并提供两个操作：
//!
//! - [`behavior_contract::project`]：把契约投影成 `atlas.capability_request/1` 片段，
//!   喂给既有 `capability.negotiate`（**不替代**协商，G6）；
//! - [`behavior_contract::witness`]：对声明的断言应用四态诚实协议，产 `atlas.io_witness/1`。
//!
//! # 零模型、零 payload
//!
//! 本 crate 不读 safetensors/GGUF payload，不加载任何模型，不执行前向/反向，
//! 也不实现公式语言求值（`transform`/`relation`/`predicate`/`tolerance` 是**数据**，
//! 由既有 atlas-formula 或探针 adapter/backend 求值）。真实 I/O 见证 ⇒ `needs_backend`。
//!
//! # 四态诚实协议（G3）
//!
//! - 缺 `tolerance` ⇒ `undetermined`（残差无界，**不补 0**）；
//! - 未声明 / 不可用访问面 ⇒ `undetermined`（**不默认可用**）；
//! - `forall` 断言**永不** `proved`，有限探针只给 `supported_on_probes`；
//! - 不可观内部机制 ⇒ `undetermined`（**永不默认 true**）。
//!
//! # status 归一化
//!
//! LP1 的草稿词表用 `available`，而 `atlas-capability` 只认 `ready` / `ok`。本 crate 在
//! [`behavior_contract::project`] 的边界把 `available` 归一化为 `ready` 再喂给 negotiate；
//! 本地判定则把 `available` / `ready` / `ok` 都当作可用。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod behavior_contract;
pub mod schema;

pub use behavior_contract::*;

#[cfg(test)]
mod tests;

/// 黑盒行为契约 kind（canonical JSON 产物）。
pub const SCHEMA_BEHAVIOR_CONTRACT: &str = "atlas.behavior_contract/1";
/// 契约投影产物 kind（含 `atlas.capability_request/1` 片段）。
pub const SCHEMA_BEHAVIOR_PROJECTION: &str = "atlas.behavior_projection/1";
/// 见证请求端口 kind。
pub const SCHEMA_WITNESS_REQUEST: &str = "atlas.behavior_witness_request/1";
/// 见证报告产物 kind（内含若干 `atlas.io_witness/1`）。
pub const SCHEMA_WITNESS_REPORT: &str = "atlas.behavior_witness_report/1";
/// 单条 I/O 见证 kind。
pub const SCHEMA_IO_WITNESS: &str = "atlas.io_witness/1";
