//! atlas-ledger —— Atlas 决策账本（非训练侧，纯 Rust）。
//!
//! §20 的四个组件在这里落地为可执行契约：
//!
//! - [`report`]：`atlas.self_report/1` 自告知账本（层级/问题/值/成本/来源/
//!   可靠性/null/允许用途/答不了什么）；
//! - [`reliability`]：`E/B/S/U/P` 代数、半径/ band /条件数护栏与决策准入；
//! - [`role`]：`atlas.role/1` 三索引角色卡 `R(z,f,v)`，必须与
//!   `(g_z, g_f, G_vv)` 一起报；单标量只在显式投影声明后存在；
//! - [`query`]：`VoI/cost` 查询规划，`atlas.query_candidates/1` → `atlas.query_plan/1`；
//! - [`program`]：函数账本 + 程序账本，函数效应必须落到程序路径，
//!   落不上标 `unknown`、命中多个标 `distributed`；
//! - [`audit`]：把 §20.8 的不变量变成逐条检查，输出 `atlas.ledger_audit/1`。
//!
//! 依赖纪律：serde / serde_json / schemars / thiserror，不碰 torch。
//! 账本只消费测量结果，不训练、不回退默认方法。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod audit;
pub mod cost;
pub mod error;
pub mod linalg;
pub mod program;
pub mod query;
pub mod reliability;
pub mod report;
pub mod role;
pub mod schema;

pub use audit::{audit, LedgerAudit, SCHEMA_LEDGER_AUDIT};
pub use cost::Cost;
pub use error::LedgerError;
pub use program::{ProgramLedger, SCHEMA_PROGRAM_LEDGER};
pub use query::{
    plan as plan_queries, QueryCandidates, QueryPlanArtifact, SCHEMA_QUERY_CANDIDATES,
    SCHEMA_QUERY_PLAN,
};
pub use reliability::{AllowedUse, Band, Level, Reliability, ReliabilityType};
pub use report::{
    validate_report_source, SelfReportEntry, SelfReportLedger, SCHEMA_SELF_REPORT,
};
pub use role::{
    aggregate as aggregate_role, build as build_role, RoleArtifact, RoleBuildRequest, SCHEMA_ROLE,
    SCHEMA_ROLE_BUILD_REQUEST,
};
