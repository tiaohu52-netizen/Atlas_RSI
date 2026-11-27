//! atlas-backend —— **外部能力**的开放协议（`atlas.backend/1`）。
//!
//! Atlas 不拥有计算：torch、HF、Python、C、远端服务、DCU 探针程序都只是
//! **外部后端**。Atlas 负责的是「后端能算什么」的声明、请求的解析与选择、
//! 结果的校验与溯源 —— 而不是把某个框架写进控制面。
//!
//! 四个产物：
//!
//! | kind | schema | 作用 |
//! | --- | --- | --- |
//! | `backend` | `atlas.backend/1` | 一个后端能算什么：capability + 模型/语料选择器 + transport |
//! | `backend_request` | `atlas.backend_request/1` | 要算什么：quantity / pathway / model / corpus / params |
//! | `backend_result` | `atlas.backend_result/1` | 算出了什么：value / unit / status / provenance |
//! | `backend_selection` | `atlas.backend_selection/1` | 哪些后端能接这条请求，哪些不能、为什么 |
//!
//! 三条纪律：
//! 1. **词表开放**：quantity / pathway / unit / transport / backend kind 都是
//!    开放字符串；Atlas 不认识的照样接收，原样携带。
//! 2. **缺就写缺**：后端算不出 → `missing`；Atlas 没有对应能力 → `needs_backend`；
//!    绝不补 0、不猜、不把失败折成 `ok`。
//! 3. **结果可核对**：`ok` 必须有非空 value 与 unit；非 `ok` 必须给出 reason；
//!    结果里的 identity 必须与请求一致，否则整条结果判为 `error`。
//!
//! 消费方：`atlas backend`（list / check / register / resolve / run）、
//! `atlas schema`（导出四份契约）、`atlas check`（契约层）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod contract;
pub mod exec;
pub mod internal;
pub mod registry;
pub mod schema;
pub mod validate;

pub use contract::{
    BackendCapability, BackendManifest, BackendMatch, BackendMiss, BackendRequest, BackendResult,
    BackendSelection, BackendStatus, ComponentProtocol, CorpusRef, CorpusSelector, ModelRef, ModelSelector,
    RequestIdentity, RequestProvenance, ResultProvenance, TransportDecl,
};
pub use exec::invoke;
pub use registry::{register_manifest, BackendEntry, BackendError, BackendRegistry};

/// 后端能力声明的 schema 标识。
pub const SCHEMA_BACKEND: &str = "atlas.backend/1";
/// 请求的 schema 标识。
pub const SCHEMA_BACKEND_REQUEST: &str = "atlas.backend_request/1";
/// 结果的 schema 标识。
pub const SCHEMA_BACKEND_RESULT: &str = "atlas.backend_result/1";
/// 选择的 schema 标识。
pub const SCHEMA_BACKEND_SELECTION: &str = "atlas.backend_selection/1";
/// `backend.resolve` 输入端口的载荷标识：一组 [`contract::BackendManifest`]。
pub const SCHEMA_BACKEND_MANIFEST_SET: &str = "atlas.backend_manifest_set/1";
/// `backend.validate_result` 输出端口的载荷标识：语义违规清单
/// （`Vec<String>`，即 `BackendResult::violations` 的返回值）。
pub const SCHEMA_BACKEND_RESULT_VALIDATION: &str = "atlas.backend_result_validation/1";
