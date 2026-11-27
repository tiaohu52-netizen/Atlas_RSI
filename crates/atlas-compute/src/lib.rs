//! atlas-compute —— **模型的语言**里的算术与查询层。
//!
//! `atlas.computation/2` 把一个量拆成「输入 + 带类型的节点 DAG + 测量身份
//! 输出」；`atlas.query/1` 再把它变成**部分绑定上的求解问题**：哪些 input
//! 已绑定、哪些只在有限候选里、哪些完全未知（free），以及要满足哪些输出
//! 目标。Atlas 不是缺模型 / 语料 / 变量就停机的引擎，而是能在部分绑定上
//! 求出未知量集合的计算机。
//!
//! | kind | schema | 作用 |
//! | --- | --- | --- |
//! | `computation` | `atlas.computation/2` | 输入 + 带类型的节点 DAG + 测量身份输出 |
//! | `computation_result` | `atlas.computation_result/2` | 逐输出 status / value / unit / reason |
//! | `computation_dispatch` | `atlas.computation_dispatch/2` | 整包交给外部执行器 + 内部已解出的值 |
//! | `computation_shard` | `atlas.computation_shard/1` | 分片派发：子图 + 所需已解输入 + 子输出 |
//! | `query` | `atlas.query/1` | 部分绑定：bound / domain / free + 数值目标 |
//! | `query_result` | `atlas.query_result/1` | 逐输出 point / set / region / empty / unknown + 可辨识性 |
//! | `model` / `corpus` / `variable` / `task` / `condition` | `atlas.*/1` | L0 对象自述（坐标，不是值） |
//!
//! 三条纪律：
//! 1. **词表开放**：`op`、输入 `role`、`quantity`、`pathway`、端口名、绑定
//!    `kind` 都是开放字符串；Atlas 不认识的 op 不拒绝整包，而是在求值时记
//!    `needs_backend` 并把该节点原样留给外部执行器。
//! 2. **单位是类型**：节点声明输出端口的单位，输出声明测量单位；端口单位与
//!    输出单位不一致是违规，不是提示。query 的 target 单位也必须与声明完全
//!    相等。
//! 3. **缺就写缺**：依赖未产出 → `missing`；需要外部能力 → `needs_backend`；
//!    真实计算失败 → `error`；free 变量影响到的输出 → `region`。绝不补 0、
//!    不猜、不把 `partial` 说成 `ok`。
//!
//! 消费方：`atlas compute check|run`、`atlas check`（语义闸）、
//! `atlas schema`（导出五份契约）。后续 exec 求值器接收的是整包
//! `atlas.computation/2`，而不是逐条 quantity 请求。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod compare;
pub mod contract;
pub mod correlation;
pub mod dispatch;
pub mod evaluate;
pub mod exec;
mod formulas;
pub mod graph;
pub mod identity;
pub mod migrate;
pub mod nla;
pub mod object;
pub mod op_meta;
pub mod query;
pub mod schema;
pub mod shard;
pub mod slice;
pub mod slice_address;
mod slice_bytes;
pub mod solve;
pub mod validate;
pub mod value;

pub use compare::{
    identity_of, verdict, Comparison, ComparisonOperand, ComparisonOutcome, ComparisonProvenance,
    ContextOrigin, RelationRef, TransportCandidateStatus, TransportValidationStatus,
    RECOMPUTABLE_RELATIONS, SCHEMA_COMPARISON,
};
pub use correlation::{
    combine_variance, CorrelationEntry, CorrelationError, CorrelationPolicy,
};
pub use contract::{
    Computation, ComputationInput, ComputationNode, ComputationOutput, ComputationProvenance,
    ComputationResult, ComputeStatus, Derivation, DerivationInput, DerivationProvenance,
    ClaimBoundary, EvaluationProvenance, ExecutionReceipt, NeedsBackend, NodeArg, NodePort,
    OutputResult,
};
pub use dispatch::{build, merge, ComputationDispatch, DispatchProvenance, ResolvedValue};
pub use evaluate::{evaluate, evaluate_with_values, Evaluation};
pub use exec::{
    bind_args, eval_finite_scalar, eval_scalar, eval_value, eval_vector, execute, ExecFailure,
    PortBinding, PortValue,
};
pub use formulas::{compile_formula_sources, local_formulas_digest_of};
pub use graph::{
    GraphViolation, RULE_ARG_PORTS, RULE_COMPARABILITY, RULE_IDENTITY_COMPARABILITY, RULE_LEVEL,
    RULE_NO_ACTION, RULE_OP_DECLARED, RULE_ORPHAN, RULE_PARAMETER_FRAME, RULE_UNIT,
    RULE_VECTOR_FRAME,
};
pub use identity::{
    ComputationObject, Level, NullBandEntry, ObjectKind, ObjectProvenance, Reference, Uncertainty,
    Undetermined, ValueIdentity, Visibility,
};
pub use migrate::{legacy_kind, load_computation, load_dispatch, load_result, migrate};
pub use nla::{
    condition_number_2, cholesky_upper, evaluate_certificate_request, eval_monomial, eval_poly,
    forward_bound, gamma, gepp_growth, hilbert_matrix, is_row_diag_dominant, laplacian_1d,
    laplacian_eig_closed_form, laplacian_kappa_closed_form, method_table, method_table_asset,
    unit_roundoff, wilkinson_growth_closed_form, wilkinson_matrix, CertificateRequest,
    GammaIndex, MethodRow, MethodTable, Monomial, NlaError, Poly, StabilityCertificate,
    StructureDeclaration, StructureReq,
};
pub use object::{
    ConditionObject, CorpusObject, ModelObject, ObjectDeclaration, TaskObject, VariableObject,
};
pub use query::{
    BindingCandidate, BindingState, Identifiability, Query, QueryBinding, QueryLimits, QueryOutput,
    QueryProvenance, QueryResult, QueryStatus, QueryTarget, SolutionKind,
};
pub use shard::{
    build_shard, merge_shards, shard, ComputationShard, ShardOutcome, ShardPlan, ShardSpec,
};
pub use solve::solve;
pub use value::{default_kind, ValueKind};

/// 数值线性代数证书请求的 schema 标识（K1 接入）。
pub const SCHEMA_NLA_CERTIFICATE_REQUEST: &str = "atlas.nla_certificate_request/1";
/// 数值线性代数稳定性证书的 schema 标识（K1 接入）。
pub const SCHEMA_NLA_STABILITY_CERTIFICATE: &str = "atlas.nla_stability_certificate/1";
/// 数值线性代数方法谱系数据资产的 schema 标识（K1 接入）。
pub const SCHEMA_NLA_METHOD_TABLE: &str = "atlas.nla_method_table/1";

/// 计算包（算术 DAG）的 schema 标识。
pub const SCHEMA_COMPUTATION: &str = "atlas.computation/2";
/// 计算结果的 schema 标识。
pub const SCHEMA_COMPUTATION_RESULT: &str = "atlas.computation_result/2";
/// 整包派发（交给外部执行器）的 schema 标识。
pub const SCHEMA_COMPUTATION_DISPATCH: &str = "atlas.computation_dispatch/2";
/// 分片派发（把待执行子图切成片）的 schema 标识。
pub const SCHEMA_COMPUTATION_SHARD: &str = "atlas.computation_shard/1";
/// 解释闭包 schema 标识。
pub const SCHEMA_DERIVATION: &str = "atlas.derivation/1";
/// 查询（部分绑定 → 解集）的 schema 标识。
pub const SCHEMA_QUERY: &str = "atlas.query/1";
/// 查询结果的 schema 标识。
pub const SCHEMA_QUERY_RESULT: &str = "atlas.query_result/1";
/// 模型对象自述。
pub const SCHEMA_MODEL: &str = "atlas.model/1";
/// 语料对象自述。
pub const SCHEMA_CORPUS: &str = "atlas.corpus/1";
/// 变量对象自述。
pub const SCHEMA_VARIABLE: &str = "atlas.variable/1";
/// 任务对象自述。
pub const SCHEMA_TASK: &str = "atlas.task/1";
/// 条件对象自述。
pub const SCHEMA_CONDITION: &str = "atlas.condition/1";
