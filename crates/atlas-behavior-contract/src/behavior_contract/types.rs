//! 契约类型：黑盒行为契约的 canonical JSON 数据模型。
//!
//! 这些类型是 LP1 语言片段 + schema 的落点；本模块不含求值逻辑。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

use crate::SCHEMA_BEHAVIOR_CONTRACT;

/// 公式表达式或具体数值：文本表达式（公式语言）或数值。
///
/// `transform` / `relation` / `predicate` / `tolerance` / `determinism_bound` 都是
/// **数据**（G2）：本 crate 不逐算子分支，也不实现公式求值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ExprOrNumber {
    /// 公式语言表达式（由 atlas-formula 或探针 adapter 求值）。
    Expr(String),
    /// 具体数值。
    Number(f64),
}

impl ExprOrNumber {
    /// 数值形式；公式表达式返回 `None`。
    pub fn as_number(&self) -> Option<f64> {
        match self {
            ExprOrNumber::Number(value) => Some(*value),
            ExprOrNumber::Expr(_) => None,
        }
    }
}

/// 探针种子：整数或字符串。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Seed {
    /// 整数值。
    Integer(i64),
    /// 字符串值。
    Text(String),
}

/// 形状轴：命名轴（含 `*` / `?` 通配）或固定整数维。rank 开放。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ShapeAxis {
    /// 命名轴（符号字符串；`*` / `?` 为通配）。
    Named(String),
    /// 固定整数维。
    Fixed(i64),
}

/// 访问面声明：模型工件实际暴露了什么。未声明 ⇒ `undetermined`（不假定可用）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccessSurfaceDecl {
    /// 开放层级名（L0..L5 约定，但任何声明值都接受；未知 ⇒ undetermined）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// 开放面名（declaration / weights / activations / io_generation / gradients /
    /// training / state / native_interface / any）。
    pub surface: String,
    /// 开放状态字符串；只有 `available` / `ready` / `ok` 算可用。
    pub status: String,
    /// 声明者（adapter/backend id）；未声明 = 来源不明，不当成已确认。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// 该面能支持的证据等级名单。
    #[serde(default)]
    pub evidence_grades: Vec<String>,
    /// 成本声明；未知不补 0。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
}

/// 访问面声明容器。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccessDeclaration {
    /// 声明的访问面清单。
    pub surfaces: Vec<AccessSurfaceDecl>,
}

/// I/O + state 端口签名。`unit` 是类型：边兼容需严格相等，无隐式换算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Port {
    /// 端口名。
    pub name: String,
    /// 开放方向：input / output / state / control / any。
    pub direction: String,
    /// 形状（命名轴 / 固定维；空 = 标量）。
    pub shape: Vec<ShapeAxis>,
    /// 开放 dtype；`opaque` / `any` 兼容但不携带精度主张。
    pub dtype: String,
    /// 开放 unit 字符串；边兼容需严格相等。
    pub unit: String,
    /// 开放角色：data / state / control / parameter / any。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// 开放可观测性：io_only / observable / undetermined。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observability: Option<String>,
}

/// 状态操作契约（reset/fork/replay 等的行为承诺）。
///
/// LP1 **声明承诺、不执行 op、不产 process_batch**；`process.compare_fork` 后续按真实
/// batch 校验。io_only 黑盒的 `internal_state_equality` 为 `undetermined`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StateOp {
    /// 开放 op 名：reset / fork / replay / step / any。
    pub op: String,
    /// 该 op 需要的访问层级 / 面；不可用 ⇒ needs_backend。
    #[serde(default)]
    pub requires: Vec<String>,
    /// 断言名（在 assertions[] 中）表达 I/O 可见后置条件。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub postcondition: Option<String>,
    /// io_only / observable / undetermined。
    pub observability: String,
    /// 黑盒为 `undetermined`：I/O 探针无法见证内部状态身份（G3/G4）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub internal_state_equality: Option<String>,
    /// 声明的 replay 确定性界；缺 ⇒ undetermined，**不补 0**。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub determinism_bound: Option<ExprOrNumber>,
}

/// 行为断言：metamorphic / invariant / state_postcondition。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Assertion {
    /// 断言名。
    pub name: String,
    /// 开放分类标签：metamorphic / invariant / state_postcondition / any。
    pub family: String,
    /// 开放量词：forall_valid_inputs / exists / on_probes；forall 只给 bounded evidence。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantifiers: Option<String>,
    /// 源输入绑定的端口。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_port: Option<String>,
    /// 模型输出绑定的端口。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_port: Option<String>,
    /// 公式表达式：由输入变量 + 常数产 follow-up 输入（metamorphic）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<String>,
    /// 公式表达式：产数值残差（应 ~0，metamorphic）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation: Option<String>,
    /// 公式布尔表达式（invariant / state_postcondition）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicate: Option<String>,
    /// 声明的残差界；缺 ⇒ undetermined（**不补 0**）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<ExprOrNumber>,
    /// 见证 kind，默认 `atlas.io_witness/1`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness_kind: Option<String>,
    /// 未证明时必须为 `undetermined`；默认 `undetermined`（禁止默认 supported）。
    #[serde(default = "default_on_unproven")]
    pub on_unproven: String,
}

fn default_on_unproven() -> String {
    "undetermined".into()
}

/// 有限 I/O 探针输入。探针走 adapter/backend；LP1 本身不执行模型。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Probe {
    /// 探针名。
    pub name: String,
    /// 输入端口名 → 具体值（嵌套列表 / 数值）。
    pub bindings: BTreeMap<String, Value>,
    /// 符号 → 值，供 transform/relation 表达式使用。
    #[serde(default)]
    pub constants: BTreeMap<String, Value>,
    /// 随机探针的种子；缺 + 随机盒子 ⇒ undetermined。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<Seed>,
}

/// 目标量：投影到访问面，演示 contract → capability.negotiate 数据流。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Target {
    /// 开放量名。
    pub quantity: String,
    /// 需要的最低访问层级（L0..L5 / 开放面）。
    pub required_level: String,
    /// 是否需要触达模型；`None` = 未声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_model_access: Option<bool>,
    /// identifiable / unidentifiable / unknown；unidentifiable ⇒ undetermined。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifiability: Option<String>,
}

/// 黑盒行为契约（canonical JSON kind `atlas.behavior_contract/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BehaviorContract {
    /// 产物 schema 标识。
    pub schema: String,
    /// 契约标识。
    pub id: String,
    /// 模型对象引用（开放；核心里没有硬编码模型名）。
    pub model: String,
    /// 访问面声明。
    pub access: AccessDeclaration,
    /// I/O + state 端口签名。
    pub ports: Vec<Port>,
    /// 状态操作契约。
    #[serde(default)]
    pub state_ops: Vec<StateOp>,
    /// 行为断言。
    #[serde(default)]
    pub assertions: Vec<Assertion>,
    /// 有限探针。
    #[serde(default)]
    pub probes: Vec<Probe>,
    /// 目标量。
    #[serde(default)]
    pub targets: Vec<Target>,
    /// 本契约不主张什么。
    #[serde(default)]
    pub non_authorities: Vec<String>,
    /// 开放权威声明；缺省 `proposal`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authority: Option<String>,
    /// defined / registered / enforced / real_evidence；LP1 最高 defined。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// 证据类别；LP1 为 synthetic-only。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_class: Option<String>,
    /// 开放标签，区分 IR 白盒图；`black_box_io` 表示只断言 I/O。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation: Option<String>,
}

impl BehaviorContract {
    /// 用 canonical kind 与 id / model 建一份空契约。
    pub fn new(id: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            schema: SCHEMA_BEHAVIOR_CONTRACT.into(),
            id: id.into(),
            model: model.into(),
            access: AccessDeclaration { surfaces: Vec::new() },
            ports: Vec::new(),
            state_ops: Vec::new(),
            assertions: Vec::new(),
            probes: Vec::new(),
            targets: Vec::new(),
            non_authorities: Vec::new(),
            authority: Some("proposal".into()),
            status: Some("defined".into()),
            evidence_class: Some("synthetic-only".into()),
            representation: Some("black_box_io".into()),
        }
    }
}

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum BehaviorError {
    /// 必需输入缺失。
    Missing(String),
    /// 前提不成立 / 不可判定（缺界不补 0）。
    Undetermined(String),
    /// 需要 I/O 探针 adapter/backend 或公式求值后端。
    NeedsBackend(String),
}

impl BehaviorError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        BehaviorError::Missing(reason.into())
    }
    /// 不可判定。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        BehaviorError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        BehaviorError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            BehaviorError::Missing(reason)
            | BehaviorError::Undetermined(reason)
            | BehaviorError::NeedsBackend(reason) => reason,
        }
    }
}

/// 投影缺口：缺什么、补什么。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionGap {
    /// 缺口种类：`unidentifiable` / `undeclared_surface` / `missing_surface`。
    pub kind: String,
    /// 具体位置或名称。
    pub edge: String,
    /// 说明。
    pub detail: String,
    /// 解锁条件。
    pub unlock: String,
}

/// 单个目标量的本地投影结论。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TargetProjection {
    /// 量名（原样回显）。
    pub quantity: String,
    /// `answerable` / `undetermined`。
    pub status: String,
    /// 需要的最低访问层级。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_level: Option<String>,
    /// 证据天花板；无来源时 `none`。
    pub evidence_ceiling: String,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<ProjectionGap>,
}

/// `atlas.capability_request/1` 片段（结构兼容，真实 verdict 属 capability.negotiate）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityRequestFragment {
    /// 固定为 `atlas.capability_request/1`。
    pub schema: String,
    /// 协商 id。
    pub id: String,
    /// 关联问题。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<String>,
    /// 目标量清单。
    #[serde(default)]
    pub targets: Vec<FragmentTarget>,
    /// 声明的访问面清单（status 已归一化）。
    #[serde(default)]
    pub surfaces: Vec<FragmentSurface>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 片段目标量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FragmentTarget {
    /// 量名。
    pub quantity: String,
    /// 需要的访问面。
    #[serde(default)]
    pub required_surfaces: Vec<String>,
    /// 是否需要触达模型。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_model_access: Option<bool>,
    /// 可识别性声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifiability: Option<String>,
}

/// 片段访问面。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FragmentSurface {
    /// 面名。
    pub surface: String,
    /// 归一化后的状态（`available` → `ready`）。
    pub status: String,
    /// 声明者。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// 证据等级名单。
    #[serde(default)]
    pub evidence_grades: Vec<String>,
}

/// 契约投影产物（`atlas.behavior_projection/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BehaviorProjection {
    /// 产物 schema 标识。
    pub schema: String,
    /// 投影 id。
    pub id: String,
    /// 被投影的契约 id。
    pub contract: String,
    /// 逐量结论。
    pub verdicts: Vec<TargetProjection>,
    /// 喂给 `capability.negotiate` 的片段。
    pub capability_request: CapabilityRequestFragment,
    /// 整体状态。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 预计算的逐探针结果（由 adapter/backend 用公式语言求值后喂入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProbeResult {
    /// 探针名。
    pub probe: String,
    /// 断言名。
    pub assertion: String,
    /// metamorphic 残差（数值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    /// invariant / postcondition 谓词值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicate_value: Option<bool>,
    /// 备注。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// 见证请求（`atlas.behavior_witness_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessRequest {
    /// 被见证的契约。
    pub contract: BehaviorContract,
    /// 是否声明了可用的 I/O 探针 adapter/backend。
    #[serde(default)]
    pub adapter_available: bool,
    /// 预计算的逐探针结果。
    #[serde(default)]
    pub probe_results: Vec<ProbeResult>,
}

/// needs_backend 的三字段说明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NeedsBackend {
    /// 缺什么。
    pub missing: String,
    /// 怎么补。
    pub unlock: String,
    /// 已经离线算出什么。
    pub computed: String,
}

/// 单条 I/O 见证（`atlas.io_witness/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IoWitness {
    /// 产物 schema 标识。
    pub schema: String,
    /// 断言名。
    pub assertion: String,
    /// `supported_on_probes` / `refuted` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 见证值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 参照表达式（relation 或 predicate）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// 不确定度说明。
    pub uncertainty: String,
    /// 来源。
    pub provenance: Value,
    /// 反例（refuted 时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub counterexample: Option<Value>,
    /// 量词说明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantifier_note: Option<String>,
    /// io_only 黑盒的内部状态等变性恒为 undetermined。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub internal_state_equality: Option<String>,
    /// needs_backend 说明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub needs_backend: Option<NeedsBackend>,
}

/// 见证报告（`atlas.behavior_witness_report/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessReport {
    /// 产物 schema 标识。
    pub schema: String,
    /// 报告 id。
    pub id: String,
    /// 被见证的契约 id。
    pub contract: String,
    /// 整体状态。
    pub status: String,
    /// 逐断言见证。
    pub witnesses: Vec<IoWitness>,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 来源。
    pub provenance: Value,
}
