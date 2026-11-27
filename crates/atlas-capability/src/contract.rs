//! 协商输入/输出的类型。访问面、通路、格式、证据等级全部是调用方声明的数据。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// 一个目标量：问题要求 Atlas 能回答的量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TargetQuantity {
    /// 量名（开放词表）。
    pub quantity: String,
    /// 需要的访问面；空 = 调用方没声明需求（此时不得声称可答，只点名缺声明）。
    #[serde(default)]
    pub required_surfaces: Vec<String>,
    /// 该量是否需要触达模型。
    ///
    /// `Some(false)` = 明确声明不触达模型（纯算术/纯证据比较），此时空
    /// `required_surfaces` 表示「不需要访问面」而不是「没声明」；
    /// `None` = 没声明，判定停在 `undetermined` 并点名缺哪条声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_model_access: Option<bool>,
    /// 可接受的证据等级名单；空 = 继承请求里的 `required_evidence`。
    #[serde(default)]
    pub acceptable_evidence: Vec<String>,
    /// 目标对象（层、区域、样本集……由调用方命名）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    /// 可识别性声明：`identifiable` / `unidentifiable` / `unknown` / 任意声明值。
    /// 声明为不可识别时结论一律 `undetermined`，有后端也不变。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifiability: Option<String>,
    /// 调用方声明的替代路径；本组件不代为发明替代方案。
    #[serde(default)]
    pub alternatives: Vec<Alternative>,
    /// 备注。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// 一条声明的替代路径。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Alternative {
    /// 走哪个 provider / 访问面（调用方命名）。
    pub via: String,
    /// 该替代路径需要的访问面。
    #[serde(default)]
    pub required_surfaces: Vec<String>,
    /// 代价声明。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 说明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// 一个访问面声明：模型工件实际暴露了什么。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccessSurface {
    /// 面名（权重 / 激活 / 梯度 / 原生接口 / 状态 / 黑盒输入输出 / 任意声明值）。
    pub surface: String,
    /// 状态：`ready` / `ok` 之外一律视为不可用（`not_ready` / `declared` / …）。
    pub status: String,
    /// 声明者（adapter 或 backend id）；未声明 = 来源不明，不当成已确认。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// 该面能支持到的证据等级名单。
    #[serde(default)]
    pub evidence_grades: Vec<String>,
    /// 原始声明文档（用于把 `execution=not_ready` 这类字段如实传播出来）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared: Option<Value>,
    /// 该面的成本声明。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
}

impl AccessSurface {
    /// 该面是否可用。
    pub fn usable(&self) -> bool {
        self.status == "ready" || self.status == "ok"
    }
}

/// provider 声明的一条能力（对应 `atlas.backend/1` 的 capabilities 条目，或
/// adapter 自报的可计算量）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProviderCapability {
    /// 该能力覆盖的量名（开放词表；`*` 不是通配符，就是字面量）。
    pub quantity: String,
    /// 该能力声明提供/需要的访问面。
    #[serde(default)]
    pub surfaces: Vec<String>,
    /// 该能力能达到的证据等级名单。
    #[serde(default)]
    pub evidence_grades: Vec<String>,
    /// 状态声明；缺省 = 未知（不当成可用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// 成本声明。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 通路 / 格式 / 设备等自由声明（来自 manifest 原样数据）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一个 adapter / backend 的声明（数据源：`backends/*.json`、adapter manifest）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProviderDecl {
    /// provider id。
    pub id: String,
    /// provider 种类（开放词表）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// 是否可用；`None` = 未声明，既不当可用也不当不可用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available: Option<bool>,
    /// 覆盖量清单。
    #[serde(default)]
    pub capabilities: Vec<ProviderCapability>,
    /// 原始声明文档（manifest 全文）；阻塞状态由它如实传播。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declaration: Option<Value>,
}

/// 协商请求（`atlas.capability_request/1`）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 本次协商的 id。
    pub id: String,
    /// 关联问题（inquiry id 或人话陈述）；能力不足时它必须原样保留。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<String>,
    /// 目标量清单。
    #[serde(default)]
    pub targets: Vec<TargetQuantity>,
    /// 声明的访问面清单。
    #[serde(default)]
    pub surfaces: Vec<AccessSurface>,
    /// 可用 adapter/backend 声明。
    #[serde(default)]
    pub providers: Vec<ProviderDecl>,
    /// 预算（开放维度）。
    #[serde(default)]
    pub budget: BTreeMap<String, f64>,
    /// 默认要求证据等级。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_evidence: Option<String>,
    /// 适用域（哪些结论只在什么范围内成立）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applicability: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一条具名缺口：缺什么、谁能补、补了会怎样。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityGap {
    /// 缺口种类：`missing_surface` / `blocked_declaration` / `no_producer` /
    /// `evidence_below_requirement` / `cost_unknown` / `budget_exceeded` /
    /// `unidentifiable` / `undeclared_requirement`。
    pub kind: String,
    /// 具体位置或名称（`surface:activations(ready)`、`declaration:execution.status=not_ready`）。
    pub edge: String,
    /// 说明。
    pub detail: String,
    /// 解锁条件。
    pub unlock: String,
}

/// 一条替代路径的评估结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AlternativeStatus {
    /// 走哪里。
    pub via: String,
    /// 该路径状态：`answerable` / `partial` / `needs_backend` / `undetermined`。
    pub status: String,
    /// 缺的边。
    #[serde(default)]
    pub gaps: Vec<CapabilityGap>,
    /// 声明成本；未知不补 0。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 说明。
    pub note: String,
}

/// 一个目标量的协商结论。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TargetVerdict {
    /// 量名（原样回显，不因不可答而删除）。
    pub quantity: String,
    /// 目标对象。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub object: Option<String>,
    /// `answerable` / `partial` / `needs_backend` / `undetermined`。
    pub status: String,
    /// 需要的访问面。
    #[serde(default)]
    pub required_surfaces: Vec<String>,
    /// 实际满足的访问面。
    #[serde(default)]
    pub satisfied_surfaces: Vec<String>,
    /// 命中的 provider 能力（含 id 与声明状态）。
    #[serde(default)]
    pub available_measurements: Vec<String>,
    /// 该量能达到的最高证据等级；无来源时 `none`。
    pub evidence_ceiling: String,
    /// 要求的证据等级。
    pub required_evidence: String,
    /// 缺哪些边（点名，不笼统）。
    #[serde(default)]
    pub gaps: Vec<CapabilityGap>,
    /// 声明的替代路径评估。
    #[serde(default)]
    pub alternatives: Vec<AlternativeStatus>,
    /// 成本声明；缺 = 空并记 `cost_unknown` 缺口。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 人话解释。
    pub explanation: String,
}

/// 协商契约（`atlas.capability_contract/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityContract {
    /// 契约标识。
    pub schema: String,
    /// 协商 id。
    pub id: String,
    /// 关联问题；能力不足也不删。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<String>,
    /// 整体状态。
    pub status: String,
    /// 逐量结论。
    pub targets: Vec<TargetVerdict>,
    /// 适用域回显。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub applicability: Option<String>,
    /// 本契约不支持的说法（禁区回显）。
    pub non_authorities: String,
    /// 输入声明的访问面回显（可核对判定依据）。
    #[serde(default)]
    pub declared_surfaces: Vec<String>,
    /// 输入声明的 provider 回显。
    #[serde(default)]
    pub declared_providers: Vec<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 解释产物（`atlas.capability_explanation/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityExplanation {
    /// 契约标识。
    pub schema: String,
    /// 被解释的契约 id。
    pub contract: String,
    /// 整体状态。
    pub status: String,
    /// 逐量解释。
    pub items: Vec<ExplanationItem>,
    /// 汇总：当前缺的访问面（去重排序）。
    pub missing_surfaces: Vec<String>,
    /// 汇总：被声明状态阻塞的字段路径。
    pub blocked_declarations: Vec<String>,
    /// 说明本产物不新增判定。
    pub note: String,
}

/// 一条解释。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExplanationItem {
    /// 量名。
    pub quantity: String,
    /// 状态。
    pub status: String,
    /// 为什么是这个状态。
    pub why: String,
    /// 补什么才能改变状态。
    pub unlock: String,
}

/// 路由候选（`atlas.capability_route/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityRoute {
    /// 契约标识。
    pub schema: String,
    /// 协商 id。
    pub id: String,
    /// 路由条目。
    pub routes: Vec<RouteItem>,
    /// 没有任何候选的目标量（点名）。
    pub no_route: Vec<String>,
    /// 排序依据声明（避免把候选顺序读成质量结论）。
    pub ordering: String,
}

/// 一条路由候选。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteItem {
    /// 目标量。
    pub quantity: String,
    /// 走哪个 provider。
    pub provider: String,
    /// 走哪条能力声明。
    pub capability: String,
    /// 需要的访问面。
    #[serde(default)]
    pub required_surfaces: Vec<String>,
    /// 缺的边。
    #[serde(default)]
    pub gaps: Vec<CapabilityGap>,
    /// 成本声明。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 该候选状态。
    pub status: String,
}
