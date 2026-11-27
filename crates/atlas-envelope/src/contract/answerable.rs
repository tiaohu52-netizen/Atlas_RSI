//! 证据范围（answerable envelope）契约。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use super::identity::{ContentRef, NumberRef, StatisticIdentity};

/// 目标问题：一句话声明「这次要回答什么」。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TargetQuestion {
    /// 问题 id（在所属 envelope 内唯一）。
    pub id: String,
    /// 问题的自然语言陈述；Atlas 只登记，不解析。
    pub statement: String,
}

/// 一条统计量要求：为回答这个问题必须采到什么。
///
/// `accepted_statuses` 是**调用方声明的**可接受状态名单，不是 Atlas 的状态机；
/// `min_precision` / `truncation` 同样是声明，Atlas 只检查证据是否满足它。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StatisticRequirement {
    /// 要求 id（在 envelope 内唯一）。
    pub id: String,
    /// 角色（`measurement` / `control` / `baseline` / 任意自报名）。
    pub role: String,
    /// 是否必需。`false` 的缺失与不满足只登记，不阻塞回答。
    pub required: bool,
    /// 要求的统计量身份。
    pub identity: StatisticIdentity,
    /// 调用方可接受的状态名单；空名单表示任何状态都不被接受。
    #[serde(default)]
    pub accepted_statuses: Vec<String>,
    /// 精度要求：证据必须声明 uncertainty、单位可比且不确定度不超过它。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_precision: Option<NumberRef>,
    /// 截断口径要求；证据必须声明同一个口径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation: Option<String>,
}

/// 一个依赖面：某个 facet 指向某个对象，并带它声明时的内容身份。
///
/// 结论的依赖记录与变更的 `changed` 名单共用这个类型，「相交」判定因此只写一遍，
/// 两侧不会各抄一份字段。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DependencyFacet {
    /// facet 种类（`model` / `corpus` / `condition` / 任意自报名）。
    pub kind: String,
    /// 被依赖对象的 id。
    pub id: String,
    /// 依赖方声明的内容身份；缺失表示「不知道变没变」，按变化处理。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<ContentRef>,
}

/// 一份外部产物的引用：谁产的、按什么契约、摘要是什么。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceRef {
    /// 产物定位符（路径 / id / uri）。
    pub id: String,
    /// 产物契约 id（`atlas.backend_result/1` 等）。
    pub schema: String,
    /// 产物内容摘要；缺失表示这条引用不可核对。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

/// 证据范围声明：问题族、要求、谓词与失效条件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnswerableEnvelope {
    /// 契约 id；必须是 `atlas.answerable_envelope/1`。
    pub schema: String,
    /// 声明 id。
    pub id: String,
    /// 问题族（`ppl` / `alignment` / 任意自报名）。
    pub problem_family: String,
    /// 这份声明要回答的问题。
    pub target_question: TargetQuestion,
    /// 必须采到的统计量清单。
    #[serde(default)]
    pub requirements: Vec<StatisticRequirement>,
    /// 声明所依赖的假设；只登记，不由 Atlas 判断真假。
    #[serde(default)]
    pub assumptions: Vec<String>,
    /// 判定用的谓词；只能引用已声明的统计量。
    pub predicate: Predicate,
    /// 哪类变化会使这份声明失效。
    #[serde(default)]
    pub invalidation: Vec<DependencyFacet>,
}

/// 证据摘要里的一条统计量读数。
///
/// 它是**测量方交来的读数**，本 crate 从不生成它。`value` / `uncertainty` 缺失就按
/// 缺失处理，绝不补 0；`status` 由测量方声明（`ok` / `needs_backend` / `missing` /
/// 任意自报名）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StatisticValue {
    /// 这条读数的身份。
    pub identity: StatisticIdentity,
    /// 测量方声明的状态。
    pub status: String,
    /// 读数；没有读数就留空，不用 0 冒充。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// 声明的不确定度，与 `identity.unit` 同单位。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
    /// 声明的截断口径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation: Option<String>,
    /// 产生这条读数的产物引用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<EvidenceRef>,
}

/// 已经采到的证据摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceSummary {
    /// 契约 id；必须是 `atlas.evidence_summary/1`。
    pub schema: String,
    /// 摘要 id。
    pub id: String,
    /// 这些读数属于哪个模型内容。
    pub model: ContentRef,
    /// 读数清单。
    #[serde(default)]
    pub statistics: Vec<StatisticValue>,
}

/// `envelope.assess` 的请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AnswerableRequest {
    /// 契约 id；必须是 `atlas.answerable_request/1`。
    pub schema: String,
    /// 请求 id。
    pub id: String,
    /// 待检查的声明。
    pub envelope: AnswerableEnvelope,
    /// 待检查的证据。
    pub evidence: EvidenceSummary,
}
/// 数值比较算子；由调用方在谓词里点名，不是 Rust 侧的算子白名单。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    /// 大于。
    Gt,
    /// 大于等于。
    Ge,
    /// 小于。
    Lt,
    /// 小于等于。
    Le,
    /// 等于。
    Eq,
    /// 不等于。
    Ne,
}

/// 声明级谓词：只能引用 envelope 自己声明的统计量。
///
/// JSON 形状是外部标签的结构体变体（`{"has": {"statistic": "ppl"}}`），与当日真跑过
/// 的载荷一致。引用未声明的统计量是声明错误（`invalid`），不是「无法判定」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Predicate {
    /// 该统计量已声明，且它的要求已被证据满足。
    Has {
        /// 统计量 id。
        statistic: String,
    },
    /// 该统计量的状态等于声明值。
    StatusIs {
        /// 统计量 id。
        statistic: String,
        /// 期望状态。
        status: String,
    },
    /// 该统计量的读数与声明的界比较。
    Compare {
        /// 统计量 id。
        statistic: String,
        /// 比较算子。
        op: CompareOp,
        /// 调用方声明的界。
        bound: NumberRef,
    },
    /// 全部子谓词为真。
    All {
        /// 子谓词。
        items: Vec<Predicate>,
    },
    /// 至少一个子谓词为真。
    Any {
        /// 子谓词。
        items: Vec<Predicate>,
    },
    /// 取反；无法判定的子谓词不会翻转成「真」。
    Not {
        /// 子谓词。
        item: Box<Predicate>,
    },
}

/// 谓词求值的一步轨迹：结论 + 为什么。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PredicateTrace {
    /// 节点名（`has(nll)` / `any` / `declared_statistics` 等）。
    pub node: String,
    /// 判定：`true` / `false` / `unknown` / `invalid`。
    pub result: String,
    /// 人话说明；`unknown` 与 `invalid` 必须给原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// `envelope.assess` 的判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceStatus {
    /// 必需要求全部满足，且谓词为真。
    Answerable,
    /// 必需的统计量缺失，或存在但不满足要求。
    Insufficient,
    /// 要求都成立，但谓词无法判定。
    Undetermined,
    /// 声明本身有错（重复 id、引用未声明统计量、单位不可比……）。
    Invalid,
}

/// `envelope.assess` 的产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceAssessment {
    /// 判定所依据的声明与证据原文。第三层闸门靠它复算结论；
    /// 不含可复算输入的判定只是自述，不构成证据。
    pub request: AnswerableRequest,
    /// 契约 id；必须是 `atlas.evidence_assessment/1`。
    pub schema: String,
    /// 产物 id。
    pub id: String,
    /// 被检查的声明 id。
    pub envelope: String,
    /// 判定。
    pub status: EvidenceStatus,
    /// 满足要求的 requirement id。
    #[serde(default)]
    pub satisfied: Vec<String>,
    /// 缺失的必需 requirement id。
    #[serde(default)]
    pub missing: Vec<String>,
    /// 存在但不满足要求的必需 requirement id。
    #[serde(default)]
    pub blocked: Vec<String>,
    /// 缺失的可选 requirement id；不参与判定。
    #[serde(default)]
    pub optional_missing: Vec<String>,
    /// 不满足要求的可选 requirement id；不参与判定。
    #[serde(default)]
    pub optional_blocked: Vec<String>,
    /// 谓词求值轨迹。
    #[serde(default)]
    pub predicate_trace: Vec<PredicateTrace>,
    /// 这份产物不主张的东西。
    pub caveat: String,
    /// 判定消费了哪些声明。
    pub provenance: Value,
}
