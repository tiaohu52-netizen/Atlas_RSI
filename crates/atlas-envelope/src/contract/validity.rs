//! 更新有效性契约。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use super::*;
use super::identity::{ContentRef, NumberRef};

/// 一条已成立的结论。
///
/// `margin` 是结论方自己声明的容许偏移；没有它就没有「有界复用」可谈。
/// `dependencies_complete` 是结论方对「依赖清单是否声明完整」的自我声明，
/// Atlas 不替它推断。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConclusionRecord {
    /// 契约 id；必须是 `atlas.conclusion_record/1`。
    pub schema: String,
    /// 结论 id。
    pub id: String,
    /// 结论陈述；只登记，不由 Atlas 解析。
    pub statement: String,
    /// 结论级别（`observation` / `mechanism` / 任意自报名）。
    pub level: String,
    /// 结论方声明的容许偏移。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<NumberRef>,
    /// 结论声明依赖的 facet 清单。
    #[serde(default)]
    pub dependencies: Vec<DependencyFacet>,
    /// 依赖清单是否声明完整；`false` 时不能主张「与变更无交集」。
    pub dependencies_complete: bool,
    /// 支撑这条结论的产物引用。
    #[serde(default)]
    pub evidence: Vec<EvidenceRef>,
}

/// 一次声明出来的模型变化。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelChange {
    /// 契约 id；必须是 `atlas.model_change/1`。
    pub schema: String,
    /// 变更 id。
    pub id: String,
    /// 变更种类（`parameter_update` / `corpus_swap` / 任意自报名）。
    pub change_kind: String,
    /// 变更前的模型内容身份。
    pub from: ContentRef,
    /// 变更后的模型内容身份。
    pub to: ContentRef,
    /// 变更方声明的 changed facets；其 `content` 是变更**后**的身份。
    #[serde(default)]
    pub changed: Vec<DependencyFacet>,
    /// 变更方声明的变化上界；缺它就只能重测。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declared_bound: Option<NumberRef>,
}

/// `envelope.revalidate` 的请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RevalidationRequest {
    /// 契约 id；必须是 `atlas.revalidation_request/1`。
    pub schema: String,
    /// 请求 id。
    pub id: String,
    /// 待复核的结论。
    pub conclusion: ConclusionRecord,
    /// 声明出来的变更。
    pub change: ModelChange,
}
/// `envelope.revalidate` 的判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValidityStatus {
    /// 依赖声明完整，且与变更无交集。
    Unaffected,
    /// 有交集，但声明界不超过声明 margin。
    Bounded,
    /// 必须重测：依赖不完整、缺界 / 缺 margin，或界超过 margin。
    MustRemeasure,
    /// 声明自相矛盾（值为负）、内容未知、没有可判定的变更或单位不可比。
    Undetermined,
}

/// `envelope.revalidate` 的产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UpdateAssessment {
    /// 复算依据：结论记录与变更声明原文。
    pub request: RevalidationRequest,
    /// 契约 id；必须是 `atlas.update_assessment/1`。
    pub schema: String,
    /// 产物 id。
    pub id: String,
    /// 被复核的结论 id。
    pub conclusion: String,
    /// 判定。
    pub status: ValidityStatus,
    /// 判定原因；每条判定都必须可读出为什么。
    #[serde(default)]
    pub reasons: Vec<String>,
    /// 与变更相交的依赖，写成 `kind:id`。
    #[serde(default)]
    pub overlap: Vec<String>,
    /// 参与比较的声明界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound: Option<NumberRef>,
    /// 参与比较的声明 margin。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<NumberRef>,
    /// 这份产物不主张的东西。
    pub caveat: String,
    /// 判定消费了哪些声明。
    pub provenance: Value,
}
