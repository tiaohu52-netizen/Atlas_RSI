//! 可执行见证契约。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 候选类里的一个候选：一段 Atlas 公式源。
///
/// 候选不是 Rust 分支。`formula` 是 `.atlas` 源文本，由 `atlas-formula` 的通用编译器
/// 解析、检查并求值；新增候选 = 新增一段数据。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessCandidate {
    /// 候选 id。
    pub id: String,
    /// 公式名（必须出现在 `formula` 源里）。
    pub name: String,
    /// 公式源文本。
    pub formula: String,
}

/// 声明出来的候选类 H。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct HypothesisClass {
    /// 候选类 id。
    pub id: String,
    /// 候选清单。
    #[serde(default)]
    pub candidates: Vec<WitnessCandidate>,
    /// 这个类声称覆盖的范围与假设；只登记，不由 Atlas 判断真假。
    #[serde(default)]
    pub assumptions: Vec<String>,
}

/// 一条观测约束 O：在某个输入上，预测必须落在期望值的容差内。
///
/// `tolerance` 由调用方声明；Atlas 不推断它，也不用默认值代替它。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationConstraint {
    /// 观测 id。
    pub id: String,
    /// 输入。
    pub input: f64,
    /// 期望值。
    pub expected: f64,
    /// 声明容差。
    pub tolerance: f64,
}

/// 目标输入 Q：希望两个可采纳候选在这里分歧。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessTarget {
    /// 目标 id。
    pub id: String,
    /// 目标输入。
    pub input: f64,
}

/// `envelope.witness` 的请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessRequest {
    /// 契约 id；必须是 `atlas.witness_request/1`。
    pub schema: String,
    /// 请求 id。
    pub id: String,
    /// 候选类 H。
    pub hypothesis: HypothesisClass,
    /// 观测约束 O。
    #[serde(default)]
    pub observations: Vec<ObservationConstraint>,
    /// 目标输入 Q。
    pub target: WitnessTarget,
    /// 最小分歧容差：超过它才算分歧。由调用方声明，Atlas 不发明它。
    pub mismatch_tolerance: f64,
}

/// 一个被证据排除的候选及排除理由。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CandidateRejection {
    /// 候选 id。
    pub id: String,
    /// 为什么它不满足观测约束。
    pub reason: String,
}

/// 两个可采纳候选在目标点的分歧。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Disagreement {
    /// 左侧候选 id。
    pub left: String,
    /// 右侧候选 id。
    pub right: String,
    /// 分歧发生的输入。
    pub at: f64,
    /// 左侧预测。
    pub left_value: f64,
    /// 右侧预测。
    pub right_value: f64,
    /// 两者之差的绝对值。
    pub delta: f64,
}

/// `envelope.witness` 的判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WitnessStatus {
    /// 找到两个可采纳候选在目标点分歧。
    Verified,
    /// 没找到见证；这不等于可识别。
    NoWitness,
    /// 候选类本身不成立（公式源编译失败等）。
    Invalid,
}

/// `envelope.witness` 的产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutableWitness {
    /// 复算依据：候选类、观测约束、目标点与声明容差。
    pub request: WitnessRequest,
    /// 契约 id；必须是 `atlas.executable_witness/1`。
    pub schema: String,
    /// 产物 id。
    pub id: String,
    /// 判定。
    pub status: WitnessStatus,
    /// 与全部观测约束相容的候选 id。
    #[serde(default)]
    pub admissible: Vec<String>,
    /// 被观测排除的候选及理由。
    #[serde(default)]
    pub rejected: Vec<CandidateRejection>,
    /// 找到的分歧；`no_witness` 时为空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disagreement: Option<Disagreement>,
    /// 实际检查过的观测约束 id。
    #[serde(default)]
    pub constraints_checked: Vec<String>,
    /// 这份产物不主张的东西。
    pub caveat: String,
    /// 判定消费了哪些声明。
    pub provenance: Value,
}
