//! 两个读数之间的比较：`atlas.comparison/1`。
//!
//! 比较不是减法。一个比较产物必须说清四件事：**比的是什么关系**、**在哪个领域**、
//! **容差多少**、**两侧的身份是否允许比**。因此：
//!
//! - 身份不一致（unit / scope / condition / estimator / task / frame）→ `incomparable`，
//!   并且**不得携带差值**：不可比的东西不静默相减；
//! - 跨产物比较时，两侧**同名**的包内引用（`model=M`、`corpus=D`……）先由
//!   [`ComparisonOperand::witnesses`] 解析成全局定位符，判定只在解析后的值上做；
//!   缺见证是事实不足 → `undetermined`，既不当成「同一个」也不当成「不同的」；
//! - 观测口径（`measurement_context`）分**见证级**与**声明级**：只有上游产物记录的
//!   口径（[`ContextOrigin::Witness`]）才算证据；调用方手填的声明能暴露冲突，
//!   不能证明两侧观测条件相同（见 [`ContextOrigin`]）；
//! - Atlas 只复算自己认识的关系（现在只有 `equal_within_tolerance`）；不认识的关系
//!   保持 `undetermined`，等声明方给出检验证据；
//! - `exact_equivalent` 必须有证明定位符；两个浮点读数恰好相等只是「在容差内」，
//!   不是等价关系的证据；
//! - 统计性结论（`empirical_equivalence_supported` / `non_equivalent`）必须同时带
//!   `reference`、`uncertainty` 与检验规则，闸门才承认它是被声明过的检验而不是口号。
//!
//! 生产端与闸门端调用同一个 [`verdict`]，中间值不作两处实现，避免漂移。

use std::collections::BTreeMap;

use atlas_core::{open_enum, Scope, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::identity::{Reference, Uncertainty, ValueIdentity};
use crate::value::ValueKind;
use atlas_backend::BackendStatus;

/// 比较结果的 schema 标识。
pub const SCHEMA_COMPARISON: &str = "atlas.comparison/1";

/// Atlas 能自己复算的关系名；其余名字只能保持 `undetermined`。
pub const RECOMPUTABLE_RELATIONS: [&str; 1] = ["equal_within_tolerance"];

open_enum! {
    /// 关系结论。分维状态，不与执行状态混写。
    pub enum ComparisonOutcome {
        /// 有证明定位符且差值为零。
        ExactEquivalent => "exact_equivalent",
        /// 预注册的统计检验支持等价（需要 reference + uncertainty + 检验规则）。
        EmpiricalEquivalenceSupported => "empirical_equivalence_supported",
        /// 差值在声明容差内；不声称等价。
        ApproximateWithinTolerance => "approximate_within_tolerance",
        /// 已发现超出容差的差异。
        EquivalenceRejected => "equivalence_rejected",
        /// 预注册检验证明不等价。
        NonEquivalent => "non_equivalent",
        /// 两侧身份不允许这次比较。
        Incomparable => "incomparable",
        /// 事实不足：缺值、缺容差或关系不可复算。
        Undetermined => "undetermined",
    }
}

open_enum! {
    /// 候选 transport 的状态；只针对指定的那条候选映射，不是全局结论。
    pub enum TransportCandidateStatus {
        /// 这次比较不需要 transport（共同行为观测）。
        NotRequired => "not_required",
        /// 需要但没有尝试。
        NotAttempted => "not_attempted",
        /// 提出了候选映射。
        Proposed => "proposed",
        /// 候选映射被接受。
        Accepted => "accepted",
        /// 候选映射被拒绝；只说明这一条失败。
        Rejected => "rejected",
        /// 有候选但事实不足以判定。
        Undetermined => "undetermined",
    }
}

open_enum! {
    /// transport 的验证状态。
    pub enum TransportValidationStatus {
        /// 已通过 held-out 响应验证。
        Validated => "validated",
        /// 验证不通过。
        Invalid => "invalid",
        /// 未验证。
        Unvalidated => "unvalidated",
        /// 这次比较不涉及 transport。
        NotApplicable => "not_applicable",
    }
}

/// 观测口径（`measurement_context`）的出处。
///
/// **为什么必须在类型上区分**：口径字段一致只说明「两侧写了一样的话」。
/// 上游测量产物写下的口径是**见证**（worker 在取量当时记录的事实）；
/// 调用方手填的口径只是**声明**——它能暴露冲突（两侧声明不同当然不可比），
/// 但不能证明两侧的观测条件真的相同。把声明当见证，等于让一份手写 JSON
/// 替测量执行器作证。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ContextOrigin {
    /// 上游测量产物记录：worker bundle 的口径，或由 bundle 观测输入派生出的
    /// 计算上下文（lineage 指回具体的 bundle 来源）。
    Witness,
    /// 调用方声明：手填的 `measurement_context`、没有 bundle 来源的输入声明、
    /// 或未经独立复算的外部执行口径。
    Declared,
    /// 未声明出处（历史产物、或不携带观测口径的比较侧）。
    #[default]
    Unknown,
}

impl ContextOrigin {
    /// wire 上的字符串（与 serde 重命名一致）。
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Witness => "witness",
            Self::Declared => "declared",
            Self::Unknown => "unknown",
        }
    }

    /// 是否能作为「两侧口径一致」的证据。
    pub fn is_witness(&self) -> bool {
        matches!(self, Self::Witness)
    }

    /// 这一侧为什么不能当见证；能当见证时返回 `None`。
    pub fn not_witness_note(&self, side: &str) -> Option<String> {
        if self.is_witness() {
            return None;
        }
        Some(format!(
            "{side}.measurement_context 的出处是 `{}`，不是上游测量见证；声明一致不能证明观测条件相同",
            self.as_str()
        ))
    }
}

/// 被声明的关系：关系名、领域、容差与证据定位符。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RelationRef {
    /// 关系名；开放词表，`RECOMPUTABLE_RELATIONS` 之外 Atlas 不复算。
    pub relation: String,
    /// 关系成立的领域（文本集、位置集、层集、α 区间……）。
    pub domain: String,
    /// 容差；由调用方给出，Atlas 不预置。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    /// 自反 / 对称 / 传递证据或检验规则的定位符。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proof: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 比较的一侧。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComparisonOperand {
    /// 来源产物定位符。
    pub artifact: String,
    /// 被引用的输出 id。
    pub output: String,
    /// 该读数的完整身份；比较是否合法由它决定。
    pub identity: ValueIdentity,
    /// 身份见证：把包内引用名解析成全局可对比的摘要定位符，
    /// 如 `{"model": "sha256:…"}`。
    ///
    /// 同一份产物里 id 天然指向同一对象，可以省略；跨产物比较时，**两侧同名的引用**
    /// 必须有见证且必须一致——否则两份各自写 `M` 的产物会被当成同一个模型。
    /// 只给发生撞名的引用即可，跨实现比较仍可共享 `corpus` / `task`。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub witnesses: BTreeMap<String, String>,
    /// 直接观测的开放口径维度。字段缺失或 null 代表缺少事实，不代表相等；
    /// 只有来源能够提供这些身份时才填写，历史产物可不带。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement_context: Option<Map<String, Value>>,
    /// `measurement_context` 的出处。**声明级口径不能顶替上游见证**：
    /// 两侧口径字段全部一致时，只要有一侧不是 [`ContextOrigin::Witness`]，
    /// 比较就只能停在 `undetermined`（见 [`verdict`]）。
    #[serde(default)]
    pub context_origin: ContextOrigin,
    /// 标量读数；缺值表示这一侧还没产出可比的数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
}

/// 比较产物的溯源。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ComparisonProvenance {
    /// 产生这条比较的入口。
    pub produced_by: String,
    /// 完整参数向量；必须足以重新执行比较。
    #[serde(default)]
    pub argv: Vec<String>,
    /// 生成时间（Unix 秒）；不写就是不声称。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_at_unix: Option<u64>,
    /// 自由补充；可放等价的完整 replay provenance。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一次比较。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Comparison {
    /// Schema 标识。
    #[serde(default = "default_schema")]
    pub schema: String,
    /// 由输入与口径决定的内容标识。
    pub id: String,
    /// 这次实际尝试的运算或干预。
    pub attempted_operation: String,
    /// 左侧。
    pub left: ComparisonOperand,
    /// 右侧。
    pub right: ComparisonOperand,
    /// 声明的关系。
    pub relation: RelationRef,
    /// 比较本身有没有跑成（与关系结论分维）。
    pub execution_status: BackendStatus,
    /// 结果载荷形态。
    #[serde(default = "crate::value::default_kind")]
    pub payload_kind: ValueKind,
    /// 绝对差；`incomparable` 必须为空。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub difference: Option<f64>,
    /// 相对差（除以两侧绝对值的较大者）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_difference: Option<f64>,
    /// 关系结论。
    pub relation_outcome: ComparisonOutcome,
    /// 候选 transport 状态。
    pub transport_candidate: TransportCandidateStatus,
    /// transport 验证状态。
    pub transport_validation: TransportValidationStatus,
    /// 为什么不是更弱的结论。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 参照。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference>,
    /// 不确定度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
    /// 这次比较没有解释掉的部分。前若干条由 [`verdict`] 产生（缺什么事实、哪个维度挡住
    /// 了结论）；生产端**可以追加**自己声明的缺口——例如拒绝把候选映射升级成已验证时，
    /// 必须写清楚为什么不升级。追加的条目同样不能是空话。
    #[serde(default)]
    pub unexplained: Vec<String>,
    /// 溯源。
    pub provenance: ComparisonProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

fn default_schema() -> String {
    SCHEMA_COMPARISON.to_string()
}

/// [`verdict`] 的返回值：结论 + 可复算的差值 + 未解释部分。
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    /// 关系结论。
    pub outcome: ComparisonOutcome,
    /// 结论理由；`approximate_within_tolerance` 等成立时为空。
    pub reason: Option<String>,
    /// 绝对差。
    pub difference: Option<f64>,
    /// 相对差。
    pub relative_difference: Option<f64>,
    /// 未被解释的缺口。
    pub unexplained: Vec<String>,
}

fn incomparable_reason(facets: &[&'static str]) -> String {
    format!(
        "两侧身份不一致（{}）；这次比较不可比，Atlas 不静默相减",
        facets.join(" / ")
    )
}

/// 参与引用撞名判定的身份维度；与 [`ValueIdentity::reference`] 的名字一致。
pub const REFERENCE_FACETS: [&str; 6] = ["model", "corpus", "condition", "variable", "task", "frame"];

/// 跨产物比较时，两侧**同名**的包内引用必须有相同见证。
///
/// 同一份产物里 `M` 天然指向同一对象；两份产物各写 `M` 则只是撞名。
/// 缺见证是事实不足；见证值冲突是身份冲突。两者都必须在数值比较前拦住。
fn witness_issues(left: &ComparisonOperand, right: &ComparisonOperand) -> (Vec<String>, Vec<String>) {
    if left.artifact == right.artifact {
        return (Vec::new(), Vec::new());
    }
    let mut gaps = Vec::new();
    let mut conflicts = Vec::new();
    for facet in REFERENCE_FACETS {
        let (Some(locator), Some(other)) = (
            left.identity.reference(facet),
            right.identity.reference(facet),
        ) else {
            continue;
        };
        if locator != other {
            continue;
        }
        match (left.witnesses.get(facet), right.witnesses.get(facet)) {
            (Some(a), Some(b)) if a == b && left.artifact != right.artifact => {}
            (Some(a), Some(b)) if a == b => gaps.push(format!(
                "{facet} 的两侧来自同一产物；相同见证值只是回显，不能证明独立身份核验"
            )),
            (Some(a), Some(b)) => conflicts.push(format!(
                "{facet} 两侧都写作 `{locator}`，但身份见证不同（左 `{a}` / 右 `{b}`）"
            )),
            _ => gaps.push(format!(
                "{facet} 两侧都写作 `{locator}`，但缺少一侧的身份见证；同名引用不能当成同一个对象"
            )),
        }
    }
    (gaps, conflicts)
}

/// 见证只能解析这一侧真的声明过的引用；指向不存在的引用是误用，不是缺口。
fn stray_witnesses(operand: &ComparisonOperand) -> Vec<String> {
    operand
        .witnesses
        .keys()
        .filter(|name| operand.identity.reference(name).is_none())
        .map(|name| {
            format!(
                "见证 `{name}` 在 {} 里没有对应的引用；见证只能给出这一侧声明过的维度",
                operand.artifact
            )
        })
        .collect()
}

/// Null nested in a structured facet still means unknown, not equality.
fn contains_unknown(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Array(items) => items.iter().any(contains_unknown),
        Value::Object(items) => items.values().any(contains_unknown),
        _ => false,
    }
}

/// 由两侧与声明的关系推出结论——生产端与闸门共用这一个实现。
pub fn verdict(
    left: &ComparisonOperand,
    right: &ComparisonOperand,
    relation: &RelationRef,
) -> Verdict {
    let facets = left.identity.comparable_with(&right.identity);
    if !facets.is_empty() {
        return Verdict {
            outcome: ComparisonOutcome::Incomparable,
            reason: Some(incomparable_reason(&facets)),
            difference: None,
            relative_difference: None,
            unexplained: facets
                .iter()
                .map(|facet| format!("{facet} 两侧不同，需先显式条件化或归一化"))
                .collect(),
        };
    }
    // The caller can explicitly name context dimensions being varied. A
    // declared contrast still requires both observed values to be known.
    let varying: std::collections::BTreeSet<String> = match relation.meta.get("vary_context") {
        None => Default::default(),
        Some(Value::Array(items)) if items.iter().all(|v| v.as_str().is_some_and(|s| !s.trim().is_empty())) =>
            items.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        Some(_) => return Verdict {
            outcome: ComparisonOutcome::Undetermined,
            reason: Some("vary_context 必须是非空名称组成的数组".into()),
            difference: None, relative_difference: None,
            unexplained: vec!["修正关系的 vary_context 声明".into()],
        },
    };
    if left.measurement_context.is_some() || right.measurement_context.is_some() || !varying.is_empty() {
        let empty = Map::new();
        let a = left.measurement_context.as_ref().unwrap_or(&empty);
        let b = right.measurement_context.as_ref().unwrap_or(&empty);
        let keys: std::collections::BTreeSet<String> = a.keys().chain(b.keys()).chain(varying.iter()).cloned().collect();
        let mut missing = Vec::new();
        let mut different = Vec::new();
        if keys.is_empty() { missing.push("measurement_context".to_string()); }
        for key in keys {
            match (a.get(&key), b.get(&key)) {
                (Some(x), Some(y)) if !contains_unknown(x) && !contains_unknown(y) => {
                    if x != y && !varying.contains(&key) { different.push(key); }
                }
                _ => missing.push(key),
            }
        }
        if !different.is_empty() {
            return Verdict {
                outcome: ComparisonOutcome::Incomparable,
                reason: Some(format!("测量口径不同（{}）；不能静默相减", different.join(" / "))),
                difference: None, relative_difference: None,
                unexplained: different.into_iter().map(|key| format!("{key} 两侧不同，需明确条件化或选择其他关系")).collect(),
            };
        }
        if !missing.is_empty() {
            return Verdict {
                outcome: ComparisonOutcome::Undetermined,
                reason: Some(format!("测量口径缺少事实（{}）", missing.join(" / "))),
                difference: None, relative_difference: None,
                unexplained: missing.into_iter().map(|key| format!("{key} 至少一侧未知")).collect(),
            };
        }
        // 字段全部一致还不够：声明级口径不能证明两侧观测条件相同。
        // 手填的 measurement_context 到这里必须停下，不能凭「写得一样」相减。
        let not_witness: Vec<String> = [
            left.context_origin.not_witness_note("left"),
            right.context_origin.not_witness_note("right"),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !not_witness.is_empty() {
            return Verdict {
                outcome: ComparisonOutcome::Undetermined,
                reason: Some(
                    "测量口径不是上游见证（至少一侧是调用方声明或未声明出处）；\
                     声明一致不能证明观测条件相同"
                        .to_string(),
                ),
                difference: None, relative_difference: None,
                unexplained: not_witness,
            };
        }
    }
    let (gaps, conflicts) = witness_issues(left, right);
    if !conflicts.is_empty() {
        return Verdict {
            outcome: ComparisonOutcome::Incomparable,
            reason: Some("跨产物身份见证冲突；不能把不同对象的数值相减".to_string()),
            difference: None,
            relative_difference: None,
            unexplained: conflicts,
        };
    }
    if !gaps.is_empty() {
        return Verdict {
            outcome: ComparisonOutcome::Undetermined,
            reason: Some("跨产物比较缺少身份见证；同名引用不能当成同一个对象".to_string()),
            difference: None,
            relative_difference: None,
            unexplained: gaps,
        };
    }
    if !RECOMPUTABLE_RELATIONS.contains(&relation.relation.as_str()) {
        return Verdict {
            outcome: ComparisonOutcome::Undetermined,
            reason: Some(format!(
                "Atlas 不认识关系 `{}`，无法复算；请由声明该关系的一方给出检验规则与证据",
                relation.relation
            )),
            difference: None,
            relative_difference: None,
            unexplained: vec![format!(
                "关系 `{}` 不在可复算集合内（当前只有 {}）",
                relation.relation,
                RECOMPUTABLE_RELATIONS.join(" / ")
            )],
        };
    }
    let (Some(left_value), Some(right_value)) = (left.value, right.value) else {
        return Verdict {
            outcome: ComparisonOutcome::Undetermined,
            reason: Some("至少一侧没有标量读数；缺值不是零，不能猜".to_string()),
            difference: None,
            relative_difference: None,
            unexplained: vec![
                "left.value".to_string(),
                "right.value".to_string(),
            ],
        };
    };
    let difference = (left_value - right_value).abs();
    let scale = left_value.abs().max(right_value.abs());
    let relative_difference = (scale > 0.0).then_some(difference / scale);
    let Some(tolerance) = relation.tolerance else {
        return Verdict {
            outcome: ComparisonOutcome::Undetermined,
            reason: Some(
                "`equal_within_tolerance` 需要显式 tolerance；Atlas 不预置容差".to_string(),
            ),
            difference: Some(difference),
            relative_difference,
            unexplained: vec!["tolerance".to_string()],
        };
    };
    if difference == 0.0 && relation.proof.is_some() {
        return Verdict {
            outcome: ComparisonOutcome::ExactEquivalent,
            reason: None,
            difference: Some(difference),
            relative_difference,
            unexplained: Vec::new(),
        };
    }
    if difference <= tolerance {
        return Verdict {
            outcome: ComparisonOutcome::ApproximateWithinTolerance,
            reason: None,
            difference: Some(difference),
            relative_difference,
            unexplained: Vec::new(),
        };
    }
    Verdict {
        outcome: ComparisonOutcome::EquivalenceRejected,
        reason: Some(format!(
            "绝对差 {difference:.12} 超过声明容差 {tolerance:.12}"
        )),
        difference: Some(difference),
        relative_difference,
        unexplained: Vec::new(),
    }
}

mod comparison;

fn same(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => (left - right).abs() <= 1e-12,
        (None, None) => true,
        _ => false,
    }
}

/// 便于 CLI 组装：把身份里没说的维度保持 `None`，不补默认值。
#[allow(clippy::too_many_arguments)] // Each argument represents a separate identity facet.
pub fn identity_of(
    quantity: String,
    pathway: String,
    scope: Scope,
    unit: Unit,
    estimator: String,
    model: Option<String>,
    corpus: Option<String>,
    condition: Option<String>,
    variable: Option<String>,
    task: Option<String>,
    frame: Option<String>,
) -> ValueIdentity {
    ValueIdentity {
        quantity: Some(quantity),
        pathway,
        scope,
        unit,
        estimator,
        model,
        corpus,
        condition,
        variable,
        task,
        frame,
    }
}

#[cfg(test)]
mod tests;
