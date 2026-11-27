//! 访问层级 / 能力类型演算（LP3 研究线接入）。
//!
//! 把「访问层级 L0–L5」升成类型：层级 → 可答性（哪些 schema 可产）、层级 → capability 面名。
//!
//! # 层级开放（G1）
//!
//! 层级名是 `String`，不是闭合枚举。`L0`..`L5` 只是约定；任何声明值都接受，未知层级
//! ⇒ `undetermined`。层级强度关系由调用方声明的 [`AccessLevelDecl::implies`] 数据给出，
//! 本模块不预设任何拓扑。
//!
//! # 零模型、零 payload
//!
//! 本模块不读 payload、不加载模型、不执行前向/反向。「哪些 schema 可产」由调用方按层级
//! 声明；本模块只做类型演算与四态诚实协议。
//!
//! # 四态诚实协议（G3）
//!
//! 层级未声明 / 不可用 / 未确定 ⇒ `undetermined`（不默认可用）；目标量声明
//! `unidentifiable` ⇒ `undetermined`（定义保留）；缺界 ⇒ `undetermined`（不补 0）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

use crate::{SCHEMA_ACCESS_LEVEL, SCHEMA_ACCESS_LEVEL_REPORT};

/// 一个访问层级的声明（全部是数据，开放词表）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccessLevelDecl {
    /// 开放层级名（`L0`..`L5` 约定，任何声明值都接受）。
    pub level: String,
    /// 开放 capability 面名（declaration / weights / activations / io_generation /
    /// gradients / training / state / native_interface / any）。
    pub surface: String,
    /// 开放状态；`available` / `ready` / `ok` 算可用，其余不可用。
    pub status: String,
    /// 该层级可产的 schema kind 清单（开放；由调用方声明）。
    #[serde(default)]
    pub producible_schemas: Vec<String>,
    /// 该层级能支持的证据等级名单。
    #[serde(default)]
    pub evidence_grades: Vec<String>,
    /// 该层级隐含的更低层级（数据驱动，开放）；如 L3 隐含 L0/L1/L2。
    #[serde(default)]
    pub implies: Vec<String>,
    /// 声明者（adapter/backend id）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// 成本声明；未知不补 0。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
}

/// 一个目标量：问题要求 Atlas 能回答的量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccessLevelTarget {
    /// 开放量名。
    pub quantity: String,
    /// 需要的最低访问层级。
    pub required_level: String,
    /// 该量需要的 schema kind 清单；空 = 未声明 schema 需求。
    #[serde(default)]
    pub required_schemas: Vec<String>,
    /// 是否需要触达模型；`None` = 未声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requires_model_access: Option<bool>,
    /// identifiable / unidentifiable / unknown；unidentifiable ⇒ undetermined。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identifiability: Option<String>,
}

/// 访问层级声明请求（`atlas.access_level_contract/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccessLevelRequest {
    /// 产物 schema 标识。
    pub schema: String,
    /// 请求 id。
    pub id: String,
    /// 声明的访问层级清单。
    #[serde(default)]
    pub levels: Vec<AccessLevelDecl>,
    /// 目标量清单。
    #[serde(default)]
    pub targets: Vec<AccessLevelTarget>,
    /// 默认要求证据等级。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_evidence: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl AccessLevelRequest {
    /// 用 canonical kind 建一份空请求。
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            schema: SCHEMA_ACCESS_LEVEL.into(),
            id: id.into(),
            levels: Vec::new(),
            targets: Vec::new(),
            required_evidence: None,
            meta: Map::new(),
        }
    }
}

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AccessLevelError {
    /// 必需输入缺失。
    Missing(String),
    /// 前提不成立 / 不可判定（缺界不补 0）。
    Undetermined(String),
    /// 需要 adapter/backend 才能实测。
    NeedsBackend(String),
}

impl AccessLevelError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        AccessLevelError::Missing(reason.into())
    }
    /// 不可判定。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        AccessLevelError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        AccessLevelError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            AccessLevelError::Missing(reason)
            | AccessLevelError::Undetermined(reason)
            | AccessLevelError::NeedsBackend(reason) => reason,
        }
    }
}

/// 演算缺口：缺什么、补什么。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccessLevelGap {
    /// `undeclared_level` / `missing_surface` / `schema_not_producible` / `unidentifiable`。
    pub kind: String,
    /// 具体位置或名称。
    pub edge: String,
    /// 说明。
    pub detail: String,
    /// 解锁条件。
    pub unlock: String,
}

/// 单层级的可答性结论。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LevelVerdict {
    /// 层级名（原样回显）。
    pub level: String,
    /// capability 面名（层级 → 面名）。
    pub surface: String,
    /// 归一化后的状态（`available` → `ready`）。
    pub status: String,
    /// 是否可用。
    pub usable: bool,
    /// 该层级实际可产的 schema；不可用时为空。
    #[serde(default)]
    pub producible_schemas: Vec<String>,
    /// 声明了但因不可用而阻塞的 schema。
    #[serde(default)]
    pub blocked_schemas: Vec<String>,
    /// 该层级能达到的最高证据等级；无则 `none`。
    pub evidence_ceiling: String,
    /// 该层级隐含的更低层级（回显）。
    #[serde(default)]
    pub implies: Vec<String>,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<AccessLevelGap>,
}

/// 单目标量的可答性结论。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TargetVerdict {
    /// 量名（原样回显）。
    pub quantity: String,
    /// 需要的最低访问层级。
    pub required_level: String,
    /// `answerable` / `partial` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 实际可产的 schema。
    #[serde(default)]
    pub producible_schemas: Vec<String>,
    /// 证据天花板。
    pub evidence_ceiling: String,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<AccessLevelGap>,
    /// 人话解释。
    pub explanation: String,
}

/// `atlas.capability_request/1` 片段（结构兼容；真实 verdict 属 capability.negotiate）。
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
    /// 归一化后的状态。
    pub status: String,
    /// 声明者。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// 证据等级名单。
    #[serde(default)]
    pub evidence_grades: Vec<String>,
}

/// 访问层级演算报告（`atlas.access_level_report/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AccessLevelReport {
    /// 产物 schema 标识。
    pub schema: String,
    /// 报告 id。
    pub id: String,
    /// 整体状态。
    pub status: String,
    /// 逐层级结论。
    #[serde(default)]
    pub levels: Vec<LevelVerdict>,
    /// 逐目标量结论。
    #[serde(default)]
    pub targets: Vec<TargetVerdict>,
    /// 喂给 `capability.negotiate` 的片段。
    pub capability_request: CapabilityRequestFragment,
    /// 本产物不主张什么。
    #[serde(default)]
    pub non_authorities: Vec<String>,
    /// 来源。
    pub provenance: Value,
}

/// 状态归一化：LP1 的 `available` → capability 的 `ready`。
pub fn normalize_status(status: &str) -> String {
    match status {
        "available" => "ready".into(),
        other => other.into(),
    }
}

fn is_usable(status: &str) -> bool {
    status == "ready" || status == "ok"
}

/// 层级 → 可答性：可产 schema = 声明的可产 schema（仅当层级可用），否则为空。
fn level_verdict(decl: &AccessLevelDecl) -> LevelVerdict {
    let status = normalize_status(&decl.status);
    let usable = is_usable(&status);
    let producible_schemas = if usable {
        decl.producible_schemas.clone()
    } else {
        Vec::new()
    };
    let blocked_schemas = if usable {
        Vec::new()
    } else {
        decl.producible_schemas.clone()
    };
    let evidence_ceiling = decl
        .evidence_grades
        .first()
        .cloned()
        .unwrap_or_else(|| "none".into());
    let gaps = if usable {
        Vec::new()
    } else {
        vec![AccessLevelGap {
            kind: "missing_surface".into(),
            edge: format!("surface:{}({})", decl.level, decl.status),
            detail: "access level declared but not usable; its schemas are not producible".into(),
            unlock: format!(
                "provide adapter exposing {} with status ready/ok",
                decl.level
            ),
        }]
    };
    LevelVerdict {
        level: decl.level.clone(),
        surface: decl.surface.clone(),
        status,
        usable,
        producible_schemas,
        blocked_schemas,
        evidence_ceiling,
        implies: decl.implies.clone(),
        gaps,
    }
}

fn gap(kind: &str, edge: String, detail: String, unlock: String) -> AccessLevelGap {
    AccessLevelGap {
        kind: kind.into(),
        edge,
        detail,
        unlock,
    }
}

/// 满足 `required_level` 的层级：本身可用，或隐含它的更强层级可用。
fn satisfying_levels<'a>(
    required_level: &str,
    levels: &'a [AccessLevelDecl],
    verdicts: &'a [LevelVerdict],
) -> Vec<&'a LevelVerdict> {
    let by_level: BTreeMap<&str, &LevelVerdict> =
        verdicts.iter().map(|v| (v.level.as_str(), v)).collect();
    levels
        .iter()
        .filter(|decl| {
            decl.level == required_level
                || decl
                    .implies
                    .iter()
                    .any(|implied| implied == required_level)
        })
        .filter_map(|decl| by_level.get(decl.level.as_str()).copied())
        .filter(|verdict| verdict.usable)
        .collect()
}

/// 目标量 → 可答性。
fn target_verdict(
    target: &AccessLevelTarget,
    levels: &[AccessLevelDecl],
    verdicts: &[LevelVerdict],
) -> TargetVerdict {
    if target.identifiability.as_deref() == Some("unidentifiable") {
        return TargetVerdict {
            quantity: target.quantity.clone(),
            required_level: target.required_level.clone(),
            status: "undetermined".into(),
            producible_schemas: Vec::new(),
            evidence_ceiling: "none".into(),
            gaps: vec![gap(
                "unidentifiable",
                format!("quantity:{}", target.quantity),
                "declared unidentifiable; definition retained".into(),
                "none (definition retained)".into(),
            )],
            explanation: "量本身被声明为不可识别；这不是缺后端".into(),
        };
    }
    if target.requires_model_access == Some(false) {
        return TargetVerdict {
            quantity: target.quantity.clone(),
            required_level: target.required_level.clone(),
            status: "answerable".into(),
            producible_schemas: target.required_schemas.clone(),
            evidence_ceiling: "L0_arithmetic".into(),
            gaps: Vec::new(),
            explanation: "明确声明不触达模型（纯算术）".into(),
        };
    }
    let satisfying = satisfying_levels(&target.required_level, levels, verdicts);
    if satisfying.is_empty() {
        // 区分：层级完全未声明 vs 声明了但不可用。
        let declared = levels.iter().any(|decl| decl.level == target.required_level);
        let gaps = if declared {
            vec![gap(
                "missing_surface",
                format!("surface:{}({})", target.required_level, target.required_level),
                "required access level is declared but not usable".into(),
                format!("provide adapter exposing {} with status ready/ok", target.required_level),
            )]
        } else {
            vec![gap(
                "undeclared_level",
                format!("surface:{}", target.required_level),
                "access level not declared (not assumed available)".into(),
                format!("declare access level {}", target.required_level),
            )]
        };
        return TargetVerdict {
            quantity: target.quantity.clone(),
            required_level: target.required_level.clone(),
            status: "undetermined".into(),
            producible_schemas: Vec::new(),
            evidence_ceiling: "none".into(),
            gaps,
            explanation: "所需访问层级未声明或不可用；不猜测".into(),
        };
    }
    // 合并所有满足层级的可产 schema 与证据等级。
    let mut producible: Vec<String> = Vec::new();
    let mut ceiling = String::new();
    for verdict in &satisfying {
        for schema in &verdict.producible_schemas {
            if !producible.contains(schema) {
                producible.push(schema.clone());
            }
        }
        if verdict.evidence_ceiling != "none" {
            ceiling = verdict.evidence_ceiling.clone();
        }
    }
    if target.required_schemas.is_empty() {
        return TargetVerdict {
            quantity: target.quantity.clone(),
            required_level: target.required_level.clone(),
            status: "answerable".into(),
            producible_schemas: producible,
            evidence_ceiling: if ceiling.is_empty() { "none".into() } else { ceiling },
            gaps: Vec::new(),
            explanation: format!(
                "访问层级 {} 可用；未声明具体 schema 需求",
                target.required_level
            ),
        };
    }
    let missing: Vec<String> = target
        .required_schemas
        .iter()
        .filter(|schema| !producible.contains(schema))
        .cloned()
        .collect();
    if missing.is_empty() {
        return TargetVerdict {
            quantity: target.quantity.clone(),
            required_level: target.required_level.clone(),
            status: "answerable".into(),
            producible_schemas: target.required_schemas.clone(),
            evidence_ceiling: if ceiling.is_empty() { "none".into() } else { ceiling },
            gaps: Vec::new(),
            explanation: format!(
                "访问层级 {} 可用，且需要的 schema 都可产",
                target.required_level
            ),
        };
    }
    let status = if missing.len() == target.required_schemas.len() {
        "undetermined"
    } else {
        "partial"
    };
    TargetVerdict {
        quantity: target.quantity.clone(),
        required_level: target.required_level.clone(),
        status: status.into(),
        producible_schemas: target
            .required_schemas
            .iter()
            .filter(|schema| !missing.contains(schema))
            .cloned()
            .collect(),
        evidence_ceiling: if ceiling.is_empty() { "none".into() } else { ceiling },
        gaps: vec![gap(
            "schema_not_producible",
            format!("quantity:{}", target.quantity),
            format!(
                "access level {} is usable but cannot produce {:?}",
                target.required_level, missing
            ),
            format!(
                "declare the missing schema kinds as producible at {}",
                target.required_level
            ),
        )],
        explanation: format!(
            "访问层级 {} 只能部分可答：缺 {:?}",
            target.required_level, missing
        ),
    }
}

/// 产出 `atlas.capability_request/1` 片段（status 在边界归一化）。
fn to_capability_request(
    request: &AccessLevelRequest,
    verdicts: &[LevelVerdict],
) -> CapabilityRequestFragment {
    CapabilityRequestFragment {
        schema: "atlas.capability_request/1".into(),
        id: format!("{}.negotiate", request.id),
        question: Some("which target quantities are answerable at which access level?".into()),
        targets: request
            .targets
            .iter()
            .map(|target| FragmentTarget {
                quantity: target.quantity.clone(),
                required_surfaces: vec![target.required_level.clone()],
                requires_model_access: target.requires_model_access,
                identifiability: target.identifiability.clone(),
            })
            .collect(),
        surfaces: request
            .levels
            .iter()
            .map(|decl| FragmentSurface {
                surface: decl.surface.clone(),
                status: normalize_status(&decl.status),
                origin: decl.origin.clone(),
                evidence_grades: decl.evidence_grades.clone(),
            })
            .collect(),
        meta: {
            let mut meta = Map::new();
            meta.insert(
                "note".into(),
                Value::String(
                    "emitted by LP3 access-level calculus; verdict computed by capability.negotiate"
                        .into(),
                ),
            );
            meta.insert(
                "lp3_level_verdicts".into(),
                serde_json::to_value(verdicts).unwrap_or(Value::Null),
            );
            meta
        },
    }
}

fn overall(targets: &[TargetVerdict]) -> String {
    if targets.is_empty() {
        return "undetermined".into();
    }
    let all_answerable = targets.iter().all(|t| t.status == "answerable");
    let all_undetermined = targets.iter().all(|t| t.status == "undetermined");
    if all_answerable {
        "answerable".into()
    } else if all_undetermined {
        "undetermined".into()
    } else {
        "partial".into()
    }
}

/// 访问层级类型演算：层级 → 可答性 + capability 面名。
pub fn evaluate_access_levels(request: &AccessLevelRequest) -> AccessLevelReport {
    let levels: Vec<LevelVerdict> = request.levels.iter().map(level_verdict).collect();
    let targets: Vec<TargetVerdict> = request
        .targets
        .iter()
        .map(|target| target_verdict(target, &request.levels, &levels))
        .collect();
    let capability_request = to_capability_request(request, &levels);
    let status = overall(&targets);
    AccessLevelReport {
        schema: SCHEMA_ACCESS_LEVEL_REPORT.into(),
        id: format!("{}.access_level", request.id),
        status,
        levels,
        targets,
        capability_request,
        non_authorities: vec![
            "model execution".into(),
            "loading tensor payloads".into(),
            "inventing access levels or producible schemas the caller did not declare".into(),
            "replacing capability.negotiate; this report only feeds it".into(),
        ],
        provenance: json!({
            "estimator": "access_level.answerable",
            "source": "declared_access_levels",
            "synthetic_only": true,
            "zero_model": true,
            "note": "层级开放（String）；层级强度由声明的 implies 数据给出，不预设拓扑",
        }),
    }
}
