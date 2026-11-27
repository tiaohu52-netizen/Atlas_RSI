//! 记录 Atlas 当前使用的组件、参照和版本。
//!
//! 「模型的模型」方向 applied to Atlas 自身：基座必须能把仪器自身写成可查询、可比较、
//! 可改进的对象，否则「内核自改进」无从谈起。仪器状态由七个面描述——五个内容摘要
//! （catalog / 公式库 / 规则集 / 规律台账 / 组合面）+ 两个版本（核版本 / 构建版本）。
//!
//! 生产者是纯函数 [`compute_instrument_state`]：从声明的仪器面（[`InstrumentFaces`]）
//! 算出七个摘要，不执行模型、不加载工件。面的采集（读 live catalog / 公式 / 规则 / 台账）
//! 由调用方（`selfmeasure.instrument` 的生产者脚本）完成；本核只对声明的面负责。
//!
//! 失效级联：任一 digest 或版本变化 ⇒ 计划缓存 / 闭包见证 / 规律有效性按 digest 重验。
//! [`instrument_delta`] 列出两快照之间变化的面；[`invalidate_instrument`] 是数据驱动的失效重验核：
//! 调用方声明每个工件依赖哪些仪器面（[`ArtifactDependency::requires`]），任一依赖面变化即判该工件
//! 失效（[`InstrumentInvalidation`]）。面→工件的依赖由调用方声明，核不硬编码依赖表。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;

use crate::contract::{canonical, sha256_text};
use crate::proposal::ProposalError;

/// schema id：仪器状态对象。
pub const SCHEMA_INSTRUMENT_STATE: &str = "atlas.instrument_state/1";
/// schema id：仪器面（生产者的输入）。
pub const SCHEMA_INSTRUMENT_FACES: &str = "atlas.instrument_faces/1";

/// `atlas.instrument_state/1` 根对象：仪器的七面自述。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InstrumentState {
    /// 格式版本。
    pub schema: String,
    /// 组件 / operation / 端口面的内容哈希。
    pub catalog_digest: String,
    /// 公式库内容哈希。
    pub formula_digest: String,
    /// check 规则集哈希。
    pub rule_digest: String,
    /// 已批准规律台账哈希。
    pub law_registry_digest: String,
    /// 已批准组合面哈希。
    pub composition_digest: String,
    /// 递归核版本。
    pub kernel_version: String,
    /// 构建版本。
    pub code_version: String,
}

/// `atlas.instrument_faces/1` 根对象：采集到的仪器面（生产者输入）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InstrumentFaces {
    /// 格式版本。
    pub schema: String,
    /// catalog manifest（组件 / operation / 端口面）。
    pub catalog: Value,
    /// 公式库内容（规范声明文本）。
    #[serde(default)]
    pub formulas: Vec<String>,
    /// check 规则 id 集。
    #[serde(default)]
    pub rules: Vec<String>,
    /// 已批准规律台账（id 或摘要）。
    #[serde(default)]
    pub laws: Vec<String>,
    /// 已批准组合 id。
    #[serde(default)]
    pub compositions: Vec<String>,
    /// 递归核版本。
    pub kernel_version: String,
    /// 构建版本。
    pub code_version: String,
}

fn sorted(values: &[String]) -> Vec<String> {
    let mut out = values.to_vec();
    out.sort();
    out.dedup();
    out
}

/// 从声明的仪器面纯函数地算出仪器状态（五个内容摘要 + 两个版本）。
///
/// 摘要与声明顺序无关（向量面排序去重后哈希），因此同一仪器内容永远给同一摘要。
pub fn compute_instrument_state(faces: &InstrumentFaces) -> InstrumentState {
    InstrumentState {
        schema: SCHEMA_INSTRUMENT_STATE.into(),
        catalog_digest: sha256_text(&canonical(&faces.catalog)),
        formula_digest: sha256_text(&canonical(&sorted(&faces.formulas))),
        rule_digest: sha256_text(&canonical(&sorted(&faces.rules))),
        law_registry_digest: sha256_text(&canonical(&sorted(&faces.laws))),
        composition_digest: sha256_text(&canonical(&sorted(&faces.compositions))),
        kernel_version: faces.kernel_version.clone(),
        code_version: faces.code_version.clone(),
    }
}

fn is_digest(value: &str) -> bool {
    value.len() == 71
        && value.starts_with("sha256:")
        && value[7..].chars().all(|ch| ch.is_ascii_hexdigit())
}

/// 仪器状态违例核：五个摘要必须是 sha256，两个版本非空。
pub fn instrument_state_violations(state: &InstrumentState) -> Vec<String> {
    let mut out = Vec::new();
    if state.schema != SCHEMA_INSTRUMENT_STATE {
        out.push(format!(
            "schema 必须是 `{SCHEMA_INSTRUMENT_STATE}`，得到 `{}`",
            state.schema
        ));
    }
    for (name, digest) in [
        ("catalog_digest", &state.catalog_digest),
        ("formula_digest", &state.formula_digest),
        ("rule_digest", &state.rule_digest),
        ("law_registry_digest", &state.law_registry_digest),
        ("composition_digest", &state.composition_digest),
    ] {
        if !is_digest(digest) {
            out.push(format!("{name} 不是 sha256 摘要：`{digest}`"));
        }
    }
    if state.kernel_version.trim().is_empty() {
        out.push("kernel_version 不能为空".into());
    }
    if state.code_version.trim().is_empty() {
        out.push("code_version 不能为空".into());
    }
    out
}

/// 仪器面违例核：版本非空，catalog 面必须声明（不能是 null）。
pub fn instrument_faces_violations(faces: &InstrumentFaces) -> Vec<String> {
    let mut out = Vec::new();
    if faces.schema != SCHEMA_INSTRUMENT_FACES {
        out.push(format!(
            "schema 必须是 `{SCHEMA_INSTRUMENT_FACES}`，得到 `{}`",
            faces.schema
        ));
    }
    if faces.catalog.is_null() {
        out.push("catalog 面不能为 null（仪器至少要声明组件面）".into());
    }
    if faces.kernel_version.trim().is_empty() {
        out.push("kernel_version 不能为空".into());
    }
    if faces.code_version.trim().is_empty() {
        out.push("code_version 不能为空".into());
    }
    out
}

/// 两快照之间变化的面（失效级联的依据）；返回变化的字段名，空 = 仪器未变。
pub fn instrument_delta(before: &InstrumentState, after: &InstrumentState) -> Vec<String> {
    let mut out = Vec::new();
    for (name, a, b) in [
        (
            "catalog_digest",
            &before.catalog_digest,
            &after.catalog_digest,
        ),
        (
            "formula_digest",
            &before.formula_digest,
            &after.formula_digest,
        ),
        ("rule_digest", &before.rule_digest, &after.rule_digest),
        (
            "law_registry_digest",
            &before.law_registry_digest,
            &after.law_registry_digest,
        ),
        (
            "composition_digest",
            &before.composition_digest,
            &after.composition_digest,
        ),
        (
            "kernel_version",
            &before.kernel_version,
            &after.kernel_version,
        ),
        ("code_version", &before.code_version, &after.code_version),
    ] {
        if a != b {
            out.push(name.to_string());
        }
    }
    out
}

/// schema id：仪器失效级联报告（P7 失效重验）。
pub const SCHEMA_INSTRUMENT_INVALIDATION: &str = "atlas.instrument_invalidation/1";
/// schema id：失效级联请求。
pub const SCHEMA_INVALIDATION_REQUEST: &str = "atlas.instrument_invalidation_request/1";

/// 仪器七面名（[`ArtifactDependency::requires`] 必须引用这些；与 [`instrument_delta`] 同口径）。
pub const INSTRUMENT_FACES: [&str; 7] = [
    "catalog_digest",
    "formula_digest",
    "rule_digest",
    "law_registry_digest",
    "composition_digest",
    "kernel_version",
    "code_version",
];

/// 一个工件对仪器面的依赖声明（**数据驱动**：面→工件的依赖由调用方声明，核不硬编码）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArtifactDependency {
    /// 工件 id（计划缓存 / 闭包见证 / 规律有效性记录等）。
    pub id: String,
    /// 工件种类（开放词表，由调用方命名）。
    pub kind: String,
    /// 该工件有效性所依赖的仪器面（[`INSTRUMENT_FACES`] 子集，非空）。
    pub requires: Vec<String>,
}

/// 失效级联请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InvalidationRequest {
    /// 改进前仪器快照。
    pub before: InstrumentState,
    /// 改进后仪器快照。
    pub after: InstrumentState,
    /// 工件依赖声明集。
    pub artifacts: Vec<ArtifactDependency>,
    /// 出处。
    pub provenance: String,
}

/// `atlas.instrument_invalidation/1` 根对象：仪器变化 ⇒ 哪些工件须重验（嵌入输入供独立复算）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InstrumentInvalidation {
    /// 格式版本。
    pub schema: String,
    /// 改进前仪器快照。
    pub before: InstrumentState,
    /// 改进后仪器快照。
    pub after: InstrumentState,
    /// 工件依赖声明集。
    pub artifacts: Vec<ArtifactDependency>,
    /// 变化的仪器面（必须等于 [`instrument_delta`] 复算）。
    pub delta: Vec<String>,
    /// 失效工件 id（任一依赖面变化；排序，必须等于复算）。
    pub invalidated: Vec<String>,
    /// 保留工件 id（依赖面均未变；排序，必须等于复算）。
    pub retained: Vec<String>,
    /// 出处。
    pub provenance: String,
}

/// 输入违例（生产者与规则共用，单一实现）：两快照自洽 + 工件依赖声明合法。
fn invalidation_input_violations(
    before: &InstrumentState,
    after: &InstrumentState,
    artifacts: &[ArtifactDependency],
    provenance: &str,
) -> Vec<String> {
    let mut out = instrument_state_violations(before);
    out.extend(instrument_state_violations(after));
    if provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for artifact in artifacts {
        if artifact.id.trim().is_empty() {
            out.push("artifact id 不能为空".into());
        } else if !seen.insert(artifact.id.as_str()) {
            out.push(format!("artifact `{}` 重复声明", artifact.id));
        }
        if artifact.kind.trim().is_empty() {
            out.push(format!("artifact `{}` kind 不能为空", artifact.id));
        }
        if artifact.requires.is_empty() {
            out.push(format!(
                "artifact `{}` requires 为空：必须声明有效性依赖哪些仪器面",
                artifact.id
            ));
        }
        for face in &artifact.requires {
            if !INSTRUMENT_FACES.contains(&face.as_str()) {
                out.push(format!(
                    "artifact `{}` 依赖未知仪器面 `{face}`",
                    artifact.id
                ));
            }
        }
    }
    out
}

/// 失效级联纯计算：变化面 ⇒ 依赖它的工件失效（数据驱动，不硬编码面→工件表）。
fn compute_invalidation(
    before: &InstrumentState,
    after: &InstrumentState,
    artifacts: &[ArtifactDependency],
) -> (Vec<String>, Vec<String>, Vec<String>) {
    let delta = instrument_delta(before, after);
    let changed: BTreeSet<&str> = delta.iter().map(String::as_str).collect();
    let mut invalidated = Vec::new();
    let mut retained = Vec::new();
    for artifact in artifacts {
        if artifact
            .requires
            .iter()
            .any(|face| changed.contains(face.as_str()))
        {
            invalidated.push(artifact.id.clone());
        } else {
            retained.push(artifact.id.clone());
        }
    }
    invalidated.sort();
    retained.sort();
    (delta, invalidated, retained)
}

/// 失效级联纯生产者：仪器前后快照 + 工件依赖声明 → 失效 / 保留工件集（可独立复算）。
pub fn invalidate_instrument(
    req: InvalidationRequest,
) -> Result<InstrumentInvalidation, ProposalError> {
    let violations =
        invalidation_input_violations(&req.before, &req.after, &req.artifacts, &req.provenance);
    if !violations.is_empty() {
        return Err(ProposalError::Invalid(violations.join("; ")));
    }
    let (delta, invalidated, retained) =
        compute_invalidation(&req.before, &req.after, &req.artifacts);
    let report = InstrumentInvalidation {
        schema: SCHEMA_INSTRUMENT_INVALIDATION.into(),
        before: req.before,
        after: req.after,
        artifacts: req.artifacts,
        delta,
        invalidated,
        retained,
        provenance: req.provenance,
    };
    let violations = instrument_invalidation_violations(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(ProposalError::Invalid(violations.join("; ")))
    }
}

/// 失效级联违例核（规则 `recursion.instrument_invalidation_sound`）：delta / 失效 / 保留必须复算。
pub fn instrument_invalidation_violations(r: &InstrumentInvalidation) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_INSTRUMENT_INVALIDATION {
        out.push(format!(
            "schema 必须是 `{SCHEMA_INSTRUMENT_INVALIDATION}`，得到 `{}`",
            r.schema
        ));
    }
    out.extend(invalidation_input_violations(
        &r.before,
        &r.after,
        &r.artifacts,
        &r.provenance,
    ));
    let (delta, invalidated, retained) = compute_invalidation(&r.before, &r.after, &r.artifacts);
    if r.delta != delta {
        out.push(format!(
            "delta {:?} 与 instrument_delta 复算 {:?} 不一致",
            r.delta, delta
        ));
    }
    if r.invalidated != invalidated {
        out.push(format!(
            "invalidated {:?} 与失效级联复算 {:?} 不一致（任一依赖面变化即失效）",
            r.invalidated, invalidated
        ));
    }
    if r.retained != retained {
        out.push(format!(
            "retained {:?} 与失效级联复算 {:?} 不一致",
            r.retained, retained
        ));
    }
    out
}

#[cfg(test)]
mod tests;
