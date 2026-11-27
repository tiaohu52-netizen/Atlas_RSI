//! 按声明的量、范围与证据检查一个模型能否替代另一个。
//!
//! 证明「虚构族可替代真实模型」不是全局断言，而是**逐量**的四条判据：
//! 1. **独立真值**：该量有种植真值指针，且容差来源独立于测量（公式 / 浮点界 / 声明字段）；
//! 2. **单轴孪生指纹生效**：支配该量的轴在 [`crate::axis_twins`] 意义下 realized（指纹不同）；
//! 3. **真实锚点留出对账**：真实模型的留出锚点测量与期望在容差内对账（不是种植拟合本身）；
//! 4. **适用域显式**：该量的适用域被显式声明。
//!
//! 判定守宪法：**域内 recovered，域外 undetermined，不外推**。每条判据三态
//! （Pass / Refuted / Missing）：缺证据 ⇒ `undetermined`（不补 0、不猜），证据被反驳 ⇒
//! `refuted`，四条全过且域内 ⇒ `recovered`。判定由 [`substitution_verdict`] 从判据重算，
//! 计数由 [`substitution_counts`] 从逐行重算（[`substitution_violations`] 强制），手改即违例。
//!
//! 本 crate 只算证书，不加载模型、不执行前向；锚点测量属于 Atlas session 产物。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::report::{STATUS_RECOVERED, STATUS_REFUTED, STATUS_UNDETERMINED};

/// schema id。
pub const SCHEMA_SUBSTITUTION_CERTIFICATE: &str = "atlas.substitution_certificate/1";

/// 替代性证书请求 schema id（装配端口契约；请求体即 [`SubstitutionRequest`]）。
pub const SCHEMA_SUBSTITUTION_REQUEST: &str = "atlas.substitution_request/1";

/// 一个量的替代性判据证据 + 重算判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubstitutionRow {
    /// 量的名字（与种植真值 / 回收报告一致）。
    pub quantity: String,
    /// 位置（张量名 / 模块名）。
    pub location: String,
    /// 判据 1：独立真值指针（`<truth_path>#/<row>`；缺 = 没有真值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truth_ref: Option<String>,
    /// 判据 1：容差来源（独立于测量；缺 = 真值无独立根据）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance_source: Option<String>,
    /// 判据 2：支配该量的轴名（缺 = 未声明轴）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<String>,
    /// 判据 2：该轴孪生指纹是否生效（来自 axis_twins 重算；缺 = 未测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis_realized: Option<bool>,
    /// 判据 3：真实锚点留出测量值（缺 = 没测到）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_measured: Option<f64>,
    /// 判据 3：真实锚点期望值（缺 = 无参照）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_expected: Option<f64>,
    /// 判据 3：锚点对账容差（缺 / 非正 = 无有效容差）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_tolerance: Option<f64>,
    /// 判据 4：显式适用域声明（缺 = 域未声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
    /// 该量是否落在声明域内（域外一律 undetermined，不外推）。
    pub in_domain: bool,
    /// 判定（`recovered` / `refuted` / `undetermined`，由判据重算）。
    pub verdict: String,
    /// 证据出处（session / artifact / 组件调用）。
    pub provenance: String,
}

/// 证书计数（必须与逐行重算一致）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SubstitutionCounts {
    /// 总行数。
    pub rows: usize,
    /// 域内四条全过（可替代）行数。
    pub recovered: usize,
    /// 域内判据被反驳（不可替代）行数。
    pub refuted: usize,
    /// 域外 / 缺证据（未判定）行数。
    pub undetermined: usize,
}

/// `atlas.substitution_certificate/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubstitutionCertificate {
    /// 格式版本。
    pub schema: String,
    /// 生产者脚本。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 虚构族规格摘要（锁定被证明的对象）。
    pub spec_digest: String,
    /// 真实锚点摘要（锁定留出对账的身份）。
    pub anchor_digest: String,
    /// 逐量判据与判定。
    pub rows: Vec<SubstitutionRow>,
    /// 计数。
    pub counts: SubstitutionCounts,
}

/// 替代性证书请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubstitutionRequest {
    /// 生产者脚本。
    pub generator: String,
    /// 生产者版本。
    pub generator_version: String,
    /// 虚构族规格摘要。
    pub spec_digest: String,
    /// 真实锚点摘要。
    pub anchor_digest: String,
    /// 逐量判据证据（verdict 由生产者重算覆盖）。
    pub rows: Vec<SubstitutionRow>,
}

/// 证书错误。
#[derive(Debug, Clone, PartialEq)]
pub enum SubstitutionError {
    /// 输入非法。
    Invalid(String),
}

impl SubstitutionError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            SubstitutionError::Invalid(m) => m,
        }
    }
}

/// 一条判据的三态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Criterion {
    /// 证据齐全且成立。
    Pass,
    /// 证据齐全但被反驳。
    Refuted,
    /// 缺证据（不补 0、不猜）。
    Missing,
}

fn non_empty(value: &Option<String>) -> bool {
    value.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false)
}

/// 判据 1：独立真值（真值指针 + 独立容差来源）。
fn independent_truth(row: &SubstitutionRow) -> Criterion {
    if !non_empty(&row.truth_ref) {
        return Criterion::Missing;
    }
    if non_empty(&row.tolerance_source) {
        Criterion::Pass
    } else {
        Criterion::Refuted
    }
}

/// 判据 2：单轴孪生指纹生效。
fn axis_realized(row: &SubstitutionRow) -> Criterion {
    if !non_empty(&row.axis) {
        return Criterion::Missing;
    }
    match row.axis_realized {
        None => Criterion::Missing,
        Some(false) => Criterion::Refuted,
        Some(true) => Criterion::Pass,
    }
}

/// 判据 3：真实锚点留出对账（三要素容差比较）。
fn anchor_holdout(row: &SubstitutionRow) -> Criterion {
    let (Some(measured), Some(expected), Some(tolerance)) =
        (row.anchor_measured, row.anchor_expected, row.anchor_tolerance)
    else {
        return Criterion::Missing;
    };
    if !measured.is_finite() || !expected.is_finite() || !tolerance.is_finite() || tolerance <= 0.0 {
        return Criterion::Missing;
    }
    if (measured - expected).abs() <= tolerance {
        Criterion::Pass
    } else {
        Criterion::Refuted
    }
}

/// 判据 4：适用域显式。
fn explicit_domain(row: &SubstitutionRow) -> Criterion {
    if non_empty(&row.domain) {
        Criterion::Pass
    } else {
        Criterion::Missing
    }
}

/// 由四条判据 + 域成员关系重算判定：域外 / 缺证据 ⇒ undetermined，被反驳 ⇒ refuted，全过 ⇒ recovered。
pub fn substitution_verdict(row: &SubstitutionRow) -> &'static str {
    if !row.in_domain {
        return STATUS_UNDETERMINED;
    }
    let criteria = [
        independent_truth(row),
        axis_realized(row),
        anchor_holdout(row),
        explicit_domain(row),
    ];
    if criteria.contains(&Criterion::Missing) {
        return STATUS_UNDETERMINED;
    }
    if criteria.contains(&Criterion::Refuted) {
        return STATUS_REFUTED;
    }
    STATUS_RECOVERED
}

/// 逐行重算计数。
pub fn substitution_counts(rows: &[SubstitutionRow]) -> SubstitutionCounts {
    let mut counts = SubstitutionCounts { rows: 0, recovered: 0, refuted: 0, undetermined: 0 };
    for row in rows {
        counts.rows += 1;
        match row.verdict.as_str() {
            STATUS_RECOVERED => counts.recovered += 1,
            STATUS_REFUTED => counts.refuted += 1,
            STATUS_UNDETERMINED => counts.undetermined += 1,
            _ => {}
        }
    }
    counts
}

/// 替代性证书纯生产者：从逐量判据证据重算判定与计数。
pub fn certify_substitution(
    req: &SubstitutionRequest,
) -> Result<SubstitutionCertificate, SubstitutionError> {
    if req.spec_digest.trim().is_empty() {
        return Err(SubstitutionError::Invalid("spec_digest 不能为空（必须锁定虚构族规格）".into()));
    }
    if req.anchor_digest.trim().is_empty() {
        return Err(SubstitutionError::Invalid("anchor_digest 不能为空（必须锁定真实锚点）".into()));
    }
    if req.generator.trim().is_empty() || req.generator_version.trim().is_empty() {
        return Err(SubstitutionError::Invalid("generator / generator_version 不能为空".into()));
    }
    if req.rows.is_empty() {
        return Err(SubstitutionError::Invalid("rows 为空：没有逐量判据就没有替代性证书".into()));
    }
    let mut rows = Vec::with_capacity(req.rows.len());
    for row in &req.rows {
        if row.quantity.trim().is_empty() || row.location.trim().is_empty() {
            return Err(SubstitutionError::Invalid("quantity / location 不能为空".into()));
        }
        if row.provenance.trim().is_empty() {
            return Err(SubstitutionError::Invalid(format!("量 `{}` 缺 provenance", row.quantity)));
        }
        let mut row = row.clone();
        row.verdict = substitution_verdict(&row).into();
        rows.push(row);
    }
    let counts = substitution_counts(&rows);
    Ok(SubstitutionCertificate {
        schema: SCHEMA_SUBSTITUTION_CERTIFICATE.into(),
        generator: req.generator.clone(),
        generator_version: req.generator_version.clone(),
        spec_digest: req.spec_digest.clone(),
        anchor_digest: req.anchor_digest.clone(),
        rows,
        counts,
    })
}

/// 证书违例核（规则 `foundry.substitution_sound`）：判定与计数必须由逐量判据复算。
pub fn substitution_violations(cert: &SubstitutionCertificate) -> Vec<String> {
    let mut out = Vec::new();
    if cert.schema != SCHEMA_SUBSTITUTION_CERTIFICATE {
        out.push(format!(
            "schema 必须是 `{SCHEMA_SUBSTITUTION_CERTIFICATE}`，得到 `{}`",
            cert.schema
        ));
    }
    if cert.spec_digest.trim().is_empty() {
        out.push("spec_digest 不能为空（必须锁定虚构族规格）".into());
    }
    if cert.anchor_digest.trim().is_empty() {
        out.push("anchor_digest 不能为空（必须锁定真实锚点）".into());
    }
    if cert.generator.trim().is_empty() || cert.generator_version.trim().is_empty() {
        out.push("generator / generator_version 不能为空".into());
    }
    if cert.rows.is_empty() {
        out.push("rows 为空：没有逐量判据就没有替代性证书".into());
    }
    let mut seen = std::collections::BTreeSet::new();
    for row in &cert.rows {
        let path = format!("row[{}:{}]", row.quantity, row.location);
        if row.quantity.trim().is_empty() || row.location.trim().is_empty() {
            out.push(format!("{path}: quantity / location 不能为空"));
        } else if !seen.insert((row.quantity.as_str(), row.location.as_str())) {
            out.push(format!("{path}: 量重复"));
        }
        if row.provenance.trim().is_empty() {
            out.push(format!("{path}: provenance 不能为空"));
        }
        let recomputed = substitution_verdict(row);
        if row.verdict != recomputed {
            out.push(format!(
                "{path}: 声明 verdict={} 与判据复算 {recomputed} 不一致（域内 recovered，域外 undetermined，不外推）",
                row.verdict
            ));
        }
    }
    let recomputed = substitution_counts(&cert.rows);
    if cert.counts != recomputed {
        out.push(format!(
            "counts 与逐行重算不一致：声明 {:?}，重算 {:?}",
            cert.counts, recomputed
        ));
    }
    out
}

#[cfg(test)]
mod tests;
