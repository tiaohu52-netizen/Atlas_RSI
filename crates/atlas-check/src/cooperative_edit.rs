//! Recompute cooperative edit decisions from the recorded model measurements.
//! The forward pass, raw weights and hidden-state acquisition remain Worker evidence.

mod digest;
mod directions;
mod panel;
mod study;

use crate::report::{violation, Rule, Violation};
use atlas_core::cooperative_edit::{
    CaseSplit, CooperativeStudy, RegionReceipt, SCHEMA_COOPERATIVE_EDIT_REPORT,
    SCHEMA_COOPERATIVE_EDIT_STUDY,
};
use serde_json::Value;
use std::collections::BTreeSet;

const ID: &str = "cooperative_edit.replay";
const THRESHOLD: &str = "报告摘要、逐样本损失、分组约束、候选选择和试算地址的复算差异为 0；模型前向与张量字节由执行 Worker 见证";
const FIX: &str = "恢复原研究、逐轨迹观测及其对应的权重修订后重新试算";

pub(crate) fn rule() -> Rule {
    Rule {
        id: ID.into(),
        kind: "cooperative_edit_report".into(),
        threshold: THRESHOLD.into(),
        remediation: FIX.into(),
        check,
    }
}
fn check(value: &Value) -> Vec<Violation> {
    replay(value)
        .err()
        .into_iter()
        .map(|error| violation(ID, THRESHOLD, FIX, &error))
        .collect()
}

/// Verify canonical integrity, recorded trajectory arithmetic and independent selection replay.
/// Does not claim independent access to the model or its historical weight store.
pub fn replay(value: &Value) -> Result<(), String> {
    if value["schema"] != SCHEMA_COOPERATIVE_EDIT_REPORT {
        return Err("协同报告 schema 不匹配".into());
    }
    let study: CooperativeStudy =
        serde_json::from_value(value["study"].clone()).map_err(|e| format!("研究声明错误：{e}"))?;
    let source = &value["provenance"];
    let digest = digest::canonical(value, true);
    if value["report_digest"] != digest {
        return Err("报告 SHA-256 与内容不一致".into());
    }
    if study.schema != SCHEMA_COOPERATIVE_EDIT_STUDY
        || value["study_id"] != study.id
        || source["source"] != study.source
        || source["study_digest"] != digest::canonical(&value["study"], false)
        || source["references"] != value["study"]["references"]
    {
        return Err("研究、样本参照或其摘要不匹配".into());
    }
    if source["session"].as_str().map_or(true, str::is_empty)
        || source["model"].as_str().map_or(true, str::is_empty)
        || source["position"].as_u64().is_none()
        || source["revision"].as_u64().is_none()
    {
        return Err("缺少模型、会话或生成边界".into());
    }
    if let Some(reference) = &study.references {
        if source["model"] != reference.model
            || source["base_model_digest"] != reference.base_model_digest
        {
            return Err("研究参照的模型或权重与执行现场不一致".into());
        }
    }
    for (name, limit) in [
        ("forwards", study.budget.max_forwards),
        ("backwards", study.budget.max_backwards),
        ("candidates", study.budget.max_candidates),
        ("editable_elements", study.budget.max_elements),
    ] {
        if !value["counters"][name]
            .as_u64()
            .is_some_and(|c| c <= limit as u64)
        {
            return Err(format!("实际 {name} 计数缺失或超过声明预算"));
        }
    }
    panel::coverage(value)?;
    study::verify(value, &study)?;
    directions::replay(value, &study)?;
    let programs = value["candidates"].as_object().ok_or("缺少被测候选")?;
    if value["counters"]["candidates"].as_u64() != Some(programs.len() as u64) {
        return Err("候选数量与实际计数不符".into());
    }
    let mut interventions = std::collections::BTreeMap::new();
    let mut combinations = BTreeSet::new();
    for (name, program) in programs {
        let ids = program["regions"].as_array().ok_or("候选缺少区域")?;
        let edits = program["edits"].as_array().ok_or("候选缺少写入记录")?;
        if name.trim().is_empty()
            || name == "base"
            || ids.is_empty()
            || ids.len() > study.search.max_order
            || edits.len() != ids.len()
        {
            return Err(format!("{name} 的候选范围与写入数量不符合声明"));
        }
        let scale = program["scale"]
            .as_f64()
            .filter(|s| study.search.scales.contains(s))
            .ok_or("候选使用了未声明的缩放")?;
        let scale_key = if scale == 0. { 0 } else { scale.to_bits() };
        let mut seen = BTreeSet::new();
        for (id, edit) in ids.iter().zip(edits) {
            let mark: RegionReceipt =
                serde_json::from_value(edit.clone()).map_err(|e| format!("区域回执错误：{e}"))?;
            if id.as_str() != Some(mark.region.id.as_str())
                || !seen.insert(mark.region.id.clone())
                || !study.regions.contains(&mark.region)
                || mark.op != "low_rank"
                || mark.dtype.trim().is_empty()
                || !is_sha(&mark.before_digest)
                || !is_sha(&mark.after_digest)
            {
                return Err(format!("{name} 的试算触及未声明地址或缺少存储字节见证"));
            }
            let r = &mark.region;
            let dir = &value["directions"][&r.id];
            if dir["before_digest"] != mark.before_digest
                || dir["dtype"] != mark.dtype
                || ((scale == 0. || dir["result"]["status"] == "no_direction")
                    && mark.before_digest != mark.after_digest)
            {
                return Err(format!("{name}/{} 的父态、数据类型或零改动不一致", r.id));
            }
            if let Some(previous) =
                interventions.insert((r.id.clone(), scale_key), mark.after_digest.clone())
            {
                if previous != mark.after_digest {
                    return Err(format!(
                        "{name}/{} 在同一缩放的不同试验中使用了不同的实际改动",
                        r.id
                    ));
                }
            }
            let size = r.rows[1]
                .checked_sub(r.rows[0])
                .and_then(|n| n.checked_mul(r.cols[1].checked_sub(r.cols[0])?));
            if !size.is_some_and(|n| n > 0 && n as u64 == mark.numel) {
                return Err(format!("{name} 的写入元素计数错误"));
            }
        }
        if !combinations.insert((seen, scale_key)) {
            return Err("同一组区域与缩放被重复计为不同试验".into());
        }
    }
    for name in [
        "validation",
        "original_validation",
        "intersection_selection",
        "audit",
    ] {
        panel::replay(value, &study, name)?;
    }
    let ids = |name: &str| -> BTreeSet<&str> {
        value[name]["candidates"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|r| r["id"].as_str())
            .collect()
    };
    if ids("validation") != programs.keys().map(String::as_str).collect() {
        return Err("验证候选覆盖与实测程序不同".into());
    }
    let original = &value["original_validation"];
    if study.lineage.is_some() != !original.is_null()
        || study.lineage.is_some() != study.origin_revision.is_some()
        || value["lineage"] != value["study"]["lineage"]
    {
        return Err("谱系与原始修订参照不一致".into());
    }
    let origin = value["origin_revision"].as_u64().ok_or("缺少原始修订")?;
    if let Some(declared) = study.origin_revision {
        if declared != origin
            || Some(origin) > source["revision"].as_u64()
            || ids("original_validation") != ids("validation")
        {
            return Err("谱系起始修订或原始验证覆盖不一致".into());
        }
        if Some(origin) == source["revision"].as_u64()
            && value["observations"]["original_validation"]["base"]
                != value["observations"]["validation"]["base"]
        {
            return Err("起始修订的原始参照与当前基线不同".into());
        }
    } else if Some(origin) != source["revision"].as_u64() {
        return Err("单轮研究的原始修订不等于本轮父态".into());
    }
    let mut selected = value["validation"]["selected"].as_str();
    let feasible: BTreeSet<_> = original["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|r| r["eligible"] == true)
        .filter_map(|r| r["id"].as_str())
        .collect();
    let needs_intersection = !original.is_null() && selected.is_some_and(|s| !feasible.contains(s));
    if needs_intersection != !value["intersection_selection"].is_null() {
        return Err("缺少或多出了原始与当前约束交集的求解".into());
    }
    if needs_intersection {
        if ids("intersection_selection") != feasible {
            return Err("交集重新选路的候选不匹配".into());
        }
        selected = value["intersection_selection"]["selected"].as_str();
    }
    if let Some(winner) =
        selected.filter(|_| study.cases.iter().any(|c| c.split == CaseSplit::Audit))
    {
        if ids("audit") != BTreeSet::from([winner]) {
            return Err("独立审计未限定到冻结的验证候选".into());
        }
        selected = value["audit"]["selected"].as_str();
    } else if !value["audit"].is_null() {
        return Err("缺少相应的验证候选或独立审计声明".into());
    }
    if value["selected"].as_str() != selected
        || match selected {
            None => value["status"] != "rejected" || value.get("proposal") != Some(&Value::Null),
            Some(_) => value["status"] != "eligible" || value["proposal"] != digest,
        }
    {
        return Err("最终提案与验证、原始参照和独立审计的复算选择不一致".into());
    }
    Ok(())
}

fn is_sha(value: &str) -> bool {
    value.strip_prefix("sha256:").is_some_and(|s| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

#[cfg(test)]
mod tests;
