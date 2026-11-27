//! Replay a loss panel against the published trajectory measurements.

use atlas_core::cooperative_edit::{CaseSplit, CooperativeStudy, EditCase};
use atlas_recursion::rsi::cooperative_edit::{decide, DecisionRequest, Phase};
use serde_json::Value;
use std::collections::BTreeSet;

/// An observed holdout arm is a use of the holdout, even if no score for it was published.
pub(super) fn coverage(report: &Value) -> Result<(), String> {
    let observed = report["observations"]
        .as_object()
        .ok_or("missing observation panels")?;
    let mut expected = BTreeSet::from(["fit", "validation"]);
    if !report["audit"].is_null() {
        expected.insert("audit");
    }
    if !report["original_validation"].is_null() {
        expected.insert("original_validation");
    }
    if observed.keys().map(String::as_str).collect::<BTreeSet<_>>() != expected {
        return Err("undeclared or missing observation partitions".into());
    }
    for name in expected {
        let mut arms = BTreeSet::from(["base"]);
        if matches!(name, "validation" | "audit") {
            let scored = report[name]["candidates"]
                .as_array()
                .ok_or("missing measured candidate list")?;
            for arm in scored {
                arms.insert(arm["id"].as_str().ok_or("unnamed observed candidate")?);
            }
        }
        let recorded = observed[name]
            .as_object()
            .ok_or("missing partition outcomes")?;
        if recorded.keys().map(String::as_str).collect::<BTreeSet<_>>() != arms {
            return Err(format!(
                "{name}: observed arms differ from the declared measurements"
            ));
        }
    }
    Ok(())
}

pub(super) fn observed_loss(observation: &Value, case: &EditCase) -> Result<f64, String> {
    let logs: Vec<f64> = serde_json::from_value(observation["path_log_probabilities"].clone())
        .map_err(|_| format!("{} 缺少实测的轨迹对数概率", case.id))?;
    if logs.is_empty()
        || logs.len() != case.accepted.len()
        || !logs.iter().all(|v| v.is_finite() && *v <= 0.)
    {
        return Err(format!("{} 的轨迹概率与声明不一致", case.id));
    }
    let peak = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mass = peak + logs.iter().map(|v| (v - peak).exp()).sum::<f64>().ln();
    let expected = match &case.reference_weights {
        None => -mass,
        Some(weights) if weights.len() == logs.len() => {
            -weights.iter().zip(&logs).map(|(w, p)| w * p).sum::<f64>()
        }
        _ => return Err(format!("{} 的参照权重未对齐", case.id)),
    };
    let read = |key: &str| {
        observation[key]
            .as_f64()
            .ok_or_else(|| format!("{} 缺少 {key}", case.id))
    };
    let loss = read("loss")?;
    // Forward labels are binary64; independent exp/log and summation orders can differ by a few ulps.
    let close = |a: f64, b: f64| {
        a.is_finite()
            && b.is_finite()
            && (a - b).abs()
                <= f64::EPSILON * (8. + 2. * logs.len() as f64) * (1. + a.abs().max(b.abs()))
    };
    if !close(read("log_accepted_mass")?, mass) || !close(loss, expected) {
        return Err(format!(
            "{} 的接受概率或损失无法由逐条轨迹读数复算",
            case.id
        ));
    }
    Ok(loss)
}

pub(super) fn replay(report: &Value, study: &CooperativeStudy, name: &str) -> Result<(), String> {
    let input = &report["measurements"][name];
    let actual = &report[name];
    if input.is_null() && actual.is_null() && name != "validation" {
        return Ok(());
    }
    let req: DecisionRequest =
        serde_json::from_value(input.clone()).map_err(|e| format!("{name} 输入错误：{e}"))?;
    let (split, phase, obs) = if name == "audit" {
        (CaseSplit::Audit, Phase::Audit, "audit")
    } else {
        (CaseSplit::Validation, Phase::Validation, "validation")
    };
    let cases: Vec<_> = study.cases.iter().filter(|c| c.split == split).collect();
    if req.policy != study.policy
        || req.phase != phase
        || req.cases.len() != cases.len()
        || req.baseline.len() != cases.len()
    {
        return Err(format!("{name} 的策略、分区或样本数量与研究声明不符"));
    }
    let base = if name == "original_validation" {
        &report["observations"]["original_validation"]["base"]
    } else {
        &report["observations"][obs]["base"]
    };
    if base.as_object().map(|m| m.len()) != Some(cases.len()) {
        return Err(format!("{name} 基线观测范围与声明不同"));
    }
    for ((case, desc), &baseline) in cases.iter().zip(&req.cases).zip(&req.baseline) {
        if case.id != desc.id
            || case.role != desc.role
            || case.group != desc.group
            || case.weight != desc.weight
            || case.split != desc.split
        {
            return Err(format!("{name} 使用了不同样本、分组、权重或角色"));
        }
        if observed_loss(&base[&case.id], case)? != baseline {
            return Err(format!("{name} 的基线损失与观测不符"));
        }
    }
    for arm in &req.candidates {
        let program = &report["candidates"][&arm.id];
        if program["scale"].as_f64() != Some(arm.scale)
            || serde_json::to_value(&arm.regions).ok().as_ref() != program.get("regions")
            || arm.losses.len() != cases.len()
            || report["observations"][obs][&arm.id]
                .as_object()
                .map(|m| m.len())
                != Some(cases.len())
        {
            return Err(format!("{name}/{} 的联合区域、缩放或观测覆盖有误", arm.id));
        }
        for (case, &loss) in cases.iter().zip(&arm.losses) {
            if observed_loss(&report["observations"][obs][&arm.id][&case.id], case)? != loss {
                return Err(format!("{name}/{} 的损失与实际观测不符", arm.id));
            }
        }
    }
    let decision = decide(&req)?;
    if serde_json::to_value(decision).map_err(|e| e.to_string())? != *actual {
        return Err(format!(
            "{name} 的候选得分、交互项、选择或输入摘要未通过复算"
        ));
    }
    Ok(())
}
