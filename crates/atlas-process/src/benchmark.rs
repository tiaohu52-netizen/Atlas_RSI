//! Paired benchmark comparison and gradient-region selection.
//!
//! Everything here consumes externally measured answer log-probabilities and
//! gradient norms. No model is loaded, no forward pass is started, and no
//! subject-level aggregate is promoted to a general claim.
//!

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// One scored benchmark item in one arm.
///
/// `choice_log_probs` 是各候选答案的 log 概率，`answer_nll` 是正确选项的 NLL。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BenchmarkItem {
    /// Stable item identity, shared by the paired arms.
    pub id: String,
    /// Subject (discipline) used for macro averaging.
    pub subject: String,
    /// Index of the correct choice.
    pub answer: usize,
    /// Log probability of each declared choice, in the same order.
    pub choice_log_probs: Vec<f64>,
    /// Negative log-likelihood of the correct answer, when measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_nll: Option<f64>,
    /// Open per-item metadata.
    #[serde(default)]
    pub meta: Value,
}

/// One arm of a paired benchmark comparison.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BenchmarkArm {
    /// Arm identity (baseline, masked region, ...).
    pub id: String,
    /// Scored items; pairing is by `id`.
    pub items: Vec<BenchmarkItem>,
}

/// Per-item paired contrast.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ItemContrast {
    /// Item identity.
    pub id: String,
    /// Subject identity.
    pub subject: String,
    /// Correct-minus-best-distractor log-probability gap in the baseline.
    pub baseline_margin: f64,
    /// Correct-minus-best-distractor log-probability gap in the arm.
    pub arm_margin: f64,
    /// Arm minus baseline margin.
    pub delta_margin: f64,
    /// Whether the baseline argmax was the correct answer.
    pub baseline_correct: bool,
    /// Whether the arm argmax was the correct answer.
    pub arm_correct: bool,
    /// Arm minus baseline answer NLL, when both sides measured it.
    pub delta_nll: Option<f64>,
}

/// Aggregate paired contrast. One number never replaces the others.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BenchmarkContrast {
    /// Baseline arm id.
    pub baseline: String,
    /// Intervention arm id.
    pub arm: String,
    /// Paired item count.
    pub n: u64,
    /// Subject-macro accuracy of the baseline.
    pub macro_accuracy_baseline: f64,
    /// Subject-macro accuracy of the arm.
    pub macro_accuracy_arm: f64,
    /// Arm minus baseline macro accuracy.
    pub delta_macro_accuracy: f64,
    /// Arm minus baseline micro accuracy.
    pub delta_micro_accuracy: f64,
    /// Mean per-item margin difference.
    pub mean_delta_margin: f64,
    /// Mean per-item NLL difference; `None` unless every item measured NLL.
    pub mean_delta_nll: Option<f64>,
    /// Per-subject accuracy difference.
    pub by_subject: BTreeMap<String, f64>,
    /// Per-item contrasts, so flips stay visible.
    pub items: Vec<ItemContrast>,
}

/// Schema id of [`BenchmarkContrast`], the output port of `process.benchmark`.
pub const SCHEMA_PROCESS_BENCHMARK_COMPARISON: &str = "atlas.process_benchmark_comparison/1";

/// Compare two arms paired by item id.
///
pub fn compare_benchmark(baseline: &BenchmarkArm, arm: &BenchmarkArm) -> Result<BenchmarkContrast, String> {
    if baseline.items.is_empty() || baseline.items.len() != arm.items.len() {
        return Err("paired benchmark arms must have the same nonzero item count".into());
    }
    let indexed: BTreeMap<&str, &BenchmarkItem> = arm.items.iter().map(|item| (item.id.as_str(), item)).collect();
    if indexed.len() != arm.items.len() {
        return Err("intervention arm has duplicate item ids".into());
    }
    let mut items = Vec::new();
    for base in &baseline.items {
        let other = indexed.get(base.id.as_str()).ok_or_else(|| format!("missing paired item `{}`", base.id))?;
        items.push(compare_item(base, other)?);
    }
    let n = items.len();
    let by_subject = subject_deltas(&items);
    let macro_baseline = macro_accuracy(baseline, &indexed)?;
    let macro_arm = macro_accuracy(arm, &baseline.items.iter().map(|item| (item.id.as_str(), item)).collect())?;
    let micro_baseline = items.iter().filter(|item| item.baseline_correct).count() as f64 / n as f64;
    let micro_arm = items.iter().filter(|item| item.arm_correct).count() as f64 / n as f64;
    let mean_delta_nll = if items.iter().all(|item| item.delta_nll.is_some()) {
        Some(items.iter().map(|item| item.delta_nll.unwrap()).sum::<f64>() / n as f64)
    } else {
        None
    };
    Ok(BenchmarkContrast {
        baseline: baseline.id.clone(),
        arm: arm.id.clone(),
        n: n as u64,
        macro_accuracy_baseline: macro_baseline,
        macro_accuracy_arm: macro_arm,
        delta_macro_accuracy: macro_arm - macro_baseline,
        delta_micro_accuracy: micro_arm - micro_baseline,
        mean_delta_margin: items.iter().map(|item| item.delta_margin).sum::<f64>() / n as f64,
        mean_delta_nll,
        by_subject,
        items,
    })
}

/// Pair one item; identity, shape and finiteness are checked before any score.
///
fn compare_item(base: &BenchmarkItem, arm: &BenchmarkItem) -> Result<ItemContrast, String> {
    if base.subject != arm.subject || base.answer != arm.answer || base.choice_log_probs.len() != arm.choice_log_probs.len() {
        return Err(format!("item `{}` changed subject, answer, or choice shape", base.id));
    }
    if base.choice_log_probs.len() < 2 || base.answer >= base.choice_log_probs.len() {
        return Err(format!("item `{}` has invalid answer/choices", base.id));
    }
    if base.choice_log_probs.iter().chain(&arm.choice_log_probs).any(|value| !value.is_finite()) {
        return Err(format!("item `{}` contains non-finite log probability", base.id));
    }
    let baseline_margin = margin(base);
    let arm_margin = margin(arm);
    Ok(ItemContrast {
        id: base.id.clone(),
        subject: base.subject.clone(),
        baseline_margin,
        arm_margin,
        delta_margin: arm_margin - baseline_margin,
        baseline_correct: predicted(base) == Some(base.answer),
        arm_correct: predicted(arm) == Some(arm.answer),
        delta_nll: match (base.answer_nll, arm.answer_nll) {
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() => Some(b - a),
            (Some(_), Some(_)) => return Err(format!("item `{}` has non-finite answer NLL", base.id)),
            _ => None,
        },
    })
}

/// Argmax choice index; `None` when no scores were recorded.
///
/// 空分数表没有 argmax——补 0 会把「没测到」变成「选了第 0 项」。
///
fn predicted(item: &BenchmarkItem) -> Option<usize> {
    item.choice_log_probs.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(index, _)| index)
}

/// Correct log probability minus the best distractor.
///
fn margin(item: &BenchmarkItem) -> f64 {
    let correct = item.choice_log_probs[item.answer];
    let distractor = item.choice_log_probs.iter().enumerate().filter(|(index, _)| *index != item.answer).map(|(_, value)| *value).fold(f64::NEG_INFINITY, f64::max);
    correct - distractor
}

/// Per-subject accuracy difference, so flips are not averaged away.
///
fn subject_deltas(items: &[ItemContrast]) -> BTreeMap<String, f64> {
    let mut counts: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    for item in items {
        let count = counts.entry(item.subject.clone()).or_default();
        count.0 += 1;
        count.1 += usize::from(item.baseline_correct);
        count.2 += usize::from(item.arm_correct);
    }
    counts.into_iter().map(|(subject, (n, base, arm))| (subject, arm as f64 / n as f64 - base as f64 / n as f64)).collect()
}

/// Subject-macro accuracy: mean over subjects of per-subject accuracy.
///
fn macro_accuracy(arm: &BenchmarkArm, indexed: &BTreeMap<&str, &BenchmarkItem>) -> Result<f64, String> {
    let mut subjects: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for item in &arm.items {
        if indexed.get(item.id.as_str()).map(|other| other.answer) != Some(item.answer) {
            return Err("macro comparison has mismatched answer identities".into());
        }
        let entry = subjects.entry(item.subject.clone()).or_default();
        entry.0 += 1;
        entry.1 += usize::from(predicted(item) == Some(item.answer));
    }
    if subjects.is_empty() {
        return Err("macro accuracy needs at least one subject".into());
    }
    Ok(subjects.values().map(|(n, correct)| *correct as f64 / *n as f64).sum::<f64>() / subjects.len() as f64)
}

/// One measured gradient region; no module-name heuristic is used.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RegionMeasure {
    /// Target module id from the external model adapter.
    pub target: String,
    /// Coordinate frame of the measured activation gradient.
    pub frame: String,
    /// Gradient L2 norm on a declared calibration subset.
    pub gradient_l2: f64,
}

/// Schema id of the ordered region subset returned by `process.select_regions`
/// (a list of [`RegionMeasure`]).
pub const SCHEMA_PROCESS_REGION_SELECTION: &str = "atlas.process_region_selection/1";

/// Select an explicit fraction of measured regions; ties are broken by target id.
///
pub fn select_regions(measures: &[RegionMeasure], fraction: f64, descending: bool) -> Result<Vec<RegionMeasure>, String> {
    if measures.is_empty() || !fraction.is_finite() || fraction <= 0.0 || fraction > 1.0 {
        return Err("region selection needs nonempty measures and fraction in (0,1]".into());
    }
    if measures.iter().any(|item| !item.gradient_l2.is_finite() || item.gradient_l2 < 0.0) {
        return Err("gradient norms must be finite and nonnegative".into());
    }
    // 同一 (target, frame) 只有一条测量：重复会让「高梯度半区」重复计入同一个区域。
    let mut seen = std::collections::BTreeSet::new();
    for measure in measures {
        if !seen.insert((measure.target.as_str(), measure.frame.as_str())) {
            return Err(format!(
                "region `{}` in frame `{}` is measured twice; one region has one measurement",
                measure.target, measure.frame
            ));
        }
    }
    let mut ordered = measures.to_vec();
    ordered.sort_by(|a, b| {
        let order = a.gradient_l2.total_cmp(&b.gradient_l2);
        let order = if descending { order.reverse() } else { order };
        order.then_with(|| a.target.cmp(&b.target))
    });
    let n = ((ordered.len() as f64 * fraction).ceil() as usize).clamp(1, ordered.len());
    Ok(ordered.into_iter().take(n).collect())
}

#[cfg(test)]
mod tests;
