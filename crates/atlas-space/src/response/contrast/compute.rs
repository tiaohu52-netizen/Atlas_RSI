//! Contrast arithmetic: scale fit, residuals, outcomes and transfers.
//!
//! These functions are the single source of truth for a relation outcome: the
//! producer calls them to write the report and the gate calls the same ones to
//! re-derive it from the published points.

use std::collections::{BTreeMap, BTreeSet};

use super::series::{
    mean_text_sd, per_text_agreement, series_point, unique_direction_by_kind,
};
use super::{
    ContrastOutcome, ContrastPair, ContrastPoint, ContrastReference, ContrastSpec,
    IncomparableItem, RankCheck, ResponseSeries, SeriesPoint, SplitTransfer,
};

/// Outcome of transferring a scale fitted on one split to a held-out split.
///
/// A transfer needs at least two fitted points and two test points; otherwise
/// the evidence cannot identify a relation, and the honest result is
/// `undetermined` rather than a green verdict.
pub(super) fn transfer_outcome(
    fit_n: usize,
    points: &[ContrastPoint],
    scale: f64,
    tolerance: f64,
) -> (ContrastOutcome, Option<String>) {
    if fit_n < 2 || points.len() < 2 {
        return (
            ContrastOutcome::Undetermined,
            Some("split transfer needs at least two fitted and two test points".to_string()),
        );
    }
    let Some(residual) = max_relative_residual(points, scale) else {
        return (
            ContrastOutcome::Undetermined,
            Some("test split has no non-zero space B response".to_string()),
        );
    };
    if residual <= tolerance {
        (ContrastOutcome::ApproximateWithinTolerance, None)
    } else {
        (
            ContrastOutcome::EquivalenceRejected,
            Some(format!(
                "max relative residual {residual:.6} exceeds tolerance {tolerance:.6}"
            )),
        )
    }
}

fn contrast_points(
    domain: &[f64],
    a_by_alpha: &BTreeMap<u64, f64>,
    b_by_alpha: &BTreeMap<u64, f64>,
    scale: Option<f64>,
) -> Vec<ContrastPoint> {
    domain
        .iter()
        .filter_map(|alpha| {
            let a = *a_by_alpha.get(&alpha.to_bits())?;
            let b = *b_by_alpha.get(&alpha.to_bits())?;
            Some(ContrastPoint {
                alpha: *alpha,
                a,
                b,
                ratio: (a != 0.0).then(|| b / a),
                residual: scale.map(|scale| b - scale * a),
            })
        })
        .collect()
}

pub(super) fn scale_of(points: &[ContrastPoint]) -> Option<f64> {
    let sxx: f64 = points.iter().map(|point| point.a * point.a).sum();
    if sxx <= 0.0 {
        return None;
    }
    let sxy: f64 = points.iter().map(|point| point.a * point.b).sum();
    let scale = sxy / sxx;
    scale.is_finite().then_some(scale)
}

pub(super) fn max_relative_residual(points: &[ContrastPoint], scale: f64) -> Option<f64> {
    let max_b = points
        .iter()
        .map(|point| point.b.abs())
        .fold(0.0_f64, f64::max);
    if max_b == 0.0 {
        return None;
    }
    let max_residual = points
        .iter()
        .map(|point| (point.b - scale * point.a).abs())
        .fold(0.0_f64, f64::max);
    Some(max_residual / max_b)
}

fn centered_r2(points: &[ContrastPoint], scale: f64) -> Option<f64> {
    if points.len() < 2 {
        return None;
    }
    let mean_b = points.iter().map(|point| point.b).sum::<f64>() / points.len() as f64;
    let ss_tot: f64 = points
        .iter()
        .map(|point| (point.b - mean_b).powi(2))
        .sum();
    if ss_tot <= 0.0 {
        return None;
    }
    let ss_res: f64 = points
        .iter()
        .map(|point| (point.b - scale * point.a).powi(2))
        .sum();
    Some(1.0 - ss_res / ss_tot)
}

pub(super) fn outcome_for(
    points: &[ContrastPoint],
    scale: Option<f64>,
    tolerance: f64,
) -> (ContrastOutcome, Option<String>, Option<f64>) {
    if points.len() < 2 {
        return (
            ContrastOutcome::Undetermined,
            Some("fewer than two matched alphas".to_string()),
            None,
        );
    }
    let Some(scale) = scale else {
        return (
            ContrastOutcome::Undetermined,
            Some("space A response is zero across the matched domain".to_string()),
            None,
        );
    };
    if scale <= 0.0 {
        // 拟合尺度退化（两侧符号相反）⇒ 残差不存在。
        // 没有计算就没有读数：0.0 在这套语义里恰是「完全吻合」的值
        // （residual ≤ tolerance ⇒ ApproximateWithinTolerance），
        // 报 0.0 会让只看残差的消费方读成「两个空间完美一致」。
        return (
            ContrastOutcome::EquivalenceRejected,
            Some(format!(
                "fitted scale {scale:.6} is not positive; response signs differ"
            )),
            None,
        );
    }
    let Some(residual) = max_relative_residual(points, scale) else {
        return (
            ContrastOutcome::Undetermined,
            Some("space B response is zero across the matched domain".to_string()),
            None,
        );
    };
    if residual <= tolerance {
        (ContrastOutcome::ApproximateWithinTolerance, None, Some(residual))
    } else {
        (
            ContrastOutcome::EquivalenceRejected,
            Some(format!(
                "max relative residual {residual:.6} exceeds tolerance {tolerance:.6}"
            )),
            Some(residual),
        )
    }
}

pub(super) fn build_contrasts(
    series: &[ResponseSeries],
    spec: &ContrastSpec,
    ambiguous: &BTreeSet<(String, String)>,
    missing: &mut Vec<String>,
    incomparable: &mut Vec<IncomparableItem>,
) -> Vec<ContrastPair> {
    let a_directions = unique_direction_by_kind(series, &spec.space_a, ambiguous, incomparable);
    let b_directions = unique_direction_by_kind(series, &spec.space_b, ambiguous, incomparable);
    let mut out = Vec::new();
    for (kind, direction_a) in &a_directions {
        let Some(direction_b) = b_directions.get(kind) else {
            missing.push(format!(
                "space `{}` has no direction of kind `{kind}` to match `{}`",
                spec.space_b, direction_a
            ));
            continue;
        };
        let a_series: Vec<&ResponseSeries> = series
            .iter()
            .filter(|item| item.space == spec.space_a && item.direction == *direction_a)
            .collect();
        let b_series: Vec<&ResponseSeries> = series
            .iter()
            .filter(|item| item.space == spec.space_b && item.direction == *direction_b)
            .collect();
        let keys: BTreeSet<(String, i8)> = a_series
            .iter()
            .map(|item| (item.split.clone(), item.sign))
            .chain(b_series.iter().map(|item| (item.split.clone(), item.sign)))
            .collect();
        for (split, sign) in keys {
            let a = a_series
                .iter()
                .find(|item| item.split == split && item.sign == sign);
            let b = b_series
                .iter()
                .find(|item| item.split == split && item.sign == sign);
            let (Some(a), Some(b)) = (a, b) else {
                missing.push(format!(
                    "kind `{kind}` split `{split}` sign `{sign:+}` exists on only one side"
                ));
                continue;
            };
            let a_map: BTreeMap<u64, f64> = a
                .points
                .iter()
                .map(|point| (point.alpha.to_bits(), point.delta_nll))
                .collect();
            let b_map: BTreeMap<u64, f64> = b
                .points
                .iter()
                .map(|point| (point.alpha.to_bits(), point.delta_nll))
                .collect();
            let mut domain: Vec<f64> = a
                .points
                .iter()
                .map(|point| point.alpha)
                .filter(|alpha| b_map.contains_key(&alpha.to_bits()))
                .collect();
            domain.sort_by(|left, right| {
                left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
            });
            if domain.is_empty() {
                missing.push(format!(
                    "kind `{kind}` split `{split}` sign `{sign:+}` has no common alpha"
                ));
                continue;
            }
            let scale = scale_of(&contrast_points(&domain, &a_map, &b_map, None));
            let points = contrast_points(&domain, &a_map, &b_map, scale);
            let (relation_outcome, reason, residual) = outcome_for(&points, scale, spec.tolerance);
            let r2 = scale.and_then(|scale| centered_r2(&points, scale));
            let a_points: Vec<&SeriesPoint> = domain
                .iter()
                .filter_map(|alpha| series_point(a, *alpha))
                .collect();
            let b_points: Vec<&SeriesPoint> = domain
                .iter()
                .filter_map(|alpha| series_point(b, *alpha))
                .collect();
            out.push(ContrastPair {
                space_a: spec.space_a.clone(),
                space_b: spec.space_b.clone(),
                direction_a: direction_a.clone(),
                direction_b: direction_b.clone(),
                kind: kind.clone(),
                split,
                sign,
                domain,
                points,
                scale,
                r2,
                max_relative_residual: residual,
                text_sd_a: mean_text_sd(&a_points),
                text_sd_b: mean_text_sd(&b_points),
                per_text_sign_agreement: per_text_agreement(&a_points, &b_points),
                relation_outcome,
                reason,
            });
        }
    }
    out
}

pub(super) fn build_rank_checks(
    series: &[ResponseSeries],
    spec: &ContrastSpec,
    ambiguous: &BTreeSet<(String, String)>,
    incomparable: &mut Vec<IncomparableItem>,
) -> Vec<RankCheck> {
    let a_directions = unique_direction_by_kind(series, &spec.space_a, ambiguous, incomparable);
    let b_directions = unique_direction_by_kind(series, &spec.space_b, ambiguous, incomparable);
    let kinds: Vec<&String> = a_directions
        .keys()
        .filter(|kind| b_directions.contains_key(*kind))
        .collect();
    let mut keys: BTreeSet<(String, i8, u64)> = BTreeSet::new();
    for item in series.iter().filter(|item| item.space == spec.space_a) {
        if !kinds.iter().any(|kind| **kind == item.kind) {
            continue;
        }
        for point in &item.points {
            keys.insert((item.split.clone(), item.sign, point.alpha.to_bits()));
        }
    }
    let mut out = Vec::new();
    for (split, sign, alpha_bits) in keys {
        let alpha = f64::from_bits(alpha_bits);
        let mut a_values = Vec::new();
        let mut b_values = Vec::new();
        for kind in &kinds {
            let a = series.iter().find(|item| {
                item.space == spec.space_a
                    && item.direction == a_directions[*kind]
                    && item.split == split
                    && item.sign == sign
            });
            let b = series.iter().find(|item| {
                item.space == spec.space_b
                    && item.direction == b_directions[*kind]
                    && item.split == split
                    && item.sign == sign
            });
            let (Some(a), Some(b)) = (a, b) else {
                continue;
            };
            let (Some(a_point), Some(b_point)) =
                (series_point(a, alpha), series_point(b, alpha))
            else {
                continue;
            };
            a_values.push(((*kind).clone(), a_point.delta_nll));
            b_values.push(((*kind).clone(), b_point.delta_nll));
        }
        if a_values.len() < 2 || a_values.len() != b_values.len() {
            continue;
        }
        a_values.sort_by(|left, right| {
            left.1
                .partial_cmp(&right.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        b_values.sort_by(|left, right| {
            left.1
                .partial_cmp(&right.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let order_a: Vec<String> = a_values.into_iter().map(|(kind, _)| kind).collect();
        let order_b: Vec<String> = b_values.into_iter().map(|(kind, _)| kind).collect();
        out.push(RankCheck {
            split,
            sign,
            alpha,
            agrees: order_a == order_b,
            order_a,
            order_b,
        });
    }
    out
}

pub(super) fn build_transfers(
    contrasts: &[ContrastPair],
    tolerance: f64,
    missing: &mut Vec<String>,
) -> Vec<SplitTransfer> {
    let splits: BTreeSet<&str> = contrasts
        .iter()
        .map(|contrast| contrast.split.as_str())
        .collect();
    if splits.len() < 2 {
        missing.push("fewer than two splits; no held-out split transfer".to_string());
        return Vec::new();
    }
    let mut out = Vec::new();
    let kinds: BTreeSet<(&str, i8)> = contrasts
        .iter()
        .map(|contrast| (contrast.kind.as_str(), contrast.sign))
        .collect();
    for (kind, sign) in kinds {
        for fit in &splits {
            for test in &splits {
                if fit == test {
                    continue;
                }
                let fit_contrast = contrasts.iter().find(|contrast| {
                    contrast.kind == kind
                        && contrast.sign == sign
                        && contrast.split == *fit
                });
                let test_contrast = contrasts.iter().find(|contrast| {
                    contrast.kind == kind
                        && contrast.sign == sign
                        && contrast.split == *test
                });
                let (Some(fit_contrast), Some(test_contrast)) = (fit_contrast, test_contrast)
                else {
                    continue;
                };
                let Some(scale) = fit_contrast.scale.filter(|scale| *scale > 0.0) else {
                    continue;
                };
                if test_contrast.points.is_empty() {
                    continue;
                }
                let residual = max_relative_residual(&test_contrast.points, scale);
                let (relation_outcome, reason) = transfer_outcome(
                    fit_contrast.points.len(),
                    &test_contrast.points,
                    scale,
                    tolerance,
                );
                out.push(SplitTransfer {
                    kind: kind.to_string(),
                    sign,
                    fit_split: (*fit).to_string(),
                    test_split: (*test).to_string(),
                    fit_n: fit_contrast.points.len() as u64,
                    scale,
                    points: test_contrast.points.clone(),
                    max_relative_residual: residual,
                    relation_outcome,
                    reason,
                });
            }
        }
    }
    out
}

pub(super) fn build_reference(
    series: &[ResponseSeries],
    spec: &ContrastSpec,
    missing: &mut Vec<String>,
) -> Vec<ContrastReference> {
    let Some(kind) = spec.reference_kind.as_deref() else {
        missing.push("no reference kind declared; control magnitudes are not summarized".to_string());
        return Vec::new();
    };
    let mut out = Vec::new();
    let keys: BTreeSet<(String, i8)> = series
        .iter()
        .filter(|item| item.kind == kind && item.space == spec.space_a)
        .map(|item| (item.split.clone(), item.sign))
        .collect();
    for (split, sign) in keys {
        let a = series.iter().find(|item| {
            item.space == spec.space_a
                && item.kind == kind
                && item.split == split
                && item.sign == sign
        });
        let b = series.iter().find(|item| {
            item.space == spec.space_b
                && item.kind == kind
                && item.split == split
                && item.sign == sign
        });
        let (Some(a), Some(b)) = (a, b) else {
            continue;
        };
        out.push(ContrastReference {
            kind: kind.to_string(),
            split,
            sign,
            magnitude_a: a
                .points
                .iter()
                .map(|point| point.delta_nll.abs())
                .fold(0.0, f64::max),
            magnitude_b: b
                .points
                .iter()
                .map(|point| point.delta_nll.abs())
                .fold(0.0, f64::max),
        });
    }
    if out.is_empty() {
        missing.push(format!(
            "reference kind `{kind}` is not present in both spaces for any split"
        ));
    }
    out
}

#[cfg(test)]
mod tests;

