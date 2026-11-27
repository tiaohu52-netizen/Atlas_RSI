//! Series extraction and cross-space matching for response contrasts.
//!
//! A series is one `space × direction × split × sign` ordered by alpha. Values
//! that are missing, non-ready or non-finite never become zeros: they land in
//! `missing` / `incomparable` so the report cannot hide a gap.

use std::collections::{BTreeMap, BTreeSet};

use crate::response::{
    ResponseBatch, ResponseMeasurement, ResponseSpace, ResponseStatus,
};

use super::{
    IncomparableItem, LinearizedDeviation, PowerLaw, ResponseSeries, SeriesPoint, TextDelta,
};

pub(super) fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite())
}

fn measurement_delta(measurement: &ResponseMeasurement) -> Option<f64> {
    finite(Some(
        measurement.values.nll? - measurement.values.baseline_nll?,
    ))
}

fn text_deltas(measurement: &ResponseMeasurement) -> Vec<TextDelta> {
    let mut out: Vec<TextDelta> = measurement
        .per_text
        .iter()
        .filter_map(|text| {
            let delta = text.values.nll? - text.values.baseline_nll?;
            delta.is_finite().then_some(TextDelta {
                index: text.index,
                delta_nll: delta,
            })
        })
        .collect();
    out.sort_by_key(|text| text.index);
    out
}

fn power_law(points: &[SeriesPoint]) -> Option<PowerLaw> {
    let samples: Vec<(f64, f64)> = points
        .iter()
        .filter(|point| point.delta_nll != 0.0 && point.alpha > 0.0)
        .map(|point| (point.alpha.ln(), point.delta_nll.abs().ln()))
        .collect();
    if samples.len() < 2 {
        return None;
    }
    let n = samples.len() as f64;
    let mean_x = samples.iter().map(|(x, _)| x).sum::<f64>() / n;
    let mean_y = samples.iter().map(|(_, y)| y).sum::<f64>() / n;
    let sxx: f64 = samples.iter().map(|(x, _)| (x - mean_x).powi(2)).sum();
    if sxx <= 0.0 {
        return None;
    }
    let sxy: f64 = samples
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum();
    let exponent = sxy / sxx;
    let ss_res: f64 = samples
        .iter()
        .map(|(x, y)| (y - (mean_y + exponent * (x - mean_x))).powi(2))
        .sum();
    let ss_tot: f64 = samples.iter().map(|(_, y)| (y - mean_y).powi(2)).sum();
    if !exponent.is_finite() {
        return None;
    }
    Some(PowerLaw {
        exponent,
        r2: (ss_tot > 0.0).then(|| 1.0 - ss_res / ss_tot),
        n: samples.len() as u64,
    })
}

fn linearized_deviation(points: &[SeriesPoint]) -> Option<LinearizedDeviation> {
    let mut ratios = Vec::new();
    let mut same_sign = 0usize;
    for point in points {
        let Some(linearized) = finite(point.linearized) else {
            continue;
        };
        if linearized == 0.0 || point.delta_nll == 0.0 {
            continue;
        }
        ratios.push(point.delta_nll / linearized);
        if point.delta_nll.signum() == linearized.signum() {
            same_sign += 1;
        }
    }
    if ratios.is_empty() {
        return None;
    }
    Some(LinearizedDeviation {
        min_ratio: ratios.iter().copied().fold(f64::INFINITY, f64::min),
        max_ratio: ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        sign_agreement: same_sign as f64 / ratios.len() as f64,
        n: ratios.len() as u64,
    })
}

fn sample_sd(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0);
    variance.is_finite().then(|| variance.sqrt())
}

fn mean_option(values: impl Iterator<Item = f64>) -> Option<f64> {
    let values: Vec<f64> = values.collect();
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

pub(super) fn build_series(
    batch: &ResponseBatch,
    spaces: &BTreeMap<&str, &crate::response::ResponseSpace>,
    missing: &mut Vec<String>,
    incomparable: &mut Vec<IncomparableItem>,
) -> Vec<ResponseSeries> {
    let directions: BTreeMap<&str, &crate::response::ResponseDirection> = batch
        .directions
        .iter()
        .map(|direction| (direction.id.as_str(), direction))
        .collect();
    let mut groups: BTreeMap<(String, String, String, i8), Vec<&ResponseMeasurement>> =
        BTreeMap::new();
    for measurement in &batch.measurements {
        if !spaces.contains_key(measurement.space.as_str()) {
            continue;
        }
        let Some(direction_id) = measurement.direction.as_deref() else {
            incomparable.push(IncomparableItem {
                subject: measurement.id.clone(),
                reason: "response measurement has no direction; not a series".to_string(),
            });
            continue;
        };
        let Some(direction) = directions.get(direction_id) else {
            incomparable.push(IncomparableItem {
                subject: measurement.id.clone(),
                reason: format!("direction `{direction_id}` is not declared"),
            });
            continue;
        };
        if direction.space != measurement.space {
            incomparable.push(IncomparableItem {
                subject: measurement.id.clone(),
                reason: format!(
                    "measurement space `{}` differs from direction space `{}`",
                    measurement.space, direction.space
                ),
            });
            continue;
        }
        let (Some(alpha), Some(sign)) = (measurement.alpha, measurement.sign) else {
            incomparable.push(IncomparableItem {
                subject: measurement.id.clone(),
                reason: "response measurement lacks alpha or sign".to_string(),
            });
            continue;
        };
        if !alpha.is_finite() || alpha <= 0.0 {
            incomparable.push(IncomparableItem {
                subject: measurement.id.clone(),
                reason: format!("alpha `{alpha}` is not a positive finite amplitude"),
            });
            continue;
        }
        if sign != -1 && sign != 1 {
            incomparable.push(IncomparableItem {
                subject: measurement.id.clone(),
                reason: format!("sign `{sign}` is neither -1 nor 1"),
            });
            continue;
        }
        groups
            .entry((
                measurement.space.clone(),
                direction_id.to_string(),
                measurement.split.clone(),
                sign,
            ))
            .or_default()
            .push(measurement);
    }

    let mut out = Vec::new();
    for ((space, direction_id, split, sign), mut measurements) in groups {
        let direction = directions[direction_id.as_str()];
        measurements.sort_by(|left, right| {
            left.alpha
                .partial_cmp(&right.alpha)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut seen = BTreeSet::new();
        let duplicate = measurements.iter().any(|measurement| {
            measurement
                .alpha
                .is_some_and(|alpha| !seen.insert(alpha.to_bits()))
        });
        if duplicate {
            incomparable.push(IncomparableItem {
                subject: format!("{space}/{direction_id}/{split}/{sign:+}"),
                reason: "duplicate alpha in the same series".to_string(),
            });
            continue;
        }

        let mut points = Vec::new();
        let mut partial = false;
        let mut negative_kl_texts = 0u64;
        let mut nonfinite = false;
        for measurement in &measurements {
            negative_kl_texts += measurement.numerical_diagnostics.negative_forward_kl_texts.len()
                as u64
                + measurement.numerical_diagnostics.negative_reverse_kl_texts.len() as u64;
            nonfinite |= measurement.numerical_diagnostics.nonfinite;
            if measurement.status != ResponseStatus::Ready {
                partial = true;
                missing.push(format!(
                    "measurement `{}` is `{}`{}",
                    measurement.id,
                    measurement.status.as_str(),
                    measurement
                        .reason
                        .as_deref()
                        .map(|reason| format!(": {reason}"))
                        .unwrap_or_default()
                ));
                continue;
            }
            let Some(delta) = measurement_delta(measurement) else {
                partial = true;
                missing.push(format!(
                    "measurement `{}` lacks a finite nll - baseline_nll",
                    measurement.id
                ));
                continue;
            };
            let Some(alpha) = measurement.alpha else {
                continue;
            };
            points.push(SeriesPoint {
                alpha,
                delta_nll: delta,
                forward_kl: finite(measurement.values.kl_base_to_intervention),
                reverse_kl: finite(measurement.values.kl_intervention_to_base),
                delta_logprob_l2: finite(measurement.values.delta_logprob_l2),
                linearized: finite(measurement.linearized.as_ref().map(|item| item.value)),
                per_text: text_deltas(measurement),
            });
        }
        if points.is_empty() {
            missing.push(format!(
                "series {space}/{direction_id}/{split}/{sign:+} has no usable points"
            ));
            continue;
        }
        let growth = power_law(&points);
        let linearized = linearized_deviation(&points);
        out.push(ResponseSeries {
            space,
            direction: direction_id,
            kind: direction.kind.clone(),
            split,
            sign,
            status: if partial { "partial" } else { "ready" }.to_string(),
            points,
            growth,
            linearized,
            negative_kl_texts,
            nonfinite,
        });
    }
    out
}

pub(super) fn unique_direction_by_kind(
    series: &[ResponseSeries],
    space: &str,
    ambiguous: &BTreeSet<(String, String)>,
    incomparable: &mut Vec<IncomparableItem>,
) -> BTreeMap<String, String> {
    let mut directions: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for item in series.iter().filter(|item| item.space == space) {
        if item.kind.trim().is_empty() {
            incomparable.push(IncomparableItem {
                subject: format!("{space}/{}", item.direction),
                reason: "direction kind is empty; it cannot be matched across spaces".to_string(),
            });
            continue;
        }
        if ambiguous.contains(&(space.to_string(), item.kind.clone())) {
            continue;
        }
        directions
            .entry(item.kind.clone())
            .or_default()
            .insert(item.direction.clone());
    }
    directions
        .into_iter()
        .filter_map(|(kind, directions)| {
            if directions.len() == 1 {
                directions.into_iter().next().map(|direction| (kind, direction))
            } else {
                None
            }
        })
        .collect()
}

/// Declared directions with the same kind in one space cannot be matched
/// unambiguously, even when only one of them has measurements.
pub(super) fn direction_ambiguities(
    batch: &ResponseBatch,
    spaces: &BTreeMap<&str, &ResponseSpace>,
    incomparable: &mut Vec<IncomparableItem>,
) -> BTreeSet<(String, String)> {
    let mut groups: BTreeMap<(&str, &str), BTreeSet<&str>> = BTreeMap::new();
    for direction in &batch.directions {
        if !spaces.contains_key(direction.space.as_str()) {
            continue;
        }
        groups
            .entry((direction.space.as_str(), direction.kind.as_str()))
            .or_default()
            .insert(direction.id.as_str());
    }
    let mut ambiguous = BTreeSet::new();
    for ((space, kind), directions) in groups {
        if directions.len() > 1 {
            ambiguous.insert((space.to_string(), kind.to_string()));
            incomparable.push(IncomparableItem {
                subject: format!("{space}/{kind}"),
                reason: format!(
                    "direction kind `{kind}` has {} declared directions; matching is ambiguous",
                    directions.len()
                ),
            });
        }
    }
    ambiguous
}

pub(super) fn series_point<'a>(series: &'a ResponseSeries, alpha: f64) -> Option<&'a SeriesPoint> {
    series
        .points
        .iter()
        .find(|point| point.alpha.to_bits() == alpha.to_bits())
}

fn text_map(point: &SeriesPoint) -> BTreeMap<usize, f64> {
    point
        .per_text
        .iter()
        .map(|text| (text.index, text.delta_nll))
        .collect()
}

pub(super) fn per_text_agreement(a_points: &[&SeriesPoint], b_points: &[&SeriesPoint]) -> Option<f64> {
    let mut agree = 0usize;
    let mut total = 0usize;
    for (a, b) in a_points.iter().zip(b_points) {
        let a_text = text_map(a);
        let b_text = text_map(b);
        for (index, a_delta) in &a_text {
            let Some(b_delta) = b_text.get(index) else {
                continue;
            };
            if *a_delta == 0.0 || *b_delta == 0.0 {
                continue;
            }
            total += 1;
            if a_delta.signum() == b_delta.signum() {
                agree += 1;
            }
        }
    }
    (total > 0).then(|| agree as f64 / total as f64)
}

pub(super) fn mean_text_sd(points: &[&SeriesPoint]) -> Option<f64> {
    mean_option(
        points
            .iter()
            .filter_map(|point| sample_sd(&point.per_text.iter().map(|text| text.delta_nll).collect::<Vec<_>>())),
    )
}

