//! 统计核心：归一化、熵、有效专家、CV、JS 散度、整报与跨 run 对比。
//!
//! 所有公式都在 [`crate`] 文档里写明；这里只做数值实现与校验。
//! 「是否漂移」只在调用方声明阈值时给出；否则 `undetermined`。

use std::collections::{BTreeMap, BTreeSet};

use crate::schema::{
    CompareVerdict, LayerJs, LayerMetrics, MetricsSource, ReportStatus, RouteCompare,
    RouteLayerInput, RouteReport, RouteSnapshot, SkippedLayer, SCHEMA_COMPARE, SCHEMA_LAYER,
    SCHEMA_REPORT, SCHEMA_SNAPSHOT,
};
use crate::RouteError;

fn validate_snapshot(snapshot: &RouteSnapshot) -> Result<(), RouteError> {
    if snapshot.schema != SCHEMA_SNAPSHOT {
        return Err(RouteError::UnknownSchema {
            expected: SCHEMA_SNAPSHOT,
            got: snapshot.schema.clone(),
        });
    }
    if snapshot.layers.is_empty() {
        return Err(RouteError::EmptySnapshot);
    }
    let mut seen = BTreeSet::new();
    for layer in &snapshot.layers {
        if layer.n_experts == 0 {
            return Err(RouteError::ZeroExperts { layer: layer.layer });
        }
        if !seen.insert(layer.layer) {
            return Err(RouteError::DuplicateLayer { layer: layer.layer });
        }
    }
    Ok(())
}

fn normalize(values: &[f64], layer: u32, expected_len: Option<usize>) -> Result<Vec<f64>, RouteError> {
    if let Some(expected) = expected_len {
        if values.len() != expected {
            return Err(RouteError::HistogramLength {
                layer,
                len: values.len(),
                n_experts: expected,
            });
        }
    }
    let mut total = 0.0;
    for value in values {
        if !value.is_finite() {
            return Err(RouteError::NonFiniteUsage { layer, value: *value });
        }
        if *value < 0.0 {
            return Err(RouteError::NegativeUsage { layer, value: *value });
        }
        total += *value;
    }
    if total <= 0.0 {
        return Err(RouteError::ZeroUsage { layer });
    }
    Ok(values.iter().map(|value| value / total).collect())
}

fn entropy_nats(p: &[f64]) -> f64 {
    let mut h = 0.0;
    for value in p {
        if *value > 0.0 {
            h -= value * value.ln();
        }
    }
    h.max(0.0)
}

fn layer_metrics(layer: &RouteLayerInput) -> Result<LayerMetrics, RouteError> {
    let n = layer.n_experts;
    let n_f = n as f64;
    let ln_e = if n > 1 { n_f.ln() } else { 0.0 };

    let mut metrics = LayerMetrics {
        schema: SCHEMA_LAYER.to_string(),
        layer: layer.layer,
        n_experts: n,
        source: MetricsSource::Absent,
        usage_entropy_nats: None,
        usage_entropy_norm: None,
        effective_experts: None,
        dead_experts: None,
        dead_fraction: None,
        load_cv: None,
        max_share: None,
        min_share: None,
        missing: Vec::new(),
    };

    if let Some(usage) = &layer.usage {
        let p = normalize(usage, layer.layer, Some(n))?;
        let h = entropy_nats(&p);
        let norm = if n > 1 { h / ln_e } else { 0.0 };
        let dead = p.iter().filter(|value| **value == 0.0).count();
        let sum_sq: f64 = p.iter().map(|value| value * value).sum();
        let cv = (n_f * sum_sq - 1.0).max(0.0).sqrt();
        let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min = p.iter().copied().fold(f64::INFINITY, f64::min);
        metrics.source = MetricsSource::Histogram;
        metrics.usage_entropy_nats = Some(h);
        metrics.usage_entropy_norm = Some(norm.clamp(0.0, 1.0));
        metrics.effective_experts = Some(h.exp());
        metrics.dead_experts = Some(dead);
        metrics.dead_fraction = Some(dead as f64 / n_f);
        metrics.load_cv = Some(cv);
        metrics.max_share = Some(max);
        metrics.min_share = Some(min);
        return Ok(metrics);
    }

    if let Some(summary) = &layer.summary {
        let mut norm = summary.usage_entropy_norm;
        let mut nats = summary.usage_entropy_nats;
        if let Some(value) = nats {
            if !value.is_finite() {
                return Err(RouteError::NonFiniteUsage {
                    layer: layer.layer,
                    value,
                });
            }
        }
        if let Some(value) = norm {
            if !value.is_finite() || !(-1e-9..=1.0 + 1e-9).contains(&value) {
                return Err(RouteError::EntropyNormOutOfRange {
                    layer: layer.layer,
                    value,
                });
            }
        }
        if norm.is_none() && nats.is_some() && n > 1 {
            norm = nats.map(|value| value / ln_e);
        }
        if nats.is_none() && norm.is_some() {
            nats = norm.map(|value| value * ln_e);
        }
        if let Some(dead) = summary.dead_experts {
            if dead > n {
                return Err(RouteError::DeadExpertsOutOfRange {
                    layer: layer.layer,
                    dead,
                    n_experts: n,
                });
            }
            metrics.dead_experts = Some(dead);
            metrics.dead_fraction = Some(dead as f64 / n_f);
        } else {
            metrics.missing.push("dead_experts".to_string());
        }
        metrics.source = MetricsSource::Summary;
        metrics.missing.push("usage_histogram".to_string());
        metrics.missing.push("load_cv".to_string());
        if let Some(value) = nats {
            metrics.usage_entropy_nats = Some(value);
        } else {
            metrics.missing.push("usage_entropy_nats".to_string());
        }
        if let Some(value) = norm {
            metrics.usage_entropy_norm = Some(value.clamp(0.0, 1.0));
            metrics.effective_experts = Some((value * ln_e).exp());
        } else {
            metrics.missing.push("usage_entropy_norm".to_string());
        }
        if let Some(value) = summary.max_freq_expert {
            if !value.is_finite() {
                return Err(RouteError::NonFiniteUsage {
                    layer: layer.layer,
                    value,
                });
            }
            metrics.max_share = Some(value);
        } else {
            metrics.missing.push("max_share".to_string());
        }
        if let Some(value) = summary.min_freq_expert {
            if !value.is_finite() {
                return Err(RouteError::NonFiniteUsage {
                    layer: layer.layer,
                    value,
                });
            }
            metrics.min_share = Some(value);
        } else {
            metrics.missing.push("min_share".to_string());
        }
        return Ok(metrics);
    }

    metrics
        .missing
        .push("usage_histogram".to_string());
    metrics.missing.push("usage_summary".to_string());
    Ok(metrics)
}

/// 计算整份快照的逐层度量与汇总。
pub fn report(snapshot: &RouteSnapshot) -> Result<RouteReport, RouteError> {
    validate_snapshot(snapshot)?;
    let mut layers: Vec<&RouteLayerInput> = snapshot.layers.iter().collect();
    layers.sort_by_key(|layer| layer.layer);

    let mut per_layer = Vec::with_capacity(layers.len());
    for layer in &layers {
        per_layer.push(layer_metrics(layer)?);
    }

    let effective: Vec<(u32, f64)> = per_layer
        .iter()
        .filter_map(|layer| layer.effective_experts.map(|value| (layer.layer, value)))
        .collect();
    let norms: Vec<f64> = per_layer
        .iter()
        .filter_map(|layer| layer.usage_entropy_norm)
        .collect();

    let mean_effective_experts = if effective.is_empty() {
        None
    } else {
        Some(effective.iter().map(|(_, value)| *value).sum::<f64>() / effective.len() as f64)
    };
    let mean_entropy_norm = if norms.is_empty() {
        None
    } else {
        Some(norms.iter().sum::<f64>() / norms.len() as f64)
    };

    let total_dead_experts = if per_layer.iter().all(|layer| layer.dead_experts.is_some()) {
        Some(
            per_layer
                .iter()
                .filter_map(|layer| layer.dead_experts)
                .sum::<usize>(),
        )
    } else {
        None
    };

    let worst_layer = effective
        .iter()
        .fold(None::<(u32, f64)>, |best, current| match best {
            Some((_, best_value)) if best_value <= current.1 => best,
            _ => Some(*current),
        })
        .map(|(layer, _)| layer);

    let complete = per_layer.iter().all(|layer| layer.missing.is_empty());

    Ok(RouteReport {
        schema: SCHEMA_REPORT.to_string(),
        model: snapshot.model.clone(),
        run: snapshot.run.clone(),
        n_layers: per_layer.len(),
        per_layer,
        mean_effective_experts,
        mean_entropy_norm,
        total_dead_experts,
        worst_layer,
        status: if complete {
            ReportStatus::Complete
        } else {
            ReportStatus::Partial
        },
    })
}

/// 两个等长使用分布的 Jensen–Shannon 散度（nat）。
///
/// `JS = ½ Σ p ln(p/m) + ½ Σ q ln(q/m)`，`m=(p+q)/2`；输入无需归一化，
/// 内部归一化；零项按 `0 ln 0 = 0` 处理。
pub fn js_divergence(p: &[f64], q: &[f64]) -> Result<f64, RouteError> {
    if p.len() != q.len() {
        return Err(RouteError::JsLengthMismatch {
            left: p.len(),
            right: q.len(),
        });
    }
    let p = normalize(p, 0, None).map_err(|_| {
        RouteError::InvalidDistribution("左侧分布含负值/非有限/总和为 0".to_string())
    })?;
    let q = normalize(q, 0, None).map_err(|_| {
        RouteError::InvalidDistribution("右侧分布含负值/非有限/总和为 0".to_string())
    })?;
    let mut js = 0.0;
    for (left, right) in p.iter().zip(&q) {
        let m = (left + right) / 2.0;
        if m <= 0.0 {
            continue;
        }
        if *left > 0.0 {
            js += 0.5 * left * (left / m).ln();
        }
        if *right > 0.0 {
            js += 0.5 * right * (right / m).ln();
        }
    }
    Ok(js.max(0.0))
}

fn layer_map<'a>(snapshot: &'a RouteSnapshot) -> BTreeMap<u32, &'a RouteLayerInput> {
    snapshot
        .layers
        .iter()
        .map(|layer| (layer.layer, layer))
        .collect()
}

/// 比较两个 run 的同层使用分布。
///
/// `threshold` 为 `None` 时只报数字、判定 `undetermined`；
/// 声明阈值后按 `mean_js <= threshold` 判 `same`，否则 `drifted`。
pub fn compare(
    a: &RouteSnapshot,
    b: &RouteSnapshot,
    threshold: Option<f64>,
) -> Result<RouteCompare, RouteError> {
    validate_snapshot(a)?;
    validate_snapshot(b)?;
    if let Some(value) = threshold {
        if !value.is_finite() || value < 0.0 {
            return Err(RouteError::InvalidThreshold(value));
        }
    }

    let map_a = layer_map(a);
    let map_b = layer_map(b);
    let mut keys: BTreeSet<u32> = BTreeSet::new();
    keys.extend(map_a.keys().copied());
    keys.extend(map_b.keys().copied());

    let mut per_layer_js = Vec::new();
    let mut skipped_layers = Vec::new();
    for layer in keys {
        match (map_a.get(&layer), map_b.get(&layer)) {
            (None, Some(_)) => skipped_layers.push(SkippedLayer {
                layer,
                reason: "missing_in_run_a".to_string(),
            }),
            (Some(_), None) => skipped_layers.push(SkippedLayer {
                layer,
                reason: "missing_in_run_b".to_string(),
            }),
            (Some(left), Some(right)) => {
                if left.n_experts != right.n_experts {
                    skipped_layers.push(SkippedLayer {
                        layer,
                        reason: format!("n_experts_mismatch:{}vs{}", left.n_experts, right.n_experts),
                    });
                    continue;
                }
                let (Some(usage_a), Some(usage_b)) = (&left.usage, &right.usage) else {
                    let reason = if left.usage.is_none() {
                        "no_usage_histogram_in_a"
                    } else {
                        "no_usage_histogram_in_b"
                    };
                    skipped_layers.push(SkippedLayer {
                        layer,
                        reason: reason.to_string(),
                    });
                    continue;
                };
                let js = js_divergence(usage_a, usage_b)?;
                per_layer_js.push(LayerJs { layer, js });
            }
            (None, None) => {}
        }
    }

    let mean_js = if per_layer_js.is_empty() {
        None
    } else {
        Some(per_layer_js.iter().map(|item| item.js).sum::<f64>() / per_layer_js.len() as f64)
    };
    let max_js = per_layer_js
        .iter()
        .map(|item| item.js)
        .fold(None, |acc, value| Some(acc.map_or(value, |best: f64| best.max(value))));

    let (verdict, reason) = match (threshold, mean_js) {
        (None, _) => (
            CompareVerdict::Undetermined,
            "no_threshold_declared".to_string(),
        ),
        (Some(_), None) => (
            CompareVerdict::Undetermined,
            "no_comparable_layers".to_string(),
        ),
        (Some(limit), Some(mean)) => {
            if mean <= limit {
                (CompareVerdict::Same, format!("mean_js<=threshold({limit})"))
            } else {
                (CompareVerdict::Drifted, format!("mean_js>threshold({limit})"))
            }
        }
    };

    Ok(RouteCompare {
        schema: SCHEMA_COMPARE.to_string(),
        run_a: a.run.clone(),
        run_b: b.run.clone(),
        comparable_layers: per_layer_js.len(),
        skipped_layers,
        per_layer_js,
        mean_js,
        max_js,
        threshold,
        verdict,
        verdict_reason: reason,
    })
}

#[cfg(test)]
mod tests;
