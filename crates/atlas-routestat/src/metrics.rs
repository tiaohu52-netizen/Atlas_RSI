//! 统计核心：归一化、熵、有效专家、CV、JS 散度、整报与跨 run 对比。
//!
//! 所有公式都在 [`crate`] 文档里写明；这里只做数值实现与校验。
//! 「是否漂移」只在调用方声明阈值时给出；否则 `undetermined`。

use std::collections::{BTreeMap, BTreeSet};

use atlas_formula::Value;
use serde_json::json;

use crate::schema::{
    CompareVerdict, LayerJs, LayerMetrics, MetricsSource, ReportStatus, RouteCompare,
    RouteLayerInput, RouteReport, RouteSnapshot, SkippedLayer, SCHEMA_COMPARE, SCHEMA_LAYER,
    SCHEMA_REPORT, SCHEMA_SNAPSHOT,
};
use crate::RouteError;

/// 公共执行切片：公式 id → 有限标量读数。
///
/// 未登记 / 载荷不合约 / 读数非有限都以 NaN 传播，不折成数字：调用方见到 NaN 就知道
/// 这一读数不可用，不会被一个看似合理的 0 骗过去。
fn formula_scalar(name: &str, args: &[Value]) -> f64 {
    match atlas_compute::eval_finite_scalar(name, args) {
        Ok(value) => value,
        Err(_) => f64::NAN,
    }
}

/// 计数型读数：公式返回的 `count` 必须是非负整数。
///
/// 不四舍五入、不截断：带小数的计数说明绑定口径错了，这里具名失败而不是把 2.7
/// 说成 2。
fn formula_count(name: &str, args: &[Value]) -> Result<usize, RouteError> {
    let value = formula_scalar(name, args);
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
        return Err(RouteError::FormulaFailure {
            formula: name.to_string(),
            reason: format!("count 读数不是非负整数：{value}"),
        });
    }
    Ok(value as usize)
}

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

/// 香农熵（nat）的定义只有一份：`crates/atlas-formula/formulas/model_math.atlas` 的
/// `entropy(p, floor) = 0.0 - sum(p .* log(clamp(p, floor, 1.0)), vocab)`。
///
/// `floor` 取最小正次正规数 `2^-1074`：clamp 对任何正概率是恒等，零项按 `0 ln 0 = 0`
/// 归零（公式在 H = 0 给规范正零）。`max(0.0)` 是本 crate 的调用方口径，保留。
fn entropy_nats(p: &[f64]) -> f64 {
    // 公共执行切片：公式对非有限载荷报错；以 NaN 传播，不折成 0。
    let value = formula_scalar(
        "entropy",
        &[Value::Vector(p.to_vec()), Value::Scalar(f64::from_bits(1))],
    );
    if value.is_nan() {
        value
    } else {
        value.max(0.0)
    }
}

/// 负载 CV 的生产口径：已登记的 `moe_load_cv_clamped`，不是无 clamp 的 `moe_load_cv`。
///
/// 公式定义只有一份：`crates/atlas-formula/formulas/moe.atlas` 的
/// `moe_load_cv_clamped(shares, n_experts) = sqrt(max(n_experts·Σq² − 1.0, 0.0))`。
/// 严格式 `moe_load_cv`（同文件）没有 clamp：完全均衡负载在浮点左 fold 下会给出
/// `E·Σq² − 1 ∈ [−2.2e-16, −1.1e-16]`（实测 E=19/21/35/38/39/42/43/49），而求值器的
/// `sqrt` 对负操作数直接报错（实数范围内无定义）——生产路径因此取 clamped 登记式，
/// 本 crate 不是 `moe_load_cv` 的生产方。
///
/// `max(0.0)` 与 NaN 放行是本 crate 的调用方口径（与 `entropy_nats` 同一条 guard）：
/// 求值失败以 NaN 传播，不折成 0。
pub const LOAD_CV_FORMULA: &str = "moe_load_cv_clamped";

#[cfg(test)]
mod probe {
    //! 契约测试探针：记录**确实经公式库求值**的次数；生产构建为空实现。
    use std::cell::Cell;

    thread_local! {
        static LOAD_CV_EVAL_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    /// 记录一次成功的公式求值。
    pub(crate) fn record() {
        LOAD_CV_EVAL_COUNT.with(|count| count.set(count.get() + 1));
    }

    /// 本线程累计的公式求值次数。
    pub(crate) fn count() -> usize {
        LOAD_CV_EVAL_COUNT.with(Cell::get)
    }

    /// 清零本线程的求值记录。
    pub(crate) fn reset() {
        LOAD_CV_EVAL_COUNT.with(|count| count.set(0));
    }
}

#[cfg(not(test))]
mod probe {
    //! 生产构建不记录求值探针（零成本）。
    /// 生产构建里没有可记录的求值探针。
    pub(crate) fn record() {}
}

#[cfg(test)]
/// 契约测试：本线程累计的公式求值次数。
pub(crate) fn load_cv_eval_count() -> usize {
    probe::count()
}

#[cfg(test)]
/// 契约测试：清零本线程的公式求值记录。
pub(crate) fn reset_load_cv_eval_count() {
    probe::reset()
}

fn load_cv(p: &[f64], n_f: f64) -> f64 {
    let value = formula_scalar(
        LOAD_CV_FORMULA,
        &[Value::Vector(p.to_vec()), Value::Scalar(n_f)],
    );
    if value.is_nan() {
        // 公式对不可求值的载荷报错；以 NaN 传播，不折成 0（no_silent_fallback）。
        return value;
    }
    // 探针只记成功的求值：契约测试锁「每层恰经公式库求值一次」。
    probe::record();
    value.max(0.0)
}

/// 逐量公式绑定（口径与 `atlas-moe` 的 provenance 相同）：
/// 只记**实际经公共执行切片取值**的读数；域分支与未登记量不冒充绑定。
pub fn provenance() -> serde_json::Value {
    json!({
        "evaluator": "atlas_formula",
        "formulas": [
            "entropy",
            "moe_entropy_norm",
            "moe_effective_experts",
            "moe_dead_experts",
            "moe_dead_fraction",
            "moe_load_cv_clamped",
            "moe_max_share",
            "moe_min_share",
        ],
        "formula_bindings": {
            "usage_entropy_nats": "entropy",
            "usage_entropy_norm": "moe_entropy_norm",
            "effective_experts": "moe_effective_experts",
            "dead_experts": "moe_dead_experts",
            "dead_fraction": "moe_dead_fraction",
            "load_cv": "moe_load_cv_clamped",
            "max_share": "moe_max_share",
            "min_share": "moe_min_share",
        },
    })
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
        let floor = Value::Scalar(f64::from_bits(1));
        let shares = Value::Vector(p.clone());
        // 定义域分支：E = 1 时 ln E = 0，`moe_entropy_norm` 的登记式在实数上无定义；
        // crate 给精确 0（与摘要降级路径 `nats = norm·ln E` 的 0 口径一致）。
        let norm = if n > 1 {
            formula_scalar(
                "moe_entropy_norm",
                &[shares.clone(), Value::Scalar(n_f), floor.clone()],
            )
        } else {
            0.0
        };
        let effective = formula_scalar("moe_effective_experts", &[shares.clone(), floor.clone()]);
        let dead = formula_count("moe_dead_experts", &[shares.clone()])?;
        let dead_fraction = formula_scalar("moe_dead_fraction", &[shares.clone()]);
        let cv = load_cv(&p, n_f);
        let max = formula_scalar("moe_max_share", &[shares.clone()]);
        let min = formula_scalar("moe_min_share", &[shares]);
        metrics.source = MetricsSource::Histogram;
        metrics.usage_entropy_nats = Some(h);
        metrics.usage_entropy_norm = Some(norm.clamp(0.0, 1.0));
        metrics.effective_experts = Some(effective);
        metrics.dead_experts = Some(dead);
        metrics.dead_fraction = Some(dead_fraction);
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

/// 求值入口（`evaluate_*` 命名契约）：assembly 的 invoke 臂直呼本函数。
pub fn evaluate_report(snapshot: &RouteSnapshot) -> Result<RouteReport, RouteError> {
    report(snapshot)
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
