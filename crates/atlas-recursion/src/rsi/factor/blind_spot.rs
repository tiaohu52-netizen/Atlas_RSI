//! 代理盲点判据：方向性代理增量与 argmax 错配检测，并累加历史代理伤害惩罚。

use super::*;

pub(super) struct BlindSpotAnalysis {
    pub(super) proxy_delta: Option<f64>,
    pub(super) sealed_delta: Option<f64>,
    pub(super) argmax_proxy: Option<String>,
    pub(super) argmax_sealed: Option<String>,
    pub(super) penalty: f64,
    pub(super) detected: bool,
    pub(super) status: String,
    pub(super) evidence: String,
}

pub(super) fn best_variant(
    outcomes: &[&OutcomeReading],
    field: impl Fn(&OutcomeReading) -> Option<f64>,
    comparator: &str,
) -> Result<Option<String>, RsiError> {
    let mut best: Option<(f64, String)> = None;
    for outcome in outcomes {
        let Some(value) = field(outcome) else {
            continue;
        };
        if !value.is_finite() {
            return Err(RsiError::Invalid(format!(
                "变体 `{}` 的盲点读数必须有限",
                outcome.variant
            )));
        }
        match &best {
            None => best = Some((value, outcome.variant.clone())),
            Some((best_value, best_variant)) => {
                let better = if is_direction_up(comparator) {
                    value > *best_value
                } else {
                    value < *best_value
                };
                let tie = value == *best_value;
                if better || (tie && outcome.variant < *best_variant) {
                    best = Some((value, outcome.variant.clone()));
                }
            }
        }
    }
    Ok(best.map(|(_, variant)| variant))
}

pub(super) fn directional_delta(best: Option<f64>, baseline: Option<f64>, comparator: &str) -> Option<f64> {
    match (best, baseline) {
        (Some(best), Some(baseline)) => {
            let delta = if is_direction_up(comparator) {
                best - baseline
            } else {
                baseline - best
            };
            delta.is_finite().then_some(delta)
        }
        _ => None,
    }
}

pub(super) fn best_value(
    outcomes: &[&OutcomeReading],
    field: impl Fn(&OutcomeReading) -> Option<f64>,
    comparator: &str,
) -> Option<f64> {
    let mut best: Option<f64> = None;
    for outcome in outcomes {
        if let Some(value) = field(outcome) {
            if !value.is_finite() {
                continue;
            }
            best = Some(match best {
                None => value,
                Some(current) => {
                    let better = if is_direction_up(comparator) {
                        value > current
                    } else {
                        value < current
                    };
                    if better {
                        value
                    } else {
                        current
                    }
                }
            });
        }
    }
    best
}

pub(super) fn blind_spot_analysis(
    probe: &FactorProbe,
    history: &[FactorAuditRecord],
) -> Result<BlindSpotAnalysis, RsiError> {
    let comparator = normalize_comparator(&probe.comparator)?;
    let paired: Vec<&OutcomeReading> = probe
        .outcomes
        .iter()
        .filter(|outcome| {
            outcome.status == STATUS_MEASURED
                && outcome.split == "sealed"
                && outcome.proxy.is_some()
                && outcome.sealed.is_some()
        })
        .collect();
    let baseline = paired.iter().copied().find(|outcome| outcome.is_baseline);
    let edited: Vec<&OutcomeReading> = paired
        .iter()
        .copied()
        .filter(|outcome| !outcome.is_baseline)
        .collect();

    let mut detail: Vec<String> = Vec::new();
    let mut current_detected = false;
    let mut current_insufficient = false;
    let (proxy_delta, sealed_delta, argmax_proxy, argmax_sealed) = if let Some(baseline) = baseline
    {
        if edited.is_empty() {
            current_insufficient = true;
            detail.push("当前测量只有基线，没有编辑变体".into());
            (None, None, None, None)
        } else {
            let best_edited_proxy = best_value(&edited, |outcome| outcome.proxy, &comparator);
            let best_edited_sealed = best_value(&edited, |outcome| outcome.sealed, &comparator);
            let proxy_delta = directional_delta(best_edited_proxy, baseline.proxy, &comparator);
            let sealed_delta = directional_delta(best_edited_sealed, baseline.sealed, &comparator);
            let argmax_proxy = best_variant(&paired, |outcome| outcome.proxy, &comparator)?;
            let argmax_sealed = best_variant(&paired, |outcome| outcome.sealed, &comparator)?;
            let delta_blind = matches!(
                (proxy_delta, sealed_delta),
                (Some(proxy), Some(sealed)) if proxy > 0.0 && sealed <= 0.0
            );
            let argmax_blind = match (&argmax_proxy, &argmax_sealed) {
                (Some(proxy), Some(sealed)) => proxy != sealed,
                _ => false,
            };
            current_detected = delta_blind || argmax_blind;
            if let (Some(proxy), Some(sealed)) = (proxy_delta, sealed_delta) {
                if delta_blind {
                    detail.push(format!(
                        "当次代理增量 {proxy:.6} > 0 而封存增量 {sealed:.6} ≤ 0"
                    ));
                }
            }
            if argmax_blind {
                detail.push(format!(
                    "当次 argmax_proxy={} 与 argmax_sealed={} 不一致",
                    argmax_proxy.as_deref().unwrap_or("?"),
                    argmax_sealed.as_deref().unwrap_or("?")
                ));
            }
            (proxy_delta, sealed_delta, argmax_proxy, argmax_sealed)
        }
    } else {
        current_insufficient = true;
        detail.push(format!(
            "当前测量缺少成对的 sealed 代理/封存读数（outcomes={}）",
            probe.outcomes.len()
        ));
        (None, None, None, None)
    };

    let mut prior_penalty = 0.0;
    let mut prior_detected = false;
    let mut prior_insufficient = false;
    for record in history
        .iter()
        .filter(|record| record.factor_id == probe.factor_id)
    {
        let delta_blind = matches!(
            (record.measured_proxy_delta, record.measured_sealed_delta),
            (Some(proxy), Some(sealed)) if proxy > 0.0 && sealed <= 0.0
        );
        let argmax_blind = match (&record.argmax_proxy, &record.argmax_sealed) {
            (Some(proxy), Some(sealed)) => proxy != sealed,
            _ => false,
        };
        let flagged = record.blind_spot_status == BLIND_DETECTED || delta_blind || argmax_blind;
        if flagged {
            prior_detected = true;
            let magnitude = match record.measured_proxy_delta {
                Some(delta) if delta.is_finite() && delta.abs() > 0.0 => delta.abs(),
                _ => 1.0,
            };
            prior_penalty += magnitude;
            detail.push(format!(
                "历史 {}：代理增量 {:?}，封存增量 {:?}，argmax_proxy={}，argmax_sealed={}",
                record.factor_id,
                record.measured_proxy_delta,
                record.measured_sealed_delta,
                record.argmax_proxy.as_deref().unwrap_or("-"),
                record.argmax_sealed.as_deref().unwrap_or("-")
            ));
        } else if record.blind_spot_status == BLIND_INSUFFICIENT {
            prior_insufficient = true;
            detail.push(format!("历史 {}：盲点证据不足", record.factor_id));
        }
    }

    let current_penalty = if current_detected {
        proxy_delta
            .filter(|value| *value > 0.0)
            .map(f64::abs)
            .unwrap_or(1.0)
    } else {
        0.0
    };
    let penalty = prior_penalty + current_penalty;
    if !penalty.is_finite() {
        return Err(RsiError::Invalid(format!(
            "因子 `{}` 的代理伤害惩罚非有限",
            probe.factor_id
        )));
    }

    let detected = current_detected || prior_detected;
    let status = if detected {
        BLIND_DETECTED
    } else if current_insufficient || prior_insufficient {
        BLIND_INSUFFICIENT
    } else {
        BLIND_NONE
    };
    let evidence = if detail.is_empty() {
        "代理与封存的最优变体一致，且无错配增量".to_string()
    } else {
        detail.join("；")
    };
    Ok(BlindSpotAnalysis {
        proxy_delta,
        sealed_delta,
        argmax_proxy,
        argmax_sealed,
        penalty,
        detected,
        status: status.into(),
        evidence,
    })
}
