use std::collections::BTreeMap;

use super::super::measure::{resolve_arm, FitnessMeasurement};
use super::super::null::check as check_null_band;
use super::super::types::*;
use crate::verdict::registry::OperatorRegistry;
use crate::verdict::Identifiability;

pub(crate) fn reachability_gate(
    coverage: &FitnessCoverage,
    thresholds: &FitnessThresholds,
    missing: &mut Vec<String>,
) -> GateCheck {
    if coverage.value.is_none() {
        missing.push("coverage".to_string());
    }
    let hidden_constant = coverage.capacity_basis.as_deref() == Some("hidden_constant_vector");
    let hidden_sparse = coverage.capacity_basis.as_deref() == Some("hidden_sparse_ternary");
    let hidden_space = hidden_constant || hidden_sparse;
    let (capacity, label) = if hidden_constant {
        (coverage.capacity_h, "capacity_h（H 空间常量向量）")
    } else if hidden_sparse {
        (coverage.capacity_h, "capacity_h（H 空间稀疏三值支撑）")
    } else {
        (coverage.capacity, "capacity（权重秩-r）")
    };
    if capacity.is_none() {
        missing.push(
            if hidden_space {
                "capacity_h"
            } else {
                "capacity"
            }
            .to_string(),
        );
    }
    match (coverage.value, capacity) {
        (Some(value), Some(capacity))
            if value > 0.0
                && value >= thresholds.coverage_floor
                && capacity >= thresholds.capacity_floor =>
        {
            GateCheck {
                name: "reachability".to_string(),
                status: GateStatus::Pass,
                value: Some(capacity),
                threshold: Some(thresholds.capacity_floor),
                why: format!(
                    "coverage {value:.4} ≥ {:.4}，{label} {capacity:.4} ≥ {:.4}",
                    thresholds.coverage_floor, thresholds.capacity_floor
                ),
            }
        }
        (Some(value), Some(capacity)) => GateCheck {
            name: "reachability".to_string(),
            status: GateStatus::Fail,
            value: Some(capacity),
            threshold: Some(thresholds.capacity_floor),
            why: format!(
                "coverage {value:.4} / {label} {capacity:.4} 未达结构可达门槛（coverage ≥ {:.4}，capacity ≥ {:.4}）",
                thresholds.coverage_floor, thresholds.capacity_floor
            ),
        },
        _ => GateCheck {
            name: "reachability".to_string(),
            status: GateStatus::Missing,
            value: None,
            threshold: Some(thresholds.capacity_floor),
            why: format!("缺 coverage 或 {label}，不能判结构可达"),
        },
    }
}

pub(crate) fn support_gate(
    damage: &Damage,
    thresholds: &FitnessThresholds,
    missing: &mut Vec<String>,
) -> GateCheck {
    match damage.tail_body {
        Some(value) if value <= thresholds.damage_floor => GateCheck {
            name: "support_preservation".to_string(),
            status: GateStatus::Pass,
            value: Some(value),
            threshold: Some(thresholds.damage_floor),
            why: format!("tail/body 损伤 {value:.4} ≤ {:.4}", thresholds.damage_floor),
        },
        Some(value) => GateCheck {
            name: "support_preservation".to_string(),
            status: GateStatus::Fail,
            value: Some(value),
            threshold: Some(thresholds.damage_floor),
            why: format!(
                "tail/body 损伤 {value:.4} > {:.4}：先保护支撑，不进入排序",
                thresholds.damage_floor
            ),
        },
        None => {
            missing.push("tail_body_damage".to_string());
            GateCheck {
                name: "support_preservation".to_string(),
                status: GateStatus::Missing,
                value: None,
                threshold: Some(thresholds.damage_floor),
                why: "缺 tail/body 分片损伤".to_string(),
            }
        }
    }
}

pub(crate) fn generalization_gate(
    generalization: &Generalization,
    thresholds: &FitnessThresholds,
    missing: &mut Vec<String>,
) -> GateCheck {
    match (
        generalization.holdout_delta,
        generalization.gap,
        generalization.train_loss,
    ) {
        (Some(holdout_delta), Some(gap), Some(_))
            if holdout_delta <= thresholds.generalization_floor
                && gap <= thresholds.train_gap_floor =>
        {
            GateCheck {
                name: "generalization".to_string(),
                status: GateStatus::Pass,
                value: Some(holdout_delta),
                threshold: Some(thresholds.generalization_floor),
                why: format!(
                    "holdout delta {holdout_delta:+.4} ≤ {:.4}，train-gap {gap:.4} ≤ {:.4}",
                    thresholds.generalization_floor, thresholds.train_gap_floor
                ),
            }
        }
        (Some(holdout_delta), Some(gap), Some(_)) => GateCheck {
            name: "generalization".to_string(),
            status: GateStatus::Fail,
            value: Some(holdout_delta),
            threshold: Some(thresholds.generalization_floor),
            why: format!(
                "holdout delta {holdout_delta:+.4} / train-gap {gap:.4} 超限（{:.4} / {:.4}）",
                thresholds.generalization_floor, thresholds.train_gap_floor
            ),
        },
        _ => {
            missing.push("loss_curve".to_string());
            GateCheck {
                name: "generalization".to_string(),
                status: GateStatus::Missing,
                value: None,
                threshold: Some(thresholds.generalization_floor),
                why: "缺 loss_curve，无法算训练-留出间隔".to_string(),
            }
        }
    }
}

pub(crate) fn identifiability_gate(
    measurement: &FitnessMeasurement,
    mode: &str,
    operator: &str,
    overall_delta: f64,
    thresholds: &FitnessThresholds,
    missing: &mut Vec<String>,
) -> (GateCheck, Identifiability) {
    let band = measurement
        .null
        .get(mode)
        .or_else(|| measurement.null.get(operator));
    match band {
        None => {
            missing.push("matched_null_band".to_string());
            (
                GateCheck {
                    name: "identifiability".to_string(),
                    status: GateStatus::Missing,
                    value: None,
                    threshold: Some(thresholds.identifiability_z),
                    why: "缺 matched null band：效应不可辨识，不能给正判决".to_string(),
                },
                Identifiability {
                    band: None,
                    status: "not_measured".to_string(),
                },
            )
        }
        Some(band) if !band.mean.is_finite() || !band.sd.is_finite() || band.sd <= 0.0 => {
            missing.push("matched_null_band".to_string());
            (
                GateCheck {
                    name: "identifiability".to_string(),
                    status: GateStatus::Missing,
                    value: None,
                    threshold: Some(thresholds.identifiability_z),
                    why: format!(
                        "null band 的 mean/sd 无效：mean={} sd={}",
                        band.mean, band.sd
                    ),
                },
                Identifiability {
                    band: None,
                    status: "invalid".to_string(),
                },
            )
        }
        Some(band) => {
            if let Err(reason) = check_null_band(
                band,
                operator,
                &measurement.model,
                &measurement.corpus,
                &measurement.args,
            ) {
                missing.push("matched_null_band".to_string());
                return (
                    GateCheck {
                        name: "identifiability".to_string(),
                        status: GateStatus::Missing,
                        value: None,
                        threshold: Some(thresholds.identifiability_z),
                        why: format!("matched null 不成立：{reason}；效应不可辨识"),
                    },
                    Identifiability {
                        band: None,
                        status: "unmatched".to_string(),
                    },
                );
            }
            let z = (overall_delta - band.mean) / band.sd;
            let status = if z >= thresholds.identifiability_z {
                GateStatus::Pass
            } else {
                GateStatus::Fail
            };
            (
                GateCheck {
                    name: "identifiability".to_string(),
                    status,
                    value: Some(z),
                    threshold: Some(thresholds.identifiability_z),
                    why: format!(
                        "null mean {:.4} sd {:.4} n {} source {}；z={z:.2}",
                        band.mean, band.sd, band.n, band.source
                    ),
                },
                Identifiability {
                    band: Some([band.mean - band.sd, band.mean + band.sd]),
                    status: if status == GateStatus::Pass {
                        "measured"
                    } else {
                        "below_floor"
                    }
                    .to_string(),
                },
            )
        }
    }
}

pub(crate) fn interaction_of(
    measurement: &FitnessMeasurement,
    mode: &str,
    combined_delta_ce: f64,
    registry: &OperatorRegistry,
) -> (Option<Interaction>, bool) {
    let components = match resolve_arm(registry, mode) {
        Ok(arm) => arm.components,
        Err(_) => return (None, false),
    };
    if components.is_empty() {
        return (None, false);
    }
    let mut values = BTreeMap::new();
    for component in &components {
        let arm = match measurement.arms.get(component) {
            Some(arm) => arm,
            None => return (None, true),
        };
        let delta = match arm.delta_ce.get("__overall__") {
            Some(delta) if delta.is_finite() => *delta,
            _ => return (None, true),
        };
        values.insert(component.clone(), delta);
    }
    let expected: f64 = values.values().sum();
    (
        Some(Interaction {
            components: components.clone(),
            component_delta_ce: values,
            combined_delta_ce,
            delta_delta: combined_delta_ce - expected,
        }),
        false,
    )
}

pub(crate) fn verdict_of(gates: &[GateCheck]) -> FitnessStatus {
    if let Some(gate) = gates.iter().find(|gate| gate.status == GateStatus::Fail) {
        return match gate.name.as_str() {
            "reachability" => FitnessStatus::StructurallyExcluded,
            "support_preservation" => FitnessStatus::SupportDamaged,
            "generalization" => FitnessStatus::Overfit,
            "identifiability" => FitnessStatus::NotIdentifiable,
            _ => FitnessStatus::NeedsMeasurement,
        };
    }
    if gates.iter().any(|gate| gate.status == GateStatus::Missing) {
        return FitnessStatus::NeedsMeasurement;
    }
    FitnessStatus::Train
}

pub(crate) fn verdict_why(
    verdict: FitnessStatus,
    damage: &Damage,
    generalization: &Generalization,
) -> String {
    match verdict {
        FitnessStatus::Train => "四门通过；可以在 token_ce 测度下排序".to_string(),
        FitnessStatus::StructurallyExcluded => {
            "结构可达失败：先补算子覆盖，不能进入后续打分".to_string()
        }
        FitnessStatus::SupportDamaged => format!(
            "尾部损伤 {:.4} 超限：先保护支撑，不能进入排序",
            damage.tail_body.unwrap_or(f64::NAN)
        ),
        FitnessStatus::Overfit => format!(
            "泛化失败：holdout delta {:+.4}，train-gap {:+.4}",
            generalization.holdout_delta.unwrap_or(f64::NAN),
            generalization.gap.unwrap_or(f64::NAN)
        ),
        FitnessStatus::NotIdentifiable => "前门通过但效应不可辨识：不能给正判决".to_string(),
        FitnessStatus::NeedsMeasurement => "缺关键测量：不能判定".to_string(),
    }
}
