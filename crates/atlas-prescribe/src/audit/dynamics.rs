//! 轨迹动力学：`D_traj,r` 的逐步变化、`ρ/κ`、符号与分叉、饱和顺序。
//!
//! 所有量都是**离散 step 上的读数**，不做曲线拟合；分母为零时写 null。
//! `R1` 是流侧静态量，不进入动力学；`R3/R4` 缺测量，也不进入。

use std::collections::BTreeMap;

use crate::audit::types::{AuditFork, AuditSaturation, AuditStep, RungSaturation, StepRung};

/// 符号判定阈值，避免浮点噪声把 0 判成 ±1。
pub(crate) const SIGN_EPS: f64 = 1e-12;

/// `κ` 的分母阈值：`Δρ_model` 小于它时不计算比率。
pub(crate) const KAPPA_EPS: f64 = 1e-12;

/// 为 step 1..n 填入 `ΔD`、符号与 `κ`。
pub(crate) fn annotate(steps: &mut [AuditStep], active: &[String]) {
    for index in 1..steps.len() {
        let (left, right) = steps.split_at_mut(index);
        let previous = &left[index - 1];
        let current = &mut right[0];
        let mut delta = BTreeMap::new();
        let mut sign = BTreeMap::new();
        let mut kappa = BTreeMap::new();
        for rung in active {
            let previous_rung = step_rung(previous, rung);
            let current_rung = step_rung(current, rung);
            let change = match (
                previous_rung.and_then(|entry| entry.distance),
                current_rung.and_then(|entry| entry.distance),
            ) {
                (Some(before), Some(after)) => Some(after - before),
                _ => None,
            };
            let signed = change.map(|value| {
                if value < -SIGN_EPS {
                    -1
                } else if value > SIGN_EPS {
                    1
                } else {
                    0
                }
            });
            delta.insert(rung.clone(), change);
            sign.insert(rung.clone(), signed);
            let ratio = match (
                previous_rung.and_then(|entry| entry.rho),
                current_rung.and_then(|entry| entry.rho),
                previous.rho_model,
                current.rho_model,
            ) {
                (Some(before), Some(after), Some(model_before), Some(model_after)) => {
                    let denominator = model_after - model_before;
                    if denominator.abs() <= KAPPA_EPS {
                        None
                    } else {
                        Some((after - before) / denominator)
                    }
                }
                _ => None,
            };
            kappa.insert(rung.clone(), ratio);
        }
        current.mixed_sign = sign.values().any(|value| *value == Some(-1))
            && sign.values().any(|value| *value == Some(1));
        current.delta_distance = delta;
        current.sign = sign;
        current.kappa = kappa;
    }
}

/// 首次混合符号事件；`positive` 是距离下降（靠近理想轨迹）的档位。
pub(crate) fn fork(steps: &[AuditStep]) -> AuditFork {
    for step in steps.iter().skip(1) {
        if !step.mixed_sign {
            continue;
        }
        let positive: Vec<String> = step
            .sign
            .iter()
            .filter(|(_, value)| **value == Some(-1))
            .map(|(rung, _)| rung.clone())
            .collect();
        let negative: Vec<String> = step
            .sign
            .iter()
            .filter(|(_, value)| **value == Some(1))
            .map(|(rung, _)| rung.clone())
            .collect();
        return AuditFork {
            detected: true,
            step: Some(step.step),
            positive,
            negative,
            note: "分叉 = 同一 eval 区间内同时出现 ΔD<0（靠近）与 ΔD>0（远离）；\
首次混合符号即事件，不要求后续持续"
                .to_string(),
        };
    }
    AuditFork {
        detected: false,
        step: None,
        positive: Vec::new(),
        negative: Vec::new(),
        note: "审计区间内没有同时出现正负 ΔD 的 step".to_string(),
    }
}

/// 每档饱和 step、单调性与粗/细顺序。
pub(crate) fn saturation(steps: &[AuditStep], active: &[String]) -> AuditSaturation {
    let mut by_rung = Vec::with_capacity(active.len());
    for rung in active {
        let rho: Vec<(u64, f64)> = steps
            .iter()
            .filter_map(|step| {
                step_rung(step, rung)
                    .and_then(|entry| entry.rho)
                    .map(|value| (step.step, value))
            })
            .collect();
        let half_step = rho
            .iter()
            .find(|(_, value)| *value >= 0.5)
            .map(|(step, _)| *step);
        let ninety_step = rho
            .iter()
            .find(|(_, value)| *value >= 0.9)
            .map(|(step, _)| *step);
        let final_rho = rho.last().map(|(_, value)| *value);
        let signs: Vec<Option<i64>> = steps
            .iter()
            .skip(1)
            .filter_map(|step| step.sign.get(rung).copied())
            .collect();
        let defined = signs.iter().filter(|value| value.is_some()).count();
        let monotonic = signs
            .iter()
            .filter(|value| matches!(value, Some(-1) | Some(0)))
            .count();
        by_rung.push(RungSaturation {
            rung: rung.clone(),
            half_step,
            ninety_step,
            final_rho,
            monotonic_fraction: if defined == 0 {
                0.0
            } else {
                monotonic as f64 / defined as f64
            },
        });
    }

    let order = classify_order(&by_rung);
    AuditSaturation {
        by_rung,
        order,
        note: "半饱和/九成饱和取首次穿越 step；顺序只用 R2（段，粗）与 R0（token，细），\
R5 按事实轴单独报告；不可比时写 insufficient"
            .to_string(),
    }
}

fn classify_order(by_rung: &[RungSaturation]) -> String {
    let half = |rung: &str| {
        by_rung
            .iter()
            .find(|entry| entry.rung == rung)
            .and_then(|entry| entry.half_step)
    };
    let (Some(coarse), Some(fine)) = (half("R2"), half("R0")) else {
        return "insufficient".to_string();
    };
    match coarse.cmp(&fine) {
        std::cmp::Ordering::Equal => "simultaneous".to_string(),
        std::cmp::Ordering::Less => "coarse_to_fine".to_string(),
        std::cmp::Ordering::Greater => "fine_to_coarse".to_string(),
    }
}

fn step_rung<'a>(step: &'a AuditStep, rung: &str) -> Option<&'a StepRung> {
    step.rungs.iter().find(|entry| entry.rung == rung)
}
