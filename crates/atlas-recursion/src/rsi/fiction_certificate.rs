//! 虚构模型体系的形式化证书发射点。
//!
//! 为什么在这里：虚构模型体系的声明分布在基质（种植位点、配对效应仪）、捕获面
//! （见证任务对）与闭环编排（认识论分层）三处。形式化层能判定的只有**运行时自己
//! 算出来的读数**，所以本模块把运行时对象投影成一份可判定的证书；本模块自己不做
//! 任何判定，判定由 Lean 内核在 `scripts/fiction_obligations.py` 生成的判定程序完成。
//!
//! 读数口径：f64 读数按 IEEE-754 的精确值展开成有理数（尾数 × 2^指数），
//! 因此 Lean 侧在 ℚ 上的比较与运行时的 f64 比较逐位一致——包括「恰好为零」。

use serde_json::{json, Value};

use crate::rsi::epistemic::{
    classify_epistemic_facts, EpistemicFacts, EpistemicRoundFacts, EPISTEMIC_SEALED_THRESHOLD,
};
use crate::rsi::env::{RsiError, RsiSplitSizes};
use crate::rsi::exact_rational::exact_rational;
use crate::rsi::substrate::{
    measure_placebo, parse_capture_task_id, placebo_signal, PlaceboPlant,
    PLACEBO_INJECTION_TRUTH_TERM, PLACEBO_ROLE_ABLATED, PLACEBO_ROLE_WIRED,
};
use crate::rsi::tasks::RsiTask;
use crate::rsi::virtual_model::{capture_virtual_model, VirtualModelSpec};

/// 证书用的标本：F3 校准标准物质（V1 与 V2 各一条安慰剂维度）。
const CERTIFICATE_SPEC_SEED: u64 = 7;


/// 一条见证任务在证书里的投影。
fn task_payload(task: &RsiTask) -> Result<Value, RsiError> {
    let data: Vec<String> = task
        .tensor
        .data
        .iter()
        .map(|value| exact_rational(*value))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({
        "id": task.id,
        "task_kind": task.kind,
        "tensor": task.tensor.name,
        "data": data,
        "truth": exact_rational(task.truth)?,
    }))
}

/// 认识论分层的判定用例：用例本身覆盖五个分支，P0 条件由运行时的判据算出。
fn epistemic_payload() -> Result<Value, RsiError> {
    let rounds = [
        EpistemicRoundFacts {
            accepted: true,
            final_sealed: 1.0,
            regression_retained: true,
        },
        EpistemicRoundFacts {
            accepted: true,
            final_sealed: 0.5,
            regression_retained: true,
        },
        EpistemicRoundFacts {
            accepted: false,
            final_sealed: 0.0,
            regression_retained: false,
        },
        EpistemicRoundFacts {
            accepted: false,
            final_sealed: 0.0,
            regression_retained: false,
        },
        EpistemicRoundFacts {
            accepted: false,
            final_sealed: 0.0,
            regression_retained: false,
        },
    ];
    let shells = [
        (1usize, true, 1usize, 0usize, true),
        (1usize, false, 0usize, 0usize, true),
        (0usize, false, 0usize, 2usize, true),
        (0usize, false, 0usize, 0usize, true),
        (0usize, false, 0usize, 0usize, false),
    ];
    let mut cases = Vec::new();
    for (round, shell) in rounds.iter().zip(shells.iter()) {
        let (improvements, c6, burned, challenges, has_round) = *shell;
        let facts = EpistemicFacts {
            accepted_atlas_improvements: improvements,
            c6_established: c6,
            debt_burned: burned,
            accepted_challenges: challenges,
            has_atlas_round: has_round,
            perfect_sealed: round.perfect_sealed(),
        };
        let (level, _reason) = classify_epistemic_facts(&facts);
        cases.push(json!({
            "round": {
                "accepted": round.accepted,
                "final_sealed": exact_rational(round.final_sealed)?,
                "regression_retained": round.regression_retained,
            },
            "facts": {
                "accepted_atlas_improvements": facts.accepted_atlas_improvements,
                "c6_established": facts.c6_established,
                "debt_burned": facts.debt_burned,
                "accepted_challenges": facts.accepted_challenges,
                "has_atlas_round": facts.has_atlas_round,
                "perfect_sealed": facts.perfect_sealed,
            },
            "level": level,
        }));
    }
    Ok(json!({
        "threshold_text": format!("{:?}", EPISTEMIC_SEALED_THRESHOLD),
        "threshold": exact_rational(EPISTEMIC_SEALED_THRESHOLD)?,
        "cases": cases,
    }))
}

/// 虚构模型体系的运行时证书：种植、配对测量、捕获见证与认识论分层的读数。
pub fn fiction_certificate() -> Result<String, RsiError> {
    let spec = VirtualModelSpec::calibration_standard(CERTIFICATE_SPEC_SEED);
    let plants: Vec<PlaceboPlant> = spec
        .placebo_axes
        .iter()
        .map(|axis| PlaceboPlant::from_kind(&axis.name, &axis.kind))
        .collect::<Result<Vec<_>, _>>()?;
    let split = RsiSplitSizes {
        train: 2,
        dev: 1,
        sealed: 1,
    };
    let capture = capture_virtual_model(&spec, CERTIFICATE_SPEC_SEED, split)?;
    let report = measure_placebo(&spec.substrate, &plants)?;

    let mut plant_rows = Vec::new();
    for plant in &plants {
        plant_rows.push(json!({
            "axis": plant.axis,
            "kind": plant.kind,
            "weight": match plant.weight {
                Some(value) => Value::from(exact_rational(value)?),
                None => Value::Null,
            },
            "injection": plant.injection,
        }));
    }

    let mut witness_rows = Vec::new();
    for axis in &spec.placebo_axes {
        let mut wired: Option<&RsiTask> = None;
        let mut ablated: Option<&RsiTask> = None;
        for task in &capture.sealed.tasks {
            let Some((kind, name, role)) = parse_capture_task_id(&task.id) else {
                continue;
            };
            if name != axis.name || kind != axis.kind {
                continue;
            }
            match role.as_str() {
                PLACEBO_ROLE_WIRED => wired = Some(task),
                PLACEBO_ROLE_ABLATED => ablated = Some(task),
                _ => {}
            }
        }
        let (wired, ablated) = match (wired, ablated) {
            (Some(wired), Some(ablated)) => (wired, ablated),
            _ => {
                return Err(RsiError::Invalid(format!(
                    "捕获面缺少安慰剂轴 {} 的见证任务对",
                    axis.name
                )))
            }
        };
        let signal = placebo_signal(&wired.tensor.data)
            .ok_or_else(|| RsiError::Invalid("见证任务的张量为空，无法取安慰剂信号".into()))?;
        witness_rows.push(json!({
            "axis": axis.name,
            "kind": axis.kind,
            "signal": exact_rational(signal)?,
            "wired": task_payload(wired)?,
            "ablated": task_payload(ablated)?,
        }));
    }

    let mut measurement_rows = Vec::new();
    for measurement in &report.readings {
        measurement_rows.push(json!({
            "axis": measurement.axis,
            "kind": measurement.kind,
            "injection": measurement.injection,
            "paired_effect": match measurement.paired_effect {
                Some(value) => Value::from(exact_rational(value)?),
                None => Value::Null,
            },
            "probe_effect": match measurement.probe_effect {
                Some(value) => Value::from(exact_rational(value)?),
                None => Value::Null,
            },
        }));
    }

    let mut axis_rows = Vec::new();
    for axis in &spec.placebo_axes {
        axis_rows.push(json!({
            "name": axis.name,
            "kind": axis.kind,
            "tolerance": match axis.tolerance {
                Some(value) => Value::from(exact_rational(value)?),
                None => Value::Null,
            },
        }));
    }

    let document = json!({
        "schema": "fiction_certificate",
        "injection_site": PLACEBO_INJECTION_TRUTH_TERM,
        "spec": {
            "role": spec.role,
            "axes": axis_rows,
        },
        "plants": plant_rows,
        "witness": witness_rows,
        "measurements": measurement_rows,
        "control_effect": match report.control_effect {
            Some(value) => Value::from(exact_rational(value)?),
            None => Value::Null,
        },
        "epistemic": epistemic_payload()?,
    });
    serde_json::to_string(&document).map_err(|error| {
        RsiError::Invalid(format!("虚构模型证书无法序列化为 JSON：{error}"))
    })
}
