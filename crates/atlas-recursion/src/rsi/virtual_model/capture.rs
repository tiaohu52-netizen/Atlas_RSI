//! 捕获面：把虚构模型物化成 train/dev/sealed，并**真的携带**安慰剂死通路。
//!
//! 为什么捕获必须携带安慰剂结构：RSI 闭环真正拿去研究的那份捕获就是研究对象。
//! 如果安慰剂轴只活在 substrate 的测量语言里，闭环消费的对象里就没有死通路，
//! 证书上的安慰剂证据与闭环研究的对象对不上——「证书说有、捕获里没有」。
//!
//! 携带方式：每个 split 里，每条声明的安慰剂轴都有一**对**见证任务：
//!
//! - wired：该轴按声明接线在场（真值含这条轴在注入点的加性项）；
//! - ablated：同一张量、同一任务种类，但该轴被消融（真值不含这条加性项）。
//!
//! 两条任务的真值之差就是这条轴在**捕获内容里**的效应——从捕获自己读出来，
//! 不是由声明推出的常量：V1（不接线）与 V2（接线但权重恰为零）的差恰好为零，
//! V3（权重非零但落在声明容差内）的差非零且不超过容差。

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::rsi::env::{RsiCapture, RsiError, RsiSplitSizes};
use crate::rsi::substrate::{
    capture_task_id, examples_from_family, parse_capture_task_id, PlaceboPlant,
    PLACEBO_KIND_RESOLUTION_BOUNDED, PLACEBO_KIND_STRUCTURAL_ZERO, PLACEBO_KIND_WEIGHT_ZERO,
    PLACEBO_ROLE_ABLATED, PLACEBO_ROLE_WIRED,
};
use crate::rsi::tasks::{RsiModelSpec, RsiTask, RsiTaskFamily, RsiTensor, TASK_KINDS, TASK_MEAN_ABS};

use super::gate::CapturePlaceboDeclaration;
use super::spec::VirtualModelSpec;

/// 把当前虚构模型物化成 train/dev/sealed 捕获；之后 Atlas 只读捕获。
///
/// 捕获**真的携带**声明的安慰剂死通路：每个 split 里每条声明的轴都有一对见证任务
/// （接线 / 消融，同一张量两种测量语言），效应从捕获内容实测。
pub fn capture_virtual_model(
    spec: &VirtualModelSpec,
    seed: u64,
    split: RsiSplitSizes,
) -> Result<RsiCapture, RsiError> {
    if split.train == 0 || split.dev == 0 || split.sealed == 0 {
        return Err(RsiError::Invalid("train/dev/sealed 都必须非空".into()));
    }
    let plants = capture_plants(spec)?;
    let train = virtual_family(spec, seed ^ 0xA1B2_C3D4_E5F6_0A1B, split.train, &plants)?;
    let dev = virtual_family(spec, seed ^ 0x0B1C_2D3E_4F50_6172, split.dev, &plants)?;
    let sealed = virtual_family(spec, seed ^ 0x1C2D_3E4F_5061_7283, split.sealed, &plants)?;
    let capture = RsiCapture {
        seed,
        difficulty: spec.substrate.difficulty,
        train,
        dev,
        sealed,
    };
    capture.validate()?;
    Ok(capture)
}

/// 声明的安慰剂轴在捕获里的种植（构造期产物，不是读数）。
fn capture_plants(spec: &VirtualModelSpec) -> Result<Vec<PlaceboPlant>, RsiError> {
    let mut plants = Vec::with_capacity(spec.placebo_axes.len());
    for axis in &spec.placebo_axes {
        plants.push(PlaceboPlant::from_kind(&axis.name, &axis.kind)?);
    }
    Ok(plants)
}

/// 一个 split 的任务族：任务种类 + 安慰剂见证任务。
fn virtual_family(
    spec: &VirtualModelSpec,
    seed: u64,
    size: usize,
    plants: &[PlaceboPlant],
) -> Result<RsiTaskFamily, RsiError> {
    let examples = examples_from_family(
        seed,
        spec.substrate.difficulty,
        size,
        &BTreeSet::new(),
        &TASK_KINDS,
        &spec.substrate.family,
        spec.substrate.width,
        spec.substrate.spectral_spread,
        &spec.substrate.median_rule,
        plants,
    )?;
    let mut tasks: Vec<RsiTask> = examples.iter().map(|example| example.task()).collect();
    // 安慰剂死通路的见证任务对：捕获真的携带这条轴（接线 / 消融）。
    tasks.extend(placebo_witness_tasks(spec, seed, plants)?);
    let width = match tasks.first() {
        Some(task) => task.tensor.rows,
        None => return Err(RsiError::Invalid("虚构模型没有生成任务".into())),
    };
    Ok(RsiTaskFamily {
        seed,
        difficulty: spec.substrate.difficulty,
        model: RsiModelSpec {
            seed,
            d_model: width,
            layers: 1,
        },
        tasks,
    })
}

/// 每条声明的安慰剂轴在捕获里的一对见证任务（接线 / 消融）。
///
/// 两条任务用同一张量、同一任务种类，区别只在这条轴是否按声明接线：
/// 真值之差就是这条轴在捕获内容里的效应。
fn placebo_witness_tasks(
    spec: &VirtualModelSpec,
    seed: u64,
    plants: &[PlaceboPlant],
) -> Result<Vec<RsiTask>, RsiError> {
    let mut tasks = Vec::with_capacity(spec.placebo_axes.len() * 2);
    for (index, axis) in spec.placebo_axes.iter().enumerate() {
        let witness_seed = seed ^ 0x9E37_79B9_0000_0000 ^ (index as u64);
        let mut ablated_plants = plants.to_vec();
        let Some(position) = ablated_plants
            .iter()
            .position(|plant| plant.axis == axis.name)
        else {
            return Err(RsiError::Invalid(format!(
                "捕获面找不到声明的安慰剂轴 {} 的种植",
                axis.name
            )));
        };
        ablated_plants.remove(position);
        let (tensor, wired_truth) = witness_example(spec, witness_seed, plants)?;
        let (_, ablated_truth) = witness_example(spec, witness_seed, &ablated_plants)?;
        tasks.push(RsiTask {
            id: capture_task_id(&axis.name, &axis.kind, PLACEBO_ROLE_WIRED, &tensor.name),
            kind: TASK_MEAN_ABS.to_string(),
            tensor: tensor.clone(),
            truth: wired_truth,
        });
        let mut ablated_tensor = tensor;
        ablated_tensor.name = format!("{}.{}", ablated_tensor.name, PLACEBO_ROLE_ABLATED);
        tasks.push(RsiTask {
            id: capture_task_id(&axis.name, &axis.kind, PLACEBO_ROLE_ABLATED, &ablated_tensor.name),
            kind: TASK_MEAN_ABS.to_string(),
            tensor: ablated_tensor,
            truth: ablated_truth,
        });
    }
    Ok(tasks)
}

/// 一条见证任务的样例：同一张量、同一任务种类，只差这条轴是否接线。
fn witness_example(
    spec: &VirtualModelSpec,
    seed: u64,
    plants: &[PlaceboPlant],
) -> Result<(RsiTensor, f64), RsiError> {
    let examples = examples_from_family(
        seed,
        spec.substrate.difficulty,
        1,
        &BTreeSet::new(),
        &[TASK_MEAN_ABS],
        &spec.substrate.family,
        spec.substrate.width,
        spec.substrate.spectral_spread,
        &spec.substrate.median_rule,
        plants,
    )?;
    let example = examples
        .into_iter()
        .next()
        .ok_or_else(|| RsiError::Invalid("安慰剂见证任务没有生成样例".into()))?;
    Ok((example.tensor.clone(), example.truth))
}

/// 捕获面里一条安慰剂轴的实测效应。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapturePlaceboEffect {
    /// 安慰剂轴名称。
    pub axis: String,
    /// 轴类别（声明面）。
    pub kind: String,
    /// 见证对真值差（接线 − 消融）的最大绝对值：这条轴在捕获内容里的实测效应。
    pub effect: f64,
    /// 见证对的条数（每个 split 一对）。
    pub pairs: usize,
}

/// 从捕获内容里实测每条声明的安慰剂轴的效应。
///
/// 效应来自捕获自己的见证任务对（接线真值 − 消融真值），不是由声明推出的常量。
pub fn capture_placebo_effects(
    capture: &RsiCapture,
    spec: &VirtualModelSpec,
) -> Vec<CapturePlaceboEffect> {
    let mut out = Vec::with_capacity(spec.placebo_axes.len());
    for axis in &spec.placebo_axes {
        let mut effect = 0.0f64;
        let mut pairs = 0usize;
        for family in [&capture.train, &capture.dev, &capture.sealed] {
            let mut wired: Option<f64> = None;
            let mut ablated: Option<f64> = None;
            for task in &family.tasks {
                let Some((kind, name, role)) = parse_capture_task_id(&task.id) else {
                    continue;
                };
                if name != axis.name || kind != axis.kind {
                    continue;
                }
                match role.as_str() {
                    PLACEBO_ROLE_WIRED => wired = Some(task.truth),
                    PLACEBO_ROLE_ABLATED => ablated = Some(task.truth),
                    _ => {}
                }
            }
            if let (Some(wired_truth), Some(ablated_truth)) = (wired, ablated) {
                effect = effect.max((wired_truth - ablated_truth).abs());
                pairs += 1;
            }
        }
        out.push(CapturePlaceboEffect {
            axis: axis.name.clone(),
            kind: axis.kind.clone(),
            effect,
            pairs,
        });
    }
    out
}

/// 捕获面自检：捕获是否真的携带了声明的安慰剂轴，以及每条轴的死通路性质是否成立。
///
/// 这不是叙述检查：效应从捕获内容里实测（见证对的真值差）。V1（不接线）与
/// V2（接线但权重恰为零）的效应必须**恰好为零**；V3（权重非零但落在声明容差内）
/// 的效应必须非零且不超过声明容差；捕获里出现未声明的轴即违例。
pub fn capture_placebo_violations(
    capture: &RsiCapture,
    spec: &VirtualModelSpec,
) -> Vec<String> {
    let mut out = Vec::new();
    for effect in capture_placebo_effects(capture, spec) {
        if effect.pairs != 3 {
            out.push(format!(
                "捕获里的安慰剂轴 {} 只有 {} 对见证任务（每个 split 一对）：捕获没有真的携带这条轴",
                effect.axis, effect.pairs
            ));
            continue;
        }
        match effect.kind.as_str() {
            PLACEBO_KIND_STRUCTURAL_ZERO | PLACEBO_KIND_WEIGHT_ZERO => {
                if effect.effect != 0.0 {
                    out.push(format!(
                        "捕获里的安慰剂轴 {}（{}）的实测效应必须恰好为零（实测 {}）：这条死通路在捕获里不 dead",
                        effect.axis, effect.kind, effect.effect
                    ));
                }
            }
            PLACEBO_KIND_RESOLUTION_BOUNDED => {
                let tolerance = spec
                    .placebo_axes
                    .iter()
                    .find(|axis| axis.name == effect.axis)
                    .and_then(|axis| axis.tolerance);
                match tolerance {
                    Some(tolerance) if tolerance.is_finite() && tolerance > 0.0 => {
                        if effect.effect == 0.0 {
                            out.push(format!(
                                "捕获里的 V3 安慰剂轴 {} 的实测效应为零：这条轴根本没进捕获",
                                effect.axis
                            ));
                        } else if effect.effect > tolerance {
                            out.push(format!(
                                "捕获里的 V3 安慰剂轴 {} 的实测效应 {} 超出声明容差 {}",
                                effect.axis, effect.effect, tolerance
                            ));
                        }
                    }
                    _ => out.push(format!(
                        "捕获里的 V3 安慰剂轴 {} 没有可用的声明容差",
                        effect.axis
                    )),
                }
            }
            other => out.push(format!(
                "捕获里的安慰剂轴 {} 的类别 {other} 未注册",
                effect.axis
            )),
        }
    }
    // 捕获里不得出现未声明的轴：证书说有、捕获里没有（或多出）都是不合约的。
    let declared: Vec<&str> = spec
        .placebo_axes
        .iter()
        .map(|axis| axis.name.as_str())
        .collect();
    for family in [&capture.train, &capture.dev, &capture.sealed] {
        for task in &family.tasks {
            let Some((_kind, name, _role)) = parse_capture_task_id(&task.id) else {
                continue;
            };
            if !declared.contains(&name.as_str()) {
                out.push(format!("捕获里出现未声明的安慰剂轴 {name}"));
            }
        }
    }
    out
}

/// 捕获面与安慰剂轴的关系声明。
///
/// 捕获面**真的携带**声明的安慰剂轴：每个 split 里每条轴都有一对见证任务
/// （接线 / 消融，同一张量、两种测量语言），效应由捕获内容实测。
/// 声明面没有安慰剂维度时，捕获面才是不携带——那时必须说清后果。
pub fn capture_placebo_declaration(spec: &VirtualModelSpec) -> CapturePlaceboDeclaration {
    let axes: Vec<String> = spec
        .placebo_axes
        .iter()
        .map(|axis| axis.name.clone())
        .collect();
    let carried = !axes.is_empty();
    let note = if carried {
        format!(
            "捕获面携带 {} 条安慰剂轴（{}）：每个 split 里每条轴都有一对见证任务（接线 / 消融，同一张量两种测量语言），效应从捕获内容实测；任务种类 {} 之外还含安慰剂见证任务",
            axes.len(),
            axes.join(" / "),
            TASK_KINDS.join(" / ")
        )
    } else {
        format!(
            "捕获面不携带安慰剂轴：声明面没有安慰剂维度，train/dev/sealed 只含任务种类 {}",
            TASK_KINDS.join(" / ")
        )
    };
    CapturePlaceboDeclaration {
        carried,
        axes,
        note,
    }
}
