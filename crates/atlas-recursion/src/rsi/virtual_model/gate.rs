//! 安慰剂闸门：构造期锁死的真值，与仪器实测读数分开对账。
//!
//! 为什么分成两个面：F3 标准物质的真值必须在**构造时**锁死（不经任何仪器），仪器只是来
//! 对账的。真值与读数一旦压进同一个字段，种植真值就能冒充仪器读数——证书不可证伪，
//! 任何坏仪器都会「通过」。
//!
//! 闸门只比对，不重算真值；没有仪器回答的锁定问题即违例（未回答不等于通过）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::substrate::{
    PLACEBO_KIND_RESOLUTION_BOUNDED, PLACEBO_KIND_STRUCTURAL_ZERO, PLACEBO_KIND_WEIGHT_ZERO,
};

use super::observation::{PlaceboReading, VirtualModelCertificate};

/// 安慰剂读数的状态：实测到了。
pub const PLACEBO_STATUS_MEASURED: &str = "measured";
/// 安慰剂读数的状态：缺测量后端——没有测量就没有读数。
pub const PLACEBO_STATUS_NEEDS_BACKEND: &str = "needs_backend";

/// 构造期锁死的期望效应。
///
/// V1（结构性缺席）与 V2（权重为零）的真值是**恰好零**——不是小于阈值，是零；
/// V3（分辨率有界）没有精确真值：带容差的比较是提议级检查，永远不能定罪，
/// 也不构成 F3 校准通过（见 docs/FICTIONAL_MODEL_STRATA.md §5.2）。
pub fn locked_expected_effect(kind: &str) -> Option<f64> {
    match kind {
        PLACEBO_KIND_STRUCTURAL_ZERO | PLACEBO_KIND_WEIGHT_ZERO => Some(0.0),
        PLACEBO_KIND_RESOLUTION_BOUNDED => None,
        _ => None,
    }
}

/// 捕获面与安慰剂轴的关系声明。
///
/// 捕获面要么把安慰剂结构真实物化进 train/dev/sealed，要么**显式声明不携带**并说清
/// 后果。不许既不物化又声称有证。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapturePlaceboDeclaration {
    /// 捕获面是否携带安慰剂轴。
    pub carried: bool,
    /// 捕获面实际物化的安慰剂轴名（`carried=false` 时必须为空）。
    pub axes: Vec<String>,
    /// 人读说明：捕获面与安慰剂轴的关系，以及证据来自哪里。
    pub note: String,
}

/// 安慰剂闸门：逐条比对构造期锁死的真值与仪器实测读数。
///
/// 判据（本模块自有，不复制 Python 侧的判据）：
///
/// - 每条声明的轴都必须有仪器回答；没有回答的锁定问题即违例。
/// - V1/V2 的读数必须**恰好**等于锁真值零（不是小于阈值）。
/// - V3 不计作精确安慰剂零点：必须带有限正容差，实测效应落在容差内。
/// - V1（结构性缺席）没有权重可换：不得报告权重探针效应。
/// - V2/V3 的权重探针效应必须非零：换权重换不动的轴不是权重级虚拟。
/// - 仪器自检的活轴对照效应必须非零：读不出活轴的仪器读数不可信。
/// - 捕获面必须声明它是否携带安慰剂轴。
pub fn placebo_gate_violations(certificate: &VirtualModelCertificate) -> Vec<String> {
    let mut violations = Vec::new();
    for axis in &certificate.spec.placebo_axes {
        let reading = certificate
            .placebo_readings
            .iter()
            .find(|reading| reading.axis == axis.name);
        let Some(reading) = reading else {
            violations.push(format!(
                "安慰剂轴 `{}` 没有仪器回答：没回答的问题不是通过的读数",
                axis.name
            ));
            continue;
        };
        if reading.kind != axis.kind {
            violations.push(format!(
                "安慰剂轴 `{}` 的读数类别 `{}` 与声明的 `{}` 不符",
                axis.name, reading.kind, axis.kind
            ));
            continue;
        }
        match reading.status.as_str() {
            PLACEBO_STATUS_MEASURED => {
                if reading.observed_effect.is_none() {
                    violations.push(format!(
                        "安慰剂轴 `{}` 标为 measured 却没有读数",
                        axis.name
                    ));
                }
                if reading.injection.is_none() {
                    violations.push(format!(
                        "安慰剂轴 `{}` 标为 measured 却没有种植位点",
                        axis.name
                    ));
                }
            }
            PLACEBO_STATUS_NEEDS_BACKEND => {
                if reading.observed_effect.is_some() {
                    violations.push(format!(
                        "安慰剂轴 `{}` 标为 needs_backend 却带着读数",
                        axis.name
                    ));
                }
            }
            other => violations.push(format!(
                "安慰剂轴 `{}` 的状态 `{other}` 未注册",
                axis.name
            )),
        }
        // 精确零轴：读数必须恰好等于锁真值（零），不是小于阈值。
        if let Some(expected) = reading.expected_effect {
            match reading.observed_effect {
                Some(observed) if observed == expected => {}
                Some(observed) => violations.push(format!(
                    "安慰剂轴 `{}` 的读数必须恰好为 {expected}，实测 {observed}",
                    axis.name
                )),
                None => violations.push(format!(
                    "安慰剂轴 `{}` 没有实测读数，无法与锁真值 {expected} 对账",
                    axis.name
                )),
            }
        }
        // V3：不计作精确安慰剂零点，但必须带有限正容差且实测落在容差内。
        if axis.kind == PLACEBO_KIND_RESOLUTION_BOUNDED {
            match (axis.tolerance, reading.observed_effect) {
                (Some(tolerance), Some(observed)) if tolerance.is_finite() && tolerance > 0.0 => {
                    if observed.abs() > tolerance {
                        violations.push(format!(
                            "V3 安慰剂轴 `{}` 的实测效应 {observed} 超出声明容差 {tolerance}",
                            axis.name
                        ));
                    }
                }
                (Some(tolerance), Some(_)) => violations.push(format!(
                    "V3 安慰剂轴 `{}` 的容差 {tolerance} 非法",
                    axis.name
                )),
                (Some(_), None) => violations.push(format!(
                    "V3 安慰剂轴 `{}` 没有实测读数",
                    axis.name
                )),
                (None, _) => violations.push(format!(
                    "V3 安慰剂轴 `{}` 没有声明容差",
                    axis.name
                )),
            }
        }
        // 权重探针：V1 没有权重可换；V2/V3 换得动（必须非零）。
        match axis.kind.as_str() {
            PLACEBO_KIND_STRUCTURAL_ZERO => {
                if reading.probe_effect.is_some() {
                    violations.push(format!(
                        "V1 安慰剂轴 `{}` 报告了权重探针效应：结构性缺席的轴没有权重可换",
                        axis.name
                    ));
                }
            }
            PLACEBO_KIND_WEIGHT_ZERO | PLACEBO_KIND_RESOLUTION_BOUNDED => match reading.probe_effect {
                Some(effect) if effect != 0.0 => {}
                Some(effect) => violations.push(format!(
                    "V2/V3 安慰剂轴 `{}` 的权重探针效应必须非零（实测 {effect}）：换权重换不动这条轴，它就不是权重级虚拟",
                    axis.name
                )),
                None => violations.push(format!(
                    "V2/V3 安慰剂轴 `{}` 缺权重探针读数：分不清权重级虚拟与结构性缺席",
                    axis.name
                )),
            },
            _ => {}
        }
    }
    // 读数里出现未声明的轴 = 仪器越界。
    for reading in &certificate.placebo_readings {
        if !certificate
            .spec
            .placebo_axes
            .iter()
            .any(|axis| axis.name == reading.axis)
        {
            violations.push(format!("安慰剂读数 `{}` 对应未声明的轴", reading.axis));
        }
    }
    // 仪器自检：活轴对照效应必须非零，否则仪器分不清真零与恒零。
    // 没有声明安慰剂轴的标本不跑仪器，自检对它不适用。
    if !certificate.spec.placebo_axes.is_empty() {
        match certificate.placebo_control_effect {
            Some(effect) if effect != 0.0 => {}
            Some(effect) => violations.push(format!(
                "仪器自检失败：活轴对照效应为 {effect}，仪器读不出活轴，读数不可信"
            )),
            None => violations.push(
                "仪器自检缺失：没有活轴对照读数，仪器读不出活轴，读数不可信".into(),
            ),
        }
    }
    // 捕获面声明：要么物化，要么说清不携带。
    let capture = &certificate.capture_placebo;
    if capture.note.trim().is_empty() {
        violations.push("捕获面没有声明它是否携带安慰剂轴".into());
    }
    if !capture.carried && !capture.axes.is_empty() {
        violations.push("捕获面声明不携带安慰剂轴，却列出了物化的轴".into());
    }
    if capture.carried {
        let declared: Vec<&str> = certificate
            .spec
            .placebo_axes
            .iter()
            .map(|axis| axis.name.as_str())
            .collect();
        let carried: Vec<&str> = capture.axes.iter().map(|axis| axis.as_str()).collect();
        if declared != carried {
            violations.push(format!(
                "捕获面声明携带安慰剂轴 {carried:?}，与声明的 {declared:?} 不符"
            ));
        }
    }
    violations
}

/// 一条安慰剂读数在因子信号表里的归宿。
#[derive(Debug, Clone, PartialEq)]
pub enum PlaceboSignalState {
    /// 实测到了：值与出处。
    Measured {
        /// 实测值。
        value: f64,
        /// 人读出处（测量链与口径）。
        note: String,
    },
    /// 没有测量：缺失状态与原因（绝不补零）。
    Absent {
        /// 缺失状态（如 needs_backend）。
        status: String,
        /// 人读原因。
        note: String,
    },
    /// 闸门没通过：读数作废。
    Invalid {
        /// 人读原因（含闸门违例）。
        note: String,
    },
}

/// 决定一条安慰剂读数在信号表里的归宿。
///
/// 规则：**没有测量就没有读数**——`observed_effect` 为空时一律走 absent 分支，
/// 绝不补零；闸门没通过时读数一律作废（坏仪器的读数不进因子信号表）。
pub fn placebo_signal_state(
    reading: &PlaceboReading,
    gate_violations: &[String],
) -> PlaceboSignalState {
    if !gate_violations.is_empty() {
        return PlaceboSignalState::Invalid {
            note: format!(
                "安慰剂闸门未通过，这条读数作废：{}；闸门违例：{}",
                reading.provenance,
                gate_violations.join("；")
            ),
        };
    }
    match reading.observed_effect {
        Some(value) => PlaceboSignalState::Measured {
            value,
            note: reading.provenance.clone(),
        },
        None => PlaceboSignalState::Absent {
            status: reading.status.clone(),
            note: reading.provenance.clone(),
        },
    }
}
