//! 安慰剂轴在基质里的种植位点、词表与配对效应测量仪。
//!
//! 为什么在这里：F3 校准标准物质不能只「声明」安慰剂维度——维度必须真的进入被测对象，
//! 否则证书里的读数没有任何东西可证伪。本模块给出两件事：
//!
//! 1. **种植**：[`PlaceboPlant`] 把一条安慰剂轴接进基质的测量语言（真值函数的加性项），
//!    位点固定在**变量的注入点**（变量进入被测对象的第一站），不是中途权重。依据
//!    `docs/FICTIONAL_MODEL_STRATA.md` 的影响冗余定理：死通路只在影响的所有通路汇聚处
//!    被截断时产生；在中途零化只会得到衰减（V3）而不是死亡（V2），这正是消融研究的
//!    头号系统误差。
//! 2. **测量**：[`measure_placebo`] 对每个种植轴做两次配对测量：
//!    - **消融配对**：去掉这条轴（其余轴仍在场）后测量语言变了多少 → 配对效应；
//!    - **权重探针**：把这条轴在注入点的权重换成非零探针后测量语言变了多少 →
//!      V1（结构性缺席）没有权重可换，探针不适用；V2（权重为零）换得动，效应非零。
//!    读数全部来自基质自己的载体读数（随机基座载体的 sealed RMSE），不是声明推出的常量。
//!    仪器还用一条**活轴**做自检：读不出活轴的仪器分不清「真零」与「恒零」。
//!
//! 词表（`structural_zero` / `weight_zero` / `resolution_bounded`）在这里是唯一来源；
//! 声明面（虚拟模型）与测量面（本模块）共用它，不各写一份。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::env::RsiError;
use crate::rsi::tasks::TASK_KINDS;

use super::basis::{Basis, Ridge};
use super::contract::SubstrateRequest;
use super::examples::examples_from_family;

/// V1 布线级虚拟：结构性缺席——测量语言的支撑集不含该轴。
pub const PLACEBO_KIND_STRUCTURAL_ZERO: &str = "structural_zero";
/// V2 权重级虚拟：布线在但权重为零。
pub const PLACEBO_KIND_WEIGHT_ZERO: &str = "weight_zero";
/// V3 动力学惰性：权重非零但影响在声明分辨率下可忽略。
pub const PLACEBO_KIND_RESOLUTION_BOUNDED: &str = "resolution_bounded";

/// 安慰剂轴的注入点位点标识：真值函数的加性项（变量进入被测对象的第一站）。
pub const PLACEBO_INJECTION_TRUTH_TERM: &str = "truth_function_additive_term";

/// 权重探针：把注入点的权重换成这个非零值。
pub const PLACEBO_WEIGHT_PROBE: f64 = 1.0;

/// 仪器自检用的活轴名（它不是被测对象的轴，只在仪器内部出现）。
pub const PLACEBO_CONTROL_AXIS: &str = "instrument-control-live-axis";

/// V3 种植的注入权重（构造常量，不是读数；读数必须来自测量链）。
pub const PLACEBO_RESOLUTION_WEIGHT: f64 = 1e-7;

/// 安慰剂轴在基质里的种植声明（构造期产物，不是读数）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlaceboPlant {
    /// 安慰剂轴名称。
    pub axis: String,
    /// 轴类别：structural_zero / weight_zero / resolution_bounded。
    pub kind: String,
    /// 注入点权重：structural_zero 不接线（`None`）；weight_zero 为零；
    /// resolution_bounded 为有限非零。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// 注入点位点标识。
    pub injection: String,
}

impl PlaceboPlant {
    /// 按声明的类别构造种植：V1 不接线，V2 在注入点把权重设为零，V3 注入一个有限非零权重。
    pub fn from_kind(axis: &str, kind: &str) -> Result<Self, RsiError> {
        let weight = match kind {
            PLACEBO_KIND_STRUCTURAL_ZERO => None,
            PLACEBO_KIND_WEIGHT_ZERO => Some(0.0),
            PLACEBO_KIND_RESOLUTION_BOUNDED => Some(PLACEBO_RESOLUTION_WEIGHT),
            other => {
                return Err(RsiError::Invalid(format!(
                    "安慰剂轴 `{axis}` 的 kind 未定义：`{other}`；可用 structural_zero、weight_zero、resolution_bounded"
                )))
            }
        };
        Ok(Self {
            axis: axis.to_string(),
            kind: kind.to_string(),
            weight,
            injection: PLACEBO_INJECTION_TRUTH_TERM.to_string(),
        })
    }

    /// 该轴是否被接线进被测对象（V1 结构性缺席 = 否）。
    pub fn wired(&self) -> bool {
        self.weight.is_some()
    }
}

/// 安慰剂轴的信号：被测输入张量的平均绝对值（基质自己的可测量量）。
pub fn placebo_signal(data: &[f64]) -> Option<f64> {
    if data.is_empty() {
        None
    } else {
        Some(data.iter().map(|value| value.abs()).sum::<f64>() / data.len() as f64)
    }
}

/// 把安慰剂轴的信号按注入点权重加进真值（变量的注入点）。
///
/// 位点说明：这里就是轴的**注入点**——轴的信号第一次进入被测对象。权重为零时
/// 贡献恰好为零（IEEE-754 下 `x + 0.0 * s == x`），轴在对象里但对任何读数无影响。
pub fn inject_placebo_signal(truth: f64, signal: f64, weight: f64) -> f64 {
    truth + weight * signal
}

/// 把一组种植按注入点权重注入到一条真值上（不接线的轴跳过）。
pub fn inject_plants(truth: f64, data: &[f64], plants: &[PlaceboPlant]) -> Result<f64, RsiError> {
    let mut value = truth;
    for plant in plants {
        let Some(weight) = plant.weight else {
            continue;
        };
        let signal = placebo_signal(data).ok_or_else(|| {
            RsiError::Invalid(format!(
                "安慰剂轴 `{}` 无法注入：被测输入张量为空",
                plant.axis
            ))
        })?;
        value = inject_placebo_signal(value, signal, weight);
    }
    Ok(value)
}

/// 一次安慰剂轴的配对效应测量读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlaceboMeasurement {
    /// 安慰剂轴名称。
    pub axis: String,
    /// 轴类别（声明面）。
    pub kind: String,
    /// 注入点位点标识。
    pub injection: String,
    /// 消融配对效应：去掉这条轴（其余轴仍在场）后测量语言的差（绝对值）。
    pub paired_effect: Option<f64>,
    /// 权重探针效应：把这条轴在注入点的权重换成非零探针后测量语言的差（绝对值）。
    /// 结构性缺席（V1）的轴没有权重可换，探针不适用（`None`）。
    pub probe_effect: Option<f64>,
}

/// 安慰剂配对效应仪的一次报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlaceboReport {
    /// 逐轴读数。
    pub readings: Vec<PlaceboMeasurement>,
    /// 活轴对照效应（仪器自检）：必须非零，否则仪器分不清「真零」与「恒零」。
    pub control_effect: Option<f64>,
    /// 仪器口径（人读）：在哪个对象、哪种测量语言上做的。
    pub configuration: String,
}

/// 仪器测量用的任务种类（基质测量语言之一）。
fn measure_kind() -> Result<&'static str, RsiError> {
    TASK_KINDS
        .first()
        .copied()
        .ok_or_else(|| RsiError::Invalid("基质没有任务种类，无法做安慰剂测量".into()))
}

/// 仪器测量口径：训练样本数取到满秩（≥ 随机基座宽度 + 1）。
///
/// 为什么抬到满秩：岭回归在欠秩设计上的零空间会把微小效应放大成不可解释的量，
/// 那样读数测的是数值病态而不是安慰剂效应。
pub fn placebo_measure_train_n(request: &SubstrateRequest) -> usize {
    request.train_n.max(request.basis + 1)
}

/// 仪器在一条臂上量到的随机基座载体 sealed RMSE。
///
/// 为什么用随机基座载体：它是纯 f64 岭回归读数，连续、不被 bf16 量化分辨率吃掉；
/// 公式载体是判别式读数（全对 / 不全对），当不了效应尺。
fn measure_basis_sealed_rmse(
    request: &SubstrateRequest,
    plants: &[PlaceboPlant],
) -> Result<f64, RsiError> {
    let kind = measure_kind()?;
    let train = examples_from_family(
        request.seed ^ 0x51B5_7A7E_0000_0001,
        request.difficulty,
        placebo_measure_train_n(request),
        &BTreeSet::new(),
        &[kind],
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        plants,
    )?;
    let sealed = examples_from_family(
        request.seed ^ 0x51B5_7A7E_0000_0002,
        request.difficulty,
        request.sealed_n,
        &train.iter().map(|example| example.tensor.name.clone()).collect(),
        &[kind],
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
        plants,
    )?;
    let train_rows: Vec<Vec<f64>> = train.iter().map(|example| example.tensor.data.clone()).collect();
    let train_targets: Vec<f64> = train.iter().map(|example| example.truth).collect();
    let sealed_rows: Vec<Vec<f64>> = sealed.iter().map(|example| example.tensor.data.clone()).collect();
    let sealed_targets: Vec<f64> = sealed.iter().map(|example| example.truth).collect();
    let input = train_rows
        .first()
        .map(Vec::len)
        .ok_or_else(|| RsiError::Invalid("安慰剂仪器的训练集为空".into()))?;
    let basis = Basis::init(input, request.basis, request.seed ^ 0x51B5_7A7E_0000_2000);
    let ridge = Ridge::fit(basis, &train_rows, &train_targets, request.ridge_lambda)?;
    let (rmse, _exact) = ridge.rmse_and_exact(&sealed_rows, &sealed_targets);
    Ok(rmse)
}

/// 安慰剂配对效应仪：逐轴做「消融配对」与「权重探针」两次测量，并用一条活轴自检。
///
/// 读数来自基质自己的载体读数：每条轴跑三次测量（基准 / 消融 / 探针），差值就是效应。
pub fn measure_placebo(
    request: &SubstrateRequest,
    plants: &[PlaceboPlant],
) -> Result<PlaceboReport, RsiError> {
    let kind = measure_kind()?;
    let base = measure_basis_sealed_rmse(request, plants)?;
    let mut readings = Vec::with_capacity(plants.len());
    for (index, plant) in plants.iter().enumerate() {
        // 消融配对：去掉这一条轴，其余轴仍在场。
        let mut ablated = plants.to_vec();
        ablated.remove(index);
        let ablated_value = measure_basis_sealed_rmse(request, &ablated)?;
        let paired_effect = Some((base - ablated_value).abs());
        // 权重探针：把这一条轴在注入点的权重换成非零探针。
        let probe_effect = match plant.weight {
            Some(_) => {
                let mut probed = plants.to_vec();
                probed[index].weight = Some(PLACEBO_WEIGHT_PROBE);
                let probed_value = measure_basis_sealed_rmse(request, &probed)?;
                Some((base - probed_value).abs())
            }
            None => None,
        };
        readings.push(PlaceboMeasurement {
            axis: plant.axis.clone(),
            kind: plant.kind.clone(),
            injection: plant.injection.clone(),
            paired_effect,
            probe_effect,
        });
    }
    // 仪器自检：同一条测量链必须能看见一条活轴。
    let mut control_plants = plants.to_vec();
    control_plants.push(PlaceboPlant {
        axis: PLACEBO_CONTROL_AXIS.to_string(),
        kind: PLACEBO_KIND_RESOLUTION_BOUNDED.to_string(),
        weight: Some(PLACEBO_WEIGHT_PROBE),
        injection: PLACEBO_INJECTION_TRUTH_TERM.to_string(),
    });
    let control_value = measure_basis_sealed_rmse(request, &control_plants)?;
    Ok(PlaceboReport {
        readings,
        control_effect: Some((base - control_value).abs()),
        configuration: format!(
            "随机基座载体 sealed RMSE；任务种类 {kind}；训练样本 {}（满秩）；封存样本 {}；基座宽度 {}；岭参数 {}",
            placebo_measure_train_n(request),
            request.sealed_n,
            request.basis,
            request.ridge_lambda
        ),
    })
}

///
/// 捕获面里安慰剂见证任务的任务 id 前缀标记。
///
/// 为什么标记写在词表里：捕获的任务 id 是「这条死通路在捕获里存在」的载体，
/// 词表只有一份（声明面与捕获面共用），不各写一份。
pub const PLACEBO_CAPTURE_TASK_TAG: &str = "placebo_dead_path";

/// 见证任务的角色：该轴按声明接线在场（真值含这条轴在注入点的加性项）。
pub const PLACEBO_ROLE_WIRED: &str = "wired";

/// 见证任务的角色：该轴被消融（真值不含这条轴在注入点的加性项）。
pub const PLACEBO_ROLE_ABLATED: &str = "ablated";

/// 捕获面里一条安慰剂见证任务的任务 id。
///
/// 格式：placebo_dead_path:<轴类别>:<轴名>:<角色>@<张量名>。
/// 轴名与轴类别不得含冒号，否则解析会歧义（声明面已拒绝空名）。
pub fn capture_task_id(axis: &str, kind: &str, role: &str, tensor: &str) -> String {
    format!("{PLACEBO_CAPTURE_TASK_TAG}:{kind}:{axis}:{role}@{tensor}")
}

/// 解析一条见证任务的任务 id：返回（轴类别，轴名，角色）。
///
/// 不是见证任务（没有标记前缀）时返回 None——不猜、不补。
pub fn parse_capture_task_id(id: &str) -> Option<(String, String, String)> {
    let head = id.split_once('@')?.0;
    let mut parts = head.split(':');
    if parts.next()? != PLACEBO_CAPTURE_TASK_TAG {
        return None;
    }
    let kind = parts.next()?.to_string();
    let axis = parts.next()?.to_string();
    let role = parts.next()?.to_string();
    if parts.next().is_some() {
        return None;
    }
    Some((kind, axis, role))
}
