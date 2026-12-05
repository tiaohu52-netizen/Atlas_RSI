use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::env::RsiError;
use crate::rsi::sim::{symmetric_eigenvalues, SimModel};
use crate::rsi::substrate::{
    measure_placebo, run_substrate, substrate_violations, PlaceboPlant, SubstrateReport,
};

use super::capture::capture_placebo_declaration;
use super::gate::{
    locked_expected_effect, placebo_gate_violations, CapturePlaceboDeclaration,
    PLACEBO_STATUS_MEASURED, PLACEBO_STATUS_NEEDS_BACKEND,
};
use super::spec::{
    VirtualModelSpec, ROLE_F1_SURROGATE, ROLE_F2_TRANSPARENT, ROLE_F3_CALIBRATION,
};

/// BF16 表征模型的实际数学读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RepresentationCertificate {
    /// 参数个数。
    pub parameter_count: usize,
    /// BF16 参数字节数。
    pub parameter_bytes: usize,
    /// 固定探针集上的训练前损失。
    pub initial_loss: f64,
    /// 固定探针集上的训练后损失。
    pub final_loss: f64,
    /// 固定探针集上的训练前准确率。
    pub initial_accuracy: f64,
    /// 固定探针集上的训练后准确率。
    pub final_accuracy: f64,
    /// 末步激活协方差谱参与比；空谱或零谱不伪造数值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activation_participation_ratio: Option<f64>,
    /// 末步参数 Gram 谱参与比；空谱或零谱不伪造数值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter_participation_ratio: Option<f64>,
    /// 末步梯度矩阵平均绝对值。
    pub mean_abs_gradient: f64,
    /// 末步参数更新矩阵平均绝对值。
    pub mean_abs_update: f64,
    /// 实际训练步数。
    pub steps: usize,
}

/// 一条安慰剂读数：**真值**与**读数**是两个可区分的字段。
///
/// 为什么必须分开：真值由构造（kind）决定并在构造期锁死，读数只能来自仪器对被测对象的
/// 测量。两者压进同一个字段时，「种植真值」就能冒充「仪器读数」——证书不可证伪，
/// 任何坏仪器都会「通过」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlaceboReading {
    /// 对应的安慰剂轴名称。
    pub axis: String,
    /// 轴类别：V1/V2/V3（声明面，构造期锁定）。
    pub kind: String,
    /// V3 容差；V1/V2 不适用。
    pub tolerance: Option<f64>,
    /// 构造期锁死的期望效应：V1/V2 = 恰好零；V3 没有精确真值。
    pub expected_effect: Option<f64>,
    /// 仪器实测的配对效应；没有测量通道时为空（不许用声明推出的常量顶替）。
    pub observed_effect: Option<f64>,
    /// 权重探针实测：把注入点权重换成非零探针后的配对效应；没有测量通道时为空。
    pub probe_effect: Option<f64>,
    /// 种植位点（注入点）；没有种植时为空。
    pub injection: Option<String>,
    /// measured / needs_backend。
    pub status: String,
    /// 读数来源或缺失原因。
    pub provenance: String,
}

/// 虚构模型的可复算证书。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VirtualModelCertificate {
    /// 声明本体。
    pub spec: VirtualModelSpec,
    /// V1/V2/V3 安慰剂逐轴读数；没有测量通道的轴明确留空值。
    #[serde(default)]
    pub placebo_readings: Vec<PlaceboReading>,
    /// 安慰剂仪器的活轴对照效应（仪器自检）：必须非零，否则仪器读数不可信。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placebo_control_effect: Option<f64>,
    /// 安慰剂闸门裁决：必须为空才可作为有效证据。
    #[serde(default)]
    pub placebo_violations: Vec<String>,
    /// 捕获面与安慰剂轴的关系声明（捕获不携带安慰剂轴时也必须说清）。
    pub capture_placebo: CapturePlaceboDeclaration,
    /// 声明摘要。
    pub spec_digest: String,
    /// 可编辑控制轴及当前值。
    pub controls: BTreeMap<String, String>,
    /// substrate 报告摘要。
    pub substrate_digest: String,
    /// substrate 自检违例；必须为空才可作为有效挑战。
    pub substrate_violations: Vec<String>,
    /// 独立构造真值的 sealed 例子总数。
    pub independent_truth_examples: usize,
    /// 理想测量轨迹。
    pub ideal_trajectory: Vec<String>,
    /// BF16 表征证书。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation: Option<RepresentationCertificate>,
}

/// 一次虚构模型观测，保留原始 substrate 报告供指标重算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VirtualModelObservation {
    /// 可读证书。
    pub certificate: VirtualModelCertificate,
    /// 三载体原始报告。
    pub substrate: SubstrateReport,
}

fn participation_ratio(matrix: &[f64], width: usize) -> Option<f64> {
    let values = symmetric_eigenvalues(matrix, width);
    let sum: f64 = values.iter().map(|value| value.max(0.0)).sum();
    let square: f64 = values.iter().map(|value| value.max(0.0).powi(2)).sum();
    (sum > 0.0 && square > 0.0).then_some(sum * sum / square)
}

fn mean_abs(values: &[f64]) -> Result<f64, RsiError> {
    if values.is_empty() {
        Err(RsiError::Invalid("空张量没有平均绝对值".into()))
    } else {
        Ok(values.iter().map(|value| value.abs()).sum::<f64>() / values.len() as f64)
    }
}

/// 物化虚构模型，并计算真实训练与表征读数。
pub fn observe_virtual_model(
    spec: &VirtualModelSpec,
    seed: u64,
) -> Result<VirtualModelObservation, RsiError> {
    if spec.name.is_empty() {
        return Err(RsiError::Invalid("虚构模型 name 不能为空".into()));
    }
    if spec.role != ROLE_F1_SURROGATE
        && spec.role != ROLE_F2_TRANSPARENT
        && spec.role != ROLE_F3_CALIBRATION
    {
        return Err(RsiError::Invalid(format!(
            "未知功能角色 `{}`；只接受 F1/F2/F3",
            spec.role
        )));
    }
    for axis in &spec.placebo_axes {
        for reason in axis.violations() {
            return Err(RsiError::Invalid(reason));
        }
    }
    if spec.role == ROLE_F3_CALIBRATION && spec.placebo_axes.is_empty() {
        return Err(RsiError::Invalid(
            "F3 有证标准物质必须声明至少一条安慰剂维度（V1 或 V2）".into(),
        ));
    }
    // 安慰剂种植：把声明的轴接进被测对象（构造期产物，不是读数）。
    let mut plants = Vec::with_capacity(spec.placebo_axes.len());
    for axis in &spec.placebo_axes {
        plants.push(PlaceboPlant::from_kind(&axis.name, &axis.kind)?);
    }
    let mut substrate_request = spec.substrate.clone();
    substrate_request.seed = seed;
    substrate_request.placebo_plants = plants.clone();
    let substrate = run_substrate(&substrate_request)?;
    let violations = substrate_violations(&substrate);
    let representation = match &spec.trained_representation {
        Some(config) => {
            let mut config = config.clone();
            config.seed = seed;
            let mut model = SimModel::new(config)?;
            let parameter_count = model.parameter_count();
            let parameter_bytes = model.parameter_bytes();
            let training = model.train();
            let last = training.snapshots.last().ok_or_else(|| {
                RsiError::Invalid("trained_representation 至少需要一个训练快照".into())
            })?;
            Some(RepresentationCertificate {
                parameter_count,
                parameter_bytes,
                initial_loss: training.initial_loss,
                final_loss: training.final_loss,
                initial_accuracy: training.initial_accuracy,
                final_accuracy: training.final_accuracy,
                activation_participation_ratio: participation_ratio(
                    &last.act_cov,
                    last.act_cov.len().isqrt(),
                ),
                parameter_participation_ratio: participation_ratio(
                    &last.param_gram,
                    last.param_gram.len().isqrt(),
                ),
                mean_abs_gradient: mean_abs(&last.grad_w1)?,
                mean_abs_update: mean_abs(&last.delta_w1)?,
                steps: training.steps.len(),
            })
        }
        None => None,
    };
    let mut controls = BTreeMap::from([
        ("role".into(), spec.role.clone()),
        ("family".into(), substrate_request.family.clone()),
        ("width".into(), format!("{:?}", substrate_request.width)),
        ("median_rule".into(), substrate_request.median_rule.clone()),
        (
            "spectral_spread".into(),
            substrate_request.spectral_spread.to_string(),
        ),
        (
            "difficulty".into(),
            substrate_request.difficulty.to_string(),
        ),
        ("hidden".into(), substrate_request.hidden.to_string()),
        ("basis".into(), substrate_request.basis.to_string()),
        ("steps".into(), substrate_request.steps.to_string()),
        ("lr".into(), substrate_request.lr.to_string()),
    ]);
    for (index, axis) in spec.placebo_axes.iter().enumerate() {
        controls.insert(
            format!("placebo.{index}"),
            format!("{}:{}", axis.name, axis.kind),
        );
    }
    // 读数只能来自仪器对被测对象的测量：配对效应仪逐轴做消融配对与权重探针。
    // 没有仪器回答的轴一律 needs_backend + 空读数（没有测量就没有读数）。
    // 没有声明安慰剂轴就不必跑仪器（仪器自检只对有安慰剂轴的标本有意义）。
    let instrument = if plants.is_empty() {
        None
    } else {
        Some(measure_placebo(&substrate_request, &plants)?)
    };
    let placebo_readings = spec
        .placebo_axes
        .iter()
        .map(|axis| {
            let measurement = instrument
                .as_ref()
                .and_then(|report| report.readings.iter().find(|item| item.axis == axis.name));
            let observed_effect = measurement.and_then(|measurement| measurement.paired_effect);
            let probe_effect = measurement.and_then(|measurement| measurement.probe_effect);
            let injection = measurement.map(|measurement| measurement.injection.clone());
            let status = match observed_effect {
                Some(_) => PLACEBO_STATUS_MEASURED,
                None => PLACEBO_STATUS_NEEDS_BACKEND,
            };
            let provenance = match (instrument.as_ref(), measurement) {
                (Some(report), Some(measurement)) => format!(
                    "安慰剂配对效应仪实测：消融配对效应 {:?}；权重探针效应 {:?}；口径：{}",
                    measurement.paired_effect,
                    measurement.probe_effect,
                    report.configuration
                ),
                _ => "安慰剂配对效应仪没有回答这条轴：没有测量就没有读数".to_string(),
            };
            PlaceboReading {
                axis: axis.name.clone(),
                kind: axis.kind.clone(),
                tolerance: axis.tolerance,
                expected_effect: locked_expected_effect(&axis.kind),
                observed_effect,
                probe_effect,
                injection,
                status: status.into(),
                provenance,
            }
        })
        .collect();
    let capture_placebo = capture_placebo_declaration(spec);
    let mut certificate = VirtualModelCertificate {
        spec: spec.clone(),
        placebo_readings,
        placebo_control_effect: instrument.as_ref().and_then(|report| report.control_effect),
        placebo_violations: Vec::new(),
        capture_placebo,
        spec_digest: spec.digest(),
        controls,
        substrate_digest: substrate.digest.clone(),
        substrate_violations: violations,
        independent_truth_examples: substrate.arms.iter().map(|arm| arm.sealed_n).sum(),
        ideal_trajectory: spec.ideal_trajectory(),
        representation,
    };
    // 闸门只比对，不重算真值。
    certificate.placebo_violations = placebo_gate_violations(&certificate);
    let certificate = certificate;
    Ok(VirtualModelObservation {
        certificate,
        substrate,
    })
}
