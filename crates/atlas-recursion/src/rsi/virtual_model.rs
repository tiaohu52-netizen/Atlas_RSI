//! 可参与的虚构模型：可读声明、可编辑构造、独立真值与真实 BF16 表征证书。
//!
//! `substrate` 提供可控矩阵对象与三载体对照；`sim` 提供非线性前向、梯度、参数更新、
//! 激活协方差和 Gram 矩阵。构造器只能通过具名编辑轴改变对象，未知轴与未知口径具名拒绝。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::{RsiCapture, RsiError, RsiSplitSizes};
use crate::rsi::sim::{symmetric_eigenvalues, SimConfig, SimModel};
use crate::rsi::substrate::{
    examples_from_family, run_substrate, substrate_violations, SubstrateReport, SubstrateRequest,
    FAMILY_BLOCK, FAMILY_DENSE, MEDIAN_LOWER, MEDIAN_UPPER,
};
use crate::rsi::tasks::{RsiModelSpec, RsiTask, RsiTaskFamily, TASK_KINDS};

/// 构造挑战的指标：语法内任务的公式 sealed 精确率均值。
pub const METRIC_FORMULA_EXACT: &str = "formula_exact_fraction";
/// 构造挑战的指标：逐 arm 三载体 sealed 精确率极差的均值。
pub const METRIC_CARRIER_SEPARATION: &str = "carrier_exact_separation";
/// 构造挑战的指标：公式相对参数/随机基座的逐 arm 精确率优势均值。
pub const METRIC_FORMULA_ADVANTAGE: &str = "formula_exact_advantage";
/// 构造挑战的指标：公式搜索求值总数。
pub const METRIC_FORMULA_COST: &str = "formula_search_evaluations";
/// 构造挑战的指标：BF16 训练损失下降量。
pub const METRIC_TRAINING_LOSS_REDUCTION: &str = "training_loss_reduction";
/// 构造挑战的指标：末步激活协方差谱的参与比。
pub const METRIC_ACTIVATION_RANK: &str = "activation_participation_ratio";

/// 功能角色：F1 代理模型 / F2 白箱标本 / F3 有证标准物质。
pub const ROLE_F1_SURROGATE: &str = "F1";
pub const ROLE_F2_TRANSPARENT: &str = "F2";
pub const ROLE_F3_CALIBRATION: &str = "F3";

/// F3 安慰剂维度：构造期锁死真值为零。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlaceboAxis {
    /// 人读名称。
    pub name: String,
    /// V1 结构零、V2 零权重通路或 V3 容差效应。
    pub kind: String,
    /// V3 允许的绝对效应容差；V1/V2 不使用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
}

impl PlaceboAxis {
    fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.name.trim().is_empty() {
            out.push("安慰剂维度 name 不能为空".into());
        }
        match self.kind.as_str() {
            "structural_zero" | "weight_zero" if self.tolerance.is_none() => {}
            "resolution_bounded" => match self.tolerance {
                Some(value) if value.is_finite() && value > 0.0 => {}
                _ => out.push(format!("V3 维度 `{}` 必须声明正有限 tolerance", self.name)),
            },
            "structural_zero" | "weight_zero" => {
                out.push(format!("V1/V2 维度 `{}` 不使用容差", self.name))
            }
            other => out.push(format!("安慰剂维度 `{}` kind 未定义：`{other}`；可用 structural_zero、weight_zero、resolution_bounded", self.name)),
        }
        out
    }
}

/// 虚构模型可主动探索的编辑轴类型。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VirtualAxisKind {
    Enum,
    Numeric,
    Boolean,
}

/// 一条声明式可编辑轴描述。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VirtualAxisSpec {
    /// apply() 使用的具名编辑轴。
    pub axis: String,
    /// 离散或连续值类型。
    pub kind: VirtualAxisKind,
    /// 当前声明值。
    pub current: String,
    /// 本研究允许测试的候选值。
    pub candidates: Vec<String>,
    /// 由实测报告计算的目标量。
    pub metric: String,
    /// 与目标比较的方向。
    pub comparator: String,
    /// 本轴一次观测的估算成本。
    pub cost: f64,
    /// 该轴可支持的最高证据精度。
    pub precision: String,
}

/// 虚构模型主动提出的可证伪编辑。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VirtualEditProposal {
    pub parent_digest: String,
    pub axis: VirtualAxisSpec,
    pub value: String,
    pub target_gap: String,
    pub rationale: String,
}

/// 一个可读、可改、可控的虚构模型声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VirtualModelSpec {
    /// 人读名称。
    pub name: String,
    /// 功能角色：F1 / F2 / F3（默认 F2）。
    #[serde(default = "default_role")]
    pub role: String,
    /// F3 安慰剂维度；F3 必须至少一条。
    #[serde(default)]
    pub placebo_axes: Vec<PlaceboAxis>,
    /// 可控矩阵对象与三载体实验声明。
    pub substrate: SubstrateRequest,
    /// 可选的真实 BF16 非线性表征模型；缺席时只有种植矩阵对象。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trained_representation: Option<SimConfig>,
}

fn default_role() -> String {
    ROLE_F2_TRANSPARENT.into()
}

impl VirtualModelSpec {
    /// 一个用于快速复验的声明；所有数值都可由请求继续修改。
    pub fn standard(seed: u64) -> Self {
        let mut substrate = SubstrateRequest::standard(seed);
        substrate.family = FAMILY_DENSE.into();
        substrate.width = Some(4);
        substrate.median_rule = MEDIAN_UPPER.into();
        substrate.train_n = 6;
        substrate.sealed_n = 4;
        substrate.hidden = 4;
        substrate.basis = 8;
        substrate.steps = 12;
        substrate.lr = 0.05;
        substrate.steering_steps = 2;
        Self {
            name: "dense-median-participant".into(),
            role: ROLE_F2_TRANSPARENT.into(),
            placebo_axes: Vec::new(),
            substrate,
            trained_representation: Some(SimConfig {
                seed,
                hidden: 4,
                vocab: 12,
                seq_len: 4,
                classes: 2,
                steps: 3,
                batch: 4,
                learning_rate: 0.05,
                init_scale: 0.2,
            }),
        }
    }

    /// F3 有证标准物质：白箱基底 + V1/V2 各一条安慰剂维度。
    pub fn calibration_standard(seed: u64) -> Self {
        let mut spec = Self::standard(seed);
        spec.name = "dense-median-calibration".into();
        spec.role = ROLE_F3_CALIBRATION.into();
        spec.placebo_axes = vec![
            PlaceboAxis {
                name: "dead-path-v1".into(),
                kind: "structural_zero".into(),
                tolerance: None,
            },
            PlaceboAxis {
                name: "dead-path-v2".into(),
                kind: "weight_zero".into(),
                tolerance: None,
            },
        ];
        spec
    }

    /// 当前声明可探索的编辑轴与候选值。
    pub fn available_axes(&self) -> Vec<VirtualAxisSpec> {
        let mut axes = vec![
            VirtualAxisSpec {
                axis: "median_rule".into(),
                kind: VirtualAxisKind::Enum,
                current: self.substrate.median_rule.clone(),
                candidates: vec![MEDIAN_LOWER.into(), MEDIAN_UPPER.into()],
                metric: METRIC_FORMULA_EXACT.into(),
                comparator: "gt".into(),
                cost: 1.0 + (self.substrate.train_n + self.substrate.sealed_n) as f64,
                precision: "P0".into(),
            },
            VirtualAxisSpec {
                axis: "family".into(),
                kind: VirtualAxisKind::Enum,
                current: self.substrate.family.clone(),
                candidates: vec![FAMILY_DENSE.into(), FAMILY_BLOCK.into()],
                metric: METRIC_FORMULA_ADVANTAGE.into(),
                comparator: "gt".into(),
                cost: 1.0 + self.substrate.width.unwrap_or(4) as f64,
                precision: "P0".into(),
            },
            VirtualAxisSpec {
                axis: "spectral_spread".into(),
                kind: VirtualAxisKind::Numeric,
                current: self.substrate.spectral_spread.to_string(),
                candidates: vec![
                    (self.substrate.spectral_spread - 0.5).to_string(),
                    (self.substrate.spectral_spread + 0.5).to_string(),
                ],
                metric: METRIC_FORMULA_ADVANTAGE.into(),
                comparator: "gt".into(),
                cost: 1.0 + (self.substrate.train_n + self.substrate.sealed_n) as f64,
                precision: "P0".into(),
            },
        ];
        axes.extend([
            VirtualAxisSpec {
                axis: "hidden".into(),
                kind: VirtualAxisKind::Numeric,
                current: self.substrate.hidden.to_string(),
                candidates: vec![
                    self.substrate.hidden.saturating_add(1).to_string(),
                    self.substrate.hidden.saturating_sub(1).max(1).to_string(),
                ],
                metric: METRIC_CARRIER_SEPARATION.into(),
                comparator: "gt".into(),
                cost: 2.0,
                precision: "P0".into(),
            },
            VirtualAxisSpec {
                axis: "basis".into(),
                kind: VirtualAxisKind::Numeric,
                current: self.substrate.basis.to_string(),
                candidates: vec![
                    self.substrate.basis.saturating_add(1).to_string(),
                    self.substrate.basis.saturating_sub(1).max(1).to_string(),
                ],
                metric: METRIC_FORMULA_COST.into(),
                comparator: "lt".into(),
                cost: 2.0,
                precision: "P0".into(),
            },
            VirtualAxisSpec {
                axis: "lr".into(),
                kind: VirtualAxisKind::Numeric,
                current: self.substrate.lr.to_string(),
                candidates: vec![
                    (self.substrate.lr * 0.5).to_string(),
                    (self.substrate.lr * 1.5).to_string(),
                ],
                metric: METRIC_CARRIER_SEPARATION.into(),
                comparator: "gt".into(),
                cost: 2.0,
                precision: "P0".into(),
            },
        ]);
        if let Some(config) = &self.trained_representation {
            axes.push(VirtualAxisSpec {
                axis: "sim.steps".into(),
                kind: VirtualAxisKind::Numeric,
                current: config.steps.to_string(),
                candidates: vec![
                    config.steps.saturating_add(1).to_string(),
                    config.steps.saturating_sub(1).max(1).to_string(),
                ],
                metric: METRIC_TRAINING_LOSS_REDUCTION.into(),
                comparator: "gt".into(),
                cost: 1.0 + config.steps as f64,
                precision: "P3".into(),
            });
            axes.push(VirtualAxisSpec {
                axis: "sim.hidden".into(),
                kind: VirtualAxisKind::Numeric,
                current: config.hidden.to_string(),
                candidates: vec![
                    config.hidden.saturating_add(1).to_string(),
                    config.hidden.saturating_sub(1).max(1).to_string(),
                ],
                metric: METRIC_ACTIVATION_RANK.into(),
                comparator: "gt".into(),
                cost: 2.0,
                precision: "P3".into(),
            });
        }
        if self.role == ROLE_F3_CALIBRATION {
            axes.push(VirtualAxisSpec {
                axis: "placebo".into(),
                kind: VirtualAxisKind::Enum,
                current: "declared".into(),
                candidates: vec!["rsi-v3:resolution_bounded:0.0001".into()],
                metric: METRIC_CARRIER_SEPARATION.into(),
                comparator: "gt".into(),
                cost: 2.0,
                precision: "P3".into(),
            });
        }
        axes.sort_by(|left, right| left.axis.cmp(&right.axis));
        axes
    }

    /// 根据可用轴和研究目标提出具名编辑，不执行候选。
    pub fn propose_edits(&self, target_gap: &str, budget: f64) -> Vec<VirtualEditProposal> {
        self.available_axes()
            .into_iter()
            .filter(|axis| axis.cost <= budget && !target_gap.is_empty())
            .flat_map(|axis| {
                let parent_digest = self.digest();
                let candidates = axis
                    .candidates
                    .iter()
                    .filter(|value| **value != axis.current)
                    .cloned()
                    .collect::<Vec<_>>();
                candidates
                    .into_iter()
                    .map(move |value| VirtualEditProposal {
                        parent_digest: parent_digest.clone(),
                        axis: axis.clone(),
                        value,
                        target_gap: target_gap.to_string(),
                        rationale: format!("在声明的测量语言内对 {} 进行可证伪干预", axis.axis),
                    })
            })
            .collect()
    }

    /// 校验提案父态并物化单轴候选。
    pub fn apply_proposal(&self, proposal: &VirtualEditProposal) -> Result<Self, RsiError> {
        if proposal.parent_digest != self.digest() {
            return Err(RsiError::Invalid(
                "虚构模型编辑提案的 parent_digest 与当前模型不一致".into(),
            ));
        }
        if !proposal.axis.candidates.contains(&proposal.value) {
            return Err(RsiError::Invalid(format!(
                "候选值 `{}` 不在轴 `{}` 的声明空间中",
                proposal.value, proposal.axis.axis
            )));
        }
        let mut edits = BTreeMap::from([(proposal.axis.axis.clone(), proposal.value.clone())]);
        if proposal.axis.axis == "family" {
            edits.insert(
                "width".into(),
                if proposal.value == FAMILY_BLOCK {
                    "none".into()
                } else {
                    self.substrate.width.unwrap_or(4).to_string()
                },
            );
        }
        self.apply(&edits)
    }

    /// 对声明应用具名构造编辑；未注册轴不会被静默忽略。
    pub fn apply(&self, edits: &BTreeMap<String, String>) -> Result<Self, RsiError> {
        let mut next = self.clone();
        for (axis, value) in edits {
            match axis.as_str() {
                "role" => {
                    if value != ROLE_F1_SURROGATE
                        && value != ROLE_F2_TRANSPARENT
                        && value != ROLE_F3_CALIBRATION
                    {
                        return Err(RsiError::Invalid(format!(
                            "未知功能角色 `{value}`；只接受 F1/F2/F3"
                        )));
                    }
                    next.role = value.clone();
                }
                "placebo" => {
                    if value == "none" {
                        next.placebo_axes.clear();
                    } else {
                        let parts: Vec<&str> = value.split(':').collect();
                        let name = parts.first().copied().unwrap_or_default();
                        let kind = parts.get(1).copied().unwrap_or_default();
                        let tolerance = parts
                            .get(2)
                            .map(|value| parse::<f64>(axis, value))
                            .transpose()?;
                        let axis = PlaceboAxis {
                            name: name.to_string(),
                            kind: kind.to_string(),
                            tolerance,
                        };
                        for reason in axis.violations() {
                            return Err(RsiError::Invalid(reason));
                        }
                        next.placebo_axes.push(axis);
                    }
                }
                "family" => next.substrate.family = value.clone(),
                "width" => {
                    next.substrate.width = if value == "none" {
                        None
                    } else {
                        Some(parse::<usize>(axis, value)?)
                    }
                }
                "median_rule" => next.substrate.median_rule = value.clone(),
                "spectral_spread" => next.substrate.spectral_spread = parse(axis, value)?,
                "difficulty" => next.substrate.difficulty = parse(axis, value)?,
                "train_n" => next.substrate.train_n = parse(axis, value)?,
                "sealed_n" => next.substrate.sealed_n = parse(axis, value)?,
                "hidden" => next.substrate.hidden = parse(axis, value)?,
                "basis" => next.substrate.basis = parse(axis, value)?,
                "steps" => next.substrate.steps = parse(axis, value)?,
                "lr" => next.substrate.lr = parse(axis, value)?,
                "steering_steps" => next.substrate.steering_steps = parse(axis, value)?,
                "sim.hidden" => sim_mut(&mut next)?.hidden = parse(axis, value)?,
                "sim.vocab" => sim_mut(&mut next)?.vocab = parse(axis, value)?,
                "sim.seq_len" => sim_mut(&mut next)?.seq_len = parse(axis, value)?,
                "sim.steps" => sim_mut(&mut next)?.steps = parse(axis, value)?,
                "sim.batch" => sim_mut(&mut next)?.batch = parse(axis, value)?,
                "sim.learning_rate" => sim_mut(&mut next)?.learning_rate = parse(axis, value)?,
                "sim.init_scale" => sim_mut(&mut next)?.init_scale = parse(axis, value)?,
                other => return Err(RsiError::Invalid(format!("未知虚构模型构造轴 `{other}`"))),
            }
        }
        Ok(next)
    }

    /// 声明的稳定身份。
    pub fn digest(&self) -> String {
        sha256_text(&canonical(self))
    }

    /// 构造轨迹：除终止动作外，声明动作可交换而不改变最终对象。
    pub fn construction_trajectory(&self) -> Vec<String> {
        let mut trajectory = vec![
            format!("role={}", self.role),
            format!("family={}", self.substrate.family),
            format!("width={:?}", self.substrate.width),
            format!("median_rule={}", self.substrate.median_rule),
            format!("spectral_spread={}", self.substrate.spectral_spread),
            format!(
                "representation={}",
                if self.trained_representation.is_some() {
                    "bf16_nonlinear"
                } else {
                    "planted_only"
                }
            ),
        ];
        for axis in &self.placebo_axes {
            trajectory.push(format!(
                "placebo:{}={}:{:?}",
                axis.name, axis.kind, axis.tolerance
            ));
        }
        trajectory.push("seal:virtual_model".into());
        trajectory
    }

    /// 理想测量轨迹：对象、表征、真值、载体比较与封存各自可见。
    pub fn ideal_trajectory(&self) -> Vec<String> {
        let mut trajectory = vec![
            format!("observe:role={}", self.role),
            "observe:parameter_tensors".into(),
            format!("declare:median={}", self.substrate.median_rule),
        ];
        for axis in &self.placebo_axes {
            trajectory.push(match axis.kind.as_str() {
                "resolution_bounded" => format!(
                    "measure:placebo_effect:{}:tolerance={:?}",
                    axis.name, axis.tolerance
                ),
                _ => format!("verify:placebo_zero:{}:{}", axis.name, axis.kind),
            });
        }
        if self.trained_representation.is_some() {
            trajectory.push("observe:activation_and_gram".into());
        }
        trajectory.extend([
            "verify:independent_truth".into(),
            "compare:formula_parameter_basis".into(),
            "seal:ideal_measurement".into(),
        ]);
        trajectory
    }
}

fn sim_mut(spec: &mut VirtualModelSpec) -> Result<&mut SimConfig, RsiError> {
    spec.trained_representation
        .as_mut()
        .ok_or_else(|| RsiError::Invalid("编辑 sim.* 前必须声明 trained_representation".into()))
}

fn parse<T: std::str::FromStr>(axis: &str, value: &str) -> Result<T, RsiError> {
    value
        .parse::<T>()
        .map_err(|_| RsiError::Invalid(format!("构造轴 `{axis}` 的值 `{value}` 无法解析")))
}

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

/// 虚构模型的可复算证书。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlaceboReading {
    /// 对应的安慰剂轴名称。
    pub axis: String,
    /// 轴类别：V1/V2/V3。
    pub kind: String,
    /// V3 容差；V1/V2 不适用。
    pub tolerance: Option<f64>,
    /// paired effect 测量值；当前 substrate 未提供该读数时为空。
    pub observed_effect: Option<f64>,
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
    /// V1/V2/V3 安慰剂逐轴读数，V3 缺少 paired effect 后端时明确留空值。
    #[serde(default)]
    pub placebo_readings: Vec<PlaceboReading>,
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
    let mut substrate_request = spec.substrate.clone();
    substrate_request.seed = seed;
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
    let placebo_readings = spec
        .placebo_axes
        .iter()
        .map(|axis| PlaceboReading {
            axis: axis.name.clone(),
            kind: axis.kind.clone(),
            tolerance: axis.tolerance,
            observed_effect: (axis.kind != "resolution_bounded").then_some(0.0),
            status: if axis.kind == "resolution_bounded" { "needs_backend" } else { "measured" }.into(),
            provenance: if axis.kind == "resolution_bounded" { "substrate 未提供 paired effect measurement" } else { "planted structural/weight zero" }.into(),
        })
        .collect();
    let certificate = VirtualModelCertificate {
        spec: spec.clone(),
        placebo_readings,
        spec_digest: spec.digest(),
        controls,
        substrate_digest: substrate.digest.clone(),
        substrate_violations: violations,
        independent_truth_examples: substrate.arms.iter().map(|arm| arm.sealed_n).sum(),
        ideal_trajectory: spec.ideal_trajectory(),
        representation,
    };
    Ok(VirtualModelObservation {
        certificate,
        substrate,
    })
}

/// 一份可证伪的构造挑战。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChallengeProposal {
    /// 挑战 id。
    pub id: String,
    /// 目标能力缺口。
    pub target_gap: String,
    /// 对虚构模型声明的具名编辑。
    pub edits: BTreeMap<String, String>,
    /// 观察指标（[`virtual_metric`] 的已注册名称）。
    pub metric: String,
    /// 比较符：`gt` / `ge` / `lt` / `le`。
    pub comparator: String,
    /// 预期阈值。
    pub threshold: f64,
    /// 人读证伪条件；机器判定由 metric/comparator/threshold 重算。
    pub falsifier: String,
}

/// 构造挑战回执。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ChallengeReceipt {
    /// 挑战 id。
    pub challenge_id: String,
    /// `accepted_valid_gap` / `already_expressed` / `refuted` / `invalid` / `no_op`。
    pub status: String,
    /// 修改前指标。
    pub before_metric: f64,
    /// 修改后指标。
    pub after_metric: f64,
    /// 修改后是否满足声明预期。
    pub expectation_satisfied: bool,
    /// 修改前是否已满足，防止把已有能力冒充新缺口。
    pub already_expressed: bool,
    /// 修改后模型摘要。
    pub candidate_spec_digest: String,
    /// 具名原因。
    pub reason: String,
}

/// 从真实报告重算一个挑战指标；未知指标或未声明表征都是具名拒绝。
pub fn virtual_metric(
    observation: &VirtualModelObservation,
    metric: &str,
) -> Result<f64, RsiError> {
    let arms = &observation.substrate.arms;
    let in_grammar: Vec<_> = arms
        .iter()
        .filter(|arm| arm.family.starts_with("in_grammar:"))
        .collect();
    let mean = |values: Vec<f64>| {
        if values.is_empty() {
            0.0
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    };
    match metric {
        METRIC_FORMULA_EXACT => Ok(mean(
            in_grammar
                .iter()
                .map(|arm| arm.formula.sealed_exact)
                .collect(),
        )),
        METRIC_CARRIER_SEPARATION => Ok(mean(
            arms.iter()
                .map(|arm| {
                    let values = [
                        arm.formula.sealed_exact,
                        arm.parameters.sealed_exact,
                        arm.basis.sealed_exact,
                    ];
                    values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                        - values.iter().copied().fold(f64::INFINITY, f64::min)
                })
                .collect(),
        )),
        METRIC_FORMULA_ADVANTAGE => Ok(mean(
            in_grammar
                .iter()
                .map(|arm| {
                    arm.formula.sealed_exact
                        - arm.parameters.sealed_exact.max(arm.basis.sealed_exact)
                })
                .collect(),
        )),
        METRIC_FORMULA_COST => Ok(arms.iter().map(|arm| arm.formula.evaluations as f64).sum()),
        METRIC_TRAINING_LOSS_REDUCTION => observation
            .certificate
            .representation
            .as_ref()
            .map(|certificate| certificate.initial_loss - certificate.final_loss)
            .ok_or_else(|| RsiError::Invalid("该指标需要 trained_representation".into())),
        METRIC_ACTIVATION_RANK => observation
            .certificate
            .representation
            .as_ref()
            .and_then(|certificate| certificate.activation_participation_ratio)
            .ok_or_else(|| RsiError::Invalid("激活谱参与比不可计算".into())),
        other => Err(RsiError::Invalid(format!("未知挑战指标 `{other}`"))),
    }
}

fn satisfies(value: f64, comparator: &str, threshold: f64) -> Result<bool, RsiError> {
    match comparator {
        "gt" => Ok(value > threshold),
        "ge" => Ok(value >= threshold),
        "lt" => Ok(value < threshold),
        "le" => Ok(value <= threshold),
        other => Err(RsiError::Invalid(format!("未知比较符 `{other}`"))),
    }
}

/// 用同一指标比较挑战前后，产出接受或驳回回执。
pub fn evaluate_challenge(
    before: &VirtualModelObservation,
    after: &VirtualModelObservation,
    challenge: &ChallengeProposal,
) -> Result<ChallengeReceipt, RsiError> {
    if challenge.id.is_empty() || !challenge.threshold.is_finite() {
        return Err(RsiError::Invalid(
            "挑战 id 不能为空，threshold 必须有限".into(),
        ));
    }
    let before_metric = virtual_metric(before, &challenge.metric)?;
    let after_metric = virtual_metric(after, &challenge.metric)?;
    let before_satisfied = satisfies(before_metric, &challenge.comparator, challenge.threshold)?;
    let after_satisfied = satisfies(after_metric, &challenge.comparator, challenge.threshold)?;
    let valid = before.certificate.substrate_violations.is_empty()
        && after.certificate.substrate_violations.is_empty();
    let no_op = before.certificate.spec_digest == after.certificate.spec_digest;
    let (status, reason) = if !valid {
        ("invalid", "substrate 自检存在违例".to_string())
    } else if no_op {
        ("no_op", "构造编辑没有改变模型声明".into())
    } else if after_satisfied && !before_satisfied {
        (
            "accepted_valid_gap",
            "封存观测满足预期且修改前未满足".into(),
        )
    } else if before_satisfied {
        ("already_expressed", "修改前已经满足，不记为新缺口".into())
    } else {
        ("refuted", challenge.falsifier.clone())
    };
    Ok(ChallengeReceipt {
        challenge_id: challenge.id.clone(),
        status: status.into(),
        before_metric,
        after_metric,
        expectation_satisfied: after_satisfied,
        already_expressed: before_satisfied,
        candidate_spec_digest: after.certificate.spec_digest.clone(),
        reason,
    })
}

/// 把当前虚构模型物化成 train/dev/sealed 捕获；之后 Atlas 只读捕获。
pub fn capture_virtual_model(
    spec: &VirtualModelSpec,
    seed: u64,
    split: RsiSplitSizes,
) -> Result<RsiCapture, RsiError> {
    if split.train == 0 || split.dev == 0 || split.sealed == 0 {
        return Err(RsiError::Invalid("train/dev/sealed 都必须非空".into()));
    }
    let train = virtual_family(spec, seed ^ 0xA1B2_C3D4_E5F6_0A1B, split.train)?;
    let dev = virtual_family(spec, seed ^ 0x0B1C_2D3E_4F50_6172, split.dev)?;
    let sealed = virtual_family(spec, seed ^ 0x1C2D_3E4F_5061_7283, split.sealed)?;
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

fn virtual_family(
    spec: &VirtualModelSpec,
    seed: u64,
    size: usize,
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
    )?;
    let tasks: Vec<RsiTask> = examples.iter().map(|example| example.task()).collect();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn available_axes_generate_bound_proposals() {
        let model = VirtualModelSpec::standard(7);
        let axes = model.available_axes();
        assert!(axes.iter().any(|axis| axis.axis == "median_rule"));
        assert!(axes.iter().any(|axis| axis.axis == "sim.steps"));
        let proposals = model.propose_edits("activation_rank", 2.0);
        assert!(proposals
            .iter()
            .any(|proposal| proposal.axis.axis == "hidden"));
        assert!(proposals
            .iter()
            .all(|proposal| proposal.parent_digest == model.digest()));
    }

    #[test]
    fn edit_proposal_binds_parent_and_candidate_space() {
        let model = VirtualModelSpec::standard(7);
        let proposal = model.propose_edits("activation_rank", 2.0).into_iter()
            .find(|proposal| proposal.axis.axis == "hidden")
            .expect("hidden edit candidate");
        let edited = model.apply_proposal(&proposal).expect("proposal applies");
        assert_ne!(edited.digest(), model.digest());
        let mut stale = proposal;
        stale.parent_digest = "other-parent".into();
        assert!(model.apply_proposal(&stale).is_err());
    }

    #[test]
    fn v3_requires_a_positive_finite_tolerance() {
        let invalid = PlaceboAxis {
            name: "below-resolution".into(),
            kind: "resolution_bounded".into(),
            tolerance: None,
        };
        assert!(!invalid.violations().is_empty());
        let valid = PlaceboAxis {
            name: "below-resolution".into(),
            kind: "resolution_bounded".into(),
            tolerance: Some(1e-4),
        };
        assert!(valid.violations().is_empty());
        let mut model = VirtualModelSpec::calibration_standard(7);
        model.placebo_axes.push(valid);
        let observed = observe_virtual_model(&model, 7).unwrap();
        let reading = observed.certificate.placebo_readings.iter().find(|reading| reading.axis == "below-resolution").unwrap();
        assert_eq!(reading.status, "needs_backend");
        assert_eq!(reading.observed_effect, None);
        assert_eq!(reading.tolerance, Some(1e-4));
    }

    #[test]
    fn f3_without_placebo_is_rejected_and_calibration_standard_passes() {
        let mut spec = VirtualModelSpec::standard(7);
        spec.role = ROLE_F3_CALIBRATION.into();
        spec.placebo_axes.clear();
        let error = observe_virtual_model(&spec, 7).unwrap_err();
        assert!(error.reason().contains("安慰剂"), "{}", error.reason());

        let calibration = VirtualModelSpec::calibration_standard(7);
        assert_eq!(calibration.role, ROLE_F3_CALIBRATION);
        assert_eq!(calibration.placebo_axes.len(), 2);
        let observation = observe_virtual_model(&calibration, 7).unwrap();
        assert!(observation.certificate.substrate_violations.is_empty());
        assert!(observation
            .certificate
            .ideal_trajectory
            .iter()
            .any(|step| step.starts_with("verify:placebo_zero:")));
    }

    #[test]
    fn apply_role_and_placebo_axes_are_named_and_fail_closed() {
        let spec = VirtualModelSpec::standard(7);
        let edited = spec
            .apply(&BTreeMap::from([
                ("role".to_string(), ROLE_F3_CALIBRATION.to_string()),
                (
                    "placebo".to_string(),
                    "dead-path:structural_zero".to_string(),
                ),
            ]))
            .unwrap();
        assert_eq!(edited.role, ROLE_F3_CALIBRATION);
        assert_eq!(edited.placebo_axes.len(), 1);
        assert!(edited
            .construction_trajectory()
            .iter()
            .any(|step| step.contains("placebo:dead-path")));

        let bad_role = spec.apply(&BTreeMap::from([(
            "role".to_string(),
            "fictional_engine".to_string(),
        )]));
        assert!(bad_role.is_err());
        let bad_placebo = spec.apply(&BTreeMap::from([(
            "placebo".to_string(),
            "dead-path:maybe".to_string(),
        )]));
        assert!(bad_placebo.is_err());
        assert!(bad_placebo
            .unwrap_err()
            .reason()
            .contains("structural_zero"));
    }
}
