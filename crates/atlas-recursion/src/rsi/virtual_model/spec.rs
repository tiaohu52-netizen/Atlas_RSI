use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;
use crate::rsi::sim::SimConfig;
use crate::rsi::substrate::{
    SubstrateRequest, FAMILY_BLOCK, FAMILY_DENSE, MEDIAN_LOWER, MEDIAN_UPPER,
    PLACEBO_KIND_RESOLUTION_BOUNDED, PLACEBO_KIND_STRUCTURAL_ZERO, PLACEBO_KIND_WEIGHT_ZERO,
};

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

/// 功能角色：F2 白箱标本。
pub const ROLE_F2_TRANSPARENT: &str = "F2";

/// 功能角色：F3 有证标准物质。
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
    pub(super) fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.name.trim().is_empty() {
            out.push("安慰剂维度 name 不能为空".into());
        }
        match self.kind.as_str() {
            PLACEBO_KIND_STRUCTURAL_ZERO | PLACEBO_KIND_WEIGHT_ZERO if self.tolerance.is_none() => {}
            PLACEBO_KIND_RESOLUTION_BOUNDED => match self.tolerance {
                Some(value) if value.is_finite() && value > 0.0 => {}
                _ => out.push(format!("V3 维度 `{}` 必须声明正有限 tolerance", self.name)),
            },
            PLACEBO_KIND_STRUCTURAL_ZERO | PLACEBO_KIND_WEIGHT_ZERO => {
                out.push(format!("V1/V2 维度 `{}` 不使用容差", self.name))
            }
            other => out.push(format!(
                "安慰剂维度 `{}` kind 未定义：`{other}`；可用 {}、{}、{}",
                self.name,
                PLACEBO_KIND_STRUCTURAL_ZERO,
                PLACEBO_KIND_WEIGHT_ZERO,
                PLACEBO_KIND_RESOLUTION_BOUNDED
            )),
        }
        out
    }
}

/// 虚构模型可主动探索的编辑轴类型。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VirtualAxisKind {
    /// 枚举轴：候选值是有限字符串集合。
    Enum,
    /// 数值轴：候选值是该轴数值的扰动。
    Numeric,
    /// 布尔轴：候选值是开与关两态。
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
    /// 提案所基于的模型声明摘要；必须等于 apply 时当前声明的 digest。
    pub parent_digest: String,
    /// 被编辑的一条声明式轴描述。
    pub axis: VirtualAxisSpec,
    /// 提案选定的候选值，必须出现在 axis.candidates 中。
    pub value: String,
    /// 本次编辑要对齐的目标差距名称。
    pub target_gap: String,
    /// 提案的人读理由，说明该干预为何可证伪。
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
                candidates: vec![format!(
                    "rsi-v3:{}:0.0001",
                    PLACEBO_KIND_RESOLUTION_BOUNDED
                )],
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
