//! `atlas.fitness/1` 的类型、状态机与阈值。
//!
//! 输入是模型侧测量的 `atlas.fitness_test/1`；输出是逐臂的适配度判定。
//! 本文件只放契约：解析在 `measure.rs`，硬门在 `judge.rs`。
//! 缺测一律写 null，不用 0 冒充；肯定性判定必须等匹配 null。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::verdict::{Identifiability, VerdictConfidence};

/// fitness 产物的 schema 标识。
pub const SCHEMA_FITNESS: &str = "atlas.fitness/1";

/// 模型侧测量产物的 schema 标识。
pub const SCHEMA_FITNESS_TEST: &str = "atlas.fitness_test/1";

/// 匹配 null band 产物的 schema 标识。
pub const SCHEMA_NULL_BAND: &str = "atlas.null_band/1";

/// fitness 阈值的 schema 标识。
pub const SCHEMA_FITNESS_THRESHOLDS: &str = "atlas.fitness_thresholds/1";

/// 适配度判定；硬门顺序见 `judge.rs`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FitnessStatus {
    /// 四门通过，可以在声明测度下排序。
    Train,
    /// 结构/容量到不了任务区域。
    StructurallyExcluded,
    /// 尾部支撑被破坏。
    SupportDamaged,
    /// 留出集变差或训练-留出间隔过大。
    Overfit,
    /// 效应落在 null band 内，或没有匹配 null。
    NotIdentifiable,
    /// 缺关键测量，无法判定。
    NeedsMeasurement,
}

/// 单个硬门的状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GateStatus {
    /// 通过。
    Pass,
    /// 未通过。
    Fail,
    /// 缺测量，不能判为通过。
    Missing,
}

/// 硬门审计行；每条必须留下读数、阈值与理由。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GateCheck {
    /// 门名：`reachability` / `support_preservation` / `generalization` / `identifiability`。
    pub name: String,
    /// 门状态。
    pub status: GateStatus,
    /// 实际读数；缺测为 null。
    pub value: Option<f64>,
    /// 判定阈值；缺测时仍写出门槛。
    pub threshold: Option<f64>,
    /// 人话理由。
    pub why: String,
}

/// 训练预算；所有字段来自测量文件的 `args`，缺失写 null。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Budget {
    /// 训练步数。
    pub steps: Option<u64>,
    /// 学习率。
    pub lr: Option<f64>,
    /// LoRA rank。
    pub rank: Option<usize>,
    /// LoRA alpha。
    pub alpha: Option<f64>,
    /// 随机种子。
    pub seed: Option<u64>,
    /// 训练章节数。
    pub train_chapters: Option<usize>,
    /// 留出章节数。
    pub holdout_chapters: Option<usize>,
    /// 可训练参数量；测量未写时为 null。
    pub trainable_params: Option<u64>,
}

/// 稀疏三值编辑的实际支撑读数；只有 `ternary` 臂才有。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SparseSupport {
    /// 每层坐标预算 k。
    pub k: usize,
    /// 每个非零坐标的编辑幅度 ε。
    pub eps: f64,
    /// 参与编辑的层数。
    pub layers: usize,
    /// 参与统计的坐标总数（层数 × hidden）。
    pub n_coords: u64,
    /// 非零坐标数。
    pub nonzero: u64,
    /// 正编辑数。
    pub positive: u64,
    /// 负编辑数。
    pub negative: u64,
    /// 零坐标占比 `1 - nonzero / n_coords`。
    pub sparsity: f64,
}

/// 参数空间覆盖读数与投影场补充量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitnessCoverage {
    /// 结构覆盖；缺测为 null。
    pub value: Option<f64>,
    /// 覆盖口径；本条固定为 `structural_only`。
    pub basis: String,
    /// 秩-r 容量；缺测为 null。
    pub capacity: Option<f64>,
    /// H 空间常量向量容量；`capacity` 不适用时使用。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_h: Option<f64>,
    /// 容量口径；`hidden_constant_vector` 表示 H 空间常量向量。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity_basis: Option<String>,
    /// 目标与响应的能量加权 cosine。
    pub align_cos: Option<f64>,
    /// 可达能量中响应-路径为负的占比。
    pub path_neg_share: Option<f64>,
    /// 稀疏三值编辑的实际支撑；只有 `hidden_sparse_ternary` 容量口径才有。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub support: Option<SparseSupport>,
}

/// 整体效应；`delta_ce > 0` 表示留出 CE 下降。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OverallEffect {
    /// 留出 CE 的改善量。
    pub delta_ce: f64,
    /// 归一化进度 `delta_ce / (CE_base - H)`。
    pub rho: f64,
    /// 参与统计的 token 数。
    pub n: u64,
    /// 留出 top-1 命中率改善量；缺测为 null（旧测量文件）。
    #[serde(default)]
    pub hit_delta: Option<f64>,
}

/// 单个分片的带符号效应。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitnessSlice {
    /// 留出 CE 的改善量；负数表示损伤。
    pub delta_ce: f64,
    /// 归一化进度。
    pub rho: f64,
    /// token 数。
    pub n: u64,
}

/// 最坏损伤分片。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SliceDamage {
    /// 分片名。
    pub slice: String,
    /// 损伤量 `max(0, -delta_ce)`。
    pub damage: f64,
}

/// 支撑保持读数；参考语料必须独立于训练集。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Damage {
    /// 参考语料口径；本条固定为 `holdout`。
    pub reference: String,
    /// `tail/body` 的损伤；缺测为 null。
    pub tail_body: Option<f64>,
    /// 整体损伤 `max(0, -overall.delta_ce)`。
    pub overall: f64,
    /// 最坏分片损伤。
    pub worst: Option<SliceDamage>,
}

/// `H` 空间参考读数；`D_ref` 与 `Damage.reference` 同一留出集。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HiddenReference {
    /// 参考口径；本条固定为 `holdout_hidden`。
    pub basis: String,
    /// 参与对齐的 token 位置数。
    pub n_positions: u64,
    /// 层数（含 embedding 输出层）。
    pub n_layers: usize,
    /// 中间深度带；漂移均值只在这些层上取。
    pub mid_layers: Vec<usize>,
    /// 基线最后一层 CE 梯度的 Fisher 范数；缺梯度为 null。
    pub base_fisher_norm: Option<f64>,
}

/// `H` 空间漂移；与 `damage` 并列。
///
/// `H` 没有典范基，因此这里只放对基不敏感的量：相对范数漂移、cosine、线性
/// CKA；逐坐标差不在契约内。`drift_H` 是机制读数，不是排序依据：排序仍在
/// `token_ce` 测度内进行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HiddenDrift {
    /// 参考读数。
    pub reference: HiddenReference,
    /// 中层带相对范数漂移均值。
    #[schemars(range(min = 0.0))]
    pub rel_drift_mid: f64,
    /// 最后一层相对范数漂移。
    #[schemars(range(min = 0.0))]
    pub rel_drift_last: f64,
    /// 中层带 cosine 漂移均值。
    #[schemars(range(min = -1.0, max = 1.0))]
    pub cos_drift_mid: f64,
    /// 中层带线性 CKA 均值。
    #[schemars(range(min = 0.0, max = 1.0))]
    pub cka_mid: f64,
    /// 最后一层线性 CKA。
    #[schemars(range(min = 0.0, max = 1.0))]
    pub cka_last: f64,
    /// 尾部漂移 / 头部入口漂移；缺任一分片为 null。
    pub tail_head_ratio: Option<f64>,
    /// 分片中层相对漂移；缺测分片不出现。
    pub slice_rel_drift: BTreeMap<String, f64>,
    /// 梯度方向上的整体 signed 投影；正值表示沿 CE 下降方向。
    pub signed_overall: Option<f64>,
    /// 尾部 signed 投影。
    pub signed_tail_body: Option<f64>,
    /// 尾部梯度范数。
    pub fisher_tail_body: Option<f64>,
}

/// 泛化读数；训练 loss 取最后若干步的均值。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Generalization {
    /// 训练 loss 尾均值；缺曲线为 null。
    pub train_loss: Option<f64>,
    /// 训练 loss 口径，例如 `mean_last_10`。
    pub train_loss_basis: String,
    /// 留出 CE。
    pub holdout_ce: Option<f64>,
    /// 基线留出 CE。
    pub base_holdout_ce: Option<f64>,
    /// 留出 CE 变化；正数表示比基线差。
    pub holdout_delta: Option<f64>,
    /// 留出 CE 与训练 loss 的间隔。
    pub gap: Option<f64>,
}

/// 组合算子的交互；`delta_delta = effect(A+B) - effect(A) - effect(B)`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Interaction {
    /// 组成臂。
    pub components: Vec<String>,
    /// 各组成臂的 `delta_ce`。
    pub component_delta_ce: BTreeMap<String, f64>,
    /// 组合臂的 `delta_ce`。
    pub combined_delta_ce: f64,
    /// 交互量；负值表示组合低于可加预期。
    pub delta_delta: f64,
}

/// 判定假设与阈值；随每条 fitness 落盘。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitnessAssumptions {
    /// 结构覆盖下限；0 表示只要求 coverage > 0。
    pub coverage_floor: f64,
    /// 容量下限。
    pub capacity_floor: f64,
    /// 尾部损伤上限。
    pub damage_floor: f64,
    /// 留出 CE 相对基线的恶化上限。
    pub generalization_floor: f64,
    /// 训练-留出间隔上限。
    pub train_gap_floor: f64,
    /// 可辨识性 z 下限。
    pub identifiability_z: f64,
}

/// 多测度 Pareto 状态。
///
/// 排名（`rank`）仍是单测度 `token_ce`；Pareto 只回答「哪些训练臂在
/// CE 与命中率两个已声明测度上互不支配」，不产生单一排序。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ParetoStatus {
    /// 是否在非支配前沿上。
    pub on_front: bool,
    /// 参与比较的测度与方向。
    pub axes: Vec<String>,
    /// 口径说明。
    pub basis: String,
}

/// fitness 阈值；默认值可被 CLI 覆盖。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FitnessThresholds {
    /// 结构覆盖下限；0 表示只要求 coverage > 0。
    pub coverage_floor: f64,
    /// 容量下限。
    pub capacity_floor: f64,
    /// 尾部损伤上限。
    pub damage_floor: f64,
    /// 留出 CE 相对基线的恶化上限。
    pub generalization_floor: f64,
    /// 训练-留出间隔上限。
    pub train_gap_floor: f64,
    /// 可辨识性 z 下限。
    pub identifiability_z: f64,
}

impl FitnessThresholds {
    /// 阈值必须是非负有限数；容量下限在 [0,1]，z 下限必须为正。
    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.coverage_floor) {
            return Err(format!(
                "coverage_floor 必须在 [0,1]，实际 {}",
                self.coverage_floor
            ));
        }
        if !(0.0..=1.0).contains(&self.capacity_floor) {
            return Err(format!(
                "capacity_floor 必须在 [0,1]，实际 {}",
                self.capacity_floor
            ));
        }
        for (name, value) in [
            ("damage_floor", self.damage_floor),
            ("generalization_floor", self.generalization_floor),
            ("train_gap_floor", self.train_gap_floor),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} 必须是非负有限数，实际 {value}"));
            }
        }
        if !self.identifiability_z.is_finite() || self.identifiability_z <= 0.0 {
            return Err(format!(
                "identifiability_z 必须为正有限数，实际 {}",
                self.identifiability_z
            ));
        }
        Ok(())
    }
}

/// 匹配 null 的来源协议。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullProtocol {
    /// band 覆盖的算子 id；组合臂用 `+` 连接。
    pub operator: String,
    /// band 所属模型；缺失时无法证明与处理臂同源。
    #[serde(default)]
    pub model: Option<String>,
    /// band 所属语料；缺失时无法证明与处理臂同源。
    #[serde(default)]
    pub corpus: Option<String>,
    /// 与处理臂相同的训练步数。
    pub steps: u64,
    /// 与处理臂相同的学习率。
    pub lr: f64,
    /// 与处理臂相同的秩预算；无秩方法为 null。
    pub rank: Option<usize>,
    /// 随机内容口径，例如 `haar_random_orthogonal`。
    pub content: String,
    /// 每个 seed 的 band 读数来源。
    pub seeds: Vec<u64>,
    /// 内容是否独立于训练数据（自报）。
    pub independent_of_data: bool,
    /// 训练前冻结时间（ISO 8601，自报）。
    pub frozen_at: String,
}

/// 单个臂的匹配 null band；测量文件里的原始读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullBand {
    /// null 均值。
    pub mean: f64,
    /// null 标准差。
    pub sd: f64,
    /// null 样本数。
    #[serde(default)]
    pub n: usize,
    /// null 构造口径，例如 `random_lora_same_rank`。
    #[serde(default)]
    pub source: String,
    /// 匹配协议；null 表示无法确认与处理臂同源。
    #[serde(default)]
    pub protocol: Option<NullProtocol>,
}

/// 一条 null 样本；保留到产物里供审计重算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullSample {
    /// 测量 run 标识。
    pub run: String,
    /// 该 run 的随机种子。
    pub seed: u64,
    /// 该 run 的留出 CE 改善量。
    pub delta_ce: f64,
}

/// `atlas.null_band/1`：由多个匹配 null run 聚合出的冻结 band。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullBandArtifact {
    /// schema 标识。
    pub schema: String,
    /// band 覆盖的算子 id。
    pub control: String,
    /// 聚合口径。
    pub source: String,
    /// 聚合读数与协议。
    pub band: NullBand,
    /// 参与聚合的逐 run 样本。
    pub samples: Vec<NullSample>,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}

/// 单个臂的适配度判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Fitness {
    /// schema 标识。
    pub schema: String,
    /// run 标识（通常取测量文件所在目录名）。
    pub run: String,
    /// 模型标识。
    pub model: String,
    /// 语料标识。
    pub corpus: String,
    /// 算子 id；组合臂用 `+` 连接。
    pub operator: String,
    /// 训练预算。
    pub budget: Budget,
    /// 测度；本条固定为 `token_ce`。
    pub measure: String,
    /// 参数空间覆盖读数。
    pub coverage: FitnessCoverage,
    /// 整体效应。
    pub overall: OverallEffect,
    /// 分片效应表。
    pub slices: BTreeMap<String, FitnessSlice>,
    /// 效率 `overall.delta_ce / coverage.value`；覆盖为 0 时 null。
    pub efficiency: Option<f64>,
    /// 支撑保持读数。
    pub damage: Damage,
    /// `H` 空间漂移；与 `damage` 并列，缺测写 null。
    pub drift_h: Option<HiddenDrift>,
    /// 泛化读数。
    pub generalization: Generalization,
    /// 组合交互；单算子为 null。
    pub interaction: Option<Interaction>,
    /// 可辨识性；复用 verdict 的契约。
    pub identifiability: Identifiability,
    /// 硬门审计行，按执行顺序排列。
    pub gates: Vec<GateCheck>,
    /// 最终判定。
    pub verdict: FitnessStatus,
    /// 置信度。
    pub confidence: VerdictConfidence,
    /// 测度内排名；只有 `train` 参与排名，其余为 null。
    pub rank: Option<usize>,
    /// 多测度 Pareto 状态；只有 `train` 且测度齐全时有定义。
    #[serde(default)]
    pub pareto: Option<ParetoStatus>,
    /// 缺哪些测量。
    pub missing_measurements: Vec<String>,
    /// 假设与阈值。
    pub assumptions: FitnessAssumptions,
    /// 人话理由。
    pub why: Vec<String>,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}
