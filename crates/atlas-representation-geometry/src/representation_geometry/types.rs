//! 契约类型与常量：请求端口、四元组读数与三态状态。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// TwoNN 默认丢弃比例（调用方可以覆盖）。
pub const DEFAULT_DISCARD: f64 = 0.1;
/// ridge readout 默认正则化系数（调用方可以覆盖）。
pub const DEFAULT_RIDGE_LAMBDA: f64 = 1e-8;

// ---------------------------------------------------------------------------
// 契约类型
// ---------------------------------------------------------------------------

/// 三个新增 operation 的判别子。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GeometryOperation {
    /// TwoNN 内禀维数。
    IntrinsicDimension,
    /// Platonic 种群收敛。
    Convergence,
    /// 相对表征零样本缝合。
    Stitch,
}

/// 诚实执行状态；`NeedsBackend` 是延迟状态，不是拒绝。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GeometryStatus {
    /// 契约 / 公式骨架已定义、未接 backend。
    Defined,
    /// 激活存在（前向产出或调用方注入）且行对齐声明成立、参数合法。
    Ready,
    /// 缺精度界、缺参照进入比较，或数学不可识别。
    Undetermined,
    /// 声明的输入缺失（激活 / anchor / 对齐声明）。
    Missing,
    /// 缺 L2 激活生成边（无前向后端）。
    NeedsBackend {
        /// 缺什么。
        missing: String,
        /// 补上能走到哪。
        would_reach: String,
        /// 已经算出什么。
        already_computed: String,
    },
}

/// 比较参照；缺参照如实记 `Missing`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GeometryReference {
    /// 闭式参照（例如 within-A 的 R²）。
    ClosedForm(f64),
    /// 置换零带；**不能**作为种群收敛增益的基线（JL confound）。
    NullBand(f64),
    /// s=0 独立基线；收敛增益的唯一合法参照。
    Baseline(f64),
    /// 无参照。
    Missing,
}

/// 精度声明；缺界如实记 `Undetermined`，绝不补 0。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GeometryUncertainty {
    /// 闭式精确（仅用于闭式对照）。
    Exact,
    /// 调用方声明的标准误。
    StandardError(f64),
    /// 无精度界。
    Undetermined,
}

/// 显式行对齐声明（与 J8 `representation.compare` 同口径）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RowAlignment {
    /// 必须明确为 `same_sample_ids_same_order`。
    pub declaration: String,
    /// 左侧矩阵每一行对应的样本 ID。
    pub left_sample_ids: Vec<String>,
    /// 右侧矩阵每一行对应的样本 ID。
    pub right_sample_ids: Vec<String>,
}

/// train / test 行索引划分；索引由调用方声明，不在代码里假设比例。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Split {
    /// 训练行索引。
    pub train: Vec<usize>,
    /// 测试行索引。
    pub test: Vec<usize>,
}

/// 请求端口 `atlas.representation_geometry_request/1`。
///
/// 三个 operation 共用一份请求结构，由 [`GeometryOperation`] 判别；未使用的字段保持
/// `None`。所有数值都是调用方提供的事实，本 crate 不采集、不推断。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RepresentationGeometryRequest {
    /// schema 标识。
    pub schema: String,
    /// 要执行的 operation。
    pub operation: GeometryOperation,
    /// 单路激活矩阵（内禀维数用），行是样本、列是特征。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations: Option<Vec<Vec<f64>>>,
    /// 激活种群（收敛用），所有矩阵行对齐。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub population: Option<Vec<Vec<Vec<f64>>>>,
    /// s=0 独立基线种群（收敛增益的参照）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_population: Option<Vec<Vec<Vec<f64>>>>,
    /// 调用方声明的置换零带；**不**作为收敛增益的基线。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_band: Option<f64>,
    /// 模型 A 的激活矩阵（缝合用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations_a: Option<Vec<Vec<f64>>>,
    /// 模型 B 的激活矩阵（缝合用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations_b: Option<Vec<Vec<f64>>>,
    /// 固定 anchor 行索引（缝合用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor_idx: Option<Vec<usize>>,
    /// readout 目标（缝合用），长度等于行数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<Vec<f64>>,
    /// train / test 划分（缝合用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split: Option<Split>,
    /// TwoNN 尾部丢弃比例，必须属于 (0,1)（内禀维数用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discard: Option<f64>,
    /// ridge 正则化系数，必须非负有限（缝合用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ridge_lambda: Option<f64>,
    /// 收敛增益的调用方声明标准误；缺省记 `Undetermined`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard_error: Option<f64>,
    /// 行对齐声明（缝合用，必须声明）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_alignment: Option<RowAlignment>,
    /// 输入来源声明；不得暗示未发生的模型采集。
    pub provenance: String,
}

/// 内禀维数明细。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IntrinsicDimensionReading {
    /// TwoNN 过原点最小二乘估计。
    pub estimate: Option<f64>,
    /// TwoNN MLE 交叉校验。
    pub mle: Option<f64>,
    /// 输入点数。
    pub n_input_points: usize,
    /// 参与拟合的 mu 点数。
    pub n_points: usize,
    /// 实际使用的尾部丢弃比例。
    pub discard: f64,
    /// 单位。
    pub unit: String,
}

/// 种群收敛明细。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConvergenceReading {
    /// 种群平均成对 CKA。
    pub mean_pairwise_cka: Option<f64>,
    /// 逐对 CKA 值。
    pub pairwise_cka: Vec<f64>,
    /// 实际参与的平均对数。
    pub n_pairs: usize,
    /// 期望对数 `K*(K-1)/2`。
    pub expected_pairs: usize,
    /// 逐对 CKA 的样本标准差。
    pub population_std: Option<f64>,
    /// s=0 基线种群的平均成对 CKA。
    pub baseline_mean_pairwise_cka: Option<f64>,
    /// 收敛增益 `mean - baseline_mean`；缺基线时为 `None`。
    pub convergence_gain: Option<f64>,
    /// 调用方声明的置换零带（仅登记，不作为增益基线）。
    pub null_band: Option<f64>,
    /// 参照种类：`baseline` / `null_band` / `missing`。
    pub reference_kind: String,
    /// 种群模型数。
    pub n_models: usize,
    /// 单位。
    pub unit: String,
    /// 诚实备注（例如 JL confound）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// 相对表征零样本缝合明细。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StitchReading {
    /// A 自测 R²（within）。
    pub r2_within: Option<f64>,
    /// A→B 零样本缝合 R²（可能为负，如实报）。
    pub r2_stitch: Option<f64>,
    /// within 与 stitch 预测的平均绝对差。
    pub prediction_gap: Option<f64>,
    /// within 与 stitch 预测的最大绝对差。
    pub max_prediction_gap: Option<f64>,
    /// 测试行上相对表征的最大绝对失真。
    pub relative_distortion: Option<f64>,
    /// 缝合成功是否以等距为前提（恒为 true）。
    pub isometry_required: bool,
    /// anchor 数。
    pub n_anchors: usize,
    /// 训练行数。
    pub n_train: usize,
    /// 测试行数。
    pub n_test: usize,
    /// 实际使用的 ridge 正则化系数。
    pub ridge_lambda: f64,
    /// 单位。
    pub unit: String,
}

/// 产物 `atlas.representation_geometry/1`：四元组 + 状态 + 操作明细。
///
/// `value` 在未定义时为 `None`，绝不以 0 替代；`reference` / `uncertainty` 分别如实
/// 记录参照与精度界。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Reading {
    /// 产物 schema 标识。
    pub schema: String,
    /// 产生本读数的 operation。
    pub operation: GeometryOperation,
    /// 量名。
    pub quantity: String,
    /// 读数值；未定义时为 `None`。
    pub value: Option<f64>,
    /// 比较参照。
    pub reference: GeometryReference,
    /// 精度声明。
    pub uncertainty: GeometryUncertainty,
    /// 输入来源与 estimator 声明。
    pub provenance: String,
    /// 执行状态。
    pub status: GeometryStatus,
    /// 单位。
    pub unit: String,
    /// 非 ready 时的状态说明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 内禀维数明细。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intrinsic_dimension: Option<IntrinsicDimensionReading>,
    /// 种群收敛明细。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<ConvergenceReading>,
    /// 缝合明细。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stitch: Option<StitchReading>,
}

impl Reading {
    /// 附加内禀维数明细。
    pub fn with_intrinsic_dimension(mut self, detail: IntrinsicDimensionReading) -> Self {
        self.intrinsic_dimension = Some(detail);
        self
    }

    /// 附加种群收敛明细。
    pub fn with_convergence(mut self, detail: ConvergenceReading) -> Self {
        self.convergence = Some(detail);
        self
    }

    /// 附加缝合明细。
    pub fn with_stitch(mut self, detail: StitchReading) -> Self {
        self.stitch = Some(detail);
        self
    }
}
