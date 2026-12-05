use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::storage::CompressionPlan;

/// 尺度实验请求契约。
pub const SCHEMA_EMERGENCE_REQUEST: &str = "atlas.machine_emergence_request/1";
/// 尺度实验报告契约。
pub const SCHEMA_EMERGENCE_REPORT: &str = "atlas.machine_emergence_report/1";

/// 一个可控参数矩阵族。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EmergenceFamily {
    /// 族 id。
    pub name: String,
    /// `iid_gaussian` / `low_rank_plus_noise` / `sparse_sign` / `toeplitz` /
    /// `product_ab` / `block_diagonal_moe`。
    pub kind: String,
    /// low-rank / product_ab 的植入秩（或内维）；block_diagonal_moe 的专家数；其它族忽略但保留声明。
    pub planted_rank: usize,
    /// low-rank 族的噪声尺度。
    pub noise_scale: f64,
    /// sparse-sign 族的非零密度。
    pub density: f64,
}

/// 跨尺度公式发现请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EmergenceRequest {
    /// 契约 id。
    pub schema: String,
    /// 主种子；三个 split 使用派生的独立种子。
    pub seed: u64,
    /// 至少一个显式族。
    pub families: Vec<EmergenceFamily>,
    /// 只用于拟合的较小宽度。
    pub calibration_widths: Vec<usize>,
    /// 只用于选式的中间宽度。
    pub dev_widths: Vec<usize>,
    /// 只用于最终裁决的未见过宽度。
    pub sealed_widths: Vec<usize>,
    /// 矩阵列为 `rows × aspect_ratio`，参数量为二者乘积。
    pub aspect_ratio: usize,
    /// 每个宽度、族、split 的独立矩阵数。
    pub replicates: usize,
    /// 声明的统计目标名称集合。
    pub targets: Vec<String>,
    /// 量化误差目标使用的真实复合压缩计划。
    pub probe_plan: CompressionPlan,
    /// sealed 相对常数零模型的最低 RMSE 降幅。
    pub min_sealed_gain: f64,
    /// 谱数值秩的相对阈值。
    pub spectral_relative_tolerance: f64,
    /// 平滑谱熵的概率下限。
    pub spectral_entropy_floor: f64,
    /// 谱请求的 top-k 声明。
    pub spectral_top_k: usize,
    /// 二阶扫描声明：固定其余配置、只换长宽比的独立涌现轮（R10）。
    ///
    /// 空 = 主轮只跑请求级 `aspect_ratio`（既有语义，字节不变）；
    /// 非空 = 每个扫描各自成一轮完整三段隔离实验，其幂律指数构成
    /// 「指数随长宽比变化」的二阶律数据点。`skip_serializing_if` 保住
    /// 既有产物的字节兼容（整机 digest 不漂移）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aspect_scans: Vec<AspectScan>,
    /// 是否对 sealed gain 做 bootstrap 95% 置信区间（R25）。默认 false 且序列化省略，
    /// 保住既有产物字节兼容；true 时结论附 CI 低/高界与重采样数。
    #[serde(default, skip_serializing_if = "is_false")]
    pub bootstrap_ci: bool,
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// 一条二阶扫描声明：一轮独立的三段隔离涌现实验，只换长宽比。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AspectScan {
    /// 该扫描声明的长宽比（覆盖请求级 `aspect_ratio`）。
    pub aspect_ratio: usize,
    /// 该轮自己的只拟合宽度。
    pub calibration_widths: Vec<usize>,
    /// 该轮自己的选式宽度。
    pub dev_widths: Vec<usize>,
    /// 该轮自己的裁决宽度。
    pub sealed_widths: Vec<usize>,
    /// 主种子 XOR 的派生偏移；扫描之间矩阵相互独立。
    pub seed_offset: u64,
}

/// 一个矩阵规模观测。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScaleObservation {
    /// 族 id。
    pub family: String,
    /// calibration/dev/sealed。
    pub split: String,
    /// 短边宽度。
    pub width: usize,
    /// 行数、列数与实际参数量。
    pub rows: usize,
    /// 列数。
    pub cols: usize,
    /// 参数量。
    pub parameters: usize,
    /// 独立重复编号。
    pub replicate: usize,
    /// 指标值；不可定义时为 None，绝不写零。
    pub metrics: BTreeMap<String, Option<f64>>,
}

/// 一个候选公式在三个 split 上的拟合与读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FormulaCandidate {
    /// constant/linear/log_linear/inverse_sqrt/power_law。
    pub id: String,
    /// 拟合系数。
    pub coefficients: BTreeMap<String, f64>,
    /// calibration 有效点数。
    pub calibration_points: usize,
    /// 未参与拟合的 dev RMSE。
    pub dev_rmse: Option<f64>,
    /// 最终 sealed RMSE；只在报告中展示，不参与选择。
    pub sealed_rmse: Option<f64>,
    /// 不适用或拟合失败的显式原因。
    pub invalid_reason: Option<String>,
}

/// 一个族 × 指标的完整选式结论。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScalingConclusion {
    /// 族与指标。
    pub family: String,
    /// 指标名。
    pub target: String,
    /// dev 选出的公式 id。
    pub selected_id: String,
    /// 可读公式；N 是实际矩阵参数量。
    pub formula: String,
    /// dev 与 sealed 的选式误差。
    pub dev_rmse: Option<f64>,
    /// sealed 误差。
    pub sealed_rmse: Option<f64>,
    /// 同一 calibration 常数零模型的 sealed 误差。
    pub constant_sealed_rmse: Option<f64>,
    /// `1 - selected/null`；零模型误差为零时为 None。
    pub sealed_gain: Option<f64>,
    /// bootstrap 95% CI 低界（仅请求 bootstrap_ci=true 时给出，否则 None 且序列化省略）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sealed_gain_ci_low: Option<f64>,
    /// bootstrap 95% CI 高界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sealed_gain_ci_high: Option<f64>,
    /// 实际 bootstrap 重采样数（None = 未启用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_resamples: Option<u64>,
    /// accepted_held_out_scaling / no_nonconstant_formula / refuted / undetermined。
    pub status: String,
    /// 带族与尺度边界的机器可读陈述。
    pub statement: String,
    /// 所有候选，包含未选中和无效项。
    pub candidates: Vec<FormulaCandidate>,
}

/// 尺度统计报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EmergenceReport {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: EmergenceRequest,
    /// 实际矩阵观测。
    pub observations: Vec<ScaleObservation>,
    /// 各族各指标的公式结论。
    pub conclusions: Vec<ScalingConclusion>,
    /// 实际谱分解次数。
    pub spectral_evaluations: u64,
    /// 实际压缩探针次数。
    pub compression_probes: u64,
    /// 二阶扫描结论（内嵌完整子报告，可独立复算）；空 = 未声明扫描。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aspect_scans: Vec<AspectScanConclusion>,
    /// 二阶律：幂律指数随 ln(长宽比) 的线性拟合 + 留一交叉验证；
    /// 只在 ≥3 个扫描且对应族 × 指标 ≥3 个可提取指数时给出。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exponent_meta_laws: Vec<ExponentMetaLaw>,
    /// 报告摘要。
    pub emergence_digest: String,
}

/// 一条二阶扫描结论：内嵌该比的完整子报告 + 提取出的幂律指数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AspectScanConclusion {
    /// 该扫描的长宽比（回显声明）。
    pub aspect_ratio: usize,
    /// 该比的完整涌现报告；子请求的 `aspect_scans` 恒为空（不递归）。
    pub report: EmergenceReport,
    /// 族 × 指标 → 该轮 dev 选出 power_law 时的指数 `alpha`；
    /// 选出其它形式或被拒时为 None（缺事实，不补 0）。
    pub power_law_exponents: BTreeMap<String, Option<f64>>,
}

/// 一条二阶律结论：`alpha(r) = slope·ln(r) + intercept`。
///
/// 诚实边界：数据点是**各扫描 dev 选出的指数**（每个比只一个数），
/// 点数天然少；泛化判据用留一交叉验证（LOO）RMSE 与拟合 RMSE 并列报告，
/// 不冒充三段隔离的 sealed——要更强的二阶 sealed 需要更多比的扫描轮。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExponentMetaLaw {
    /// 族 id。
    pub family: String,
    /// 指标名。
    pub target: String,
    /// 斜率（alpha 对 ln(r) 的变化率）。
    pub slope: f64,
    /// 截距。
    pub intercept: f64,
    /// 全点拟合 RMSE。
    pub fit_rmse: f64,
    /// 留一交叉验证 RMSE（每次留出一个比的指数）。
    pub loo_rmse: f64,
    /// 数据点：(长宽比, alpha)。
    pub points: Vec<(usize, f64)>,
}

pub(super) const TARGETS: &[&str] = &[
    "parameter_kurtosis",
    "spectral_participation_ratio",
    "spectral_stable_rank",
    "spectral_entropy",
    "spectral_effective_rank",
    "mp_ks_deviation",
    "quantization_relative_mse",
];
