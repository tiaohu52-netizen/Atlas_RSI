//! 跨参数规模的统计公式发现。
//!
//! 对象是声明族生成的显式矩阵及其真实谱/矩/量化误差，不是外部 LLM 能力曲线。
//! calibration 拟合、dev 选式、sealed 大尺度与独立种子裁决严格分开；常数零模型
//! 在 sealed 上未被击败时，不签发尺度公式。这里的 emergence 指统计规律随规模表达，
//! 不指能力相变，也不外推为普遍定律。

use std::collections::{BTreeMap, BTreeSet};

use atlas_weights::{analyze_spectrum, SpectralRequest};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;
use crate::rsi::tasks::Rng;
use crate::rsi::storage::{
    run_storage, CompressionPlan, StorageRequest, StorageTensor, SCHEMA_STORAGE_REQUEST,
};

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

const TARGETS: &[&str] = &[
    "parameter_kurtosis",
    "spectral_participation_ratio",
    "spectral_stable_rank",
    "spectral_entropy",
    "spectral_effective_rank",
    "mp_ks_deviation",
    "quantization_relative_mse",
];

fn normal(rng: &mut Rng) -> f64 {
    let u1 = ((rng.next() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0;
    let u2 = ((rng.next() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0;
    (-2.0f64 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Marchenko–Pastur 特征值 CDF（标准 σ²=1，形状比 γ=rows/cols∈(0,1]）。
///
/// MP 密度 `f(λ)=√((b−λ)(λ−a))/(2πγλ)`，支撑 `[a,b]=[(1∓√γ)²]`。
/// 用代换 `λ=a+(b−a)sin²θ` 去掉两端平方根奇点后复合 Simpson 积分，
/// 被积函数光滑，256 段即可到 ~1e-9。γ=1 时 a=0，θ=0 处用极限值避免 0/0。
fn mp_eigenvalue_cdf(x: f64, gamma: f64) -> f64 {
    let sqrt_g = gamma.sqrt();
    let a = (1.0 - sqrt_g).powi(2);
    let b = (1.0 + sqrt_g).powi(2);
    if x <= a {
        return 0.0;
    }
    if x >= b {
        return 1.0;
    }
    let span = b - a;
    let theta_x = ((x - a) / span).sqrt().asin();
    let integrand = |theta: f64| {
        let s2 = theta.sin().powi(2);
        let c2 = theta.cos().powi(2);
        let denom = a + span * s2;
        if denom <= 0.0 {
            span / (std::f64::consts::PI * gamma)
        } else {
            span * span * s2 * c2 / (std::f64::consts::PI * gamma * denom)
        }
    };
    let panels = 256usize;
    let h = theta_x / panels as f64;
    let mut sum = integrand(0.0) + integrand(theta_x);
    for i in 1..panels {
        let weight = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += weight * integrand(i as f64 * h);
    }
    (sum * h / 3.0).clamp(0.0, 1.0)
}

/// 经验谱对 MP 律的 Kolmogorov–Smirnov 偏离。
///
/// 口径：特征值 `λ=s²` 先按均值归一（MP 标准律均值=1），使指标对整体尺度不变，
/// 度量的是谱形状偏离 iid MP 参照的程度。对 `iid_gaussian`（entries~N(0,1/cols)）
/// 这是拟合优度：随短边增大 KS→0（谱收敛到 MP）；对含植入结构的族则是「偏离 iid
/// 参照」的读数，不声称该族本身服从 MP。空谱/零能量返回 None，不补 0。
fn mp_ks_deviation(singular_values: &[f64], rows: usize, cols: usize) -> Option<f64> {
    if rows == 0 || cols == 0 || singular_values.is_empty() {
        return None;
    }
    let gamma = rows as f64 / cols as f64;
    if !(gamma > 0.0 && gamma <= 1.0) {
        return None;
    }
    let mut lambda: Vec<f64> = singular_values.iter().map(|s| s * s).collect();
    let mean = lambda.iter().sum::<f64>() / lambda.len() as f64;
    if !(mean > 0.0) || !mean.is_finite() {
        return None;
    }
    for value in &mut lambda {
        *value /= mean;
    }
    lambda.sort_by(|left, right| left.total_cmp(right));
    let n = lambda.len() as f64;
    let mut ks = 0.0f64;
    for (index, &x) in lambda.iter().enumerate() {
        let cdf = mp_eigenvalue_cdf(x, gamma);
        let d_plus = (index + 1) as f64 / n - cdf;
        let d_minus = cdf - index as f64 / n;
        ks = ks.max(d_plus).max(d_minus);
    }
    ks.is_finite().then_some(ks)
}

/// 按声明族生成真实显式矩阵。供整机存储与尺度实验共享同一构造器。
pub fn synthetic_matrix(
    family: &EmergenceFamily,
    rows: usize,
    cols: usize,
    seed: u64,
) -> Result<Vec<f64>, RsiError> {
    if rows == 0 || cols == 0 || !family.noise_scale.is_finite() || family.noise_scale < 0.0 {
        return Err(RsiError::Invalid("矩阵形状或 noise_scale 无效".into()));
    }
    let mut rng = Rng::new(seed | 1);
    let mut values = vec![0.0; rows * cols];
    match family.kind.as_str() {
        "iid_gaussian" => {
            let scale = 1.0 / (cols as f64).sqrt();
            for value in &mut values {
                *value = normal(&mut rng) * scale;
            }
        }
        "low_rank_plus_noise" => {
            let rank = family.planted_rank;
            if rank == 0 || rank > rows.min(cols) {
                return Err(RsiError::Invalid(format!(
                    "low_rank 秩 {rank} 超出矩阵 {rows}x{cols} 的可表达范围"
                )));
            }
            let u: Vec<f64> = (0..rows * rank).map(|_| normal(&mut rng)).collect();
            let v: Vec<f64> = (0..cols * rank).map(|_| normal(&mut rng)).collect();
            let signal_scale = 1.0 / ((rank * cols) as f64).sqrt();
            let noise_scale = family.noise_scale / (cols as f64).sqrt();
            for row in 0..rows {
                for col in 0..cols {
                    let signal: f64 = (0..rank)
                        .map(|k| u[row * rank + k] * v[col * rank + k])
                        .sum();
                    values[row * cols + col] =
                        signal * signal_scale + normal(&mut rng) * noise_scale;
                }
            }
        }
        "sparse_sign" => {
            if !(family.density > 0.0 && family.density <= 1.0) || !family.density.is_finite() {
                return Err(RsiError::Invalid("sparse_sign density 必须在 (0,1]".into()));
            }
            let scale = 1.0 / (cols as f64 * family.density).sqrt();
            let threshold = (family.density * u64::MAX as f64) as u64;
            for value in &mut values {
                if rng.next() <= threshold {
                    *value = if rng.next() & 1 == 0 { scale } else { -scale };
                }
            }
        }
        "toeplitz" => {
            // 常对角线：A[i,j]=t[i−j]，每条对角线一个独立 N(0,1/cols) 抽样。
            // 谱由符号（symbol）决定，区别于 iid 的 MP 体。
            let scale = 1.0 / (cols as f64).sqrt();
            let diagonals = rows + cols - 1;
            let t: Vec<f64> = (0..diagonals).map(|_| normal(&mut rng) * scale).collect();
            for row in 0..rows {
                for col in 0..cols {
                    values[row * cols + col] = t[row + cols - 1 - col];
                }
            }
        }
        "product_ab" => {
            // W=B·C，B:rows×rank、C:rank×cols，均 iid 高斯；归一到每 entry 方差 1/cols。
            // rank<短边时低秩；rank=短边时是两高斯矩阵之积（Fuss–Catalan 型谱，非 MP）。
            let rank = family.planted_rank;
            if rank == 0 {
                return Err(RsiError::Invalid("product_ab 需要 planted_rank≥1 作内维".into()));
            }
            let s = (1.0 / ((rank * cols) as f64)).powf(0.25);
            let b: Vec<f64> = (0..rows * rank).map(|_| normal(&mut rng) * s).collect();
            let c: Vec<f64> = (0..rank * cols).map(|_| normal(&mut rng) * s).collect();
            for row in 0..rows {
                for col in 0..cols {
                    let mut acc = 0.0;
                    for k in 0..rank {
                        acc += b[row * rank + k] * c[k * cols + col];
                    }
                    values[row * cols + col] = acc;
                }
            }
        }
        "block_diagonal_moe" => {
            // MoE 型：planted_rank 个专家块沿对角排列，每块 iid 高斯，非对角块为 0。
            // 谱是各块谱的并。要求专家数整除两边（实验选兼容宽度），不静默截断。
            let blocks = family.planted_rank;
            if blocks == 0 || rows % blocks != 0 || cols % blocks != 0 {
                return Err(RsiError::Invalid(format!(
                    "block_diagonal_moe 需 planted_rank(专家数) 整除 rows 与 cols；blocks={blocks}, {rows}x{cols}"
                )));
            }
            let scale = 1.0 / (cols as f64).sqrt();
            let br = rows / blocks;
            let bc = cols / blocks;
            for block in 0..blocks {
                for i in 0..br {
                    for j in 0..bc {
                        values[(block * br + i) * cols + block * bc + j] =
                            normal(&mut rng) * scale;
                    }
                }
            }
        }
        other => {
            return Err(RsiError::Invalid(format!(
                "未知 emergence 矩阵族 `{other}`；已注册为 iid_gaussian / low_rank_plus_noise / sparse_sign / toeplitz / product_ab / block_diagonal_moe"
            )))
        }
    }
    Ok(values)
}

fn validate(request: &EmergenceRequest) -> Result<(), RsiError> {
    if request.schema != SCHEMA_EMERGENCE_REQUEST
        || request.families.is_empty()
        || request.calibration_widths.is_empty()
        || request.dev_widths.is_empty()
        || request.sealed_widths.is_empty()
        || request.aspect_ratio == 0
        || request.replicates == 0
        || request.targets.is_empty()
        || !(request.min_sealed_gain.is_finite() && request.min_sealed_gain >= 0.0)
        || !(request.spectral_relative_tolerance.is_finite()
            && request.spectral_relative_tolerance > 0.0)
        || !(request.spectral_entropy_floor.is_finite() && request.spectral_entropy_floor > 0.0)
        || request.spectral_top_k == 0
    {
        return Err(RsiError::Invalid("emergence 请求缺少必要声明或参数无效".into()));
    }
    let mut widths = BTreeSet::new();
    for &width in request
        .calibration_widths
        .iter()
        .chain(&request.dev_widths)
        .chain(&request.sealed_widths)
    {
        if width < 2 || width > 64 || !widths.insert(width) {
            return Err(RsiError::Invalid(format!(
                "宽度 {width} 越界或跨 calibration/dev/sealed 泄漏；要求 2..=64 且互不相交"
            )));
        }
        if width.saturating_mul(request.aspect_ratio) > 1024 {
            return Err(RsiError::Invalid("矩阵长边超过精确谱后端边界 1024".into()));
        }
    }
    for target in &request.targets {
        if !TARGETS.contains(&target.as_str()) {
            return Err(RsiError::Invalid(format!(
                "未知尺度指标 `{target}`；已注册为 {}",
                TARGETS.join(" / ")
            )));
        }
    }
    // 二阶扫描声明：比必须为正且互不重复；每轮自己的宽度也要满足
    // 2..=64 且互不相交、长边不超精确谱后端边界（复用同一套边界纪律）。
    let mut seen_ratios = BTreeSet::new();
    for scan in &request.aspect_scans {
        if scan.aspect_ratio == 0 || !seen_ratios.insert(scan.aspect_ratio) {
            return Err(RsiError::Invalid(format!(
                "二阶扫描的长宽比 `{}` 为零或重复；扫描比必须互不相同",
                scan.aspect_ratio
            )));
        }
        let mut scan_widths = BTreeSet::new();
        for &width in scan
            .calibration_widths
            .iter()
            .chain(&scan.dev_widths)
            .chain(&scan.sealed_widths)
        {
            if width < 2 || width > 64 || !scan_widths.insert(width) {
                return Err(RsiError::Invalid(format!(
                    "扫描 {} 的宽度 {width} 越界或跨段泄漏；要求 2..=64 且互不相交",
                    scan.aspect_ratio
                )));
            }
            if width.saturating_mul(scan.aspect_ratio) > 1024 {
                return Err(RsiError::Invalid(format!(
                    "扫描 {} 的矩阵长边超过精确谱后端边界 1024",
                    scan.aspect_ratio
                )));
            }
        }
    }
    Ok(())
}

fn observe(
    request: &EmergenceRequest,
    family: &EmergenceFamily,
    split: &str,
    width: usize,
    replicate: usize,
    spectral_evaluations: &mut u64,
    compression_probes: &mut u64,
) -> Result<ScaleObservation, RsiError> {
    let rows = width;
    let cols = width * request.aspect_ratio;
    let split_salt = match split {
        "calibration" => 0x11u64,
        "dev" => 0x29u64,
        "sealed" => 0x43u64,
        _ => 0x71u64,
    };
    let seed = request
        .seed
        .wrapping_add(split_salt << 32)
        .wrapping_add(width as u64 * 0x9e37)
        .wrapping_add(replicate as u64 * 0x1_0001);
    let values = synthetic_matrix(family, rows, cols, seed)?;
    let n = values.len() as f64;
    let second = values.iter().map(|value| value * value).sum::<f64>() / n;
    let fourth = values.iter().map(|value| value.powi(4)).sum::<f64>() / n;
    let needs_spectrum = request.targets.iter().any(|target| {
        matches!(
            target.as_str(),
            "spectral_participation_ratio"
                | "spectral_stable_rank"
                | "spectral_entropy"
                | "spectral_effective_rank"
                | "mp_ks_deviation"
        )
    });
    let spectrum = if needs_spectrum {
        *spectral_evaluations += 1;
        Some(
            analyze_spectrum(&SpectralRequest {
                matrix: values.clone(),
                rows,
                cols,
                relative_tolerance: request.spectral_relative_tolerance,
                entropy_floor: request.spectral_entropy_floor,
                top_k: request.spectral_top_k,
            })
            .map_err(|error| {
                RsiError::Invalid(format!("{}x{} 谱计算失败：{error:?}", rows, cols))
            })?,
        )
    } else {
        None
    };
    let quantization = if request.targets.iter().any(|target| target == "quantization_relative_mse") {
        *compression_probes += 1;
        let storage = run_storage(&StorageRequest {
            schema: SCHEMA_STORAGE_REQUEST.into(),
            tensors: vec![StorageTensor {
                id: format!("{}-{split}-{width}-{replicate}", family.name),
                family: family.name.clone(),
                split: split.into(),
                rows,
                cols,
                values: values.clone(),
            }],
            plans: vec![request.probe_plan.clone()],
        })?;
        storage.tensors[0].measurements[0]
            .relative_frobenius_error
            .map(|value| value * value)
    } else {
        None
    };
    let mut metrics = BTreeMap::new();
    for target in &request.targets {
        let value = match target.as_str() {
            "parameter_kurtosis" => (second > 0.0).then_some(fourth / (second * second)),
            "spectral_participation_ratio" => spectrum.as_ref().and_then(|report| {
                report
                    .metrics
                    .iter()
                    .find(|metric| metric.name == "participation_ratio")
                    .and_then(|metric| metric.value)
            }),
            "spectral_stable_rank" => spectrum.as_ref().and_then(|report| {
                report
                    .metrics
                    .iter()
                    .find(|metric| metric.name == "stable_rank")
                    .and_then(|metric| metric.value)
            }),
            "spectral_entropy" => spectrum.as_ref().and_then(|report| {
                report
                    .metrics
                    .iter()
                    .find(|metric| metric.name == "matrix_entropy")
                    .and_then(|metric| metric.value)
            }),
            "spectral_effective_rank" => spectrum.as_ref().and_then(|report| {
                report
                    .metrics
                    .iter()
                    .find(|metric| metric.name == "effective_rank")
                    .and_then(|metric| metric.value)
            }),
            "mp_ks_deviation" => spectrum
                .as_ref()
                .and_then(|report| mp_ks_deviation(&report.singular_values, rows, cols)),
            "quantization_relative_mse" => quantization,
            _ => None,
        };
        metrics.insert(target.clone(), value);
    }
    Ok(ScaleObservation {
        family: family.name.clone(),
        split: split.into(),
        width,
        rows,
        cols,
        parameters: values.len(),
        replicate,
        metrics,
    })
}

fn points(
    observations: &[ScaleObservation],
    family: &str,
    target: &str,
    split: &str,
) -> Vec<(f64, f64)> {
    observations
        .iter()
        .filter(|observation| {
            observation.family == family && observation.split == split
        })
        .filter_map(|observation| {
            observation
                .metrics
                .get(target)
                .copied()
                .flatten()
                .filter(|value| value.is_finite())
                .map(|value| (observation.parameters as f64, value))
        })
        .collect()
}

fn linear_fit(samples: &[(f64, f64)]) -> Option<(f64, f64)> {
    if samples.len() < 2 {
        return None;
    }
    let n = samples.len() as f64;
    let mean_x = samples.iter().map(|(x, _)| *x).sum::<f64>() / n;
    let mean_y = samples.iter().map(|(_, y)| *y).sum::<f64>() / n;
    let sxx = samples.iter().map(|(x, _)| (x - mean_x).powi(2)).sum::<f64>();
    if sxx <= 0.0 || !sxx.is_finite() {
        return None;
    }
    let sxy = samples
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum::<f64>();
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;
    (slope.is_finite() && intercept.is_finite()).then_some((intercept, slope))
}

fn rmse(model: &dyn Fn(f64) -> Option<f64>, samples: &[(f64, f64)]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut total = 0.0;
    for &(x, y) in samples {
        let prediction = model(x)?;
        if !prediction.is_finite() {
            return None;
        }
        total += (prediction - y).powi(2);
    }
    Some((total / samples.len() as f64).sqrt())
}

/// 由公式 id + 系数直接求值（供 bootstrap 重采样复用，不重建闭包）。
fn evaluate_formula(id: &str, coefficients: &BTreeMap<String, f64>, x: f64) -> Option<f64> {
    match id {
        "constant" => coefficients.get("c").copied(),
        "linear" => Some(coefficients.get("intercept")? + coefficients.get("slope")? * x),
        "log_linear" => Some(coefficients.get("intercept")? + coefficients.get("slope")? * x.ln()),
        "inverse_sqrt" => Some(coefficients.get("intercept")? + coefficients.get("slope")? / x.sqrt()),
        "power_law" => Some(coefficients.get("c")? * x.powf(*coefficients.get("alpha")?)),
        _ => None,
    }
}

fn rmse_points(id: &str, coefficients: &BTreeMap<String, f64>, samples: &[(f64, f64)]) -> Option<f64> {
    if samples.is_empty() {
        return None;
    }
    let mut total = 0.0;
    for &(x, y) in samples {
        let prediction = evaluate_formula(id, coefficients, x)?;
        if !prediction.is_finite() {
            return None;
        }
        total += (prediction - y).powi(2);
    }
    Some((total / samples.len() as f64).sqrt())
}

/// sealed gain 的 bootstrap 95% CI：对 sealed 观测点有放回重采样 B 次，每次重算
/// selected/constant 的 RMSE 与 gain，取 2.5/97.5 百分位（线性插值）。确定性派生种子。
/// CI 低界>0 表示「击败常数零模型」的泛化增益可靠为正，而非单点噪声。
fn bootstrap_gain_ci(
    seed: u64,
    selected_id: &str,
    selected_coef: &BTreeMap<String, f64>,
    constant_coef: &BTreeMap<String, f64>,
    sealed: &[(f64, f64)],
    resamples: u64,
) -> (Option<f64>, Option<f64>) {
    if sealed.len() < 2 {
        return (None, None);
    }
    let mut rng = Rng::new(seed ^ 0xB007_5EED);
    let n = sealed.len();
    let mut gains: Vec<f64> = Vec::with_capacity(resamples as usize);
    let mut sample: Vec<(f64, f64)> = Vec::with_capacity(n);
    for _ in 0..resamples {
        sample.clear();
        for _ in 0..n {
            let idx = (rng.next() % n as u64) as usize;
            sample.push(sealed[idx]);
        }
        if let (Some(sel), Some(nul)) = (
            rmse_points(selected_id, selected_coef, &sample),
            rmse_points("constant", constant_coef, &sample),
        ) {
            if nul > 0.0 {
                let gain = 1.0 - sel / nul;
                if gain.is_finite() {
                    gains.push(gain);
                }
            }
        }
    }
    if gains.len() < 20 {
        return (None, None);
    }
    gains.sort_by(|left, right| left.total_cmp(right));
    let percentile = |q: f64| {
        let pos = q * (gains.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - lo as f64;
        gains[lo] * (1.0 - frac) + gains[hi] * frac
    };
    (Some(percentile(0.025)), Some(percentile(0.975)))
}

fn fit_candidate(
    id: &str,
    calibration: &[(f64, f64)],
    dev: &[(f64, f64)],
    sealed: &[(f64, f64)],
) -> FormulaCandidate {
    let mut coefficients = BTreeMap::new();
    let mut invalid_reason = None;
    let model: Box<dyn Fn(f64) -> Option<f64>> = match id {
        "constant" => {
            if calibration.is_empty() {
                invalid_reason = Some("calibration 没有有限观测".into());
                Box::new(|_| None)
            } else {
                let mean = calibration.iter().map(|(_, y)| *y).sum::<f64>()
                    / calibration.len() as f64;
                coefficients.insert("c".into(), mean);
                Box::new(move |_| Some(mean))
            }
        }
        "linear" | "log_linear" | "inverse_sqrt" => {
            let transformed: Vec<(f64, f64)> = calibration
                .iter()
                .map(|&(x, y)| {
                    (
                        match id {
                            "linear" => x,
                            "log_linear" => x.ln(),
                            _ => 1.0 / x.sqrt(),
                        },
                        y,
                    )
                })
                .collect();
            match linear_fit(&transformed) {
                Some((intercept, slope)) => {
                    coefficients.insert("intercept".into(), intercept);
                    coefficients.insert("slope".into(), slope);
                    let kind = id.to_string();
                    Box::new(move |x| {
                        let transformed = match kind.as_str() {
                            "linear" => x,
                            "log_linear" => x.ln(),
                            _ => 1.0 / x.sqrt(),
                        };
                        Some(intercept + slope * transformed)
                    })
                }
                None => {
                    invalid_reason = Some("线性化最小二乘不可解".into());
                    Box::new(|_| None)
                }
            }
        }
        "power_law" => {
            if calibration.iter().any(|(_, y)| *y <= 0.0) {
                invalid_reason = Some("power_law 要求 calibration 目标全部为正".into());
                Box::new(|_| None)
            } else {
                let transformed: Vec<(f64, f64)> = calibration
                    .iter()
                    .map(|&(x, y)| (x.ln(), y.ln()))
                    .collect();
                match linear_fit(&transformed) {
                    Some((intercept, exponent)) => {
                        let scale = intercept.exp();
                        coefficients.insert("c".into(), scale);
                        coefficients.insert("alpha".into(), exponent);
                        Box::new(move |x| Some(scale * x.powf(exponent)))
                    }
                    None => {
                        invalid_reason = Some("log-log 最小二乘不可解".into());
                        Box::new(|_| None)
                    }
                }
            }
        }
        _ => {
            invalid_reason = Some(format!("未知候选公式 `{id}`"));
            Box::new(|_| None)
        }
    };
    let dev_rmse = if invalid_reason.is_none() {
        rmse(&model, dev)
    } else {
        None
    };
    let sealed_rmse = if invalid_reason.is_none() {
        rmse(&model, sealed)
    } else {
        None
    };
    FormulaCandidate {
        id: id.into(),
        coefficients,
        calibration_points: calibration.len(),
        dev_rmse,
        sealed_rmse,
        invalid_reason,
    }
}

fn formula_text(candidate: &FormulaCandidate) -> String {
    let c = candidate.coefficients.get("c").copied();
    let intercept = candidate.coefficients.get("intercept").copied();
    let slope = candidate.coefficients.get("slope").copied();
    match candidate.id.as_str() {
        "constant" => format!("y = {:.10e}", c.unwrap_or(f64::NAN)),
        "linear" => format!(
            "y = {:.10e} + {:.10e} * N",
            intercept.unwrap_or(f64::NAN),
            slope.unwrap_or(f64::NAN)
        ),
        "log_linear" => format!(
            "y = {:.10e} + {:.10e} * ln(N)",
            intercept.unwrap_or(f64::NAN),
            slope.unwrap_or(f64::NAN)
        ),
        "inverse_sqrt" => format!(
            "y = {:.10e} + {:.10e} / sqrt(N)",
            intercept.unwrap_or(f64::NAN),
            slope.unwrap_or(f64::NAN)
        ),
        "power_law" => format!(
            "y = {:.10e} * N^({:.10e})",
            c.unwrap_or(f64::NAN),
            candidate.coefficients.get("alpha").copied().unwrap_or(f64::NAN)
        ),
        _ => "invalid".into(),
    }
}

fn conclude(
    request: &EmergenceRequest,
    observations: &[ScaleObservation],
    family: &str,
    target: &str,
) -> ScalingConclusion {
    let calibration = points(observations, family, target, "calibration");
    let dev = points(observations, family, target, "dev");
    let sealed = points(observations, family, target, "sealed");
    let mut candidates: Vec<FormulaCandidate> = [
        "constant",
        "linear",
        "log_linear",
        "inverse_sqrt",
        "power_law",
    ]
    .iter()
    .map(|id| fit_candidate(id, &calibration, &dev, &sealed))
    .collect();
    candidates.sort_by(|left, right| {
        left.dev_rmse
            .unwrap_or(f64::INFINITY)
            .total_cmp(&right.dev_rmse.unwrap_or(f64::INFINITY))
            .then(left.id.cmp(&right.id))
    });
    let selected = candidates[0].clone();
    let constant = candidates
        .iter()
        .find(|candidate| candidate.id == "constant")
        .cloned();
    let constant_sealed_rmse = constant.as_ref().and_then(|candidate| candidate.sealed_rmse);
    let constant_coef = constant
        .map(|candidate| candidate.coefficients)
        .unwrap_or_default();
    let sealed_gain = match (selected.sealed_rmse, constant_sealed_rmse) {
        (Some(selected), Some(null)) if null > 0.0 => Some(1.0 - selected / null),
        _ => None,
    };
    let (ci_low, ci_high, bootstrap_resamples) = if request.bootstrap_ci {
        let (low, high) = bootstrap_gain_ci(
            request.seed,
            &selected.id,
            &selected.coefficients,
            &constant_coef,
            &sealed,
            200,
        );
        (low, high, Some(200u64))
    } else {
        (None, None, None)
    };
    let status = if selected.id == "constant" {
        "no_nonconstant_formula"
    } else if selected.dev_rmse.is_none() || selected.sealed_rmse.is_none() {
        "undetermined"
    } else if sealed_gain.is_some_and(|gain| gain >= request.min_sealed_gain) {
        "accepted_held_out_scaling"
    } else {
        "refuted"
    };
    let formula = formula_text(&selected);
    let statement = format!(
        "family={family}, target={target}, calibration_widths={:?}, dev_widths={:?}, sealed_widths={:?}: {}; status={status}; sealed_gain={:?}",
        request.calibration_widths, request.dev_widths, request.sealed_widths, formula, sealed_gain
    );
    ScalingConclusion {
        family: family.into(),
        target: target.into(),
        selected_id: selected.id.clone(),
        formula,
        dev_rmse: selected.dev_rmse,
        sealed_rmse: selected.sealed_rmse,
        constant_sealed_rmse,
        sealed_gain,
        sealed_gain_ci_low: ci_low,
        sealed_gain_ci_high: ci_high,
        bootstrap_resamples,
        status: status.into(),
        statement,
        candidates,
    }
}

/// 生成真实规模观测并完成分离式公式发现。
pub fn run_emergence(request: &EmergenceRequest) -> Result<EmergenceReport, RsiError> {
    validate(request)?;
    let mut observations = Vec::new();
    let mut spectral_evaluations = 0;
    let mut compression_probes = 0;
    for family in &request.families {
        for (split, widths) in [
            ("calibration", &request.calibration_widths),
            ("dev", &request.dev_widths),
            ("sealed", &request.sealed_widths),
        ] {
            for &width in widths {
                for replicate in 0..request.replicates {
                    observations.push(observe(
                        request,
                        family,
                        split,
                        width,
                        replicate,
                        &mut spectral_evaluations,
                        &mut compression_probes,
                    )?);
                }
            }
        }
    }
    let mut conclusions = Vec::new();
    for family in &request.families {
        for target in &request.targets {
            conclusions.push(conclude(request, &observations, &family.name, target));
        }
    }
    // —— 二阶扫描：每条声明独立成轮（内嵌完整子报告），提取幂律指数（R10）——
    let mut aspect_scans = Vec::new();
    for scan in &request.aspect_scans {
        let mut scan_request = request.clone();
        scan_request.aspect_ratio = scan.aspect_ratio;
        scan_request.calibration_widths = scan.calibration_widths.clone();
        scan_request.dev_widths = scan.dev_widths.clone();
        scan_request.sealed_widths = scan.sealed_widths.clone();
        scan_request.seed ^= scan.seed_offset;
        // 子报告不递归扫描：嵌套请求的 aspect_scans 恒为空。
        scan_request.aspect_scans = Vec::new();
        let scan_report = run_emergence(&scan_request)?;
        let mut power_law_exponents = BTreeMap::new();
        for conclusion in &scan_report.conclusions {
            let alpha = if conclusion.selected_id == "power_law" {
                conclusion
                    .candidates
                    .iter()
                    .find(|candidate| candidate.id == "power_law")
                    .and_then(|candidate| candidate.coefficients.get("alpha").copied())
            } else {
                None
            };
            power_law_exponents.insert(
                format!("{}/{}", conclusion.family, conclusion.target),
                alpha,
            );
        }
        aspect_scans.push(AspectScanConclusion {
            aspect_ratio: scan.aspect_ratio,
            report: scan_report,
            power_law_exponents,
        });
    }
    let exponent_meta_laws = fit_exponent_meta_laws(&aspect_scans);
    let mut report = EmergenceReport {
        schema: SCHEMA_EMERGENCE_REPORT.into(),
        request: request.clone(),
        observations,
        conclusions,
        spectral_evaluations,
        compression_probes,
        aspect_scans,
        exponent_meta_laws,
        emergence_digest: String::new(),
    };
    report.emergence_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 二阶律拟合：每个族 × 指标，把各扫描的幂律指数对 ln(r) 做线性拟合，
/// 同时给留一交叉验证 RMSE。少于 3 个可提取指数的指标不拟合——
/// 缺事实不硬算，也不给常数模型冒充的斜率。
fn fit_exponent_meta_laws(scans: &[AspectScanConclusion]) -> Vec<ExponentMetaLaw> {
    let mut by_metric: BTreeMap<String, Vec<(usize, f64)>> = BTreeMap::new();
    for scan in scans {
        for (key, alpha) in &scan.power_law_exponents {
            if let Some(alpha) = alpha {
                by_metric
                    .entry(key.clone())
                    .or_default()
                    .push((scan.aspect_ratio, *alpha));
            }
        }
    }
    let mut laws = Vec::new();
    for (key, mut points) in by_metric {
        if points.len() < 3 {
            continue;
        }
        points.sort_by_key(|(ratio, _)| *ratio);
        let ln_points: Vec<(f64, f64)> = points
            .iter()
            .map(|(ratio, alpha)| ((*ratio as f64).ln(), *alpha))
            .collect();
        let Some((intercept, slope)) = linear_fit(&ln_points) else {
            continue;
        };
        let squared: f64 = ln_points
            .iter()
            .map(|(x, y)| {
                let predicted = slope * x + intercept;
                (predicted - y) * (predicted - y)
            })
            .sum();
        let fit_rmse = (squared / ln_points.len() as f64).sqrt();
        // 留一交叉验证：每次留出一个比，用其余点拟合后预测被留点。
        // 任何一折拟合不出（退化输入）都不补默认值，整条律不产出。
        let n = ln_points.len();
        let mut loo_squared = Vec::new();
        let mut loo_complete = true;
        for leave in 0..n {
            let rest: Vec<(f64, f64)> = ln_points
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != leave)
                .map(|(_, point)| *point)
                .collect();
            match linear_fit(&rest) {
                Some((b, m)) => {
                    let (x, y) = ln_points[leave];
                    let predicted = m * x + b;
                    loo_squared.push((predicted - y) * (predicted - y));
                }
                None => {
                    loo_complete = false;
                    break;
                }
            }
        }
        if !loo_complete {
            continue;
        }
        let loo_rmse =
            (loo_squared.iter().sum::<f64>() / loo_squared.len() as f64).sqrt();
        let (family, target) = key.split_once('/').unwrap_or((key.as_str(), ""));
        laws.push(ExponentMetaLaw {
            family: family.to_string(),
            target: target.to_string(),
            slope,
            intercept,
            fit_rmse,
            loo_rmse,
            points,
        });
    }
    laws
}

/// 从请求复算矩阵、谱、压缩误差与公式选择。
pub fn emergence_violations(report: &EmergenceReport) -> Vec<String> {
    match run_emergence(&report.request) {
        Ok(recomputed) if canonical(&recomputed) == canonical(report) => Vec::new(),
        Ok(_) => vec!["emergence 报告与真实规模复算不一致".into()],
        Err(error) => vec![format!("emergence 复算失败：{}", error.reason())],
    }
}
