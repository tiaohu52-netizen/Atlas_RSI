//! 版本化数据模型：点集、拟合结果、eval 日志抽取。
//!
//! 四个 kind 全部落在新前缀 `atlas.capcurve_*`（提交前对全仓做过
//! `grep -rIl capcurve crates schemas atlas_runtime`，命中 0）：
//!
//! | kind | 回答什么 |
//! |---|---|
//! | `capcurve_points` | 拟合输入：模型、基线、单位、档位点、目标、族 |
//! | `capcurve_point` | 一个档位的观测与来源 |
//! | `capcurve_fit` | 拟合输出：系数、R²、LOO、目标点状态 |
//! | `capcurve_eval_extract` | eval2 逐 chunk 表的口径化结果 |
//!
//! 版本号是契约的一部分：存储与跨 crate 传递都校验 `schema` 字段，
//! 改字段就升版本，旧产物不会被新代码静默解释。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 点集 schema 标识。
pub const SCHEMA_POINTS: &str = "atlas.capcurve_points/1";
/// 单点 schema 标识。
pub const SCHEMA_POINT: &str = "atlas.capcurve_point/1";
/// 拟合结果 schema 标识。
pub const SCHEMA_FIT: &str = "atlas.capcurve_fit/1";
/// eval 日志抽取 schema 标识。
pub const SCHEMA_EVAL_EXTRACT: &str = "atlas.capcurve_eval_extract/1";

/// `capcurve.extract` 的调用方声明（E12 接线）：日志文本由入口层读入（组件保持
/// 纯函数），bpw 与产出元数据由调用方声明——日志本身不含档位 bpw。
pub const SCHEMA_CAPCURVE_EXTRACT_REQUEST: &str = "atlas.capcurve_extract_request/1";
/// 提取产物的产出元数据（CurvePoints 的 model/baseline/axis/unit 是调用方口径）。
pub const SCHEMA_CAPCURVE_EXTRACT_META: &str = "atlas.capcurve_extract_meta/1";
/// J5 scaling estimator 输入 schema 标识。
pub const SCHEMA_SCALING_INPUT: &str = "atlas.capcurve_scaling_input/1";
/// J5 scaling estimator 输出 schema 标识。
pub const SCHEMA_SCALING_ESTIMATE: &str = "atlas.capcurve_scaling_estimate/1";

/// 可导出的 kind 名单。
pub const SCHEMA_KINDS: [&str; 8] = [
    "capcurve_points",
    "capcurve_point",
    "capcurve_fit",
    "capcurve_eval_extract",
    "capcurve_extract_request",
    "capcurve_extract_meta",
    "capcurve_scaling_input",
    "capcurve_scaling_estimate",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 8] = [
    ("capcurve_points", SCHEMA_POINTS),
    ("capcurve_point", SCHEMA_POINT),
    ("capcurve_fit", SCHEMA_FIT),
    ("capcurve_eval_extract", SCHEMA_EVAL_EXTRACT),
    ("capcurve_extract_request", SCHEMA_CAPCURVE_EXTRACT_REQUEST),
    ("capcurve_extract_meta", SCHEMA_CAPCURVE_EXTRACT_META),
    ("capcurve_scaling_input", SCHEMA_SCALING_INPUT),
    ("capcurve_scaling_estimate", SCHEMA_SCALING_ESTIMATE),
];

/// 由产物里的 `schema` 标识反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "capcurve_points" => serde_json::to_value(schema_for!(CurvePoints)).ok(),
        "capcurve_point" => serde_json::to_value(schema_for!(CurvePoint)).ok(),
        "capcurve_fit" => serde_json::to_value(schema_for!(CurveFit)).ok(),
        "capcurve_eval_extract" => serde_json::to_value(schema_for!(EvalExtract)).ok(),
        "capcurve_extract_request" => serde_json::to_value(schema_for!(ExtractRequest)).ok(),
        "capcurve_extract_meta" => serde_json::to_value(schema_for!(ExtractMeta)).ok(),
        "capcurve_scaling_input" => serde_json::to_value(schema_for!(ScalingInput)).ok(),
        "capcurve_scaling_estimate" => serde_json::to_value(schema_for!(ScalingEstimate)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

/// 拟合族：由调用方声明，不在代码里替模型挑曲线。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CurveFamily {
    /// `δ(b) = a + c·b`。
    Linear,
    /// `δ(b) = a + c·ln(b)`。
    LogLinear,
    /// 加权保序回归（PAVA，对 bpw 非增）。
    Isotonic,
}

impl Default for CurveFamily {
    fn default() -> Self {
        Self::Isotonic
    }
}

/// 拟合状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FitStatus {
    /// 拟合成立，目标（若有）可预测。
    Fit,
    /// 去重后有效点少于 3 个，不给出目标预测。
    Insufficient,
    /// 设计矩阵退化（例如所有点同一 bpw），退化为常数但不出系数。
    Degenerate,
}

/// 目标点的预测状态：绝不把外推伪装成插值。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PredictionStatus {
    /// 目标落在观测区间内。
    Interpolated,
    /// 目标落在观测区间外；`distance_bpw` 给出到最近端点的距离。
    Extrapolated,
}

/// 一个压缩档位的观测。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurvePoint {
    /// 契约标识。
    pub schema: String,
    /// 每权重比特数。
    pub bits_per_weight: f64,
    /// 相对基线的 NLL 增量；负值表示压缩后 NLL 下降。
    pub delta_nll_per_token: f64,
    /// 参与聚合的 chunk 数；用作 PAVA/OLS 的权重。
    pub n_chunks: u32,
    /// 逐 chunk 差的标准差（若已测量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_delta: Option<f64>,
    /// 出处（日志路径、账本 key 等）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

impl CurvePoint {
    /// 构造一个点。
    pub fn new(bits_per_weight: f64, delta_nll_per_token: f64, n_chunks: u32) -> Self {
        Self {
            schema: SCHEMA_POINT.to_string(),
            bits_per_weight,
            delta_nll_per_token,
            n_chunks,
            sd_delta: None,
            source: None,
        }
    }

    /// 附加出处。
    pub fn with_source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }
}

/// 拟合输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurvePoints {
    /// 契约标识。
    pub schema: String,
    /// 模型或实验对象。
    pub model: String,
    /// 基线档名（例如 `bf16`）。
    pub baseline: String,
    /// 量轴名，例如 `mean_dnll_per_token`。
    pub axis: String,
    /// 单位，例如 `nat/token`。
    pub unit: String,
    /// 档位点，按 bpw 升序或乱序均可，拟合前会排序去重。
    pub points: Vec<CurvePoint>,
    /// 目标 bpw；`None` 表示只拟合不预测。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_bpw: Option<f64>,
    /// 拟合族。
    #[serde(default)]
    pub family: CurveFamily,
}

impl CurvePoints {
    /// 构造一个点集（不改动点顺序）。
    pub fn new(
        model: impl Into<String>,
        baseline: impl Into<String>,
        axis: impl Into<String>,
        unit: impl Into<String>,
        points: Vec<CurvePoint>,
    ) -> Self {
        Self {
            schema: SCHEMA_POINTS.to_string(),
            model: model.into(),
            baseline: baseline.into(),
            axis: axis.into(),
            unit: unit.into(),
            points,
            target_bpw: None,
            family: CurveFamily::Isotonic,
        }
    }

    /// 声明目标 bpw。
    pub fn with_target(mut self, target_bpw: f64) -> Self {
        self.target_bpw = Some(target_bpw);
        self
    }

    /// 声明拟合族。
    pub fn with_family(mut self, family: CurveFamily) -> Self {
        self.family = family;
        self
    }
}

/// 参数族的系数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurveCoefficients {
    /// 截距；等距回归（isotonic）时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intercept: Option<f64>,
    /// 斜率；等距回归时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slope: Option<f64>,
    /// 自变量基：`bpw` 或 `ln(bpw)`；等距回归为 `pava_blocks`。
    pub basis: String,
    /// 等距回归的单调块；参数族为空。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocks: Vec<IsotonicBlock>,
}

/// 等距回归的一段常数块。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IsotonicBlock {
    /// 块内首个点的下标（按去重后的顺序）。
    pub first_index: usize,
    /// 块内末个点的下标。
    pub last_index: usize,
    /// 块覆盖的 bpw 下界。
    pub first_bpw: f64,
    /// 块覆盖的 bpw 上界。
    pub last_bpw: f64,
    /// 块的加权均值。
    pub value: f64,
    /// 块的权重和。
    pub weight: f64,
}

/// 目标点的预测。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TargetPrediction {
    /// 目标 bpw。
    pub bits_per_weight: f64,
    /// 预测的 ΔNLL。
    pub predicted_delta_nll: f64,
    /// 内插 / 外推。
    pub status: PredictionStatus,
    /// 到最近观测端点的 bpw 距离；内插时为 0。
    pub distance_bpw: f64,
    /// 最近的观测端点 bpw。
    pub nearest_observed_bpw: f64,
}

/// 拟合结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CurveFit {
    /// 契约标识。
    pub schema: String,
    /// 模型或实验对象。
    pub model: String,
    /// 拟合族。
    pub family: CurveFamily,
    /// 拟合状态。
    pub status: FitStatus,
    /// 输入点数。
    pub n_points_in: usize,
    /// 去重后参与拟合的点数。
    pub n_points_used: usize,
    /// 原始相邻点里「bpw 增大但 ΔNLL 也增大」的次数。
    pub monotone_violations: usize,
    /// 系数。
    pub coefficients: CurveCoefficients,
    /// 加权 R²；总平方和为 0 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub r2: Option<f64>,
    /// 留一交叉验证 RMSE；点太少时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loo_rmse: Option<f64>,
    /// 拟合残差 RMSE（描述量，不是置信区间）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_rmse: Option<f64>,
    /// 目标预测；无目标或状态不可预测时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<TargetPrediction>,
    /// 诊断备注（去重、非单调斜率等），不是判定。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// eval2 日志里的一个 chunk 行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvalChunk {
    /// chunk 序号（1 起）。
    pub index: usize,
    /// 量化模型的 PPL。
    pub ppl: f64,
    /// `ln(PPL(Q)/PPL(base))`，即该 chunk 的 ΔNLL per token。
    pub ln_ppl_ratio: f64,
    /// KL 散度（若该行给出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl: Option<f64>,
    /// Δp RMS（若该行给出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dp_rms: Option<f64>,
    /// Same top p（若该行给出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same_top_p: Option<f64>,
}

/// 一个 eval2 日志的逐 chunk 抽取。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvalExtract {
    /// 契约标识。
    pub schema: String,
    /// 来源文件。
    pub source: String,
    /// 该档位的 bits-per-weight（由调用方给出，日志本身不含）。
    pub bits_per_weight: f64,
    /// chunk 数。
    pub n_chunks: usize,
    /// 逐 chunk ΔNLL per token 的均值。
    pub mean_dnll_per_token: f64,
    /// 逐 chunk ΔNLL per token 的样本标准差；n < 2 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd_dnll_per_token: Option<f64>,
    /// 逐 chunk 明细。
    pub chunks: Vec<EvalChunk>,
}

impl EvalExtract {
    /// 转成曲线上的一个点（保留出处）。
    pub fn to_point(&self) -> CurvePoint {
        let mut point = CurvePoint::new(
            self.bits_per_weight,
            self.mean_dnll_per_token,
            self.n_chunks as u32,
        )
        .with_source(self.source.clone());
        point.sd_delta = self.sd_dnll_per_token;
        point
    }
}

/// J5 scaling estimator 的显式参数化输入；数值只代表调用方提供的测量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScalingInput {
    /// 契约标识。
    pub schema: String,
    /// 输入观测；响应或任一尺度缺失时不参与拟合。
    pub observations: Vec<ScalingObservation>,
    /// 预测时每个轴的目标尺度，顺序与 `axes` 一致。
    pub target_scales: Vec<f64>,
    /// 轴名称；对数线性化前要求观测与目标均为正。
    pub axes: Vec<String>,
    /// 响应阈值，用于显式报告预测是否达到目标。
    pub threshold: Option<f64>,
    /// 调用方给定的资源预算；只作为输出条件，不由 estimator 推断。
    pub budget: Option<f64>,
    /// 正态近似置信倍数；None 表示不计算置信区间。
    pub confidence_z: Option<f64>,
    /// 拟合模型名称，仅描述形式，不代表真实 scaling law。
    pub model: ScalingModel,
}

/// 一次显式测量；缺响应或缺尺度不得补零。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScalingObservation {
    /// 各资源轴的观测尺度，None 表示缺测。
    pub scales: Vec<Option<f64>>,
    /// 指标观测，None 表示缺测。
    pub value: Option<f64>,
    /// 观测权重；必须为正有限值。
    pub weight: f64,
    /// 可选出处。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// 拟合形式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScalingModel {
    /// 单轴幂律：`ln(y) = intercept + exponent * ln(x)`。
    SingleAxisPower,
    /// 多轴线性化幂律：`ln(y) = intercept + sum(exponent_i * ln(x_i))`。
    MultiAxisPower,
}

/// Scaling estimator 状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScalingStatus {
    /// 满秩拟合成功。
    Fit,
    /// 可用观测不足以估计所有参数。
    Insufficient,
    /// 设计矩阵不满秩，参数不可辨识。
    RankDeficient,
    /// 输入尺度/响应非正或其他输入不合法。
    InvalidInput,
}

/// 预测条件/范围标记。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ScalingPredictionStatus {
    /// 预测位置在各轴观测范围内。
    WithinObservedRange,
    /// 至少一个轴超出观测范围，属于外推。
    Extrapolated,
}

/// scaling 估计结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScalingEstimate {
    /// 契约标识。
    pub schema: String,
    /// 拟合状态。
    pub status: ScalingStatus,
    /// 观测行数（包含缺测行）。
    pub n_observations: usize,
    /// 实际参与拟合的行数。
    pub n_used: usize,
    /// 设计矩阵秩。
    pub rank: usize,
    /// 截距；不可估计时为 None。
    pub intercept: Option<f64>,
    /// 各轴幂指数；不可估计时为 None。
    pub exponents: Option<Vec<f64>>,
    /// 目标尺度下预测响应；不可估计时为 None。
    pub predicted_value: Option<f64>,
    /// delta-method 置信区间；需显式给 confidence_z 且可计算时提供。
    pub confidence_interval: Option<[f64; 2]>,
    /// 目标的观测范围条件。
    pub prediction_status: Option<ScalingPredictionStatus>,
    /// 显式阈值是否满足；缺预测或阈值时为 None。
    pub threshold_met: Option<bool>,
    /// 调用方预算回显，不代表预算可行性判定。
    pub budget: Option<f64>,
    /// 此结果是经验拟合，不是经验证的真实 scaling law。
    pub empirical_only: bool,
}


/// `capcurve.extract` 的调用方声明：日志文本（入口层已读入）+ 声明的 bpw 与产出元数据。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractRequest {
    /// 契约标识。
    pub schema: String,
    /// eval 日志全文（llama.cpp `chunk / PPL / Δp` 表）。
    pub log_text: String,
    /// 来源标注（日志路径 / 账本 key；进产物 provenance）。
    pub source: String,
    /// 该档位的 bits-per-weight（日志不含，调用方声明）。
    pub bits_per_weight: f64,
}

/// 提取产物的产出元数据（CurvePoints 的口径字段是调用方声明）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExtractMeta {
    /// 契约标识。
    pub schema: String,
    /// 模型或实验对象。
    pub model: String,
    /// 基线档名（例如 `bf16`）。
    pub baseline: String,
    /// 量轴名，例如 `mean_dnll_per_token`。
    pub axis: String,
    /// 单位，例如 `nat/token`。
    pub unit: String,
}

/// 由提取结果 + 调用方元数据装配曲线点集（E12 单一实现）。
///
/// 一个档位一个点：`delta` = 逐 chunk ΔNLL 均值，`n_chunks` = 参与聚合的 chunk 数
/// （拟合的权重），`sd_delta` = 逐 chunk 样本标准差。逐 chunk 明细不展开成同 bpw
/// 的多点——`fit` 的排序去重会折叠它们，聚合权重与 sd 保留同量信息。
pub fn extract_to_points(
    extract: &EvalExtract,
    meta: &ExtractMeta,
) -> Result<CurvePoints, String> {
    if extract.bits_per_weight <= 0.0 || !extract.bits_per_weight.is_finite() {
        return Err(format!("bits_per_weight {} 非正有限", extract.bits_per_weight));
    }
    if extract.n_chunks == 0 || extract.chunks.is_empty() {
        return Err("extract 没有任何 chunk：没有观测就没有曲线点".into());
    }
    Ok(CurvePoints::new(
        meta.model.clone(),
        meta.baseline.clone(),
        meta.axis.clone(),
        meta.unit.clone(),
        vec![extract.to_point()],
    ))
}


#[cfg(test)]
mod tests;
