//! 学习理论界：VC / Rademacher / PAC-Bayes / 稳定性 / Fano / Le Cam / NFL 与可算性分级。
//!
//! 数学定义来自 K8 报告（`research/kseries_20261107/K8/`，文献见该报告 §1）：
//! Vapnik–Chervonenkis (1971)、Massart (2000)、Seeger (2002)、Bousquet–Elisseeff (2002)、
//! Fano (1961)、Tsybakov (2009)、Wolpert (1996)、Bartlett–Harvey–Liaw–Mehrabian (2019)。
//! 闭式量同时登记在公式语言里（`formulas/learn.atlas`）。
//!
//! 本模块只做纯算术，不执行任何学习算法，不读任何矩阵 payload。

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::{
    LearningError, SCHEMA_BOUND_GAP, SCHEMA_BOUND_REQUEST, SCHEMA_COMPUTABILITY_GRADE,
    SCHEMA_BOUND_GAP_REQUEST, SCHEMA_COMPUTABILITY_GRADE_REQUEST, SCHEMA_GENERALIZATION_BOUND,
};

const E: f64 = std::f64::consts::E;

/// 界族（数据字段，不是算子分支）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BoundFamily {
    /// VC 一致收敛界。
    Vc,
    /// Massart 有限类 Rademacher 上界。
    MassartRademacher,
    /// 范数 Rademacher 上界（线性类）。
    NormRademacher,
    /// PAC-Bayes 界。
    PacBayes,
    /// 一致稳定性界。
    Stability,
    /// Fano 极小极大下界。
    Fano,
    /// Le Cam 两点下界。
    LeCam,
    /// No-free-lunch 平均误差（精确恒等式）。
    Nfl,
}

/// 可算性分级。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Grade {
    /// 只凭 KA0/KA1 声明即可算。
    ComputableFromKa0Ka1,
    /// 需要 L1/L2/L5 的后端产物。
    NeedsBackend,
    /// 数学上不可判定 / 不可识别。
    Undetermined,
}

/// 界请求（`atlas.generalization_bound_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct BoundRequest {
    /// 界族。
    pub family: BoundFamily,
    /// 样本量。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
    /// VC 维（VC 族用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d_vc: Option<u64>,
    /// 有限类大小 `N`（Massart / Fano 用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_hypotheses: Option<u64>,
    /// 函数类一致上界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c: Option<f64>,
    /// 线性类范数上界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b: Option<f64>,
    /// 数据范数**声明上界**（不是实测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub x_max: Option<f64>,
    /// `KL(Q‖P)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kl: Option<f64>,
    /// 损失 Lipschitz 常数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lipschitz: Option<f64>,
    /// 正则化强度（强凸参数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    /// 损失上界。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l_max: Option<f64>,
    /// 置信参数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<f64>,
    /// 互信息（Fano 用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mutual_info: Option<f64>,
    /// 总变差（Le Cam 用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_variation: Option<f64>,
    /// 参数量（VC 维上界用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<u64>,
    /// 层数（VC 维上界用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<u64>,
    /// 定理常数（由定理声明，是输入不是默认值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constant: Option<f64>,
}

/// 界读数产物（`atlas.generalization_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct GeneralizationBound {
    /// 固定为 [`crate::SCHEMA_GENERALIZATION_BOUND`]。
    pub schema: String,
    /// 界族。
    pub family: BoundFamily,
    /// 界值（`null` = 未产出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_value: Option<f64>,
    /// 是否空泛（界值 > `l_max` 或下界为负）。
    pub vacuous: bool,
    /// 成立条件（逐条）。
    #[serde(default)]
    pub conditions: Vec<String>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 可算性分级请求（`atlas.computability_grade_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ComputabilityGradeRequest {
    /// 被分级的项（如 `empirical_rademacher`）。
    pub term: String,
}

/// 可算性分级产物（`atlas.computability_grade/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ComputabilityGrade {
    /// 固定为 [`crate::SCHEMA_COMPUTABILITY_GRADE`]。
    pub schema: String,
    /// 被分级的项（如 `empirical_rademacher`）。
    pub term: String,
    /// 分级。
    pub grade: Grade,
    /// `needs_backend` 时必填的所需级别。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_level: Option<String>,
    /// 分级理由。
    pub reason: String,
    /// 只到 KA0/KA1 时已算出的部分。
    pub already_computed: String,
}

/// 界差距请求（`atlas.bound_gap_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct BoundGapRequest {
    /// 界值（L2；`null` = 未产出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_value: Option<f64>,
    /// 实测泛化差（L1；`null` = 未产出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_gap: Option<f64>,
    /// 界是否空泛。
    #[serde(default)]
    pub vacuous: bool,
}

/// 界 vs 实测差距产物（`atlas.bound_gap/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct BoundGap {
    /// 固定为 [`crate::SCHEMA_BOUND_GAP`]。
    pub schema: String,
    /// 界值（L2）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_value: Option<f64>,
    /// 实测泛化差（L1）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_gap: Option<f64>,
    /// 差距 `bound − measured`（L3 派生量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gap: Option<f64>,
    /// 界是否成立（`measured ≤ bound`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bound_holds: Option<bool>,
    /// 界是否空泛。
    pub vacuous: bool,
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源；界与实测分槽登记。
    pub provenance: Value,
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, LearningError> {
    atlas_compute::eval_scalar(name, args).map_err(LearningError::from)
}

impl From<atlas_compute::ExecFailure> for LearningError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        LearningError::Undetermined(failure.reason().to_string())
    }
}

fn require_n(n: u64) -> Result<f64, LearningError> {
    if n == 0 {
        return Err(LearningError::missing("n_zero: 样本量 n 必须 ≥ 1"));
    }
    Ok(n as f64)
}

fn require_delta(delta: f64) -> Result<(), LearningError> {
    if !(0.0 < delta && delta < 1.0) {
        return Err(LearningError::missing(format!(
            "delta_out_of_range: δ={delta} 必须 ∈ (0,1)"
        )));
    }
    Ok(())
}

/// VC 一致收敛界 `ε_VC = sqrt((8/n)(d_VC(ln(2e·n/d_VC) + 1) + ln(4/δ)))`。
/// 数学定义唯一来源是公式 `learn_vc_bound`（`ln(2e·x)=ln(2x)+1` 已在公式内登记）。
pub fn vc_bound(n: u64, d_vc: u64, delta: f64) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    if d_vc == 0 {
        return Err(LearningError::missing("d_vc_zero: VC 维必须 ≥ 1"));
    }
    require_delta(delta)?;
    if d_vc > 2 * n {
        return Err(LearningError::undetermined(format!(
            "vc_dimension_exceeds_2n: d_vc={d_vc} > 2n={} ⇒ Sauer–Shelah 不适用",
            2 * n
        )));
    }
    let df = d_vc as f64;
    eval_scalar(
        "learn_vc_bound",
        &[
            atlas_formula::Value::Scalar(nf),
            atlas_formula::Value::Scalar(df),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// Massart 有限类 Rademacher 上界 `R_n(F) ≤ c·sqrt(2 ln(2N) / n)`（两尾联合界形式）。
///
/// **修正记录（2026-11-08，K83 接入时发现）**：原实现为 `c·sqrt(2 ln N/n)`，
/// 对一般有限类不是上界（`N=2, n=2`、`F={(1,1),(1,-1)}` 的精确值 `1.0` >
/// `sqrt(2 ln 2/2) = 0.8326`）。见 [`massart_two_sided_counterexample`]。
pub fn massart_rademacher_bound(
    num_hypotheses: u64,
    c: f64,
    n: u64,
) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    if num_hypotheses == 0 {
        return Err(LearningError::missing(
            "num_hypotheses_zero: 有限类大小 N 必须 ≥ 1",
        ));
    }
    if !(c >= 0.0 && c.is_finite()) {
        return Err(LearningError::missing(format!(
            "c_invalid: 一致上界 c={c} 必须非负有限"
        )));
    }
    // 数学定义唯一来源是公式 learn_massart_rademacher_bound（两尾联合界 ln(2N) 形式，已修正）。
    eval_scalar(
        "learn_massart_rademacher_bound",
        &[
            atlas_formula::Value::Scalar(num_hypotheses as f64),
            atlas_formula::Value::Scalar(c),
            atlas_formula::Value::Scalar(nf),
        ],
    )
}

/// Massart 两尾形式的回归对照：`N=2, n=2`、`F={(1,1),(1,-1)}`、`c=1`。
///
/// 精确 Rademacher 复杂度 = 1.0（四个 σ 符号下 max 都是 1）；
/// `ln N` 形式给 0.8326（违反），`ln(2N)` 形式给 1.1774（成立）。
pub fn massart_two_sided_counterexample() -> (f64, f64, f64) {
    let exact = 1.0;
    let log_n = (2.0f64 * 2.0f64.ln() / 2.0).sqrt();
    let log_2n = (2.0f64 * (2.0 * 2.0f64).ln() / 2.0).sqrt();
    (exact, log_n, log_2n)
}

/// 范数 Rademacher 上界 `R_n(F) ≤ B·X_max/sqrt(n)`（Khintchine–Kahane）。
pub fn norm_rademacher_bound(b: f64, x_max: f64, n: u64) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    if !(b >= 0.0 && b.is_finite()) {
        return Err(LearningError::missing(format!(
            "b_invalid: 范数上界 B={b} 必须非负有限"
        )));
    }
    if !(x_max >= 0.0 && x_max.is_finite()) {
        return Err(LearningError::missing(format!(
            "x_max_invalid: 数据范数声明上界 X_max={x_max} 必须非负有限（不得用实测顶替）"
        )));
    }
    // 数学定义唯一来源是公式 learn_norm_rademacher_bound。
    eval_scalar(
        "learn_norm_rademacher_bound",
        &[
            atlas_formula::Value::Scalar(b),
            atlas_formula::Value::Scalar(x_max),
            atlas_formula::Value::Scalar(nf),
        ],
    )
}

/// 标量高斯 KL 散度 `KL(Q‖P)`，`Q=N(μ,σ²)`、`P=N(μ0,σ0²)`。
///
/// 数学定义唯一来源是公式 `learn_kl_gaussian`。原手写 log 项 `(σ0²/σ²).sqrt().ln()`
/// 恒等于公式的 `0.5·log(σ0²/σ²)`（`ln√x = ½ln x`）——2026-11-12 修正的因子 2 在两侧一致，
/// 迁移经求值器取值，不改正确数学。
pub fn kl_gaussian(
    mu: f64,
    sigma2: f64,
    mu0: f64,
    sigma0_2: f64,
) -> Result<f64, LearningError> {
    if !(sigma2 > 0.0 && sigma2.is_finite()) {
        return Err(LearningError::undetermined(format!(
            "sigma2_invalid: σ²={sigma2} 必须为正有限"
        )));
    }
    if !(sigma0_2 > 0.0 && sigma0_2.is_finite()) {
        return Err(LearningError::undetermined(format!(
            "sigma0_2_invalid: σ0²={sigma0_2} 必须为正有限"
        )));
    }
    if !mu.is_finite() || !mu0.is_finite() {
        return Err(LearningError::missing("mu_invalid: μ/μ0 必须有限"));
    }
    eval_scalar(
        "learn_kl_gaussian",
        &[
            atlas_formula::Value::Scalar(mu),
            atlas_formula::Value::Scalar(sigma2),
            atlas_formula::Value::Scalar(mu0),
            atlas_formula::Value::Scalar(sigma0_2),
        ],
    )
}

/// PAC-Bayes 界 `sqrt((KL(Q‖P) + ln(2n/δ))/(2n))`：数学定义唯一来源是公式 `learn_pac_bayes_bound`。
pub fn pac_bayes_bound(n: u64, kl: f64, delta: f64) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    require_delta(delta)?;
    if !(kl >= 0.0 && kl.is_finite()) {
        return Err(LearningError::undetermined(format!(
            "kl_invalid: KL={kl} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_pac_bayes_bound",
        &[
            atlas_formula::Value::Scalar(nf),
            atlas_formula::Value::Scalar(kl),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// λ-正则 ERM 的一致稳定性系数 `β ≤ L²/(λn)`：数学定义唯一来源是公式 `learn_stability_beta`。
pub fn stability_beta(lipschitz: f64, lambda: f64, n: u64) -> Result<f64, LearningError> {
    let nf = require_n(n)?;
    if !(lipschitz >= 0.0 && lipschitz.is_finite()) {
        return Err(LearningError::missing(format!(
            "lipschitz_invalid: L={lipschitz} 必须非负有限"
        )));
    }
    if !(lambda > 0.0 && lambda.is_finite()) {
        return Err(LearningError::undetermined(format!(
            "lambda_not_positive: λ={lambda} 必须为正有限（强凸参数）"
        )));
    }
    eval_scalar(
        "learn_stability_beta",
        &[
            atlas_formula::Value::Scalar(lipschitz),
            atlas_formula::Value::Scalar(lambda),
            atlas_formula::Value::Scalar(nf),
        ],
    )
}

/// 一致稳定性界 `R ≤ R_hat + 2β + (4nβ + L_max)·sqrt(ln(1/δ)/(2n))`。
/// 数学定义唯一来源是公式 `learn_stability_bound`（内部经 `learn_stability_beta` 单一给出）。
pub fn stability_bound(
    lipschitz: f64,
    lambda: f64,
    n: u64,
    l_max: f64,
    delta: f64,
) -> Result<f64, LearningError> {
    // 复用 stability_beta 对 L/λ/n 的输入校验；全界由公式单一给出，不在此手写组合。
    stability_beta(lipschitz, lambda, n)?;
    require_delta(delta)?;
    if !(l_max >= 0.0 && l_max.is_finite()) {
        return Err(LearningError::missing(format!(
            "l_max_invalid: 损失上界 L_max={l_max} 必须非负有限"
        )));
    }
    let nf = n as f64;
    eval_scalar(
        "learn_stability_bound",
        &[
            atlas_formula::Value::Scalar(lipschitz),
            atlas_formula::Value::Scalar(lambda),
            atlas_formula::Value::Scalar(nf),
            atlas_formula::Value::Scalar(l_max),
            atlas_formula::Value::Scalar(delta),
        ],
    )
}

/// Fano 极小极大下界 `P_e ≥ 1 − (I(X;J) + 1)/ln M`：数学定义唯一来源是公式 `learn_fano_lower_bound`。
pub fn fano_lower_bound(num_hypotheses: u64, mutual_info: f64) -> Result<f64, LearningError> {
    if num_hypotheses < 2 {
        return Err(LearningError::missing(format!(
            "num_hypotheses_lt_2: M={num_hypotheses} < 2 ⇒ Fano 不适用"
        )));
    }
    if !(mutual_info >= 0.0 && mutual_info.is_finite()) {
        return Err(LearningError::missing(format!(
            "mutual_info_invalid: I={mutual_info} 必须非负有限"
        )));
    }
    eval_scalar(
        "learn_fano_lower_bound",
        &[
            atlas_formula::Value::Scalar(num_hypotheses as f64),
            atlas_formula::Value::Scalar(mutual_info),
        ],
    )
}

/// Le Cam 两点下界 `(1 − β_TV)/2`：数学定义唯一来源是公式 `learn_le_cam_lower_bound`。
pub fn le_cam_lower_bound(total_variation: f64) -> Result<f64, LearningError> {
    if !(0.0..=1.0).contains(&total_variation) {
        return Err(LearningError::undetermined(format!(
            "total_variation_out_of_range: β_TV={total_variation} 必须 ∈ [0,1]"
        )));
    }
    eval_scalar(
        "learn_le_cam_lower_bound",
        &[atlas_formula::Value::Scalar(total_variation)],
    )
}

/// No-free-lunch 平均误差（Wolpert 1996）：精确恒等式 `1/2`。
pub fn nfl_average_error() -> f64 {
    0.5
}

/// 分段线性网络 VC 维上界 `d_VC ≤ C·W·L·ln(W·L)`：数学定义唯一来源是公式 `learn_vc_dimension_upper_bound`。
pub fn vc_dimension_upper_bound(
    weights: u64,
    layers: u64,
    constant: f64,
) -> Result<f64, LearningError> {
    if weights == 0 {
        return Err(LearningError::missing("weights_zero: W 必须 ≥ 1"));
    }
    if layers == 0 {
        return Err(LearningError::missing("layers_zero: L 必须 ≥ 1"));
    }
    if !(constant > 0.0 && constant.is_finite()) {
        return Err(LearningError::missing(format!(
            "constant_invalid: 定理常数 C={constant} 必须为正有限（由定理声明，不是默认值）"
        )));
    }
    let wl = (weights as f64) * (layers as f64);
    if wl <= 1.0 {
        return Err(LearningError::undetermined(
            "weights_times_layers_le_1: W·L ≤ 1 ⇒ 上界无意义".to_string(),
        ));
    }
    eval_scalar(
        "learn_vc_dimension_upper_bound",
        &[
            atlas_formula::Value::Scalar(weights as f64),
            atlas_formula::Value::Scalar(layers as f64),
            atlas_formula::Value::Scalar(constant),
        ],
    )
}

/// 由请求产出界读数；缺输入/条件不成立时产出带原因的三态。
pub fn evaluate_bound(request: &BoundRequest) -> Result<GeneralizationBound, LearningError> {
    let mut conditions: Vec<String> = Vec::new();
    let mut value: Option<f64> = None;
    let mut status = "ready".to_string();
    let mut reason: Option<String> = None;

    let (result, bound_formula): (Result<f64, LearningError>, Option<&str>) = match request.family {
        BoundFamily::Vc => {
            let n = request.n.ok_or_else(|| LearningError::missing("n_absent: 样本量未声明"))?;
            let d_vc = request
                .d_vc
                .ok_or_else(|| LearningError::missing("d_vc_absent: VC 维未声明"))?;
            let delta = request
                .delta
                .ok_or_else(|| LearningError::missing("delta_absent: 置信参数未声明"))?;
            conditions.push("d_vc ≤ 2n（Sauer–Shelah)".into());
            conditions.push("0 < δ < 1".into());
            (vc_bound(n, d_vc, delta), Some("learn_vc_bound"))
        }
        BoundFamily::MassartRademacher => {
            let n = request.n.ok_or_else(|| LearningError::missing("n_absent: 样本量未声明"))?;
            let num = request.num_hypotheses.ok_or_else(|| {
                LearningError::missing("num_hypotheses_absent: 有限类大小 N 未声明")
            })?;
            let c = request
                .c
                .ok_or_else(|| LearningError::missing("c_absent: 一致上界未声明"))?;
            conditions.push("N ≥ 1, c ≥ 0, n ≥ 1".into());
            (massart_rademacher_bound(num, c, n), Some("learn_massart_rademacher_bound"))
        }
        BoundFamily::NormRademacher => {
            let n = request.n.ok_or_else(|| LearningError::missing("n_absent: 样本量未声明"))?;
            let b = request
                .b
                .ok_or_else(|| LearningError::missing("b_absent: 范数上界未声明"))?;
            let x_max = request
                .x_max
                .ok_or_else(|| LearningError::missing("x_max_absent: 数据范数声明上界未声明"))?;
            conditions.push("B ≥ 0, X_max ≥ 0（声明上界，不是实测）, n ≥ 1".into());
            (norm_rademacher_bound(b, x_max, n), Some("learn_norm_rademacher_bound"))
        }
        BoundFamily::PacBayes => {
            let n = request.n.ok_or_else(|| LearningError::missing("n_absent: 样本量未声明"))?;
            let kl = request
                .kl
                .ok_or_else(|| LearningError::missing("kl_absent: KL(Q‖P) 未声明"))?;
            let delta = request
                .delta
                .ok_or_else(|| LearningError::missing("delta_absent: 置信参数未声明"))?;
            conditions.push("KL 有限非负, 0 < δ < 1, n ≥ 1".into());
            (pac_bayes_bound(n, kl, delta), Some("learn_pac_bayes_bound"))
        }
        BoundFamily::Stability => {
            let n = request.n.ok_or_else(|| LearningError::missing("n_absent: 样本量未声明"))?;
            let lipschitz = request
                .lipschitz
                .ok_or_else(|| LearningError::missing("lipschitz_absent: Lipschitz 常数未声明"))?;
            let lambda = request
                .lambda
                .ok_or_else(|| LearningError::missing("lambda_absent: 正则化强度未声明"))?;
            let l_max = request
                .l_max
                .ok_or_else(|| LearningError::missing("l_max_absent: 损失上界未声明"))?;
            let delta = request
                .delta
                .ok_or_else(|| LearningError::missing("delta_absent: 置信参数未声明"))?;
            conditions.push("L ≥ 0, λ > 0, L_max ≥ 0, 0 < δ < 1".into());
            (stability_bound(lipschitz, lambda, n, l_max, delta), Some("learn_stability_bound"))
        }
        BoundFamily::Fano => {
            let num = request.num_hypotheses.ok_or_else(|| {
                LearningError::missing("num_hypotheses_absent: 有限类大小 M 未声明")
            })?;
            let mutual_info = request
                .mutual_info
                .ok_or_else(|| LearningError::missing("mutual_info_absent: 互信息未声明"))?;
            conditions.push("M ≥ 2, I ≥ 0".into());
            (fano_lower_bound(num, mutual_info), Some("learn_fano_lower_bound"))
        }
        BoundFamily::LeCam => {
            let beta_tv = request.total_variation.ok_or_else(|| {
                LearningError::missing("total_variation_absent: 总变差 β_TV 未声明")
            })?;
            conditions.push("β_TV ∈ [0,1]".into());
            (le_cam_lower_bound(beta_tv), Some("learn_le_cam_lower_bound"))
        }
        BoundFamily::Nfl => {
            conditions.push("精确恒等式（均匀先验、有限输入空间、0-1 损失）".into());
            // NFL 平均误差是精确恒等式 1/2（声明回显），不经求值器，不绑定公式。
            (Ok(nfl_average_error()), None)
        }
    };

    match result {
        Ok(v) => value = Some(v),
        Err(error) => {
            status = match error {
                LearningError::Missing(_) => "missing",
                LearningError::Undetermined(_) => "undetermined",
                LearningError::NeedsBackend(_) => "needs_backend",
            }
            .into();
            reason = Some(error.reason().to_string());
        }
    }

    // 空泛检查：上界 > l_max 或下界为负。
    let vacuous = match (value, request.l_max) {
        (Some(v), Some(l_max)) if v > l_max => true,
        (Some(v), None) if matches!(request.family, BoundFamily::Fano | BoundFamily::LeCam) && v < 0.0 => true,
        _ => false,
    };
    if vacuous {
        conditions.push("vacuous: 界值空泛（读数保留，不丢弃）".into());
    }

    // 按 family 绑定实际生产 bound_value 的公式；NFL 是恒等式声明回显，不绑定。
    let formula_bindings = match bound_formula {
        Some(id) => json!({ "bound_value": id }),
        None => json!({}),
    };

    Ok(GeneralizationBound {
        schema: SCHEMA_GENERALIZATION_BOUND.into(),
        family: request.family,
        bound_value: value,
        vacuous,
        conditions,
        status,
        reason,
        provenance: json!({
            "estimator": crate::ESTIMATOR_GENERALIZATION_BOUND,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": formula_bindings,
            "inputs": "declared",
            "note": "界值经公式求值器（按 family 绑定 bound_value）；NFL 是精确恒等式 1/2（声明回显），\
                     vacuous 与 conditions 是条件判定，均不是闭式公式量",
            "literature": [
                "Vapnik-Chervonenkis (1971)",
                "Massart (2000)",
                "Seeger (2002)",
                "Bousquet-Elisseeff (2002)",
                "Tsybakov (2009), doi:10.1007/978-0-387-79355-7",
                "Wolpert (1996)",
            ],
        }),
    })
}

/// 由界值与实测值产出差距（L3 派生量）。
pub fn evaluate_gap_request(request: &BoundGapRequest) -> Result<BoundGap, LearningError> {
    evaluate_gap(request.bound_value, request.measured_gap, request.vacuous)
}

/// 由界值与实测值产出差距（L3 派生量）。
pub fn evaluate_gap(
    bound: Option<f64>,
    measured: Option<f64>,
    vacuous: bool,
) -> Result<BoundGap, LearningError> {
    let bound_value = bound.ok_or_else(|| {
        LearningError::missing("bound_absent: 界值未产出（L2），差距不成立")
    })?;
    let measured_gap = measured.ok_or_else(|| {
        LearningError::missing("measured_absent: 实测泛化差未产出（L1），差距不成立")
    })?;
    if vacuous {
        return Err(LearningError::undetermined(
            "vacuous_bound: 界空泛 ⇒ 差距无意义（保留两侧数值，不冒充结论）",
        ));
    }
    let bound_holds = measured_gap <= bound_value;
    if !bound_holds {
        return Err(LearningError::undetermined(format!(
            "bound_violated: 实测差 {measured_gap} > 界 {bound_value} ⇒ 界或实测有误（保留两侧数值）"
        )));
    }
    // 差距 bound − measured：数学定义唯一来源是公式 learn_generalization_gap。
    let gap = eval_scalar(
        "learn_generalization_gap",
        &[
            atlas_formula::Value::Scalar(bound_value),
            atlas_formula::Value::Scalar(measured_gap),
        ],
    )?;
    Ok(BoundGap {
        schema: SCHEMA_BOUND_GAP.into(),
        bound_value: Some(bound_value),
        measured_gap: Some(measured_gap),
        gap: Some(gap),
        bound_holds: Some(true),
        vacuous,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": crate::ESTIMATOR_GENERALIZATION_BOUND,
            "source": "l3_derived",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "gap": "learn_generalization_gap",
            },
            "note": "界是 L2、实测是 L1、差距是 L3；三分槽登记，不混。bound_holds 是判据（measured≤bound），不是闭式公式量",
        }),
    })
}

/// 可算性分级：把某个项分成 KA0/KA1 可算 / 需要后端 / 不可判定。
pub fn evaluate_grade(term: &str) -> ComputabilityGrade {
    let (grade, required_level, reason, already_computed) = match term {
        "vc_upper_bound" => (
            Grade::ComputableFromKa0Ka1,
            None,
            "VC 一致收敛界只依赖 (n, d_vc, δ) 声明".to_string(),
            "界值可算；精确 d_vc 需架构分析（另项）".to_string(),
        ),
        "vc_dimension" => (
            Grade::NeedsBackend,
            Some("L1".into()),
            "精确 VC 维需权重结构/参数量与架构分析".to_string(),
            "参数量上界可经 Bartlett et al. 公式从声明算".to_string(),
        ),
        "empirical_rademacher" => (
            Grade::NeedsBackend,
            Some("L1".into()),
            "经验 Rademacher 复杂度需样本与假设类的显式损失矩阵".to_string(),
            "Massart/范数 Rademacher 上界可算".to_string(),
        ),
        "learned_posterior_kl" => (
            Grade::NeedsBackend,
            Some("L5".into()),
            "学习后验与先验的 KL 需训练产物（后验参数）".to_string(),
            "给定声明的高斯参数时 KL 可算".to_string(),
        ),
        "empirical_stability" => (
            Grade::NeedsBackend,
            Some("L1".into()),
            "经验稳定性系数需留一重训的显式差分".to_string(),
            "λ-正则 ERM 的稳定性上界可算".to_string(),
        ),
        "true_risk" => (
            Grade::NeedsBackend,
            Some("L3".into()),
            "真实风险需数据分布上的期望（生成面）".to_string(),
            "经验风险与界可算".to_string(),
        ),
        "nfl_average" => (
            Grade::ComputableFromKa0Ka1,
            None,
            "NFL 平均误差是精确恒等式 1/2".to_string(),
            "恒等式本身".to_string(),
        ),
        other => (
            Grade::Undetermined,
            None,
            format!("unknown_term: `{other}` 不在可算性分级表里"),
            "无".to_string(),
        ),
    };
    ComputabilityGrade {
        schema: SCHEMA_COMPUTABILITY_GRADE.into(),
        term: term.to_string(),
        grade,
        required_level,
        reason,
        already_computed,
    }
}

/// 序列化用的请求 schema 标识（供 adapter 与测试引用）。
pub fn request_schema() -> &'static str {
    SCHEMA_BOUND_REQUEST
}

/// 可算性分级请求的 schema 标识。
pub fn grade_request_schema() -> &'static str {
    SCHEMA_COMPUTABILITY_GRADE_REQUEST
}

/// `E` 常量（供测试与公式对照使用）。
pub fn e() -> f64 {
    E
}

#[cfg(test)]
mod tests;
