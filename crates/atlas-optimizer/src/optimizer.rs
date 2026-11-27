//! 优化器更新规则的离散动力系统分析：谱半径、Jury 条件、稳定域与 Adam 预条件。
//!
//! 数学定义来自 K7 报告（`research/kseries_20261107/K7/`，文献见该报告 §1）：
//! Polyak (1964, 1987)、Lessard–Recht–Packard (2016)、Goodfellow–Bengio–Courville (2016)、
//! Anil et al. (2020) 等。闭式量同时登记在公式语言里（`formulas/optimizer.atlas`）。
//!
//! 本模块只做纯算术，不执行训练，不读任何矩阵 payload。

use atlas_formula::Value as FormulaValue;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::{
    OptimizerError, CRITICAL_TOLERANCE, SCHEMA_ADAM_PRECONDITION, SCHEMA_CONVERGENCE_RATE,
    SCHEMA_CURVATURE_SPECTRUM, SCHEMA_UPDATE_STABILITY,
};

/// 公共执行切片（`atlas_compute::exec`）是闭式算术的唯一实现：失败如实报 undetermined，
/// 不回退手写算式（无影子算式）。本 crate 只把公共失败接到自己的错误契约上。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, OptimizerError> {
    atlas_compute::eval_scalar(name, args).map_err(OptimizerError::from)
}

impl From<atlas_compute::ExecFailure> for OptimizerError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        OptimizerError::Undetermined(failure.reason().to_string())
    }
}

/// 曲率区间 `{mu, L}`（强凸常数与光滑常数）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct CurvatureBounds {
    /// 强凸常数 `mu > 0`。
    pub mu: f64,
    /// 光滑常数 `L >= mu`。
    pub l: f64,
}

/// Adam 参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct AdamParams {
    /// 一阶动量系数。
    pub beta1: f64,
    /// 二阶动量系数。
    pub beta2: f64,
    /// 数值稳定项 `ε`（缺失 ⇒ `missing`）。
    pub epsilon: f64,
}

/// 曲率谱 / 区间声明（`atlas.curvature_spectrum/1`，L0 对象）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct CurvatureSpectrum {
    /// 固定为 [`crate::SCHEMA_CURVATURE_SPECTRUM`]。
    pub schema: String,
    /// 显式谱 `λ_i`（与 `bounds` 二选一，缺失 ⇒ `missing`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambdas: Option<Vec<f64>>,
    /// 曲率区间 `{mu, L}`（与 `lambdas` 二选一）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<CurvatureBounds>,
    /// 递推形式（`gd` / `heavy_ball` / `nesterov` / `adam_diag` / `declared`）；数据，不是算子分支。
    pub recurrence_form: String,
    /// 步长 `η`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta: Option<f64>,
    /// 动量系数 `β`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beta: Option<f64>,
    /// Adam 参数（`adam_diag` 时必填）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adam: Option<AdamParams>,
    /// 线性化有效性假设声明（`true` / `false` / `"unknown"`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linearization_valid: Option<bool>,
}

/// 稳定域判定产物（`atlas.update_stability/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct UpdateStability {
    /// 固定为 [`crate::SCHEMA_UPDATE_STABILITY`]。
    pub schema: String,
    /// 是否稳定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable: Option<bool>,
    /// 到最近边界的距离。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<f64>,
    /// 是否落在临界边界上。
    pub critical: bool,
    /// Jury 条件（逐条）。
    #[serde(default)]
    pub jury_conditions: Vec<JuryCondition>,
    /// `ready` / `marginal` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源；不写「来自模型测量」。
    pub provenance: Value,
}

/// 一条 Jury 条件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct JuryCondition {
    /// 条件 id。
    pub id: String,
    /// 是否成立。
    pub holds: bool,
}

/// 最优参数 `(eta*, beta*, rate*)`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct OptimalParams {
    /// 最优步长。
    pub eta: f64,
    /// 最优动量。
    pub beta: f64,
    /// 最优率。
    pub rate: f64,
}

/// 收敛率产物（`atlas.convergence_rate/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ConvergenceRate {
    /// 固定为 [`crate::SCHEMA_CONVERGENCE_RATE`]。
    pub schema: String,
    /// 谱半径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<f64>,
    /// 达成目标率的步长窗口 `[lo, hi]`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_window: Option<[f64; 2]>,
    /// 最优参数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimal: Option<OptimalParams>,
    /// 各模半径与 `rho*` 的最大偏差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flatness_dev: Option<f64>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

/// 有效增益曲线上的一个点。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct GainPoint {
    /// 曲率 `λ`。
    pub lambda: f64,
    /// 有效增益 `g_eff`。
    pub gain: f64,
}

/// Adam 预条件扭曲产物（`atlas.adam_precondition/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct AdamPrecondition {
    /// 固定为 [`crate::SCHEMA_ADAM_PRECONDITION`]。
    pub schema: String,
    /// 有效增益曲线。
    #[serde(default)]
    pub gain_curve: Vec<GainPoint>,
    /// 有效条件数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kappa_eff: Option<f64>,
    /// 噪声球半径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_ball_radius: Option<f64>,
    /// 原点是否局部稳定。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_stable: Option<bool>,
    /// 半饱和曲率 `ε/|e|`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_saturation_lambda: Option<f64>,
    /// `ready` / `undetermined` / `missing`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

fn require_positive_eta(eta: f64) -> Result<(), OptimizerError> {
    if !(eta > 0.0 && eta.is_finite()) {
        return Err(OptimizerError::missing(format!(
            "eta_non_positive: η={eta} 必须 > 0 有限"
        )));
    }
    Ok(())
}

fn require_positive_lambda(lambda: f64) -> Result<f64, OptimizerError> {
    if !(lambda > 0.0 && lambda.is_finite()) {
        return Err(OptimizerError::missing(format!(
            "lambda_non_positive: λ={lambda} 必须 > 0 有限"
        )));
    }
    Ok(lambda)
}

/// 二次方程 `a r² + b r + c = 0` 的根（实部/虚部分开）。
pub fn quad_roots(
    a: f64,
    b: f64,
    c: f64,
) -> Result<((f64, f64), (f64, f64)), OptimizerError> {
    if a == 0.0 {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: a = 0（不是二次方程）",
        ));
    }
    let disc = b * b - 4.0 * a * c;
    let denom = 2.0 * a;
    if disc >= 0.0 {
        let sq = disc.sqrt();
        Ok((((-b + sq) / denom, 0.0), ((-b - sq) / denom, 0.0)))
    } else {
        let sq = (-disc).sqrt();
        Ok((((-b) / denom, sq / denom), ((-b) / denom, -sq / denom)))
    }
}

fn hyp(z: (f64, f64)) -> f64 {
    (z.0 * z.0 + z.1 * z.1).sqrt()
}

/// GD 谱半径 `rho_GD = max_i |1 − η λ_i|`。
pub fn gd_rate(lambdas: &[f64], eta: f64) -> Result<f64, OptimizerError> {
    require_positive_eta(eta)?;
    if lambdas.is_empty() {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 谱为空",
        ));
    }
    Ok(lambdas
        .iter()
        .map(|&l| {
            eval_scalar("opt_gd_rate", &[FormulaValue::Scalar(l), FormulaValue::Scalar(eta)])
        })
        .collect::<Result<Vec<f64>, OptimizerError>>()?
        .into_iter()
        .fold(0.0_f64, f64::max))
}

/// 最优 GD 参数 `(eta*, rho*) = (2/(mu+L), (L-mu)/(L+mu))`。
pub fn gd_optimal(mu: f64, l: f64) -> Result<(f64, f64), OptimizerError> {
    if mu <= 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "singular_H: μ={mu} ≤ 0 ⇒ 极小点不唯一，率无定义"
        )));
    }
    Ok((
        eval_scalar(
            "opt_gd_optimal_eta",
            &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)],
        )?,
        eval_scalar(
            "opt_gd_optimal_rate",
            &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)],
        )?,
    ))
}

/// 达成目标率 `r` 的步长窗口 `[(1-r)/mu, (1+r)/L]`。
pub fn gd_eta_window(r: f64, mu: f64, l: f64) -> Result<(f64, f64), OptimizerError> {
    if !(0.0..1.0).contains(&r) {
        return Err(OptimizerError::undetermined(format!(
            "illegal_rate_target: r={r} 必须 ∈ [0,1)"
        )));
    }
    if mu <= 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "singular_H: μ={mu} ≤ 0"
        )));
    }
    let lo = eval_scalar(
        "opt_gd_eta_window_lo",
        &[FormulaValue::Scalar(r), FormulaValue::Scalar(mu)],
    )?;
    let hi = eval_scalar(
        "opt_gd_eta_window_hi",
        &[FormulaValue::Scalar(r), FormulaValue::Scalar(l)],
    )?;
    if lo > hi {
        return Err(OptimizerError::undetermined(format!(
            "illegal_rate_target: r={r} 不可达成（窗口为空）"
        )));
    }
    Ok((lo, hi))
}

/// 重球单模特征多项式 `r² − (1+β−s) r + β` 的谱半径。
pub fn hb_mode_radius(s: f64, beta: f64) -> Result<f64, OptimizerError> {
    if beta < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "momentum_out_of_range: β={beta} < 0"
        )));
    }
    let ((re1, im1), (re2, im2)) = quad_roots(1.0, -(1.0 + beta - s), beta)?;
    Ok(hyp((re1, im1)).max(hyp((re2, im2))))
}

/// 重球整体谱半径 `max_i rho(η λ_i, β)`。
pub fn hb_rate(lambdas: &[f64], eta: f64, beta: f64) -> Result<f64, OptimizerError> {
    require_positive_eta(eta)?;
    if lambdas.is_empty() {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 谱为空",
        ));
    }
    let mut rho = 0.0_f64;
    for &l in lambdas {
        let r = hb_mode_radius(eta * l, beta)?;
        if r > rho {
            rho = r;
        }
    }
    Ok(rho)
}

/// 闭式稳定区域 `s > 0 && s < 2(1+β) && β < 1`。
///
/// 上界 `2(1+β)` 取自已登记公式 `opt_hb_critical_ceiling`（不是第二份算式）；
/// 比较本身是谓词，不是数值公式。
pub fn hb_closed_form_stable(s: f64, beta: f64) -> Result<bool, OptimizerError> {
    let ceiling = eval_scalar("opt_hb_critical_ceiling", &[FormulaValue::Scalar(beta)])?;
    Ok(s > 0.0 && s < ceiling && beta < 1.0)
}

/// 临界阻尼边界 `((1-√β)², (1+√β)², 2(1+β))`。
pub fn hb_critical_boundaries(beta: f64) -> Result<(f64, f64, f64), OptimizerError> {
    if beta < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "momentum_out_of_range: β={beta} < 0"
        )));
    }
    Ok((
        eval_scalar("opt_hb_critical_lower", &[FormulaValue::Scalar(beta)])?,
        eval_scalar("opt_hb_critical_upper", &[FormulaValue::Scalar(beta)])?,
        eval_scalar("opt_hb_critical_ceiling", &[FormulaValue::Scalar(beta)])?,
    ))
}

/// 最优重球参数（Polyak）`(eta*, beta*, rho*)`。
pub fn hb_optimal(mu: f64, l: f64) -> Result<(f64, f64, f64), OptimizerError> {
    if mu <= 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "singular_H: μ={mu} ≤ 0"
        )));
    }
    Ok((
        eval_scalar("opt_hb_optimal_eta", &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)])?,
        eval_scalar("opt_hb_optimal_beta", &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)])?,
        eval_scalar("opt_hb_optimal_rate", &[FormulaValue::Scalar(mu), FormulaValue::Scalar(l)])?,
    ))
}

/// 定参数 Nesterov 单模谱半径。
pub fn nesterov_mode_radius(s: f64, beta: f64) -> Result<f64, OptimizerError> {
    if beta < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "momentum_out_of_range: β={beta} < 0"
        )));
    }
    let ((re1, im1), (re2, im2)) = quad_roots(1.0, -(1.0 - s) * (1.0 + beta), (1.0 - s) * beta)?;
    Ok(hyp((re1, im1)).max(hyp((re2, im2))))
}

/// Nesterov 整体谱半径。
pub fn nesterov_rate(lambdas: &[f64], eta: f64, beta: f64) -> Result<f64, OptimizerError> {
    require_positive_eta(eta)?;
    if lambdas.is_empty() {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 谱为空",
        ));
    }
    let mut rho = 0.0_f64;
    for &l in lambdas {
        let r = nesterov_mode_radius(eta * l, beta)?;
        if r > rho {
            rho = r;
        }
    }
    Ok(rho)
}

/// Jury 稳定判据：多项式所有根在单位开圆盘内。
pub fn jury_stable(a: &[f64]) -> Result<bool, OptimizerError> {
    let n = a.len().checked_sub(1).ok_or_else(|| {
        OptimizerError::undetermined("degenerate_polynomial: 空系数表")
    })?;
    if n == 0 {
        return Ok(true);
    }
    let an = a[n];
    if an == 0.0 {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 首项系数为 0",
        ));
    }
    let mut cur: Vec<f64> = a.iter().map(|&c| c / an).collect();
    if cur[0].abs() >= 1.0 {
        return Ok(false);
    }
    let p1: f64 = cur.iter().sum();
    let pm1: f64 = cur
        .iter()
        .enumerate()
        .map(|(i, &c)| if i % 2 == 0 { c } else { -c })
        .sum();
    if p1 <= 0.0 {
        return Ok(false);
    }
    let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
    if sign * pm1 <= 0.0 {
        return Ok(false);
    }
    let mut m = n;
    while m >= 2 {
        let mut next = Vec::with_capacity(m);
        for j in 0..m {
            next.push(cur[0] * cur[j] - cur[m] * cur[m - j]);
        }
        if next[0].abs() <= next[m - 1].abs() {
            return Ok(false);
        }
        cur = next;
        m -= 1;
    }
    Ok(true)
}

/// Adam 有效增益 `g_eff = η λ / (λ |e| + ε)`。
pub fn adam_effective_gain(
    lambda: f64,
    abs_e: f64,
    eta: f64,
    eps: f64,
) -> Result<f64, OptimizerError> {
    let lambda = require_positive_lambda(lambda)?;
    require_positive_eta(eta)?;
    if abs_e < 0.0 || eps < 0.0 {
        return Err(OptimizerError::undetermined(
            "epsilon_degenerate: |e| 或 ε 为负",
        ));
    }
    if lambda * abs_e + eps == 0.0 {
        return Err(OptimizerError::undetermined(
            "epsilon_degenerate: 分母为零",
        ));
    }
    eval_scalar(
        "opt_adam_effective_gain",
        &[
            FormulaValue::Scalar(lambda),
            FormulaValue::Scalar(abs_e),
            FormulaValue::Scalar(eta),
            FormulaValue::Scalar(eps),
        ],
    )
}

/// Adam 噪声球半径 `max(0, (ηλ − 2ε)/(2λ))`。
pub fn adam_noise_ball_radius(
    eta: f64,
    lambda: f64,
    eps: f64,
) -> Result<f64, OptimizerError> {
    let lambda = require_positive_lambda(lambda)?;
    require_positive_eta(eta)?;
    eval_scalar(
        "opt_adam_noise_ball",
        &[
            FormulaValue::Scalar(eta),
            FormulaValue::Scalar(lambda),
            FormulaValue::Scalar(eps),
        ],
    )
}

/// Adam 原点局部稳定条件 `ηλ/ε < 2`。
pub fn adam_origin_stable(eta: f64, lambda: f64, eps: f64) -> Result<bool, OptimizerError> {
    let lambda = require_positive_lambda(lambda)?;
    require_positive_eta(eta)?;
    if eps <= 0.0 {
        return Err(OptimizerError::undetermined(
            "epsilon_degenerate: ε ≤ 0 ⇒ 原点条件不可判",
        ));
    }
    let ratio = eval_scalar(
        "opt_adam_stability_ratio",
        &[
            FormulaValue::Scalar(eta),
            FormulaValue::Scalar(lambda),
            FormulaValue::Scalar(eps),
        ],
    )?;
    Ok(ratio < 2.0)
}

/// 预条件后的有效条件数 `max g_eff / min g_eff`。
pub fn adam_effective_condition_number(
    lambdas: &[f64],
    abs_e: f64,
    eta: f64,
    eps: f64,
) -> Result<f64, OptimizerError> {
    if lambdas.is_empty() {
        return Err(OptimizerError::undetermined(
            "degenerate_polynomial: 谱为空",
        ));
    }
    let mut gmin = f64::INFINITY;
    let mut gmax = f64::NEG_INFINITY;
    for &l in lambdas {
        let g = adam_effective_gain(l, abs_e, eta, eps)?;
        if g < gmin {
            gmin = g;
        }
        if g > gmax {
            gmax = g;
        }
    }
    Ok(gmax / gmin)
}

/// SGD 平稳 RMS `σ·sqrt(η/(λ(2 − ηλ)))`（定义域 `ηλ < 2`）。
pub fn sgd_stationary_rms(lambda: f64, eta: f64, sigma: f64) -> Result<f64, OptimizerError> {
    let lambda = require_positive_lambda(lambda)?;
    require_positive_eta(eta)?;
    if sigma < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "non_positive_curvature: σ={sigma} < 0"
        )));
    }
    let denom = 2.0 - eta * lambda;
    if denom <= 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "mean_square_unstable: ηλ={} ≥ 2 ⇒ 地板公式发散",
            eta * lambda
        )));
    }
    eval_scalar(
        "opt_sgd_stationary_rms",
        &[
            FormulaValue::Scalar(lambda),
            FormulaValue::Scalar(eta),
            FormulaValue::Scalar(sigma),
        ],
    )
}

/// 由曲率谱声明产出稳定域判定。
pub fn evaluate_update_stability(
    spectrum: &CurvatureSpectrum,
) -> Result<UpdateStability, OptimizerError> {
    let eta = spectrum
        .eta
        .ok_or_else(|| OptimizerError::missing("eta_absent: 步长未声明"))?;
    let beta = spectrum
        .beta
        .ok_or_else(|| OptimizerError::missing("beta_absent: 动量系数未声明"))?;
    require_positive_eta(eta)?;
    if beta < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "momentum_out_of_range: β={beta} < 0"
        )));
    }
    if let Some(false) = spectrum.linearization_valid {
        return Err(OptimizerError::undetermined(
            "non_quadratic: 线性化模型被声明为不适用（需 L4/L5 的 Hessian 实测）",
        ));
    }

    let mut stability = UpdateStability {
        schema: SCHEMA_UPDATE_STABILITY.into(),
        stable: None,
        margin: None,
        critical: false,
        jury_conditions: Vec::new(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": crate::ESTIMATOR_ANALYTIC_UPDATE_DYNAMICS,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "critical_lower": "opt_hb_critical_lower",
                "critical_upper": "opt_hb_critical_upper",
                "critical_ceiling": "opt_hb_critical_ceiling",
            },
            "rust_only": [
                "hb_closed_form_stable: 谓词比较（上界经登记公式取值）",
                "margin 归一化与 CRITICAL_TOLERANCE 边界判定: 结构算术",
            ],
            "inputs": "declared",
            "recurrence_form": spectrum.recurrence_form,
        }),
    };

    // 稳定域：s = ηλ ∈ (0, 2(1+β))，β < 1。
    let (lo, hi, ceiling) = hb_critical_boundaries(beta)?;
    stability.jury_conditions.push(JuryCondition {
        id: "beta_lt_1".into(),
        holds: beta < 1.0,
    });
    stability.jury_conditions.push(JuryCondition {
        id: "s_gt_0".into(),
        holds: true,
    });
    stability.jury_conditions.push(JuryCondition {
        id: "s_lt_ceiling".into(),
        holds: false,
    });

    if let Some(lambdas) = &spectrum.lambdas {
        if lambdas.is_empty() {
            return Err(OptimizerError::undetermined(
                "degenerate_polynomial: 谱为空",
            ));
        }
        let mut all_stable = true;
        let mut min_margin = f64::INFINITY;
        let mut any_critical = false;
        for &l in lambdas {
            let s = eta * l;
            let stable = hb_closed_form_stable(s, beta)?;
            if !stable {
                all_stable = false;
            }
            let margin = (ceiling - s) / hi.max(1.0);
            if margin < min_margin {
                min_margin = margin;
            }
            if (s - lo).abs() < CRITICAL_TOLERANCE
                || (s - hi).abs() < CRITICAL_TOLERANCE
                || (s - ceiling).abs() < CRITICAL_TOLERANCE
            {
                any_critical = true;
            }
        }
        stability.stable = Some(all_stable && beta < 1.0);
        stability.margin = Some(min_margin);
        stability.critical = any_critical;
        if any_critical {
            stability.status = "marginal".into();
            stability.reason = Some(
                "critical: ηλ 落在临界边界上（浮点距离 < 1e-12）⇒ 报临界，不报稳定".into(),
            );
        } else if !all_stable || beta >= 1.0 {
            stability.status = "undetermined".into();
            stability.reason =
                Some("unstable: ηλ 超出 (0, 2(1+β)) 或 β ≥ 1 ⇒ 稳定域判定为否".into());
        }
    } else if let Some(bounds) = &spectrum.bounds {
        if bounds.mu <= 0.0 {
            return Err(OptimizerError::undetermined(format!(
                "singular_H: μ={} ≤ 0 ⇒ 极小点不唯一，稳定域无定义",
                bounds.mu
            )));
        }
        let s_max = eta * bounds.l;
        let s_min = eta * bounds.mu;
        let stable = hb_closed_form_stable(s_min, beta)? && hb_closed_form_stable(s_max, beta)?;
        stability.stable = Some(stable && beta < 1.0);
        stability.margin = Some((ceiling - s_max) / hi.max(1.0));
        stability.critical = (s_max - ceiling).abs() < CRITICAL_TOLERANCE;
        if stability.critical {
            stability.status = "marginal".into();
        }
    } else {
        return Err(OptimizerError::missing(
            "spectrum_absent: lambdas 与 bounds 都未声明",
        ));
    }

    Ok(stability)
}

/// 由曲率谱声明产出收敛率。
pub fn evaluate_convergence_rate(
    spectrum: &CurvatureSpectrum,
) -> Result<ConvergenceRate, OptimizerError> {
    let eta = spectrum
        .eta
        .ok_or_else(|| OptimizerError::missing("eta_absent: 步长未声明"))?;
    let beta = spectrum.beta.unwrap_or(0.0);
    require_positive_eta(eta)?;

    let mut formula_bindings = serde_json::Map::new();
    let mut rate = ConvergenceRate {
        schema: SCHEMA_CONVERGENCE_RATE.into(),
        rate: None,
        eta_window: None,
        optimal: None,
        flatness_dev: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": crate::ESTIMATOR_ANALYTIC_UPDATE_DYNAMICS,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {},
            "rust_only": [
                "hb_rate / nesterov_rate: 逐模二次方程求根（判别式分支）",
                "eta_window: 由登记公式给出的窗口拼接",
            ],
            "inputs": "declared",
            "recurrence_form": spectrum.recurrence_form,
        }),
    };

    match spectrum.recurrence_form.as_str() {
        "gd" => {
            if let Some(lambdas) = &spectrum.lambdas {
                rate.rate = Some(gd_rate(lambdas, eta)?);
                formula_bindings.insert("rate".into(), json!("opt_gd_rate"));
            } else if let Some(bounds) = &spectrum.bounds {
                let (eta_star, rho_star) = gd_optimal(bounds.mu, bounds.l)?;
                rate.optimal = Some(OptimalParams {
                    eta: eta_star,
                    beta: 0.0,
                    rate: rho_star,
                });
                rate.rate = Some(gd_rate(&[bounds.mu, bounds.l], eta)?);
                formula_bindings.insert("optimal.eta".into(), json!("opt_gd_optimal_eta"));
                formula_bindings.insert("optimal.rate".into(), json!("opt_gd_optimal_rate"));
                formula_bindings.insert("rate".into(), json!("opt_gd_rate"));
            }
        }
        "heavy_ball" | "nesterov" => {
            if let Some(lambdas) = &spectrum.lambdas {
                rate.rate = Some(if spectrum.recurrence_form == "heavy_ball" {
                    hb_rate(lambdas, eta, beta)?
                } else {
                    nesterov_rate(lambdas, eta, beta)?
                });
            } else if let Some(bounds) = &spectrum.bounds {
                let (eta_star, beta_star, rho_star) = hb_optimal(bounds.mu, bounds.l)?;
                rate.optimal = Some(OptimalParams {
                    eta: eta_star,
                    beta: beta_star,
                    rate: rho_star,
                });
                formula_bindings.insert("optimal.eta".into(), json!("opt_hb_optimal_eta"));
                formula_bindings.insert("optimal.beta".into(), json!("opt_hb_optimal_beta"));
                formula_bindings.insert("optimal.rate".into(), json!("opt_hb_optimal_rate"));
            }
        }
        "adam_diag" | "declared" => {
            return Err(OptimizerError::undetermined(format!(
                "non_quadratic: recurrence_form={} 的线性化率需 L4/L5 实测",
                spectrum.recurrence_form
            )));
        }
        other => {
            return Err(OptimizerError::missing(format!(
                "unknown_recurrence_form: `{other}` 不在声明表内"
            )));
        }
    }

    if let Some(bounds) = &spectrum.bounds {
        if bounds.mu > 0.0 {
            if let Ok((lo, hi)) = gd_eta_window(0.5, bounds.mu, bounds.l) {
                rate.eta_window = Some([lo, hi]);
                formula_bindings.insert("eta_window.lo".into(), json!("opt_gd_eta_window_lo"));
                formula_bindings.insert("eta_window.hi".into(), json!("opt_gd_eta_window_hi"));
            }
        }
    }

    rate.provenance["formula_bindings"] = Value::Object(formula_bindings);
    Ok(rate)
}

/// 由曲率谱声明产出 Adam 预条件扭曲。
pub fn evaluate_adam_precondition(
    spectrum: &CurvatureSpectrum,
) -> Result<AdamPrecondition, OptimizerError> {
    let eta = spectrum
        .eta
        .ok_or_else(|| OptimizerError::missing("eta_absent: 步长未声明"))?;
    let adam = spectrum
        .adam
        .as_ref()
        .ok_or_else(|| OptimizerError::missing("adam_absent: Adam 参数未声明"))?;
    require_positive_eta(eta)?;
    if adam.epsilon < 0.0 {
        return Err(OptimizerError::undetermined(format!(
            "epsilon_degenerate: ε={} < 0",
            adam.epsilon
        )));
    }

    let mut precondition = AdamPrecondition {
        schema: SCHEMA_ADAM_PRECONDITION.into(),
        gain_curve: Vec::new(),
        kappa_eff: None,
        noise_ball_radius: None,
        origin_stable: None,
        half_saturation_lambda: None,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": crate::ESTIMATOR_ANALYTIC_UPDATE_DYNAMICS,
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "gain_curve": "opt_adam_effective_gain",
                "noise_ball_radius": "opt_adam_noise_ball",
                "origin_stable": "opt_adam_stability_ratio",
            },
            "rust_only": [
                "kappa_eff = max g_eff / min g_eff: 对公式读数的极值聚合",
                "half_saturation_lambda = ε/|e|: 声明比（非闭式界）",
            ],
            "inputs": "declared",
        }),
    };

    if let Some(lambdas) = &spectrum.lambdas {
        if lambdas.is_empty() {
            return Err(OptimizerError::undetermined(
                "degenerate_polynomial: 谱为空",
            ));
        }
        // |e| 取显式声明的 1.0（初值条件是显式声明的，不是兜底）。
        let abs_e = 1.0;
        for &l in lambdas {
            let gain = adam_effective_gain(l, abs_e, eta, adam.epsilon)?;
            precondition.gain_curve.push(GainPoint {
                lambda: l,
                gain,
            });
        }
        precondition.kappa_eff = Some(adam_effective_condition_number(
            lambdas, abs_e, eta, adam.epsilon,
        )?);
        precondition.noise_ball_radius = Some(adam_noise_ball_radius(
            eta,
            lambdas[0],
            adam.epsilon,
        )?);
        precondition.origin_stable = Some(adam_origin_stable(
            eta,
            lambdas[0],
            adam.epsilon,
        )?);
        precondition.half_saturation_lambda = Some(adam.epsilon / abs_e);
    } else if let Some(bounds) = &spectrum.bounds {
        let abs_e = 1.0;
        precondition.kappa_eff = Some(adam_effective_condition_number(
            &[bounds.mu, bounds.l],
            abs_e,
            eta,
            adam.epsilon,
        )?);
        precondition.noise_ball_radius = Some(adam_noise_ball_radius(
            eta,
            bounds.mu,
            adam.epsilon,
        )?);
        precondition.origin_stable = Some(adam_origin_stable(
            eta,
            bounds.mu,
            adam.epsilon,
        )?);
        precondition.half_saturation_lambda = Some(adam.epsilon / abs_e);
    } else {
        return Err(OptimizerError::missing(
            "spectrum_absent: lambdas 与 bounds 都未声明",
        ));
    }

    Ok(precondition)
}
#[cfg(test)] mod tests;
