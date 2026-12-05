//! 实现等价性算术：前向分歧、后向误差归因、bootstrap CI、符号检验与覆盖计数。
//!
//! 数学定义来自 K6 报告（`research/kseries_20261107/K6/`，文献见该报告 §1）：
//! Higham (2002) 后向误差框架、Demmel (1992) 实现等价、
//! Sundaram et al. (2018) 变形关系覆盖、Srivastava et al. (2018) 差分测试。
//! 闭式量（前向分歧 / 前向误差 / 覆盖比）的唯一实现是公式库 `formulas/equivalence.atlas`，
//! 生产路径经 `atlas_compute::eval_scalar` 取值；后向误差残差 / 归因 / bootstrap / 符号检验
//! 是本模块的判据与循环（不在公式语言里）。
//!
//! 本模块只做纯算术，不执行两条实现路径，不读任何矩阵 payload。

use atlas_formula::Value as FormulaValue;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
#[cfg(feature = "schema")]
use schemars::JsonSchema;

use crate::{
    EquivalenceError, SCHEMA_COVERAGE_REQUEST, SCHEMA_DIVERGENCE_MEASUREMENT,
    SCHEMA_METAMORPHIC_COVERAGE,
};

/// 一条实现路径的算法声明（数据字段，不是算子分支）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct PathDeclaration {
    /// 算法名。
    pub algorithm: String,
    /// 是否形成 Gram 矩阵。
    pub forms_gram: bool,
    /// 正交化方式。
    pub orthogonalization: String,
}

/// 一条显式输入（含两条路径的输出）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct LinearSystem {
    /// 矩阵 `A`（行主序）。
    pub a: Vec<Vec<f64>>,
    /// 右端 `b`。
    pub b: Vec<f64>,
    /// 路径 A 的输出 `x_p`。
    pub xp: Vec<f64>,
    /// 路径 B 的输出 `x_q`。
    pub xq: Vec<f64>,
    /// 精确解 `x*`（参照类型为 exact_solution 时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xstar: Option<Vec<f64>>,
}

/// condition 清单（声明对象，L0）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ConditionManifest {
    /// 固定为 [`crate::SCHEMA_CONDITION_MANIFEST`]。
    pub schema: String,
    /// dtype。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    /// 后端。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// 版本。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// 编译标志。
    #[serde(default)]
    pub compile_flags: Vec<String>,
    /// 归约顺序。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reduction_order: Option<String>,
}

/// 实现等价性声明（`atlas.implementation_equivalence/1`，L0 对象）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct ImplementationEquivalence {
    /// 固定为 [`crate::SCHEMA_IMPLEMENTATION_EQUIVALENCE`]。
    pub schema: String,
    /// 被实现的数学定义（公式语言引用）。
    pub definition: String,
    /// 路径 A 声明。
    pub path_a: PathDeclaration,
    /// 路径 B 声明。
    pub path_b: PathDeclaration,
    /// 显式输入集（含两条路径的输出）。
    pub input_set: Vec<LinearSystem>,
    /// 参照类型（`exact_solution` / `second_implementation` / `metamorphic_relation` / `absent`）。
    pub reference_kind: String,
    /// 参照定位符。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_locator: Option<String>,
    /// 后向误差阈值 `τ_η`（输入，不是常量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau_eta: Option<f64>,
    /// 分歧阈值 `τ_fd`（输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau_fd: Option<f64>,
    /// 等价界 `ε_eq`（输入；缺失 ⇒ 等价结论 `undetermined`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps_eq: Option<f64>,
    /// 检验水平 `α`（输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// 变形关系容差（输入）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tol_relations: Option<f64>,
    /// condition 清单。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition_manifest: Option<ConditionManifest>,
    /// 允许变化的 condition 维度。
    #[serde(default)]
    pub vary_context: Vec<String>,
    /// bootstrap 重抽样次数 `B`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap: Option<BootstrapParams>,
}

/// bootstrap 参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct BootstrapParams {
    /// 重抽样次数 `B`。
    pub draws: u64,
    /// 置信水平 `1−α`。
    pub alpha: f64,
    /// 随机种子（可复算）。
    pub seed: u64,
}

/// 分歧测量产物（`atlas.divergence_measurement/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct DivergenceMeasurement {
    /// 固定为 [`crate::SCHEMA_DIVERGENCE_MEASUREMENT`]。
    pub schema: String,
    /// 逐条前向分歧 `fd`。
    #[serde(default)]
    pub fd_sequence: Vec<f64>,
    /// `fd` 均值。
    pub fd_mean: f64,
    /// 路径 A 的逐条前向误差。
    #[serde(default)]
    pub fe_sequence_a: Vec<f64>,
    /// 路径 B 的逐条前向误差。
    #[serde(default)]
    pub fe_sequence_b: Vec<f64>,
    /// 路径 A 的逐条后向误差。
    #[serde(default)]
    pub eta_sequence_a: Vec<f64>,
    /// 路径 B 的逐条后向误差。
    #[serde(default)]
    pub eta_sequence_b: Vec<f64>,
    /// 归因。
    pub attribution: String,
    /// bootstrap 置信区间。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bootstrap_ci: Option<[f64; 2]>,
    /// 精确符号检验 p 值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sign_test_p: Option<f64>,
    /// 等价判定。
    pub equivalence_verdict: String,
    /// 等价界（声明输入；旧 `/1` 可缺）。
    ///
    /// 它与 `fd_mean` / `bootstrap_ci` 一起构成 verdict 的**完整重算面**：
    /// `divergence_verdict_violations` 据此独立复算判定——门控证据不再只能
    /// 「声明式采信」。缺省 ⇒ verdict 无法复算（消费方如实降级 missing）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps_eq: Option<f64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default)]
    pub reasons: Vec<String>,
    /// 公式 id + 输入来源；不写「来自模型测量」。
    pub provenance: Value,
}

/// 变形覆盖产物（`atlas.metamorphic_coverage/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct MetamorphicCoverage {
    /// 固定为 [`crate::SCHEMA_METAMORPHIC_COVERAGE`]。
    pub schema: String,
    /// 声明的输入划分。
    #[serde(default)]
    pub regions: Vec<String>,
    /// 声明的关系集。
    #[serde(default)]
    pub relations: Vec<String>,
    /// 覆盖的 (区域, 关系) 对数。
    pub covered: u64,
    /// 总对数。
    pub total: u64,
    /// 无测试用例的区域对数。
    pub missing_region_pairs: u64,
    /// 覆盖比 `covered/(total−missing)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage_ratio: Option<f64>,
    /// 逐条关系的偏差。
    #[serde(default)]
    pub relation_deviations: Vec<f64>,
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
    /// 非 ready 时的原因。
    #[serde(default)]
    pub reasons: Vec<String>,
    /// 公式 id + 输入来源。
    pub provenance: Value,
}

impl From<atlas_compute::ExecFailure> for EquivalenceError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        EquivalenceError::undetermined(failure.reason().to_string())
    }
}

/// 闭式量的唯一实现是公式库：按 `formula_id` 取值，失败如实报 `undetermined`，
/// 不回退手写算式（无影子算式、不补默认值）。
fn eval_scalar(name: &str, args: &[FormulaValue]) -> Result<f64, EquivalenceError> {
    atlas_compute::eval_scalar(name, args).map_err(EquivalenceError::from)
}

fn l2_norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn frobenius(a: &[Vec<f64>]) -> f64 {
    a.iter().flat_map(|row| row.iter()).map(|v| v * v).sum::<f64>().sqrt()
}

fn mat_vec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    a.iter()
        .map(|row| row.iter().zip(x.iter()).map(|(a, b)| a * b).sum())
        .collect()
}

/// 前向分歧 `fd = 2‖xp−xq‖/(‖xp‖+‖xq‖)`（零尺度 ⇒ undetermined）。
pub fn forward_divergence(xp: &[f64], xq: &[f64]) -> Result<f64, EquivalenceError> {
    // 域外分支（零尺度）由本 crate 判定；定义域内的读数只由公式求值。
    if l2_norm(xp) + l2_norm(xq) == 0.0 {
        return Err(EquivalenceError::undetermined(
            "zero_scale: ‖xp‖+‖xq‖ = 0 ⇒ 相对分歧无定义",
        ));
    }
    eval_scalar(
        "equiv_forward_divergence",
        &[
            FormulaValue::Vector(xp.to_vec()),
            FormulaValue::Vector(xq.to_vec()),
        ],
    )
}

/// 前向误差 `‖xhat−xstar‖/‖xstar‖`（零尺度 ⇒ undetermined）。
pub fn forward_error(xhat: &[f64], xstar: &[f64]) -> Result<f64, EquivalenceError> {
    // 域外分支（零参照）由本 crate 判定。
    if l2_norm(xstar) == 0.0 {
        return Err(EquivalenceError::undetermined(
            "zero_scale: ‖x*‖ = 0 ⇒ 相对前向误差无定义",
        ));
    }
    eval_scalar(
        "equiv_forward_error",
        &[
            FormulaValue::Vector(xhat.to_vec()),
            FormulaValue::Vector(xstar.to_vec()),
        ],
    )
}

/// 后向误差残差 `‖A·xhat−b‖/(‖A‖_F·‖xhat‖+‖b‖)`（零分母 ⇒ undetermined）。
pub fn backward_error_residual(
    a: &[Vec<f64>],
    xhat: &[f64],
    b: &[f64],
) -> Result<f64, EquivalenceError> {
    let denom = frobenius(a) * l2_norm(xhat) + l2_norm(b);
    if denom == 0.0 {
        return Err(EquivalenceError::undetermined(
            "zero_denominator: ‖A‖_F‖xhat‖+‖b‖ = 0 ⇒ 后向误差无定义",
        ));
    }
    let residual = sub(&mat_vec(a, xhat), b);
    Ok(l2_norm(&residual) / denom)
}

fn sub(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y.iter()).map(|(a, b)| a - b).collect()
}

/// 归因规则：`fd` 与 `η` 的相对大小。
pub fn attribution(
    fd: f64,
    eta_a: f64,
    eta_b: f64,
    tau_eta: Option<f64>,
    tau_fd: Option<f64>,
) -> Result<String, EquivalenceError> {
    if tau_eta.is_none() || tau_fd.is_none() {
        return Err(EquivalenceError::undetermined(
            "thresholds_absent: τ_η 或 τ_fd 未声明 ⇒ 归因不成立（fd/η 仍可读）",
        ));
    }
    let eta_diff = (eta_a - eta_b).abs();
    if fd <= tau_fd.unwrap() && eta_diff <= tau_eta.unwrap() {
        Ok("forward_divergence".into())
    } else {
        Ok("backward_error_difference".into())
    }
}

/// 精确符号检验 p 值（二项 CDF 的两侧最小尾 ×2）。
pub fn sign_test_p(m: u64, s: u64) -> Result<f64, EquivalenceError> {
    if m == 0 {
        return Err(EquivalenceError::undetermined(
            "m_zero: M=0 ⇒ 符号检验无定义",
        ));
    }
    let n = m;
    let k = s.min(n);
    // 精确二项 CDF（p=0.5）
    let mut tail = 0.0f64;
    for i in 0..=k {
        tail += binom(n, i) * 0.5f64.powi(n as i32);
    }
    Ok((2.0 * tail).min(1.0))
}

fn binom(n: u64, k: u64) -> f64 {
    let mut result = 1.0f64;
    for i in 0..k {
        result *= (n - i) as f64 / (i + 1) as f64;
    }
    result
}

/// 覆盖比 `covered/(total−missing)`（`missing` 不计入分母）。
pub fn coverage_ratio(covered: u64, total: u64, missing: u64) -> Result<f64, EquivalenceError> {
    // `missing >= total` 时旧口径的分母饱和归零（域外），与公式的负分母区分开；
    // 定义域内 `total - missing` 与饱和减法的整数值一致（计数 <= 2^53 时精确）。
    let denom = total.saturating_sub(missing);
    if denom == 0 {
        return Err(EquivalenceError::undetermined(
            "zero_denominator: total−missing = 0 ⇒ 覆盖比无定义",
        ));
    }
    eval_scalar(
        "equiv_coverage",
        &[
            FormulaValue::Scalar(covered as f64),
            FormulaValue::Scalar(total as f64),
            FormulaValue::Scalar(missing as f64),
        ],
    )
}

/// 由声明产出分歧测量。
pub fn evaluate_divergence(
    declaration: &ImplementationEquivalence,
) -> Result<DivergenceMeasurement, EquivalenceError> {
    if declaration.input_set.is_empty() {
        return Err(EquivalenceError::missing(
            "input_set_absent: 显式输入集为空 ⇒ 分歧测量不成立",
        ));
    }
    let mut reasons: Vec<String> = Vec::new();
    let mut status = "ready".to_string();

    if declaration.reference_kind == "absent" {
        reasons.push("reference_missing: reference_kind=absent ⇒ 跨实现等价不成立".into());
        status = "undetermined".into();
    }

    let mut fd_sequence = Vec::new();
    let mut fe_a = Vec::new();
    let mut fe_b = Vec::new();
    let mut eta_a = Vec::new();
    let mut eta_b = Vec::new();
    let mut fd_sum = 0.0f64;
    let mut eta_a_sum = 0.0f64;
    let mut eta_b_sum = 0.0f64;

    for system in &declaration.input_set {
        let fd = forward_divergence(&system.xp, &system.xq)?;
        fd_sequence.push(fd);
        fd_sum += fd;

        if let Some(xstar) = &system.xstar {
            fe_a.push(forward_error(&system.xp, xstar)?);
            fe_b.push(forward_error(&system.xq, xstar)?);
        }
        eta_a.push(backward_error_residual(&system.a, &system.xp, &system.b)?);
        eta_b.push(backward_error_residual(&system.a, &system.xq, &system.b)?);
        eta_a_sum += *eta_a.last().unwrap();
        eta_b_sum += *eta_b.last().unwrap();
    }

    let n = declaration.input_set.len() as f64;
    let fd_mean = fd_sum / n;
    let eta_a_mean = eta_a_sum / n;
    let eta_b_mean = eta_b_sum / n;

    let attribution_rule = attribution(
        fd_mean,
        eta_a_mean,
        eta_b_mean,
        declaration.tau_eta,
        declaration.tau_fd,
    )
    .unwrap_or_else(|error| {
        reasons.push(error.reason().to_string());
        "undetermined".into()
    });

    // bootstrap CI（简化：正态近似，B 次重抽样用显式种子）
    let mut bootstrap_ci = None;
    if let Some(bootstrap) = &declaration.bootstrap {
        if fd_sequence.len() < 20 {
            reasons.push(format!(
                "bootstrap_insufficient: N={} < 20 ⇒ bootstrap CI 不成立",
                fd_sequence.len()
            ));
            if status == "ready" {
                status = "undetermined".into();
            }
        } else {
            let mut rng = bootstrap.seed;
            let mut means = Vec::with_capacity(bootstrap.draws as usize);
            for _ in 0..bootstrap.draws {
                let mut sum = 0.0f64;
                for _ in 0..fd_sequence.len() {
                    // 线性同余生成器（确定性、可复算）
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let idx = (rng >> 33) as usize % fd_sequence.len();
                    sum += fd_sequence[idx];
                }
                means.push(sum / fd_sequence.len() as f64);
            }
            means.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let lo = means[((bootstrap.draws as f64 * bootstrap.alpha / 2.0) as usize)
                .min(means.len() - 1)];
            let hi = means[((bootstrap.draws as f64 * (1.0 - bootstrap.alpha / 2.0)) as usize)
                .min(means.len() - 1)];
            bootstrap_ci = Some([lo, hi]);
        }
    }

    // 等价判定
    let mut verdict = "undetermined".to_string();
    if let Some(eps) = declaration.eps_eq {
        if fd_mean <= eps {
            verdict = "empirical_equivalence_supported".into();
        } else {
            verdict = "non_equivalent".into();
        }
        if let Some([lo, hi]) = bootstrap_ci {
            if lo <= eps && eps <= hi {
                verdict = "undetermined".into();
                reasons.push(
                    "ci_straddles_margin: bootstrap CI 横跨等价界 ⇒ 结论不成立".into(),
                );
            }
        }
    } else {
        reasons.push(
            "missing_equivalence_margin: eps_eq 未声明 ⇒ 等价结论不成立（fd/η/归因仍可读）".into(),
        );
    }
    // 结论不成立时，测量级别的状态同步降级；读数（fd/η/fe/归因）仍保留在产物里。
    if verdict == "undetermined" && status == "ready" {
        status = "undetermined".into();
    }

    Ok(DivergenceMeasurement {
        schema: SCHEMA_DIVERGENCE_MEASUREMENT.into(),
        fd_sequence,
        fd_mean,
        fe_sequence_a: fe_a,
        fe_sequence_b: fe_b,
        eta_sequence_a: eta_a,
        eta_sequence_b: eta_b,
        attribution: attribution_rule,
        bootstrap_ci,
        sign_test_p: None,
        equivalence_verdict: verdict,
        eps_eq: declaration.eps_eq,
        status,
        reasons,
        provenance: json!({
            "estimator": "divergence_metric",
            "source": "explicit_output_arithmetic",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "fd": "equiv_forward_divergence",
                "fe": "equiv_forward_error",
            },
            "formulas": ["equiv_forward_divergence", "equiv_forward_error"],
            "crate_local_components": [
                "equiv_backward_error_residual", "equiv_attribution",
                "equiv_bootstrap_ci", "equiv_sign_test_p",
            ],
            "inputs": "declared",
            "note": "fd/fe 经公式库求值；后向误差残差 / 归因 / bootstrap CI / 符号检验是 crate 内判据与循环（公式语言不覆盖），列在 crate_local_components 而不是 formulas",
        }),
    })
}

/// 等价判定的独立重算核：verdict 必须由 `(fd_mean, eps_eq, bootstrap_ci)` 复算。
///
/// 与 `evaluate_divergence` 的判定分支是**同一份逻辑**（单一实现）：有 `eps_eq`
/// 时比较均值、CI 横跨界 ⇒ undetermined；缺 `eps_eq` 时 verdict 只能是
/// `undetermined`。声明式 verdict 与复算不一致即违例——门控证据消费方
/// （`recursion.collect_gate_evidence`）据此前置自证，不再只能采信。
pub fn divergence_verdict_violations(m: &DivergenceMeasurement) -> Vec<String> {
    let mut out = Vec::new();
    if m.schema != crate::SCHEMA_DIVERGENCE_MEASUREMENT {
        out.push(format!(
            "schema 必须是 `{}`，得到 `{}`",
            crate::SCHEMA_DIVERGENCE_MEASUREMENT, m.schema
        ));
    }
    let recomputed = match m.eps_eq {
        None => "undetermined",
        Some(eps) => {
            let straddles = m
                .bootstrap_ci
                .is_some_and(|[lo, hi]| lo <= eps && eps <= hi);
            if straddles {
                "undetermined"
            } else if m.fd_mean <= eps {
                "empirical_equivalence_supported"
            } else {
                "non_equivalent"
            }
        }
    };
    if m.equivalence_verdict != recomputed {
        out.push(format!(
            "equivalence_verdict `{}` 与 (fd_mean={}, eps_eq={:?}, bootstrap_ci={:?}) 复算的 `{recomputed}` 不一致",
            m.equivalence_verdict, m.fd_mean, m.eps_eq, m.bootstrap_ci
        ));
    }
    // 判定不成立时测量状态同步降级（evaluate_divergence 的既有规则）。
    if recomputed == "undetermined" && m.status == "ready" {
        out.push("status=ready 但 verdict 不可判（undetermined）⇒ 状态未同步降级".into());
    }
    out
}

/// 由请求产出变形覆盖。
pub fn evaluate_metamorphic_coverage(
    regions: &[String],
    relations: &[String],
    covered: u64,
    missing_region_pairs: u64,
    deviations: &[f64],
    tol: Option<f64>,
) -> Result<MetamorphicCoverage, EquivalenceError> {
    if regions.is_empty() || relations.is_empty() {
        return Err(EquivalenceError::missing(
            "regions_or_relations_absent: 区域或关系集为空 ⇒ 覆盖计数不成立",
        ));
    }
    let total = regions.len() as u64 * relations.len() as u64;
    let ratio = coverage_ratio(covered, total, missing_region_pairs)?;
    let mut status = "ready".to_string();
    let mut reasons: Vec<String> = Vec::new();
    if let Some(tol) = tol {
        if deviations.iter().any(|d| *d > tol) {
            status = "undetermined".into();
            reasons.push(format!(
                "relation_deviation_exceeds_tol: 关系偏差超过容差 {tol} ⇒ 覆盖结论不成立"
            ));
        }
    } else {
        reasons.push("tol_absent: 变形关系容差未声明 ⇒ 只报计数，不判关系成立".into());
    }
    Ok(MetamorphicCoverage {
        schema: SCHEMA_METAMORPHIC_COVERAGE.into(),
        regions: regions.to_vec(),
        relations: relations.to_vec(),
        covered,
        total,
        missing_region_pairs,
        coverage_ratio: Some(ratio),
        relation_deviations: deviations.to_vec(),
        status,
        reasons,
        provenance: json!({
            "estimator": "metamorphic_coverage",
            "source": "declared_test_set",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "coverage_ratio": "equiv_coverage",
            },
            "formulas": ["equiv_coverage"],
            "inputs": "declared",
        }),
    })
}

/// 变形覆盖请求（`atlas.metamorphic_coverage_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct CoverageRequest {
    /// 声明的输入划分。
    pub regions: Vec<String>,
    /// 声明的关系集。
    pub relations: Vec<String>,
    /// 覆盖的 (区域, 关系) 对数。
    pub covered: u64,
    /// 无测试用例的区域对数。
    pub missing_region_pairs: u64,
    /// 逐条关系的偏差。
    #[serde(default)]
    pub relation_deviations: Vec<f64>,
    /// 变形关系容差。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tol: Option<f64>,
}

/// 由覆盖请求产出变形覆盖。
pub fn evaluate_coverage_request(
    request: &CoverageRequest,
) -> Result<MetamorphicCoverage, EquivalenceError> {
    evaluate_metamorphic_coverage(
        &request.regions,
        &request.relations,
        request.covered,
        request.missing_region_pairs,
        &request.relation_deviations,
        request.tol,
    )
}

/// 覆盖请求的 schema 标识。
pub fn coverage_request_schema() -> &'static str {
    SCHEMA_COVERAGE_REQUEST
}

#[cfg(test)]
mod tests;
