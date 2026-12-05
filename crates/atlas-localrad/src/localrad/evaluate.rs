//! 三个入口：由请求产出局部 Rademacher 读数、快速率界读数与可算性分级。

use serde_json::{json, Value};

use crate::{SCHEMA_COMPLEXITY_PROFILE, SCHEMA_FAST_RATE_BOUND, SCHEMA_LOCAL_RADEMACHER};

use super::entropy::{dudley_entropy_integral_l2_ball, dudley_entropy_integral_power};
use super::enumeration::{exact_rademacher_enum, khintchine_bound, local_massart_bound};
use super::error::{LocalradError, MAX_ENUMERATION_N};
use super::fast_rate::{bernstein_condition, fast_rate_bound};
use super::types::{
    ComplexityProfile, FastRateBound, FastRateRequest, LocalRademacher,
    LocalRademacherRequest,
};

use super::eval_scalar;

/// 由请求产出局部 Rademacher 读数。
pub fn evaluate_local_rademacher(
    request: &LocalRademacherRequest,
) -> Result<LocalRademacher, LocalradError> {
    let mut conditions = serde_json::Map::new();
    // 逐方法记录实际绑定的公式：只有可登记的标量闭式才进公式，枚举/级数留在 Rust。
    let mut formula_bindings = serde_json::Map::new();
    let method = request.method.as_str();
    let (value, local_set_size) = match method {
        "exact_enum" => {
            let values = request
                .values
                .as_ref()
                .ok_or_else(|| LocalradError::missing("values: 精确枚举需要显式函数值"))?;
            let n = request
                .n
                .ok_or_else(|| LocalradError::missing("n: 精确枚举需要样本量"))?;
            let value = exact_rademacher_enum(values, n)?;
            conditions.insert("enumeration_within_limit".into(), json!(n <= MAX_ENUMERATION_N));
            (Some(value), Some(values.len() as u32))
        }
        "local_massart" => {
            let c = request
                .c
                .ok_or_else(|| LocalradError::missing("c: 局部 Massart 界需要一致上界 c"))?;
            let n = request
                .n
                .ok_or_else(|| LocalradError::missing("n: 局部 Massart 界需要样本量"))?;
            let local = request
                .pf2
                .as_ref()
                .and_then(|pf2| request.r.map(|r| pf2.iter().filter(|&&p| p <= r * r).count()))
                .ok_or_else(|| {
                    LocalradError::missing("pf2/r: 局部 Massart 界需要局部集大小")
                })? as u32;
            let value = local_massart_bound(c, n, local)?;
            formula_bindings.insert(
                "rademacher_value".into(),
                json!("learn_local_massart_bound"),
            );
            conditions.insert("local_set_nonempty".into(), json!(local > 0));
            (Some(value), Some(local))
        }
        "dudley_entropy" => {
            let c_d = request
                .c_d
                .ok_or_else(|| LocalradError::missing("c_d: 熵积分需要 Dudley 常数"))?;
            let n = request
                .n
                .ok_or_else(|| LocalradError::missing("n: 熵积分需要样本量"))?;
            let value = match (
                request.b,
                request.x_max,
                request.d,
                request.eps0,
                request.p,
                request.diam,
            ) {
                (Some(b), Some(x_max), Some(d), _, _, _) => {
                    formula_bindings.insert(
                        "rademacher_value".into(),
                        json!("learn_dudley_entropy_integral_l2_ball"),
                    );
                    dudley_entropy_integral_l2_ball(c_d, b, x_max, d, n)?
                }
                (_, _, _, Some(eps0), Some(p), Some(diam)) => {
                    // 幂律覆盖需要 Γ(3/2, ln(ε0/diam)) 的级数（自变量随声明变化）⇒ 未登记。
                    dudley_entropy_integral_power(c_d, eps0, p, diam, n)?
                }
                _ => {
                    return Err(LocalradError::missing(
                        "coverage: 熵积分需要 (B, X_max, d) 或 (eps0, p, diam)",
                    ))
                }
            };
            conditions.insert("coverage_declared".into(), json!(true));
            (Some(value), None)
        }
        "khintchine" => {
            let b = request
                .b
                .ok_or_else(|| LocalradError::missing("b: Khintchine 界需要线性类参数 B"))?;
            let x_max = request
                .x_max
                .ok_or_else(|| LocalradError::missing("x_max: Khintchine 界需要 X_max"))?;
            let n = request
                .n
                .ok_or_else(|| LocalradError::missing("n: Khintchine 界需要样本量"))?;
            let value = khintchine_bound(b, x_max, n)?;
            formula_bindings.insert("rademacher_value".into(), json!("learn_khintchine_bound"));
            conditions.insert("norm_bounded".into(), json!(true));
            (Some(value), None)
        }
        other => {
            return Err(LocalradError::undetermined(format!(
                "method_unknown: {other} 不在 {{exact_enum, local_massart, dudley_entropy, khintchine}}"
            )))
        }
    };

    let mut vacuous = false;
    if let Some(value) = value {
        // 空泛判定有两支：> 1（平凡上界）与 > c（函数类一致上界）。
        // c 未声明时第二支无法计算，不得折成「不空泛」（false）：具名缺失。
        let c = request
            .c
            .ok_or_else(|| LocalradError::missing("c: 空泛判定需要一致上界 c"))?;
        vacuous = value > 1.0 || value > c;
    }
    conditions.insert("vacuous".into(), json!(vacuous));

    Ok(LocalRademacher {
        schema: SCHEMA_LOCAL_RADEMACHER.into(),
        method: request.method.clone(),
        rademacher_value: value,
        local_set_size,
        vacuous,
        conditions: Value::Object(conditions),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": match method {
                "exact_enum" => "local_rademacher",
                "local_massart" => "local_massart",
                "dudley_entropy" => "dudley_entropy_integral",
                "khintchine" => "khintchine_kahane",
                _ => "local_rademacher",
            },
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": Value::Object(formula_bindings.clone()),
            "formulas": formula_bindings
                .values()
                .filter_map(|value| value.as_str())
                .collect::<Vec<_>>(),
            "note": "显式函数值 / 显式覆盖数声明上的算术（synthetic-only / 零模型）；不读 payload、不训练。\
                     2^n 精确枚举、上不完全 Γ 级数与幂律覆盖熵积分是真算法/特殊函数，公式语言未登记，\
                     由本 crate 单一实现；vacuous 是 >1 / >c 判定（Rust）",
        }),
    })
}

/// 由请求产出快速率界读数。
pub fn evaluate_fast_rate(request: &FastRateRequest) -> Result<FastRateBound, LocalradError> {
    let mut conditions = serde_json::Map::new();
    let n = request
        .n
        .ok_or_else(|| LocalradError::missing("n: 快速率需要样本量"))?;
    let delta = request
        .delta
        .ok_or_else(|| LocalradError::missing("delta: 快速率需要置信参数 δ"))?;
    let beta = request
        .beta
        .ok_or_else(|| LocalradError::missing("beta: 快速率需要 Bernstein 指数 β"))?;
    let k = request
        .k
        .ok_or_else(|| LocalradError::missing("k: 快速率需要 Bernstein 常数 K"))?;
    let c_beta = request
        .c_beta
        .ok_or_else(|| LocalradError::missing("c_beta: 快速率需要常数 C_β"))?;
    conditions.insert("delta_in_range".into(), json!(delta > 0.0 && delta < 1.0));
    conditions.insert("beta_in_range".into(), json!(beta > 0.0 && beta <= 1.0));
    conditions.insert("k_positive".into(), json!(k > 0.0));

    let bernstein_holds = match (request.pf, request.pf2) {
        (Some(pf), Some(pf2)) => Some(bernstein_condition(pf, pf2, k, beta)?),
        _ => None,
    };
    if let Some(holds) = bernstein_holds {
        conditions.insert("bernstein_condition".into(), json!(holds));
    }

    let value = fast_rate_bound(n, delta, beta, k, c_beta)?;
    // 指数 `1/(2−β)` 是可登记的标量闭式（无变量指数）：数学定义唯一来源是公式
    // learn_fast_rate_exponent；界本身含变量指数，仍由 fast_rate_bound 单一实现。
    let exponent = eval_scalar(
        "learn_fast_rate_exponent",
        &[atlas_formula::Value::Scalar(beta)],
    )?;
    conditions.insert("vacuous".into(), json!(value > 1.0));

    Ok(FastRateBound {
        schema: SCHEMA_FAST_RATE_BOUND.into(),
        bound_value: Some(value),
        exponent: Some(exponent),
        bernstein_holds,
        vacuous: value > 1.0,
        conditions: Value::Object(conditions),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "fast_rate",
            "source": "declared_inputs",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "exponent": "learn_fast_rate_exponent",
            },
            "note": "显式参数上的闭式算术（synthetic-only / 零模型）；不读 payload、不训练。\
                     界 C_β·K^{1/(2−β)}·(ln(1/δ)/n)^{1/(2−β)} 与 Bernstein 谓词含变量指数，\
                     公式语言未登记（learn_fast_rate_bound / learn_bernstein_condition 刻意不存在），\
                     由本 crate 单一实现",
        }),
    })
}

/// 可算性分级表：把 K83 的各项复杂度分成 KA0/KA1 可算 / 需要后端 / 不可判定。
pub fn complexity_profile(term: &str) -> Option<ComplexityProfile> {
    let profile = match term {
        "empirical_local_rademacher" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "needs_backend".into(),
            required_level: Some("L1".into()),
            reason: "经验局部 Rademacher 需要真实样本上的函数值；本线只接显式给定的矩阵".into(),
            already_computed: Some("局部 Massart 界与 Dudley 熵积分（解析侧）可算".into()),
        },
        "exact_local_rademacher" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "computable_from_KA0_KA1".into(),
            required_level: None,
            reason: "显式函数值 + n ≤ 16 ⇒ 2^n 枚举精确可得".into(),
            already_computed: Some("精确值与局部集大小".into()),
        },
        "local_massart_bound" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "computable_from_KA0_KA1".into(),
            required_level: None,
            reason: "(c, n, N_r) 声明即可算（两尾联合界形式）".into(),
            already_computed: Some("界值".into()),
        },
        "dudley_entropy_integral" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "computable_from_KA0_KA1".into(),
            required_level: None,
            reason: "覆盖数函数声明 + 常数 ⇒ 闭式（ℓ2 球 / 幂律）".into(),
            already_computed: Some("界值".into()),
        },
        "fast_rate_bound" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "computable_from_KA0_KA1".into(),
            required_level: None,
            reason: "(n, δ, β, K, C_β) 声明即可算".into(),
            already_computed: Some("界值与指数".into()),
        },
        "excess_risk" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "needs_backend".into(),
            required_level: Some("L5".into()),
            reason: "真实超额风险需要训练产物与真实数据分布".into(),
            already_computed: Some("快速率界（先验侧）可算".into()),
        },
        "learned_class_complexity" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "needs_backend".into(),
            required_level: Some("L5".into()),
            reason: "学习后类复杂度依赖训练后的假设类".into(),
            already_computed: Some("先验界（VC / Massart / 熵积分）可算".into()),
        },
        "coverage_function" => ComplexityProfile {
            schema: SCHEMA_COMPLEXITY_PROFILE.into(),
            term: term.into(),
            grade: "undetermined".into(),
            required_level: None,
            reason: "覆盖数函数是**声明**而非可推导量：未声明时不可判定，不猜".into(),
            already_computed: None,
        },
        _ => return None,
    };
    Some(profile)
}

