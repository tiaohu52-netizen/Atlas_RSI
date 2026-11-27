//! 类内上限与归一化分母。
//!
//! 类内上限用 TRAINING_PLAN §3.2(c) 的线性化探针：
//! `L*_class ≈ L0 − ½ gᵀ(H+λI)⁻¹g`，其中 `½gᵀ(H+λI)⁻¹g` 就是 probe 的
//! `gradient.linearized_gain`。它只在**候选算子允许的参数子空间**内最优，
//! 不是整个基座函数类的真值，因此 `approx` 写 `linearized`、`rank` 单独报，
//! 二阶残差与 θ* 实测校验缺失时保持 null。
//!
//! 归一化分母优先用类内上限；类内上限缺失时退回绝对上限，并在
//! `normalizer` 里明确写 `absolute_fallback`，不许静默当类内用。

use crate::ideal::types::{AbsoluteCeiling, ClassCeiling, Deviance};
use crate::probe::ProbeArtifact;

const LN_2: f64 = std::f64::consts::LN_2;

/// 构造类内上限；没有 probe 时显式 `coverage_gap`。
pub(crate) fn build(probe: Option<&ProbeArtifact>, tokens_per_char: Option<f64>) -> ClassCeiling {
    let Some(probe) = probe else {
        return missing("没有 probe：类内上限需要 t=0 的线性化梯度测量");
    };
    let baseline = probe.eval.baseline_nll;
    let gain = probe.gradient.linearized_gain.value;
    if !baseline.is_finite() || baseline <= 0.0 {
        return missing("probe 的 baseline_nll 非有限正数");
    }
    if !gain.is_finite() || gain < 0.0 {
        return missing("probe 的 linearized_gain 非有限非负数");
    }
    let tpc = Some(tokens_per_char.unwrap_or(probe.corpus.tokens_per_char));
    let class_nll = (baseline - gain).max(0.0);
    ClassCeiling {
        status: "available".to_string(),
        construction: "operator_subspace_linearized".to_string(),
        approx: "linearized".to_string(),
        baseline_nll: Some(baseline),
        baseline_bpc: Some(probe.eval.baseline_bpc),
        linearized_gain_nll: Some(gain),
        class_nll: Some(class_nll),
        class_bpc: tpc.map(|v| class_nll * v / LN_2),
        rank: Some(probe.gradient.rank),
        second_order_residual: None,
        measured_check: None,
        note:
            "线性化算子子空间（rank 见 rank）的近似类上限；二阶残差与 θ* 实测校验缺失，不冒充真值"
                .to_string(),
    }
}

fn missing(note: &str) -> ClassCeiling {
    ClassCeiling {
        status: "coverage_gap".to_string(),
        construction: "missing".to_string(),
        approx: "none".to_string(),
        baseline_nll: None,
        baseline_bpc: None,
        linearized_gain_nll: None,
        class_nll: None,
        class_bpc: None,
        rank: None,
        second_order_residual: None,
        measured_check: None,
        note: note.to_string(),
    }
}

/// 组装偏差与归一化分母。
pub(crate) fn deviance(
    model_nll: Option<f64>,
    absolute: &AbsoluteCeiling,
    class: &ClassCeiling,
    tokens_per_char: Option<f64>,
) -> Deviance {
    let d_model_nll = match (model_nll, absolute.status.as_str()) {
        (Some(l0), "available") => Some(l0 - absolute.macro_nll_per_token),
        _ => None,
    };
    let d_class_nll = match (model_nll, class.class_nll) {
        (Some(l0), Some(star)) => Some(l0 - star),
        _ => None,
    };
    let (normalizer, normalizer_nll) = if let Some(value) = class.class_nll {
        ("class".to_string(), Some(value))
    } else if absolute.status == "available" {
        (
            "absolute_fallback".to_string(),
            Some(absolute.macro_nll_per_token),
        )
    } else {
        ("missing".to_string(), None)
    };
    let normalizer_bpc = match (normalizer_nll, tokens_per_char) {
        (Some(value), Some(tpc)) => Some(value * tpc / LN_2),
        _ => None,
    };
    let headroom_class_bpc = match (d_class_nll, tokens_per_char) {
        (Some(value), Some(tpc)) => Some(value * tpc / LN_2),
        _ => None,
    };
    let note = if normalizer == "class" {
        "归一化分母 = L0 − L*_class（线性化近似）；rho 的分母用该值"
    } else if normalizer == "absolute_fallback" {
        "类内上限缺失，归一化分母退回绝对上限；会把小模型低估为「没学会」，不可与 class 口径混用"
    } else {
        "两层上限都不可用（绝对上限缺失或已证伪 not_upper_bound），rho 无法计算"
    };
    Deviance {
        model_nll,
        d_model_nll,
        d_class_nll,
        normalizer,
        normalizer_nll,
        normalizer_bpc,
        headroom_class_bpc,
        note: note.to_string(),
    }
}
