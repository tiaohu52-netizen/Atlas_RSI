//! 通用代数原语：建边可接受性、公式草图、线性中介闭式代数与四元组裁定。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::types::*;

/// 建边可接受性（ATLAS.md §4 四条件）。拒绝一条边是正确输出，不是失败。
/// `unit` 必须严格相等；`estimator` 不得混用。
pub fn edge_admissible(a: &Identity, b: &Identity) -> Result<(), &'static str> {
    if a.unit != b.unit {
        return Err("unit not strictly equal");
    }
    if a.estimator != b.estimator {
        return Err("estimator mixed; add a normalisation node instead");
    }
    if a.scope != b.scope {
        return Err("scope incompatible; declare conditioning explicitly");
    }
    if a.condition != b.condition {
        return Err("condition incomparable; match split/skeleton/alpha/seed/corpus");
    }
    Ok(())
}

/// Atlas 公式语言风格的公式草图（纸面）。`do()` 是结构干预；`Y` 是读数；
/// 下标 base/src 是 clean/counterfactual 输入。
pub fn formula_sketch(e: &Estimand) -> &'static str {
    match e {
        Estimand::TotalEffect => "TE = Y(do X=x_src) - Y(do X=x_base)",
        Estimand::NaturalDirectEffect => "NDE = Y(X=x_src, M=M(x_base)) - Y(X=x_base)",
        Estimand::NaturalIndirectEffect => "NIE = Y(X=x_base, M=M(x_src)) - Y(X=x_base)",
        Estimand::PathSpecific { .. } => {
            "PSE(path) = Y(do edge activations along path <- src, others frozen) - Y_base"
        }
        Estimand::InterchangeInterventionAccuracy => {
            "IIA = mean_interventions[ |Y_low(do align) - Y_high| <= tol ]"
        }
        Estimand::CircuitFaithfulness => {
            "faith = (Y_circuit(src)-Y_circuit(base)) / (Y_full(src)-Y_full(base))"
        }
    }
}

/// 线性中介电路：`m = a*x`，`y = b*x + c*m`。系数是输入。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LinearMediation {
    /// `x -> m` 系数。
    pub a: f64,
    /// `x -> y` 直连系数。
    pub b: f64,
    /// `m -> y` 系数。
    pub c: f64,
}

impl LinearMediation {
    /// 总效应 `(b + c*a) * dx`。
    pub fn total(&self, dx: f64) -> f64 {
        (self.b + self.c * self.a) * dx
    }
    /// 自然直接效应 `b * dx`。
    pub fn direct(&self, dx: f64) -> f64 {
        self.b * dx
    }
    /// 自然间接效应 `c*a * dx`。
    pub fn indirect(&self, dx: f64) -> f64 {
        self.c * self.a * dx
    }
    /// 路径 patch 隔离 `x->m->y`，等于间接效应（冻结 `x->y` 直连）。
    pub fn path_patch_mediator(&self, dx: f64) -> f64 {
        self.c * self.a * dx
    }
    /// 节点互换 `m`（把 `m_base` 换成 `m_src`）⇒ `c*(m_src-m_base) = c*a*dx`。
    pub fn node_patch_mediator(&self, dx: f64) -> f64 {
        self.c * self.a * dx
    }
}

/// 由四元组读数给出裁定。
pub fn assess(r: &Readout) -> Verdict {
    let value = match r.value {
        None => return Verdict::MissingValue,
        Some(v) => v,
    };
    let null_half = match &r.reference {
        Reference::Missing => return Verdict::MissingReference,
        Reference::Control {
            null_half_width, ..
        } => *null_half_width,
    };
    let (lo, hi) = match &r.uncertainty {
        Uncertainty::Undetermined => return Verdict::Undetermined,
        Uncertainty::Ci95 { lo, hi, .. } => (*lo, *hi),
    };
    let ci_half = (hi - lo) / 2.0;
    let ci_excludes_zero = lo > 0.0 || hi < 0.0;
    if ci_excludes_zero && value.abs() - ci_half > null_half {
        Verdict::ExceedsNull
    } else {
        Verdict::Undetermined
    }
}
