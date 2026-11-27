//! 语义桥：`atlas.error_budget_randomized/1` → `atlas.error_budget_request/1`。
//!
//! 为什么需要这座桥：随机化判定组件（`atlas-errorbudget`）产出的是**判定错误概率界 /
//! Yao 期望代价下界**（`proven` / `conjectured` / `sampled`、用到的定理、方案闸），
//! 而不确定性组件（本 crate）消费的是**误差预算请求**（输入 + 分量 + 推导 DAG）。
//! 两边此前没有边，于是随机化侧算出的界无法进入不确定性组合——这是能力图上一处
//! **有语义依据的缺口**，不是数字游戏。
//!
//! 映射口径（不猜；2026-11-12 T1-05 修正）：
//! - `mode = hash | concentration`：`bound` 是**失败概率上界**，只有
//!   `status = ready` ∧ `cert_kind = proven` ∧ `scheme_gate ≠ refused` ∧ `bound ∈ [0,1]`
//!   才落硬区间 `[0, bound]`（置信水平 1.0），**可组合**；
//! - `mode = yao`：`bound` 是**期望代价下界**，方向相反，不得进入概率预算；桥接为
//!   `randomized_cost` 目标 + `External(direction=lower)`，**不可组合**；
//! - `conjectured` / `sampled` / `status != ready` / 缺 `bound` / 概率界 > 1 ⇒
//!   `Uncertainty::External`（结构不归本组件解释，但不丢），**不可组合**。
//!
//! 本桥只做**契约形状转换 + 口径映射**，不重算任何界：`bound` 原样搬运，
//! `theorem_used` / `cert_kind` 原样进 `assumptions` 与 `provenance`。

use atlas_compute::Uncertainty;
use atlas_core::Unit;
use atlas_errorbudget::ErrorBudgetReading;
use serde_json::{json, Map};

use crate::{
    CorrelationDecl, DerivationNode, ErrorBudgetRequest, ErrorComponent, InputDecl,
    SCHEMA_REQUEST,
};

/// 由随机化判定读物构造不确定性预算请求。
///
/// 概率模式的目标量是 `randomized_error`（判定错误概率），推导是恒等式
/// `randomized_error(p) = p`；Yao 模式的目标量是 `randomized_cost`（期望代价下界），
/// 推导同样是恒等式——本桥不发明新的算术关系，也不改变界的方向。
pub fn from_randomized(reading: &ErrorBudgetReading) -> ErrorBudgetRequest {
    let mode = reading.mode.as_str();
    let probability = matches!(mode, "hash" | "concentration");
    let yao = mode == "yao";
    let bound = reading.bound.filter(|value| value.is_finite() && *value >= 0.0);
    // `scheme_gate` 是三态：`passed` / `refused` / `not_applicable`。只有明确 `refused`
    // 才不可组合；`not_applicable`（该模式没有方案闸）不等于被拒。
    // `status` 必须显式 `ready`：partial / undetermined 的数值不是可用的硬界。
    let proven = reading.status == "ready"
        && reading.cert_kind == "proven"
        && reading.scheme_gate != "refused";
    // 可组合的前提不只是「proven + 概率模式」：概率界还必须落在 [0,1]。
    // 缺 bound 或 >1 时结构已降级为 External，combinable 不能仍说 true。
    let admissible_probability =
        probability && bound.is_some_and(|value| value <= 1.0);

    let uncertainty = if probability {
        match bound {
            Some(value) if proven && value <= 1.0 => Some(Uncertainty::Interval {
                low: 0.0,
                high: value,
                unit: Unit::from_name("probability"),
                level: 1.0,
                method: format!("randomized proven bound ({})", reading.theorem_used),
            }),
            Some(value) => Some(Uncertainty::External {
                source: format!("atlas.error_budget_randomized/1#{mode}"),
                meta: {
                    let mut meta = Map::new();
                    meta.insert("bound".into(), json!(value));
                    meta.insert("cert_kind".into(), json!(reading.cert_kind));
                    meta.insert("theorem_used".into(), json!(reading.theorem_used));
                    meta.insert("scheme_gate".into(), json!(reading.scheme_gate));
                    meta.insert("status".into(), json!(reading.status));
                    meta.insert("reason".into(), json!(reading.reason));
                    if value > 1.0 {
                        meta.insert("out_of_unit".into(), json!("概率上界 > 1，不是合法的失败概率"));
                    }
                    meta
                },
            }),
            None => Some(Uncertainty::External {
                source: format!("atlas.error_budget_randomized/1#{mode}"),
                meta: {
                    let mut meta = Map::new();
                    meta.insert("cert_kind".into(), json!(reading.cert_kind));
                    meta.insert("status".into(), json!(reading.status));
                    meta.insert("reason".into(), json!(reading.reason));
                    meta.insert("gaps".into(), json!(reading.gaps));
                    meta
                },
            }),
        }
    } else {
        // Yao 下界与未知 mode 都不解释成概率，只携带方向与量；未知 mode 不冒充 Yao。
        Some(Uncertainty::External {
            source: format!("atlas.error_budget_randomized/1#{mode}"),
            meta: {
                let mut meta = Map::new();
                meta.insert("bound".into(), json!(bound));
                meta.insert("direction".into(), json!(if yao { "lower" } else { "unknown" }));
                meta.insert(
                    "quantity".into(),
                    json!(if yao { "expected_cost" } else { "unknown_mode" }),
                );
                meta.insert("cert_kind".into(), json!(reading.cert_kind));
                meta.insert("status".into(), json!(reading.status));
                meta.insert("reason".into(), json!(reading.reason));
                meta.insert("gaps".into(), json!(reading.gaps));
                meta.insert(
                    "note".into(),
                    json!(if yao {
                        "Yao 下界不是概率上界；不进入概率预算，也不与概率分量组合"
                    } else {
                        "未知 mode 的 bound 方向未声明；不进入概率预算，也不与概率分量组合"
                    }),
                );
                meta
            },
        })
    };
    let target = if probability {
        "randomized_error"
    } else if yao {
        "randomized_cost"
    } else {
        "randomized_mode_unknown"
    };
    let input_name = if probability {
        "p_err"
    } else if yao {
        "cost_lower"
    } else {
        "bound_unclassified"
    };
    let unit = if probability {
        Some("probability".to_string())
    } else {
        None
    };

    let mut assumptions = vec![format!(
        "cert_kind={} theorem={} scheme_gate={} status={}",
        reading.cert_kind, reading.theorem_used, reading.scheme_gate, reading.status
    )];
    if yao {
        assumptions.push("direction=lower: 代价下界原样搬运，不转概率".into());
    } else if !probability {
        assumptions.push("mode_unknown: bound 的方向未声明，不按 Yao 下界或概率上界解释".into());
    }
    assumptions.extend(reading.gaps.iter().cloned());

    ErrorBudgetRequest {
        schema: Some(SCHEMA_REQUEST.into()),
        id: format!("from_randomized.{mode}"),
        target: target.into(),
        inputs: vec![InputDecl {
            name: input_name.into(),
            value: bound,
            unit: unit.clone(),
            components: vec!["s_randomized".into()],
        }],
        derivation: vec![DerivationNode {
            id: target.into(),
            formula: format!("formula {target}({input_name}: scalar) -> scalar = {input_name}"),
            unit,
            depends: vec![input_name.into()],
        }],
        components: vec![ErrorComponent {
            name: "s_randomized".into(),
            kind: "numerical".into(),
            applies_to: vec![input_name.into()],
            uncertainty,
            combinable: Some(proven && admissible_probability),
            qualitative: None,
            distribution: None,
            quantile_bounds: None,
            assumptions,
            provenance: Some(reading.provenance.clone()),
        }],
        correlations: Vec::<CorrelationDecl>::new(),
        formula_sources: Vec::new(),
        qualitative_scale: Vec::new(),
        applicability: Some(format!(
            "由 atlas.error_budget_randomized/1 桥接（mode={mode}，target={target}）"
        )),
        meta: {
            let mut meta = Map::new();
            meta.insert(
                "bridge".into(),
                json!("error_budget_randomized -> error_budget_request"),
            );
            meta.insert("source_schema".into(), json!(reading.schema));
            meta.insert("source_mode".into(), json!(mode));
            meta
        },
    }
}

#[cfg(test)]
mod tests;
