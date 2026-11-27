use super::*;
use serde_json::json;

fn reading_with(
    mode: &str,
    bound: Option<f64>,
    cert: &str,
    gate: &str,
    status: &str,
) -> ErrorBudgetReading {
    serde_json::from_value(json!({
        "schema": "atlas.error_budget_randomized/1",
        "mode": mode,
        "status": status,
        "cert_kind": cert,
        "bound": bound,
        "theorem_used": "Chernoff",
        "scheme_gate": gate,
        "details": {},
        "gaps": [],
        "provenance": {"source": "test"}
    }))
    .unwrap()
}

fn reading(bound: Option<f64>, cert: &str, gate: &str, status: &str) -> ErrorBudgetReading {
    reading_with("hash", bound, cert, gate, status)
}

#[test]
fn proven_bound_becomes_a_combinable_interval() {
    let request = from_randomized(&reading(Some(0.01), "proven", "passed", "ready"));
    assert_eq!(request.target, "randomized_error");
    let component = &request.components[0];
    assert_eq!(component.combinable, Some(true));
    match &component.uncertainty {
        Some(Uncertainty::Interval { low, high, level, .. }) => {
            assert_eq!((*low, *high, *level), (0.0, 0.01, 1.0));
        }
        other => panic!("应为区间，得到 {other:?}"),
    }
}

#[test]
fn conjectured_bound_is_external_and_not_combinable() {
    let request = from_randomized(&reading(Some(0.05), "conjectured", "passed", "ready"));
    let component = &request.components[0];
    assert_eq!(component.combinable, Some(false));
    assert!(matches!(component.uncertainty, Some(Uncertainty::External { .. })));
}

#[test]
fn refused_scheme_gate_is_not_combinable() {
    let request = from_randomized(&reading(Some(0.01), "proven", "refused", "undetermined"));
    assert_eq!(request.components[0].combinable, Some(false));
}

#[test]
fn not_applicable_gate_is_not_a_refusal() {
    // `not_applicable` 是「该模式没有方案闸」，不是被拒 ⇒ proven 界仍可组合。
    let request = from_randomized(&reading(Some(0.01), "proven", "not_applicable", "ready"));
    assert_eq!(request.components[0].combinable, Some(true));
    assert!(matches!(request.components[0].uncertainty, Some(Uncertainty::Interval { .. })));
}

#[test]
fn missing_bound_keeps_the_external_component_and_names_the_gap() {
    let request = from_randomized(&reading(None, "sampled", "not_applicable", "undetermined"));
    let component = &request.components[0];
    assert_eq!(component.combinable, Some(false));
    assert!(component.assumptions.iter().any(|a| a.contains("scheme_gate")));
    assert!(matches!(component.uncertainty, Some(Uncertainty::External { .. })));
}

/// 未知 mode 的 bound 方向未声明，不得冒充 Yao 的期望代价下界。
#[test]
fn unknown_mode_is_not_labelled_as_a_yao_lower_bound() {
    let request =
        from_randomized(&reading_with("mystery", Some(0.5), "proven", "not_applicable", "ready"));
    assert_eq!(request.target, "randomized_mode_unknown");
    assert_eq!(request.inputs[0].name, "bound_unclassified");
    assert_eq!(request.components[0].combinable, Some(false));
    match &request.components[0].uncertainty {
        Some(Uncertainty::External { meta, .. }) => {
            assert_eq!(
                meta.get("direction").and_then(|value| value.as_str()),
                Some("unknown")
            );
            assert_eq!(
                meta.get("quantity").and_then(|value| value.as_str()),
                Some("unknown_mode")
            );
        }
        other => panic!("应为未知 mode 的外部读数，得到 {other:?}"),
    }
}

/// hash 模式的 partial 读数不是可用的概率上界，不得落硬区间。
#[test]
fn hash_partial_status_is_not_a_hard_interval() {
    let request = from_randomized(&reading_with("hash", Some(0.02), "proven", "passed", "partial"));
    assert_eq!(request.target, "randomized_error");
    assert_eq!(request.components[0].combinable, Some(false));
    assert!(matches!(
        request.components[0].uncertainty,
        Some(Uncertainty::External { .. })
    ));
}

/// Yao 的 `yao_violation` 是下界超过最坏代价的诊断，不是概率读数；即便状态 ready
/// 也不得落 `[0,bound]` 区间。
#[test]
fn yao_violation_never_becomes_a_probability_interval() {
    let mut reading = reading_with("yao", Some(0.01), "proven", "not_applicable", "ready");
    reading.gaps.push("yao_violation: lower bound exceeds declared cost".into());
    let request = from_randomized(&reading);
    assert_eq!(request.target, "randomized_cost");
    assert_eq!(request.components[0].combinable, Some(false));
    match &request.components[0].uncertainty {
        Some(Uncertainty::External { meta, .. }) => {
            assert_eq!(
                meta.get("direction").and_then(|value| value.as_str()),
                Some("lower")
            );
            assert_eq!(
                meta.get("quantity").and_then(|value| value.as_str()),
                Some("expected_cost")
            );
        }
        other => panic!("应为外部下界，得到 {other:?}"),
    }
}

/// partial 状态的数值不是可用的硬界：即便 cert_kind=proven，也不得落区间。
#[test]
fn partial_status_is_not_a_hard_interval() {
    let request =
        from_randomized(&reading_with("concentration", Some(0.02), "proven", "passed", "partial"));
    assert_eq!(request.target, "randomized_error");
    assert_eq!(request.components[0].combinable, Some(false));
    assert!(matches!(
        request.components[0].uncertainty,
        Some(Uncertainty::External { .. })
    ));
}

/// 概率界 > 1 不是合法失败概率，不得落 [0, bound] 区间。
#[test]
fn probability_bound_above_one_is_not_an_interval() {
    let request = from_randomized(&reading(Some(2.0), "proven", "passed", "ready"));
    assert_eq!(request.components[0].combinable, Some(false));
    assert!(matches!(
        request.components[0].uncertainty,
        Some(Uncertainty::External { .. })
    ));
}

#[test]
fn proven_bound_is_recomputable_by_the_uncertainty_kernel() {
    let request = from_randomized(&reading(Some(0.01), "proven", "passed", "ready"));
    let budget = crate::propagate::propagate(&request);
    assert_eq!(budget.status, "combined", "{budget:?}");
    let interval = budget.interval.expect("proven bound must propagate to an interval");
    assert_eq!((interval.low, interval.high), (0.0, 0.01));
    assert_eq!(budget.precision_claim, "bounded");
}

/// Yao 的 `bound` 是期望代价下界（方向朝下），不是概率上界：2.0 / 0.5 这类合法下界
/// 不得被当成 200% / 50% 的失败概率，也不得进入概率预算。
#[test]
fn yao_lower_bound_never_enters_the_probability_budget() {
    for bound in [2.0, 0.5] {
        let request = from_randomized(&reading_with(
            "yao",
            Some(bound),
            "proven",
            "not_applicable",
            "ready",
        ));
        assert_eq!(request.target, "randomized_cost");
        assert_eq!(request.inputs[0].name, "cost_lower");
        assert_eq!(request.inputs[0].value, Some(bound));
        assert_eq!(request.components[0].combinable, Some(false));
        match &request.components[0].uncertainty {
            Some(Uncertainty::External { meta, .. }) => {
                assert_eq!(
                    meta.get("direction").and_then(|value| value.as_str()),
                    Some("lower")
                );
                assert_eq!(meta.get("bound").and_then(|value| value.as_f64()), Some(bound));
            }
            other => panic!("应为外部不确定性，得到 {other:?}"),
        }
    }
}
