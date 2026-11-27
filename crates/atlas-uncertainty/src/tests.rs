//! uncertainty 组件的硬规则测试：线性解析传播与独立 Monte Carlo 对账、缺相关性不假设
//! 独立、缺分布不编造标准差、缺分量不算精确、不可组合保持 undetermined。

use atlas_compute::Uncertainty;
use serde_json::json;

use crate::{
    declare, explain, propagate, CorrelationDecl, DerivationNode, DistributionDecl, ErrorBudget,
    ErrorBudgetRequest, ErrorComponent, InputDecl, QuantileBounds, SCHEMA_REQUEST,
};

fn sd_component(name: &str, kind: &str, applies_to: &str, sigma: f64) -> ErrorComponent {
    ErrorComponent {
        name: name.into(),
        kind: kind.into(),
        applies_to: vec![applies_to.into()],
        uncertainty: Some(Uncertainty::Sd {
            value: sigma,
            unit: atlas_core::Unit::from_name("scalar"),
            n: 100,
            method: "fixture".into(),
        }),
        combinable: None,
        qualitative: None,
        distribution: None,
        quantile_bounds: None,
        assumptions: Vec::new(),
        provenance: Some(json!({"source": "fixture"})),
    }
}

fn interval_component(name: &str, applies_to: &str, low: f64, high: f64) -> ErrorComponent {
    ErrorComponent {
        name: name.into(),
        kind: "numerical".into(),
        applies_to: vec![applies_to.into()],
        uncertainty: Some(Uncertainty::Interval {
            low,
            high,
            unit: atlas_core::Unit::from_name("scalar"),
            level: 0.95,
            method: "fixture_bound".into(),
        }),
        combinable: None,
        qualitative: None,
        distribution: None,
        quantile_bounds: None,
        assumptions: vec!["区间是声明的保守界".into()],
        provenance: None,
    }
}

fn input(name: &str, value: f64, components: &[&str]) -> InputDecl {
    InputDecl {
        name: name.into(),
        value: Some(value),
        unit: Some("scalar".into()),
        components: components.iter().map(|item| item.to_string()).collect(),
    }
}

fn node(id: &str, formula: &str, depends: &[&str]) -> DerivationNode {
    DerivationNode {
        id: id.into(),
        formula: formula.into(),
        unit: Some("scalar".into()),
        depends: depends.iter().map(|item| item.to_string()).collect(),
    }
}

fn request(target: &str, derivation: Vec<DerivationNode>, inputs: Vec<InputDecl>, components: Vec<ErrorComponent>, correlations: Vec<CorrelationDecl>) -> ErrorBudgetRequest {
    ErrorBudgetRequest {
        schema: Some(SCHEMA_REQUEST.into()),
        id: format!("budget.{target}"),
        target: target.into(),
        inputs,
        derivation,
        components,
        correlations,
        formula_sources: Vec::new(),
        qualitative_scale: Vec::new(),
        applicability: Some("fixture 适用域".into()),
        meta: serde_json::Map::new(),
    }
}

/// 确定性伪随机（xorshift64）+ Box-Muller：Monte Carlo 参照只用标准库。
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.unit().max(f64::MIN_POSITIVE);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// 独立正态抽样的经验标准差。
fn monte_carlo_sd(coefficients: &[f64], sigmas: &[f64], samples: usize, seed: u64) -> f64 {
    let mut rng = Rng(seed);
    let mut values: Vec<f64> = Vec::with_capacity(samples);
    for _ in 0..samples {
        let mut total = 0.0;
        for (coefficient, sigma) in coefficients.iter().zip(sigmas) {
            total += coefficient * rng.normal() * sigma;
        }
        values.push(total);
    }
    let mean = values.iter().sum::<f64>() / samples as f64;
    let variance = values.iter().map(|value| (value - mean) * (value - mean)).sum::<f64>()
        / (samples as f64 - 1.0);
    variance.sqrt()
}

#[test]
fn analytic_linear_propagation_matches_independent_monte_carlo() {
    // f = 0.5·a + 2·b，σa = 0.1，σb = 0.02，相关性显式声明为 0（不是「默认独立」）。
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar, b: scalar) -> scalar = 0.5 * a + 2 * b",
            &["a", "b"],
        )],
        vec![
            input("a", 4.0, &["sa"]),
            input("b", 1.0, &["sb"]),
        ],
        vec![
            sd_component("sa", "sampling", "a", 0.1),
            sd_component("sb", "measurement", "b", 0.02),
        ],
        vec![CorrelationDecl {
            left: "a".into(),
            right: "b".into(),
            coefficient: 0.0,
            basis: Some("夹具：声明为不相关".into()),
        }],
    );
    let budget = propagate(&built);
    assert_eq!(budget.status, "combined", "{:?}", budget.issues);
    let expected = (0.5_f64.powi(2) * 0.1_f64.powi(2) + 2.0_f64.powi(2) * 0.02_f64.powi(2)).sqrt();
    let actual = budget.distribution.as_ref().unwrap().sd.expect("应有标准差");
    assert!(
        (actual - expected).abs() < 1e-9,
        "解析值 {expected} vs {actual}"
    );
    let simulated = monte_carlo_sd(&[0.5, 2.0], &[0.1, 0.02], 200_000, 0x2026_1103);
    assert!(
        (actual - simulated).abs() / expected < 0.05,
        "解析 {actual} 与独立 Monte Carlo {simulated} 应在 5% 内一致"
    );
    assert_eq!(budget.value, Some(0.5 * 4.0 + 2.0 * 1.0));
}

#[test]
fn undeclared_correlation_is_not_treated_as_independent() {
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar, b: scalar) -> scalar = 0.5 * a + 2 * b",
            &["a", "b"],
        )],
        vec![input("a", 4.0, &["sa"]), input("b", 1.0, &["sb"])],
        vec![
            sd_component("sa", "sampling", "a", 0.1),
            sd_component("sb", "measurement", "b", 0.02),
        ],
        Vec::new(),
    );
    let budget = propagate(&built);
    let distribution = budget.distribution.expect("至少应有上界记录");
    assert_eq!(distribution.sd, None, "缺相关性就不许给组合标准差");
    assert_eq!(budget.independence, "not_assumed");
    assert_eq!(budget.undeclared_pairs, vec!["a~b".to_string()]);
    let bound = distribution.sd_upper_bound.expect("Minkowski 上界");
    assert!(
        (bound - (0.5 * 0.1 + 2.0 * 0.02)).abs() < 1e-9,
        "上界应是 Σ|∂f/∂x|σ：{bound}"
    );
    assert_eq!(budget.status, "partial");
    assert!(budget
        .issues
        .iter()
        .any(|issue| issue.code == "independence_not_declared"));
    // 上界对任意相关结构成立，因此不该比真值小。
    for rho in [-1.0, -0.3, 0.6, 1.0] {
        let with_rho = request(
            "ub_total",
            vec![node(
                "ub_total",
                "formula ub_total(a: scalar, b: scalar) -> scalar = 0.5 * a + 2 * b",
                &["a", "b"],
            )],
            vec![input("a", 4.0, &["sa"]), input("b", 1.0, &["sb"])],
            vec![
                sd_component("sa", "sampling", "a", 0.1),
                sd_component("sb", "measurement", "b", 0.02),
            ],
            vec![CorrelationDecl {
                left: "a".into(),
                right: "b".into(),
                coefficient: rho,
                basis: None,
            }],
        );
        let exact = propagate(&with_rho).distribution.unwrap().sd.unwrap();
        assert!(exact <= bound + 1e-9, "rho={rho}：{exact} 不得大于上界 {bound}");
    }
}

#[test]
fn chain_rule_over_two_nodes() {
    // f1 = a + b；f2 = 2·f1 ⇒ ∂f2/∂a = ∂f2/∂b = 2。
    let built = request(
        "f2",
        vec![
            node("f1", "formula f1(a: scalar, b: scalar) -> scalar = a + b", &["a", "b"]),
            node("f2", "formula f2(f1: scalar) -> scalar = 2 * f1", &["f1"]),
        ],
        vec![input("a", 1.0, &["sa"]), input("b", 2.0, &["sb"])],
        vec![
            sd_component("sa", "measurement", "a", 0.1),
            sd_component("sb", "measurement", "b", 0.1),
        ],
        vec![CorrelationDecl {
            left: "a".into(),
            right: "b".into(),
            coefficient: 0.5,
            basis: Some("共享样本".into()),
        }],
    );
    let budget = propagate(&built);
    let inside = 4.0_f64 * 0.01 + 4.0 * 0.01 + 2.0 * 0.5 * 2.0 * 2.0 * 0.1 * 0.1;
    let expected = inside.sqrt();
    let actual = budget.distribution.unwrap().sd.unwrap();
    assert!(
        (actual - expected).abs() < 1e-9,
        "链式法则应给 {expected}，实得 {actual}"
    );
    assert_eq!(budget.value, Some(2.0 * (1.0 + 2.0)));
    assert_eq!(budget.dominant.len(), 2, "两个叶子贡献相等 → 并列主导");
}

#[test]
fn missing_component_prevents_an_exact_claim() {
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar, b: scalar) -> scalar = a + b",
            &["a", "b"],
        )],
        vec![input("a", 1.0, &["sa"]), input("b", 2.0, &[])],
        vec![sd_component("sa", "measurement", "a", 0.1)],
        Vec::new(),
    );
    let budget = propagate(&built);
    assert_eq!(budget.missing_components, vec!["b".to_string()]);
    assert_eq!(budget.precision_claim, "not_exact");
    assert_ne!(budget.status, "combined");
    assert!(budget
        .issues
        .iter()
        .any(|issue| issue.code == "missing_component"));
}

#[test]
fn sd_without_distribution_never_becomes_an_interval() {
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 3 * a",
            &["a"],
        )],
        vec![input("a", 1.0, &["sa"])],
        vec![sd_component("sa", "sampling", "a", 0.2)],
        Vec::new(),
    );
    let budget = propagate(&built);
    assert!(budget.interval.is_none(), "没声明分布就不能把 σ 当成区间");
    assert!(budget
        .issues
        .iter()
        .any(|issue| issue.code == "no_distribution"));
    let actual = budget.distribution.unwrap().sd.expect("单分量应有 σ");
    assert!((actual - 0.6).abs() < 1e-12, "一阶传播给 {actual}");
}

#[test]
fn declared_distribution_allows_a_sd_interval() {
    let mut component = sd_component("sa", "sampling", "a", 0.2);
    component.distribution = Some(DistributionDecl {
        family: "normal".into(),
        multiplier: 1.96,
        basis: Some("夹具声明的双侧覆盖".into()),
    });
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 3 * a",
            &["a"],
        )],
        vec![input("a", 1.0, &["sa"])],
        vec![component],
        Vec::new(),
    );
    let budget = propagate(&built);
    let interval = budget.interval.expect("声明了分布与覆盖倍数后应有区间");
    assert!(interval.low <= 3.0 - 1.96 * 0.6 && interval.high >= 3.0 + 1.96 * 0.6, "{interval:?}");
}

#[test]
fn qualitative_only_never_invents_a_sigma() {
    let mut component = sd_component("sa", "measurement", "a", 0.0);
    component.uncertainty = None;
    component.qualitative = Some("high".into());
    let mut built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 3 * a",
            &["a"],
        )],
        vec![input("a", 1.0, &["sa"])],
        vec![component],
        Vec::new(),
    );
    built.qualitative_scale = vec!["low".into(), "medium".into(), "high".into()];
    let budget = propagate(&built);
    assert_eq!(budget.qualitative.as_deref(), Some("high"));
    assert!(budget
        .distribution
        .as_ref()
        .and_then(|item| item.sd)
        .is_none(), "定性等级不许编造 σ");
    assert!(budget.interval.is_none());
    assert_eq!(budget.precision_claim, "not_exact");
}

#[test]
fn unidentifiable_term_stays_out_of_the_budget() {
    let mut component = sd_component("sx", "unidentifiable", "a", 0.5);
    component.combinable = Some(false);
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 3 * a",
            &["a"],
        )],
        vec![input("a", 1.0, &["sa", "sx"])],
        vec![sd_component("sa", "measurement", "a", 0.1), component],
        Vec::new(),
    );
    let budget = propagate(&built);
    assert_eq!(budget.unidentifiable, vec!["sx".to_string()]);
    assert!(budget.excluded.iter().any(|term| term.name == "sx"));
    assert_eq!(budget.precision_claim, "not_exact");
    assert_eq!(budget.status, "partial");
}

#[test]
fn non_combinable_ast_keeps_undetermined() {
    // 分母区间跨 0：没有可靠区间规则，点名而不是放宽。
    let mut quantiled = interval_component("ib", "b", -1.0, 1.0);
    quantiled.name = "ib".into();
    let built = request(
        "ub_ratio",
        vec![node(
            "ub_ratio",
            "formula ub_ratio(a: scalar, b: scalar) -> scalar = a / b",
            &["a", "b"],
        )],
        vec![input("a", 1.0, &["ia"]), input("b", 0.5, &["ib"])],
        vec![interval_component("ia", "a", 0.9, 1.1), quantiled],
        Vec::new(),
    );
    let budget = propagate(&built);
    assert_eq!(budget.status, "undetermined", "{:?}", budget.interval);
    assert!(budget
        .issues
        .iter()
        .any(|issue| issue.code == "not_analyzable"));
    assert!(budget.interval.is_none());
}

#[test]
fn unit_mismatch_is_refused() {
    let mut component = sd_component("sa", "measurement", "a", 0.1);
    component.uncertainty = Some(Uncertainty::Sd {
        value: 0.1,
        unit: atlas_core::Unit::from_name("count"),
        n: 10,
        method: "fixture".into(),
    });
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 2 * a",
            &["a"],
        )],
        vec![InputDecl {
            name: "a".into(),
            value: Some(1.0),
            unit: Some("nll".into()),
            components: vec!["sa".into()],
        }],
        vec![component],
        Vec::new(),
    );
    let declared = declare(&built);
    assert_eq!(declared.status, "invalid");
    assert!(declared
        .issues
        .iter()
        .any(|issue| issue.code == "unit_mismatch"));
}

#[test]
fn unit_mismatch_blocks_bounded_claim_in_propagate() {
    // 单位不一致的误差输入不许得到 `bounded` 结论：声明层缺陷必须挡住精确性声明。
    let mut component = sd_component("sa", "measurement", "a", 0.1);
    component.uncertainty = Some(Uncertainty::Sd {
        value: 0.1,
        unit: atlas_core::Unit::from_name("count"),
        n: 10,
        method: "fixture".into(),
    });
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 2 * a",
            &["a"],
        )],
        vec![InputDecl {
            name: "a".into(),
            value: Some(1.0),
            unit: Some("nll".into()),
            components: vec!["sa".into()],
        }],
        vec![component],
        Vec::new(),
    );
    let budget = propagate(&built);
    assert_eq!(budget.precision_claim, "not_exact", "{:?}", budget.issues);
    assert_eq!(budget.status, "partial");
    assert!(budget
        .issues
        .iter()
        .any(|issue| issue.code == "unit_mismatch"));
}

#[test]
fn applies_to_component_unit_is_checked() {
    // 分量只通过 applies_to 作用到输入（input.components 为空）时，单位也要核对：
    // 否则 applies_to 会成为绕过单位检查的口子。
    let mut component = sd_component("sa", "measurement", "a", 0.1);
    component.uncertainty = Some(Uncertainty::Sd {
        value: 0.1,
        unit: atlas_core::Unit::from_name("count"),
        n: 10,
        method: "fixture".into(),
    });
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 2 * a",
            &["a"],
        )],
        vec![InputDecl {
            name: "a".into(),
            value: Some(1.0),
            unit: Some("nll".into()),
            components: vec![],
        }],
        vec![component],
        Vec::new(),
    );
    let declared = declare(&built);
    assert!(
        declared
            .issues
            .iter()
            .any(|issue| issue.code == "unit_mismatch"),
        "applies_to 分量也必须核对单位：{:?}",
        declared.issues
    );
}

#[test]
fn cyclic_derivation_is_refused() {
    let built = request(
        "c1",
        vec![
            node("c1", "formula c1(c2: scalar) -> scalar = c2 + 1", &["c2"]),
            node("c2", "formula c2(c1: scalar) -> scalar = c1 + 1", &["c1"]),
        ],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    );
    let budget = propagate(&built);
    assert_eq!(budget.status, "undetermined");
    assert!(budget.issues.iter().any(|issue| issue.code == "cycle"));
}

#[test]
fn quantiles_need_declared_bounds_keys() {
    let mut component = sd_component("q", "sampling", "a", 0.0);
    component.uncertainty = Some(Uncertainty::Quantiles {
        values: [("p05".to_string(), 0.4), ("p95".to_string(), 0.6)]
            .into_iter()
            .collect(),
        unit: atlas_core::Unit::from_name("scalar"),
        method: "bootstrap".into(),
    });
    component.quantile_bounds = Some(QuantileBounds {
        low: "p05".into(),
        high: "p95".into(),
    });
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 2 * a",
            &["a"],
        )],
        vec![input("a", 1.0, &["q"])],
        vec![component],
        Vec::new(),
    );
    let budget = propagate(&built);
    // 分位数只给区间端点（没声明分布 ⇒ 没有 σ）。
    assert!(budget.interval.is_some());
    assert!(budget.distribution.is_none());
    assert!(budget
        .interval
        .as_ref()
        .map(|item| item.method.contains("declared_quantiles"))
        .unwrap_or(false));

    let mut loose = built.clone();
    loose.components[0].quantile_bounds = None;
    let budget = propagate(&loose);
    assert!(budget
        .issues
        .iter()
        .any(|issue| issue.code == "quantile_bounds_undeclared"));
    assert!(budget.interval.is_none(), "没声明边界键就不自己挑分位");
}

#[test]
fn declare_stage_combines_nothing() {
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 2 * a",
            &["a"],
        )],
        vec![input("a", 1.0, &["sa"])],
        vec![sd_component("sa", "measurement", "a", 0.1)],
        Vec::new(),
    );
    let declared = declare(&built);
    assert_eq!(declared.status, "declared");
    assert!(declared.interval.is_none() && declared.distribution.is_none());
    assert!(!declared.dominant_unknown.is_empty());
}

#[test]
fn explain_does_not_move_any_number() {
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar, b: scalar) -> scalar = a + b",
            &["a", "b"],
        )],
        vec![input("a", 1.0, &["sa"]), input("b", 2.0, &["sb"])],
        vec![
            sd_component("sa", "measurement", "a", 0.3),
            sd_component("sb", "measurement", "b", 0.1),
        ],
        vec![CorrelationDecl {
            left: "a".into(),
            right: "b".into(),
            coefficient: -0.2,
            basis: None,
        }],
    );
    let budget: ErrorBudget = propagate(&built);
    let explanation = explain(&budget);
    assert_eq!(explanation.status, budget.status);
    assert_eq!(explanation.dominant, budget.dominant);
    assert!(explanation
        .items
        .iter()
        .any(|line| line.contains("贡献 a") && line.contains("量级")));
    assert_eq!(budget.dominant, vec!["a".to_string()], "σ 大的那个是主导");
}

#[test]
fn a_formula_defined_in_the_request_gets_both_paths_for_free() {
    // 复用 atlas-formula：新公式只写在请求数据里，区间与敏感度都由 AST 推出。
    let mut built = request(
        "ub_custom",
        vec![node(
            "ub_custom",
            "formula ub_custom(a: scalar) -> scalar = helper(a) * a",
            &["a"],
        )],
        vec![input("a", 2.0, &["sa"])],
        vec![sd_component("sa", "measurement", "a", 0.1)],
        Vec::new(),
    );
    built.formula_sources = vec!["formula helper(x: scalar) -> scalar = sqrt(x)".into()];
    let budget = propagate(&built);
    assert_eq!(budget.value, Some(2.0_f64.sqrt() * 2.0));
    assert!(budget.interval.is_some() || budget.distribution.is_some());
    assert!(budget
        .issues
        .iter()
        .all(|issue| issue.code != "not_analyzable"));
}

#[test]
fn invalid_correlation_is_named_and_not_clamped() {
    let built = request(
        "ub_total",
        vec![node(
            "ub_total",
            "formula ub_total(a: scalar) -> scalar = 2 * a",
            &["a"],
        )],
        vec![input("a", 1.0, &["sa"])],
        vec![sd_component("sa", "measurement", "a", 0.1)],
        vec![CorrelationDecl {
            left: "a".into(),
            right: "sa".into(),
            coefficient: 1.7,
            basis: None,
        }],
    );
    let declared = declare(&built);
    assert!(declared
        .issues
        .iter()
        .any(|issue| issue.code == "invalid_correlation"));
}
