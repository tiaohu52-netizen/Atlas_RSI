use super::*;
use crate::Library;

/// 只在测试源里定义一条新公式：导数零 Rust 改动即可用（阶段 2 验收 #2）。
#[test]
fn derivative_of_a_fresh_formula_needs_no_rust() {
    let source = "formula scale3(x: scalar) -> scalar = 4 * x + 1";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    let ast = &lib.get("scale3").unwrap().formula.body;
    let mut env: BTreeMap<&str, Dual> = BTreeMap::new();
    env.insert("x", Dual::variable(2.0));
    let d = jvp(ast, &env, &lib).unwrap();
    assert_eq!(d.value, 9.0);
    assert_eq!(d.deriv, 4.0);
}

#[test]
fn product_and_exp_rules_are_correct() {
    let source = "formula p(x: scalar) -> scalar = x * exp(x)";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    let ast = &lib.get("p").unwrap().formula.body;
    // d/dx [x·eˣ] at x=0 = e⁰ + 0·e⁰ = 1。
    assert_eq!(partial(ast, "x", 0.0, &BTreeMap::new(), &lib).unwrap(), 1.0);
}

#[test]
fn log_rule_carries_reciprocal_derivative() {
    let source = "formula l(x: scalar) -> scalar = log(x)";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    let ast = &lib.get("l").unwrap().formula.body;
    assert!(
        (partial(ast, "x", 2.0, &BTreeMap::new(), &lib).unwrap() - 0.5).abs() < 1e-12
    );
}

#[test]
fn reductions_report_missing_derivative_capability() {
    let source = "formula s(x: scalar[]) -> scalar = sum(x)";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    let ast = &lib.get("s").unwrap().formula.body;
    let env: BTreeMap<&str, Dual> = BTreeMap::new();
    let err = jvp(ast, &env, &lib).unwrap_err();
    assert!(matches!(err, NotAnalyzable::Kernel(_)), "{err:?}");
}
