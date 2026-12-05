//! 精确有理求值的单元测试：字面量进值、运算闭合、超越点的精确/不可表达分划。

use num_bigint::BigInt;
use num_rational::BigRational;

use super::{eval_exact, parse_number, wire, ExactEnv};
use crate::{parser, Library};

fn rat(n: i64, d: i64) -> BigRational {
    BigRational::new(BigInt::from(n), BigInt::from(d))
}

fn eval(source: &str, env: &ExactEnv) -> Result<BigRational, crate::FormulaError> {
    let lib = Library::from_sources(&["formula dummy(x: scalar) -> scalar = x"]).unwrap();
    let item = parser::parse_items(&format!("formula probe(x: scalar) -> scalar = {source}"))
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let parser::Item::Formula(formula) = item else {
        panic!("probe 应该是一条公式");
    };
    let mut inner = ExactEnv::new();
    inner.insert("x".to_string(), rat(3, 1));
    for (key, value) in env {
        inner.insert(key.clone(), value.clone());
    }
    eval_exact(&formula.body, &inner, &lib)
}

#[test]
fn decimal_literals_enter_as_written_not_as_f64_rounding() {
    assert_eq!(parse_number("0.1").unwrap(), rat(1, 10));
    assert_eq!(parse_number("1e-3").unwrap(), rat(1, 1000));
    assert_eq!(parse_number(".25").unwrap(), rat(1, 4));
    assert_eq!(parse_number("2.").unwrap(), rat(2, 1));
    assert_eq!(parse_number("-3.5e2").unwrap(), rat(-350, 1));
    assert_eq!(parse_number("3/4").unwrap(), rat(3, 4));
    assert_eq!(parse_number("6/8").unwrap(), rat(3, 4));
    assert!(parse_number("1/0").is_err());
    assert!(parse_number("abc").is_err());
    assert!(parse_number("").is_err());
}

#[test]
fn arithmetic_is_exact_where_f64_is_not() {
    // 0.1 + 0.2 在 f64 下是 0.30000000000000004；精确路径就是 3/10。
    assert_eq!(eval("0.1 + 0.2", &ExactEnv::new()).unwrap(), rat(3, 10));
    assert_eq!(eval("1 / 3 * 3", &ExactEnv::new()).unwrap(), rat(1, 1));
    assert_eq!(eval("x * x - 9", &ExactEnv::new()).unwrap(), rat(0, 1));
}

#[test]
fn comparisons_produce_exact_flags() {
    assert_eq!(eval("1 < 2", &ExactEnv::new()).unwrap(), rat(1, 1));
    assert_eq!(eval("2 <= 1", &ExactEnv::new()).unwrap(), rat(0, 1));
    assert_eq!(eval("3 > 2", &ExactEnv::new()).unwrap(), rat(1, 1));
    assert_eq!(eval("1 >= 2", &ExactEnv::new()).unwrap(), rat(0, 1));
    assert_eq!(eval("x == 3", &ExactEnv::new()).unwrap(), rat(1, 1));
    assert_eq!(eval("x != 3", &ExactEnv::new()).unwrap(), rat(0, 1));
}

#[test]
fn sqrt_is_exact_only_on_perfect_squares() {
    assert_eq!(eval("sqrt(9/4)", &ExactEnv::new()).unwrap(), rat(3, 2));
    assert_eq!(eval("sqrt(0)", &ExactEnv::new()).unwrap(), rat(0, 1));
    let error = eval("sqrt(2)", &ExactEnv::new()).unwrap_err();
    assert_eq!(error.kind, "exact_inexact");
    let error = eval("sqrt(-1)", &ExactEnv::new()).unwrap_err();
    assert_eq!(error.kind, "value");
}

#[test]
fn power_is_exact_only_for_integer_exponents() {
    assert_eq!(eval("pow(2, 10)", &ExactEnv::new()).unwrap(), rat(1024, 1));
    assert_eq!(eval("pow(2, -2)", &ExactEnv::new()).unwrap(), rat(1, 4));
    assert_eq!(eval("pow(0, 0)", &ExactEnv::new()).unwrap(), rat(1, 1));
    let error = eval("pow(2, 0.5)", &ExactEnv::new()).unwrap_err();
    assert_eq!(error.kind, "exact_inexact");
    let error = eval("pow(0, -1)", &ExactEnv::new()).unwrap_err();
    assert_eq!(error.kind, "value");
}

#[test]
fn transcendentals_have_exactly_their_rational_points() {
    assert_eq!(eval("exp(0)", &ExactEnv::new()).unwrap(), rat(1, 1));
    assert_eq!(eval("log(1)", &ExactEnv::new()).unwrap(), rat(0, 1));
    assert_eq!(eval("log1p(0)", &ExactEnv::new()).unwrap(), rat(0, 1));
    assert_eq!(eval("sin(0)", &ExactEnv::new()).unwrap(), rat(0, 1));
    assert_eq!(eval("cos(0)", &ExactEnv::new()).unwrap(), rat(1, 1));
    assert_eq!(eval("exp(0.5)", &ExactEnv::new()).unwrap_err().kind, "exact_inexact");
    assert_eq!(eval("log(2)", &ExactEnv::new()).unwrap_err().kind, "exact_inexact");
}

#[test]
fn division_by_zero_is_a_value_error() {
    assert_eq!(eval("1 / 0", &ExactEnv::new()).unwrap_err().kind, "value");
}

#[test]
fn library_formulas_inline_exactly() {
    let lib = Library::from_sources(&[
        "formula square(x: scalar) -> scalar = x * x",
        "formula quad(x: scalar) -> scalar = square(x) + square(x)",
        "formula probe(x: scalar) -> scalar = quad(x)",
    ])
    .unwrap();
    let body = &lib.get("probe").unwrap().formula.body;
    let mut env = ExactEnv::new();
    env.insert("x".to_string(), rat(1, 2));
    // quad(1/2) = (1/4) + (1/4) = 1/2。
    assert_eq!(eval_exact(body, &env, &lib).unwrap(), rat(1, 2));
}

#[test]
fn arrays_and_elementwise_multiplication_are_named_unsupported() {
    assert_eq!(
        eval("x .* x", &ExactEnv::new()).unwrap_err().kind,
        "exact_unsupported"
    );
    assert_eq!(
        eval("sum(x)", &ExactEnv::new()).unwrap_err().kind,
        "exact_unsupported"
    );
}

#[test]
fn let_bindings_shadow_exactly() {
    assert_eq!(eval("let y = 1/4 in y + y", &ExactEnv::new()).unwrap(), rat(1, 2));
    let mut env = ExactEnv::new();
    env.insert("x".to_string(), rat(5, 1));
    assert_eq!(eval("let x = 2 in x", &env).unwrap(), rat(2, 1));
}

#[test]
fn wire_format_roundtrips_through_parse() {
    for (n, d) in [(3, 4), (7, 1), (-2, 5), (0, 1)] {
        let value = rat(n, d);
        assert_eq!(parse_number(&wire(&value)).unwrap(), value);
    }
}
