//! Mathematical syntax must work independently of formatting and unit vocabulary.

use atlas_core::Unit;
use atlas_formula::{ArgType, Library, Value};

#[test]
fn subtraction_does_not_require_spaces() {
    for body in ["x-y", "x-1", "x - y", "x- y"] {
        let source = format!("formula difference(x: scalar, y: scalar) -> scalar = {body}");
        let library = Library::from_sources(&[&source]).unwrap();
        let result = library.eval("difference", &[Value::Scalar(7.0), Value::Scalar(2.0)]).unwrap().unwrap();
        let expected = if body == "x-1" { 6.0 } else { 5.0 };
        assert_eq!(result, Value::Scalar(expected), "{body}");
    }
}

#[test]
fn scientific_literals_include_fractional_and_signed_exponents() {
    let library = Library::from_sources(&[
        "formula constants() -> scalar = 1e-3+.5+2E+1",
    ]).unwrap();
    let Value::Scalar(value) = library.eval("constants", &[]).unwrap().unwrap() else { panic!("expected scalar") };
    assert!((value - 20.501).abs() < 1e-12);
}

#[test]
fn malformed_and_unrepresentable_literals_fail_at_compile_time() {
    for literal in ["1e", "1e+", "1e-", "1e309", "1e-999", "1.2.3", "."] {
        let source = format!("formula bad() -> scalar = {literal}");
        let error = Library::from_sources(&[&source]).unwrap_err();
        assert_eq!(error.kind, "syntax", "{literal}: {error}");
    }
}

#[test]
fn quoted_names_allow_hyphens_and_open_units() {
    let library = Library::from_sources(&[
        "formula `scale-up`(`input-value`: `bits/token`) -> `bits/token` = `input-value`*2",
    ]).unwrap();
    let unit = library.return_unit("scale-up", &[ArgType {unit: Unit::from_name("bits/token"), array: false}]).unwrap().unwrap();
    assert_eq!(unit, Unit::from_name("bits/token"));
    assert_eq!(library.eval("scale-up", &[Value::Scalar(3.0)]).unwrap().unwrap(), Value::Scalar(6.0));
}

#[test]
fn quoted_names_allow_unicode_and_doubled_backticks() {
    let library = Library::from_sources(&[
        "formula `示例``公式`(`测量值`: `每秒/次`) -> `每秒/次` = `测量值`",
    ]).unwrap();
    assert_eq!(library.eval("示例`公式", &[Value::Scalar(3.0)]).unwrap().unwrap(), Value::Scalar(3.0));
}

#[test]
fn nonfinite_inputs_never_become_successful_readings() {
    let library = Library::from_sources(&[
        "formula identity(x: scalar) -> scalar = x",
        "formula ignore(x: scalar) -> scalar = 1",
        "formula minimum(x: scalar) -> scalar = min(x, 1)",
        "formula vector(x: scalar[]) -> scalar[] = x",
    ]).unwrap();
    for (name, value) in [
        ("identity", Value::Scalar(f64::NAN)),
        ("ignore", Value::Scalar(f64::INFINITY)),
        ("minimum", Value::Scalar(f64::NAN)),
        ("vector", Value::Vector(vec![1.0, f64::NEG_INFINITY])),
    ] {
        assert_eq!(library.eval(name, &[value]).unwrap().unwrap_err().kind, "value", "{name}");
    }
}
