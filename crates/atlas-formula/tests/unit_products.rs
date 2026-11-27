//! Regression coverage for products in formula signatures and slice dot products.

use atlas_core::Unit;
use atlas_formula::{library, ArgType, Library, Value};

fn arg(unit: &str, array: bool) -> ArgType {
    ArgType {
        unit: Unit::from_name(unit),
        array,
    }
}

#[test]
fn slice_dot_returns_the_squared_unit_for_equal_unit_vectors() {
    let lib = library();
    assert_eq!(
        lib.return_unit("slice_dot", &[arg("count", true), arg("count", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count^2")
    );
    assert_eq!(
        lib.eval(
            "slice_dot",
            &[Value::Vector(vec![1.0, 2.0]), Value::Vector(vec![3.0, 4.0])]
        )
        .unwrap()
        .unwrap(),
        Value::Scalar(11.0)
    );
}

#[test]
fn slice_dot_returns_the_product_of_distinct_units_in_either_order() {
    let lib = library();
    for (left, right) in [("count", "seconds"), ("seconds", "count")] {
        assert_eq!(
            lib.return_unit("slice_dot", &[arg(left, true), arg(right, true)])
                .unwrap()
                .unwrap(),
            Unit::from_name("count*seconds"),
            "{left} dot {right}"
        );
    }
}

#[test]
fn slice_dot_keeps_dimensionless_results_and_rejects_non_vectors() {
    let lib = library();
    assert_eq!(
        lib.return_unit("slice_dot", &[arg("scalar", true), arg("scalar", true)])
            .unwrap()
            .unwrap(),
        Unit::Scalar
    );
    assert!(lib
        .return_unit("slice_dot", &[arg("scalar", true), arg("scalar", false)])
        .unwrap()
        .is_err());
    let error = lib
        .eval(
            "slice_dot",
            &[Value::Vector(vec![1.0, 2.0]), Value::Vector(vec![3.0])],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value");
}

#[test]
fn slice_dot_preserves_open_unit_names_in_products() {
    let lib = library();
    assert_eq!(
        lib.return_unit(
            "slice_dot",
            &[arg("sensor:events", true), arg("sensor:events", true)]
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("sensor:events^2")
    );
    assert_eq!(
        lib.return_unit(
            "slice_dot",
            &[arg("sensor:events", true), arg("tick@device", true)]
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("sensor:events*tick@device")
    );
}

#[test]
fn product_signature_instantiates_for_independent_unit_parameters() {
    // In a type, `u*v` is a unit expression: this signature does not require
    // the two operands to have the same unit.
    let lib = Library::from_sources(&["formula product<u,v>(x: u[], y: v[]) -> u*v = dot(x, y)"])
        .expect("unit products must be expressible in formula signatures");
    for (left, right, result) in [
        ("count", "count", "count^2"),
        ("count", "seconds", "count*seconds"),
        ("seconds", "count", "count*seconds"),
        ("scalar", "count", "count"),
        ("scalar", "scalar", "scalar"),
    ] {
        assert_eq!(
            lib.return_unit("product", &[arg(left, true), arg(right, true)])
                .unwrap()
                .unwrap(),
            Unit::from_name(result),
            "{left} dot {right}"
        );
    }
}

#[test]
fn product_return_type_composes_through_another_formula() {
    let lib = Library::from_sources(&[
        "formula product<u,v>(x: u[], y: v[]) -> u*v = dot(x, y)",
        "formula twice_product<u,v>(x: u[], y: v[]) -> u*v = product(x, y) * 2",
    ])
    .expect("the caller must see the instantiated product signature");
    assert_eq!(
        lib.return_unit("twice_product", &[arg("count", true), arg("seconds", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count*seconds")
    );
    assert_eq!(
        lib.eval(
            "twice_product",
            &[Value::Vector(vec![1.0, 2.0]), Value::Vector(vec![3.0, 4.0])]
        )
        .unwrap()
        .unwrap(),
        Value::Scalar(22.0)
    );
}

#[test]
fn product_signature_rejects_a_return_unit_that_disagrees_with_the_body() {
    let error = Library::from_sources(&[
        "formula wrong(x: count[], y: seconds[]) -> count*count = dot(x, y)",
    ])
    .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
}

#[test]
fn repeated_unit_parameter_still_requires_equal_units() {
    let lib =
        Library::from_sources(&["formula same_product<u>(x: u[], y: u[]) -> u*u = dot(x, y)"])
            .expect("a squared unit is a product of the same unit variable");
    assert_eq!(
        lib.return_unit("same_product", &[arg("count", true), arg("count", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count^2")
    );
    let error = lib
        .return_unit("same_product", &[arg("count", true), arg("seconds", true)])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit");
}

#[test]
fn repeated_unit_parameter_does_not_erase_dimensionless_semantics() {
    let lib =
        Library::from_sources(&["formula same_product<u>(x: u[], y: u[]) -> u*u = dot(x, y)"])
            .expect("a squared unit is a product of the same unit variable");
    assert_eq!(
        lib.return_unit("same_product", &[arg("ratio", true), arg("ratio", true)])
            .unwrap()
            .unwrap(),
        Unit::Scalar
    );
    let error = lib
        .return_unit("same_product", &[arg("ratio", true), arg("share", true)])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit");
}

#[test]
fn existing_same_unit_signature_rejects_different_dimensionless_labels() {
    // The repeated `u` requires the same unit, even when both units happen to
    // be dimensionless. The two sides of a subtraction are not interchangeable.
    let lib = library();
    assert!(lib
        .return_unit("slice_diff", &[arg("ratio", true), arg("ratio", true)])
        .unwrap()
        .is_ok());
    let error = lib
        .return_unit("slice_diff", &[arg("ratio", true), arg("share", true)])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit");
}

#[test]
fn existing_identity_signature_preserves_dimensionless_unit_labels() {
    let lib = library();
    assert_eq!(
        lib.return_unit("slice_diff", &[arg("ratio", true), arg("ratio", true)])
            .unwrap()
            .unwrap(),
        Unit::Ratio
    );
}

#[test]
fn named_dimensionless_units_do_not_accept_a_different_semantic_label() {
    let lib = Library::from_sources(&["formula use_ratio(x: ratio) -> ratio = x"]).unwrap();
    assert!(lib
        .return_unit("use_ratio", &[arg("ratio", false)])
        .unwrap()
        .is_ok());
    assert!(lib
        .return_unit("use_ratio", &[arg("share", false)])
        .unwrap()
        .is_err());
    assert!(lib
        .return_unit("use_ratio", &[arg("scalar", false)])
        .unwrap()
        .is_err());
}

#[test]
fn inferred_products_remain_composable_as_inputs_to_other_functions() {
    let lib =
        Library::from_sources(&["formula product<u,v>(x: u[], y: v[]) -> u*v = dot(x,y)"]).unwrap();
    let first = lib
        .return_unit("product", &[arg("count", true), arg("seconds", true)])
        .unwrap()
        .unwrap();
    let next = lib
        .return_unit(
            "product",
            &[
                ArgType {
                    unit: first,
                    array: true,
                },
                arg("count", true),
            ],
        )
        .unwrap()
        .unwrap();
    assert_eq!(next, Unit::from_name("count^2*seconds"));
}

#[test]
fn an_explicit_compound_type_matches_the_equivalent_computed_unit() {
    let lib =
        Library::from_sources(&["formula identity_product(x: count*seconds) -> count*seconds = x"])
            .unwrap();
    assert!(lib
        .return_unit("identity_product", &[arg("count*seconds", false)])
        .unwrap()
        .is_ok());
}

#[test]
fn named_unit_semantics_are_checked_across_formula_calls() {
    let error = Library::from_sources(&[
        "formula use_ratio(x: ratio) -> ratio = x",
        "formula wrong(x: share) -> ratio = use_ratio(x)",
    ])
    .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
}

#[test]
fn shared_type_parameters_remain_strict_through_formula_calls() {
    let error = Library::from_sources(&[
        "formula same<u>(x: u, y: u) -> u = x",
        "formula wrong(x: ratio, y: share) -> ratio = same(x, y)",
    ])
    .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
}

#[test]
fn inferred_constraints_propagate_through_multiple_formula_layers() {
    let lib = Library::from_sources(&[
        "formula base<u>(x: u, y: count) -> u = x + y",
        "formula middle<u>(x: u, y: count) -> u = base(x, y)",
        "formula outer<u>(x: u, y: count) -> u = middle(x, y)",
    ])
    .unwrap();
    for name in ["base", "middle", "outer"] {
        assert!(
            lib.return_unit(name, &[arg("count", false), arg("count", false)])
                .unwrap()
                .is_ok(),
            "{name} must accept count"
        );
        assert!(
            lib.return_unit(name, &[arg("ratio", false), arg("count", false)])
                .unwrap()
                .is_err(),
            "{name} lost the constraint from base"
        );
    }
}

#[test]
fn recursive_formula_definitions_are_rejected_before_execution() {
    for sources in [
        vec!["formula loop(x: scalar) -> scalar = loop(x)"],
        vec![
            "formula first(x: scalar) -> scalar = second(x)",
            "formula second(x: scalar) -> scalar = first(x)",
        ],
    ] {
        let error = Library::from_sources(&sources).unwrap_err();
        assert_eq!(error.kind, "syntax", "{error}");
    }
}

#[test]
fn a_long_acyclic_formula_chain_is_not_rejected_by_a_fixed_depth_limit() {
    let mut sources = vec!["formula f0(x: scalar) -> scalar = x".to_string()];
    for index in 1..=80 {
        sources.push(format!(
            "formula f{index}(x: scalar) -> scalar = f{}(x)",
            index - 1
        ));
    }
    let refs: Vec<&str> = sources.iter().map(String::as_str).collect();
    let lib = Library::from_sources(&refs).unwrap();
    assert_eq!(
        lib.eval("f80", &[Value::Scalar(2.0)]).unwrap().unwrap(),
        Value::Scalar(2.0)
    );
}

#[test]
fn long_unit_constraint_chains_resolve_to_their_actual_unit() {
    use atlas_formula::check::{normalize, unify, Inferred, Subst};
    use atlas_formula::UnitExpr;

    let make = |dim| Inferred {
        dim,
        rank: atlas_formula::Rank::Scalar,
        unit: None,
        axes: Vec::new(),
    };
    let mut bindings = Subst::default();
    for index in 0..80 {
        unify(
            &make(UnitExpr::var(&format!("u{index}"))),
            &make(UnitExpr::var(&format!("u{}", index + 1))),
            &mut bindings,
            "chain",
        )
        .unwrap();
    }
    unify(
        &make(UnitExpr::var("u80")),
        &make(UnitExpr::of(&Unit::Count)),
        &mut bindings,
        "chain",
    )
    .unwrap();
    assert_eq!(
        normalize(&UnitExpr::var("u0"), &bindings),
        UnitExpr::of(&Unit::Count)
    );
}

#[test]
fn direct_evaluation_respects_parameter_shape_even_if_body_ignores_it() {
    let lib = Library::from_sources(&["formula sample(x: scalar[]) -> scalar = 1"]).unwrap();
    let error = lib
        .eval("sample", &[Value::Scalar(2.0)])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value", "{error}");
}

#[test]
fn duplicate_parameter_names_cannot_silently_overwrite_an_argument() {
    let error = Library::from_sources(&["formula duplicate(x: scalar, x: scalar) -> scalar = x"])
        .unwrap_err();
    assert_eq!(error.kind, "syntax", "{error}");
}

#[test]
fn formula_names_cannot_shadow_mathematical_primitives() {
    let error = Library::from_sources(&["formula sum(x: scalar) -> scalar = x"]).unwrap_err();
    assert_eq!(error.kind, "syntax", "{error}");
}

#[test]
fn a_literal_cannot_supply_a_vector_parameter() {
    let error = Library::from_sources(&[
        "formula total(x: count[]) -> count = sum(x)",
        "formula bad() -> count = total(1)",
    ])
    .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
}

#[test]
fn bare_vector_multiplication_is_rejected_during_compilation() {
    let error =
        Library::from_sources(&["formula bad(x: scalar[], y: scalar[]) -> scalar[] = x * y"])
            .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
}

#[test]
fn scalar_minimum_can_infer_a_unit_from_either_operand() {
    let lib = Library::from_sources(&["formula lower<u>(x: u) -> u = min(0, x)"]).unwrap();
    assert_eq!(
        lib.return_unit("lower", &[arg("count", false)])
            .unwrap()
            .unwrap(),
        Unit::Count
    );
}

#[test]
fn scalar_minimum_does_not_accept_vectors_at_compile_time() {
    let error =
        Library::from_sources(&["formula bad(x: count[]) -> count[] = min(x, x)"]).unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
}

#[test]
fn unit_product_and_quotient_cancel_across_computations() {
    let lib = Library::from_sources(&[
        "formula product<u,v>(x: u[], y: v[]) -> u*v = dot(x,y)",
        "formula divide<u,v>(x: u, y: v) -> u/v = x/y",
    ])
    .unwrap();
    let product = lib
        .return_unit("product", &[arg("count", true), arg("seconds", true)])
        .unwrap()
        .unwrap();
    let cancelled = lib
        .return_unit(
            "divide",
            &[
                ArgType {
                    unit: product,
                    array: false,
                },
                arg("seconds", false),
            ],
        )
        .unwrap()
        .unwrap();
    assert_eq!(cancelled, Unit::from_name("count"));
}

#[test]
fn unit_constraints_solve_for_a_product_with_known_dimensions() {
    let lib = Library::from_sources(&[
        "formula solve_unit<u>(x: u, scale: count, target: seconds) -> seconds = x * scale + target",
    ]).unwrap();
    assert_eq!(
        lib.return_unit("solve_unit", &[
            arg("count^-1*seconds", false), arg("count", false), arg("seconds", false),
        ]).unwrap().unwrap(),
        Unit::from_name("seconds")
    );
    assert!(lib.return_unit("solve_unit", &[
        arg("count", false), arg("count", false), arg("seconds", false),
    ]).unwrap().is_err());
}

#[test]
fn unit_constraints_solve_exact_integer_powers() {
    let lib = Library::from_sources(&[
        "formula normalized_square<u>(x: u, y: count) -> scalar = (x * x) / (y * y)",
    ]).unwrap();
    assert!(lib.return_unit("normalized_square", &[arg("count", false), arg("count", false)])
        .unwrap().is_ok());
    assert!(lib.return_unit("normalized_square", &[arg("seconds", false), arg("count", false)])
        .unwrap().is_err());
}

#[test]
fn unit_constraints_preserve_relations_between_multiple_unknown_units() {
    let lib = Library::from_sources(&[
        "formula relation<u,v>(x: u, y: v, target: seconds) -> seconds = x * y + target",
    ]).unwrap();
    assert!(lib.return_unit("relation", &[
        arg("count", false), arg("count^-1*seconds", false), arg("seconds", false),
    ]).unwrap().is_ok());
    assert!(lib.return_unit("relation", &[
        arg("count", false), arg("seconds", false), arg("seconds", false),
    ]).unwrap().is_err());
}

#[test]
fn square_roots_preserve_fractional_units_instead_of_rejecting_them() {
    let lib = Library::from_sources(&[
        "formula root<u>(x: u) -> sqrt(u) = sqrt(x)",
        "formula product<u,v>(x: u[], y: v[]) -> u*v = dot(x,y)",
    ]).unwrap();
    let half = lib.return_unit("root", &[arg("count", false)]).unwrap().unwrap();
    assert_eq!(half, Unit::from_name("count^(1/2)"));
    assert_eq!(lib.eval("root", &[Value::Scalar(9.0)]).unwrap().unwrap(), Value::Scalar(3.0));
    let product = lib.return_unit("product", &[
        ArgType { unit: half.clone(), array: true }, ArgType { unit: half, array: true },
    ]).unwrap().unwrap();
    assert_eq!(product, Unit::Count);
}

#[test]
fn unit_equations_can_solve_for_fractional_dimensions() {
    let lib = Library::from_sources(&["formula square<u>(x: u) -> count = x * x"]).unwrap();
    assert_eq!(lib.return_unit("square", &[arg("count^(1/2)", false)]).unwrap().unwrap(), Unit::Count);
    assert!(lib.return_unit("square", &[arg("count", false)]).unwrap().is_err());
}

#[test]
fn equivalent_compound_units_are_not_dependent_on_factor_order() {
    let lib = Library::from_sources(&[
        "formula same_product<u>(x: u[], y: u[]) -> u*u = dot(x,y)",
    ]).unwrap();
    assert_eq!(lib.return_unit("same_product", &[
        arg("count*seconds", true), arg("seconds*count", true),
    ]).unwrap().unwrap(), Unit::from_name("count^2*seconds^2"));
}

#[test]
fn unit_equivalence_preserves_dimensionless_semantic_labels() {
    use atlas_formula::equivalent_units;
    let unit = Unit::from_name;
    assert!(equivalent_units(&unit("ratio*count"), &unit("count*ratio")));
    assert!(!equivalent_units(&unit("count*ratio"), &unit("count*share")));
    assert!(!equivalent_units(&unit("count*ratio"), &unit("count")));
    assert!(!equivalent_units(&unit("ratio"), &unit("share")));
}

#[test]
fn large_unit_exponents_and_open_names_are_preserved() {
    let lib = library();
    let result = lib
        .return_unit(
            "slice_dot",
            &[arg("count^2147483648", true), arg("count^2147483648", true)],
        )
        .unwrap()
        .unwrap();
    assert_eq!(result, Unit::from_name("count^4294967296"));
    let result = lib
        .return_unit("slice_dot", &[arg("?sensor", true), arg("?sensor", true)])
        .unwrap()
        .unwrap();
    assert_eq!(result, Unit::from_name("?sensor^2"));
    let result = lib
        .return_unit(
            "slice_dot",
            &[arg(r"sensor\*events", true), arg(r"sensor\*events", true)],
        )
        .unwrap()
        .unwrap();
    assert_eq!(result, Unit::from_name(r"sensor\*events^2"));
}
