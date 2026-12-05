//! The measurements the Rust-side recomputation performs.
//!
//! Every function here is a measurement over one substrate of the F3 calibration standard:
//! the exact derivative of the continuous graph, the value function and the Shapley values
//! of the multilinear specimen, and the minimal measurement language of the oracle. They
//! are the second implementation the gate verdict is recomputed with; the Python gate owns
//! the first.

use std::collections::BTreeSet;

use atlas_open_compute::{ComputeRequest, ComputeStatus};
use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{json, Map, Value};

use super::instrument_dag::{describe_issues, parse_text, zero, Folded, Graph};
use super::instrument_standard::{DagConstruction, MultilinearSpecimen};

/// Build the continuous substrate: the constant plus one weighted term per wired axis.
pub(crate) fn build_dag(
    construction: &DagConstruction,
    override_axis: Option<(&str, &str)>,
) -> Result<(Graph, usize), String> {
    let mut graph = Graph::new();
    let mut accumulator = graph.constant(parse_text(&construction.constant)?);
    for axis in &construction.axes {
        let Some(coefficient) = axis.coefficient.as_deref() else {
            continue;
        };
        let text = match override_axis {
            Some((name, value)) if name == axis.name => value,
            _ => coefficient,
        };
        let weight = graph.constant(parse_text(text)?);
        let symbol = graph.symbol(&axis.name);
        let term = graph.mul(weight, symbol);
        accumulator = graph.add(accumulator, term);
    }
    Ok((graph, accumulator))
}

/// The exact value of a derivative graph, when it has one.
pub(crate) fn constant_of(graph: &Graph, node: usize) -> Result<BigRational, String> {
    let folded = match graph.fold(node)? {
        Folded::Constant(value) => value,
        Folded::Symbolic => {
            return Err(
                "the derivative is not a constant: no exact rational value exists".to_string(),
            )
        }
    };
    let (reduced, output) = graph.folded(node)?;
    let evaluated = reduced.evaluate(output)?;
    if evaluated != folded {
        return Err(format!(
            "the folded derivative {folded} and the kernel evaluation {evaluated} disagree"
        ));
    }
    Ok(evaluated)
}

/// Every axis at least one term mentions.
pub(crate) fn mentioned_axes(specimen: &MultilinearSpecimen) -> BTreeSet<String> {
    specimen
        .terms
        .iter()
        .flat_map(|term| term.axes.iter().cloned())
        .collect()
}

/// The single axis no term mentions.
pub(crate) fn inert_axis(
    specimen: &MultilinearSpecimen,
    mentioned: &BTreeSet<String>,
) -> Result<String, String> {
    let inert: Vec<&String> = specimen
        .axes
        .iter()
        .filter(|axis| !mentioned.contains(*axis))
        .collect();
    match inert.as_slice() {
        [axis] => Ok((*axis).clone()),
        [] => Err(
            "the multilinear construction declares no inert axis: every axis is mentioned by a term"
                .to_string(),
        ),
        _ => Err(format!(
            "the multilinear construction declares {} inert axes: the placebo questions name one",
            inert.len()
        )),
    }
}

/// The first declared axis a term mentions.
pub(crate) fn first_active_axis(
    specimen: &MultilinearSpecimen,
    mentioned: &BTreeSet<String>,
) -> Result<String, String> {
    specimen
        .axes
        .iter()
        .find(|axis| mentioned.contains(*axis))
        .cloned()
        .ok_or_else(|| "the multilinear construction declares no active axis".to_string())
}

/// The value function at a coalition.
pub(crate) fn value(specimen: &MultilinearSpecimen, mask: &BTreeSet<String>) -> Result<BigRational, String> {
    let mut total = zero();
    for term in &specimen.terms {
        if !term.axes.iter().all(|axis| mask.contains(axis)) {
            continue;
        }
        let [coefficient] = term.coefficient.as_slice() else {
            return Err(format!(
                "a term over {:?} does not declare exactly one coefficient",
                term.axes
            ));
        };
        total += parse_text(coefficient)?;
    }
    Ok(total)
}

/// The Shapley value of an axis, by the definition over every coalition.
pub(crate) fn shapley_definition(
    specimen: &MultilinearSpecimen,
    target: &str,
) -> Result<BigRational, String> {
    if specimen.axes.len() > 16 {
        return Err(format!(
            "the multilinear specimen declares {} axes: an exhaustive Shapley recomputation refuses more than 16",
            specimen.axes.len()
        ));
    }
    if !specimen.axes.iter().any(|axis| axis == target) {
        return Err(format!("the specimen declares no axis named {target:?}"));
    }
    let others: Vec<&String> = specimen
        .axes
        .iter()
        .filter(|axis| axis.as_str() != target)
        .collect();
    let count = specimen.axes.len();
    let mut total = zero();
    for subset in 0u32..(1u32 << others.len()) {
        let mut coalition = BTreeSet::new();
        let mut size = 0usize;
        for (position, axis) in others.iter().enumerate() {
            if subset & (1 << position) != 0 {
                coalition.insert((*axis).clone());
                size += 1;
            }
        }
        let weight = factorial(size) * factorial(count - size - 1) / factorial(count);
        let mut with = coalition.clone();
        with.insert(target.to_string());
        total += weight * (value(specimen, &with)? - value(specimen, &coalition)?);
    }
    Ok(total)
}

/// The Shapley value of an axis, by the closed form over the terms that mention it.
pub(crate) fn shapley_closed_form(
    specimen: &MultilinearSpecimen,
    target: &str,
) -> Result<BigRational, String> {
    if !specimen.axes.iter().any(|axis| axis == target) {
        return Err(format!("the specimen declares no axis named {target:?}"));
    }
    let mut total = zero();
    for term in &specimen.terms {
        if !term.axes.iter().any(|axis| axis == target) {
            continue;
        }
        let [coefficient] = term.coefficient.as_slice() else {
            return Err(format!(
                "a term over {:?} does not declare exactly one coefficient",
                term.axes
            ));
        };
        total += parse_text(coefficient)?
            / BigRational::from_integer(BigInt::from(term.axes.len() as u64));
    }
    Ok(total)
}

/// Whether adding an axis to any coalition leaves the value function unchanged.
pub(crate) fn independence_holds(
    specimen: &MultilinearSpecimen,
    axis: &str,
) -> Result<bool, String> {
    if specimen.axes.len() > 16 {
        return Err(format!(
            "the multilinear specimen declares {} axes: an exhaustive independence check refuses more than 16",
            specimen.axes.len()
        ));
    }
    if !specimen.axes.iter().any(|candidate| candidate == axis) {
        return Err(format!("the specimen declares no axis named {axis:?}"));
    }
    let others: Vec<&String> = specimen
        .axes
        .iter()
        .filter(|candidate| candidate.as_str() != axis)
        .collect();
    for subset in 0u32..(1u32 << others.len()) {
        let mut coalition = BTreeSet::new();
        for (position, candidate) in others.iter().enumerate() {
            if subset & (1 << position) != 0 {
                coalition.insert((*candidate).clone());
            }
        }
        let mut with = coalition.clone();
        with.insert(axis.to_string());
        if value(specimen, &with)? != value(specimen, &coalition)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the minimal language of the active question needs an edge of the inert axis.
pub(crate) fn oracle_active_language(
    specimen: &MultilinearSpecimen,
    axis: &str,
    inert: &str,
) -> Result<String, String> {
    let source = serde_json::to_value(specimen)
        .map_err(|error| format!("the specimen is not serializable: {error}"))?;
    let operators = json!({
        "delta": [{
            "sub": [
                {"probe": {"mask": [], "output": 0}},
                {"probe": {"mask": [axis], "output": 0}}
            ]
        }]
    });
    let mut inputs = Map::new();
    inputs.insert("source".to_string(), source);
    inputs.insert("operators".to_string(), operators);
    inputs.insert("steps".to_string(), json!(["delta"]));
    inputs.insert(
        "targets".to_string(),
        json!([{"mask": [], "outputs": [0]}]),
    );
    let request = ComputeRequest {
        id: "atlas.instrument.recompute".to_string(),
        capability: "oracle.study".to_string(),
        inputs,
        params: Map::new(),
        provenance: Map::new(),
    };
    let result = atlas_open_compute::oracle::evaluate(&request);
    if result.status != ComputeStatus::Ready {
        return Err(describe_issues(&result));
    }
    let value = result
        .value
        .ok_or_else(|| "the oracle returned no value".to_string())?;
    let rows = value
        .get("minimal_language")
        .and_then(Value::as_array)
        .ok_or_else(|| "the oracle returned no minimal language".to_string())?;
    let mut present = false;
    for row in rows {
        let mask = row
            .get("edge")
            .and_then(|edge| edge.get("mask"))
            .and_then(Value::as_array)
            .ok_or_else(|| "a minimal language row carries no edge mask".to_string())?;
        for name in mask {
            if name.as_str() == Some(inert) {
                present = true;
            }
        }
    }
    Ok(if present { "present" } else { "absent" }.to_string())
}

/// The factorial of a count, as an exact rational.
pub(crate) fn factorial(count: usize) -> BigRational {
    let mut product = BigInt::from(1u64);
    for factor in 2..=count {
        product *= BigInt::from(factor as u64);
    }
    BigRational::from_integer(product)
}

#[cfg(test)]
mod tests {
    use super::super::instrument_standard::MultilinearTerm;
    use super::*;

    fn specimen(axes: &[&str], terms: &[(&[&str], &str)]) -> MultilinearSpecimen {
        MultilinearSpecimen {
            format: "atlas-multilinear-specimen-v1".to_string(),
            axes: axes.iter().map(|axis| axis.to_string()).collect(),
            terms: terms
                .iter()
                .map(|(term_axes, coefficient)| MultilinearTerm {
                    axes: term_axes.iter().map(|axis| axis.to_string()).collect(),
                    coefficient: vec![coefficient.to_string()],
                })
                .collect(),
            readout: json!({"leaves": []}),
            reference: json!({"active": []}),
        }
    }

    #[test]
    fn the_value_function_sums_the_terms_the_coalition_covers() {
        let surface = specimen(
            &["x", "y", "z"],
            &[(&[], "2"), (&["x"], "1"), (&["y"], "3"), (&["x", "y"], "5")],
        );
        let at = |axes: &[&str]| -> BigRational {
            value(
                &surface,
                &axes.iter().map(|axis| axis.to_string()).collect::<BTreeSet<String>>(),
            )
            .expect("the value function evaluates")
        };
        assert_eq!(at(&[]), parse_text("2").expect("2 is rational"));
        assert_eq!(at(&["x"]), parse_text("3").expect("3 is rational"));
        assert_eq!(at(&["y"]), parse_text("5").expect("5 is rational"));
        assert_eq!(at(&["z"]), parse_text("2").expect("2 is rational"));
        assert_eq!(at(&["x", "y"]), parse_text("11").expect("11 is rational"));
        assert_eq!(at(&["x", "y", "z"]), parse_text("11").expect("11 is rational"));
    }

    #[test]
    fn the_oracle_reading_reports_an_edge_when_the_question_needs_it() {
        let surface = specimen(&["x", "y"], &[(&[], "1"), (&["x"], "1")]);
        assert_eq!(
            oracle_active_language(&surface, "y", "y").expect("the oracle answers"),
            "present"
        );
        assert_eq!(
            oracle_active_language(&surface, "x", "y").expect("the oracle answers"),
            "absent"
        );
    }

    #[test]
    fn the_shapley_definition_agrees_with_the_closed_form() {
        let surface = specimen(
            &["x", "y", "z"],
            &[(&[], "2"), (&["x"], "1"), (&["y"], "3"), (&["x", "y"], "5")],
        );
        for axis in ["x", "y", "z"] {
            assert_eq!(
                shapley_definition(&surface, axis).expect("the definition evaluates"),
                shapley_closed_form(&surface, axis).expect("the closed form evaluates"),
                "{axis}"
            );
        }
    }

    #[test]
    fn independence_fails_for_an_axis_a_term_mentions() {
        let surface = specimen(
            &["x", "y", "z"],
            &[(&[], "2"), (&["x"], "1"), (&["z"], "3")],
        );
        assert!(
            !independence_holds(&surface, "z").expect("the check evaluates"),
            "a term mentions z, so the value function depends on it"
        );
        assert!(
            independence_holds(&surface, "y").expect("the check evaluates"),
            "no term mentions y, so adding it changes nothing"
        );
    }

    #[test]
    fn a_derivative_that_keeps_a_symbol_has_no_constant_value() {
        let mut graph = Graph::new();
        let two = graph.constant(parse_text("2").expect("2 is rational"));
        let x = graph.symbol("x");
        let y = graph.symbol("y");
        let product = graph.mul(x, y);
        let scaled = graph.mul(two, product);
        let (derivative, node) = graph.derivative(scaled, "x");
        assert!(matches!(derivative.fold(node), Ok(Folded::Symbolic)));
        let error = constant_of(&derivative, node).expect_err("no constant value exists");
        assert!(error.contains("not a constant"), "{error}");
    }

    #[test]
    fn a_zero_factor_folds_the_symbol_away() {
        let mut graph = Graph::new();
        let zero_weight = graph.constant(zero());
        let x = graph.symbol("x");
        let term = graph.mul(zero_weight, x);
        let (derivative, node) = graph.derivative(term, "x");
        assert_eq!(
            constant_of(&derivative, node).expect("the derivative is a constant"),
            zero()
        );
    }
}
