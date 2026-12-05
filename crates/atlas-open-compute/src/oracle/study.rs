//! 研究主体：算子编译、按步迭代、支撑集（最小语言）与见证。
//!
//! 这一层把协议层的请求变成一份 `ready` 报告：先把每个算子编译成多项式模板，
//! 再按步骤序列迭代传播，最后给出支撑集、每个边的消费方与（可选的）见证。

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Map, Value};

use crate::contract::ComputeRequest;

use super::error::OracleError;
use super::limits::Limits;
use super::polynomial::{expression, instantiate, Edge, Polynomial};
use super::protocol::{
    evaluate_cells, initial_table, mask_list, plan, python_list, sequence, support, targets,
};
use super::surface::Surface;
use super::SCHEMA;

pub(super) fn study(request: &ComputeRequest) -> Result<Value, OracleError> {
    let mut limits = Limits::from_value(request.params.get("limits"))?;
    let source = request
        .inputs
        .get("source")
        .ok_or_else(|| OracleError::invalid("oracle studies require a source specimen"))?;
    let operators = request
        .inputs
        .get("operators")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            OracleError::invalid("oracle studies need named operators and a nonempty step sequence")
        })?;
    let steps = request.inputs.get("steps").ok_or_else(|| {
        OracleError::invalid("oracle studies need named operators and a nonempty step sequence")
    })?;
    let surface = Surface::parse(source, &mut limits)?;
    let sequence = sequence(steps, operators, &limits)?;
    let mut compiled: BTreeMap<String, Vec<Polynomial>> = BTreeMap::new();
    for (name, expressions) in operators {
        if name.is_empty() {
            return Err(OracleError::invalid(
                "operators need nonempty names and expression lists",
            ));
        }
        let expressions = expressions.as_array().ok_or_else(|| {
            OracleError::invalid("operators need nonempty names and expression lists")
        })?;
        if expressions.len() != surface.width {
            return Err(OracleError::invalid(
                "each operator must produce the current readout width",
            ));
        }
        let mut templates = Vec::new();
        for raw_expression in expressions {
            templates.push(expression(raw_expression, &surface, &mut limits, 0)?);
        }
        compiled.insert(name.clone(), templates);
    }

    let mut cells = vec![vec![Polynomial::new(); surface.width]; surface.points()];
    for mask in 0..surface.points() {
        for output in 0..surface.width {
            cells[mask][output].insert(
                vec![Edge { mask, output }],
                BigRational::from_integer(BigInt::from(1)),
            );
        }
    }
    let mut trace = Vec::new();
    for (name, repeat) in sequence {
        let templates = &compiled[&name];
        for iteration in 1..=repeat {
            let template_terms: usize = templates.iter().map(|poly| poly.len() + 1).sum();
            limits.spend(surface.points().saturating_mul(template_terms))?;
            let mut next = vec![vec![Polynomial::new(); surface.width]; surface.points()];
            for mask in 0..surface.points() {
                for output in 0..surface.width {
                    next[mask][output] =
                        instantiate(&templates[output], mask, &cells, &mut limits)?;
                }
            }
            cells = next;
            // The term count of the current iterate is a measurement, not a default. The
            // specimen parser rejects an empty coefficient vector, so a parsed surface
            // always has at least one cell to measure; an iterate without a cell breaks
            // that invariant and is reported instead of being read as "0 terms".
            let biggest = cells
                .iter()
                .flat_map(|row| row.iter())
                .map(Polynomial::len)
                .max()
                .ok_or_else(|| {
                    OracleError::invalid("operator study iterate has no cell to measure")
                })?;
            if biggest > limits.max_terms {
                return Err(OracleError::budget("max_terms", biggest, limits.max_terms));
            }
            let mut row = Map::new();
            row.insert("operator".to_string(), Value::String(name.clone()));
            row.insert("iteration".to_string(), Value::from(iteration));
            row.insert("max_terms_per_cell".to_string(), Value::from(biggest));
            trace.push(Value::Object(row));
        }
    }

    let wanted = targets(request.inputs.get("targets"), &surface)?;
    let planned = plan(request.inputs.get("plan"), &surface)?;
    let mut support_consumers: BTreeMap<Edge, Vec<(usize, usize)>> = BTreeMap::new();
    let mut contexts: BTreeMap<(Edge, usize, usize), Vec<Value>> = BTreeMap::new();
    for (mask, output) in &wanted {
        let poly = &cells[*mask][*output];
        for edge in support(poly) {
            support_consumers
                .entry(edge)
                .or_default()
                .push((*mask, *output));
        }
        for (monomial, coefficient) in poly {
            for edge in monomial {
                let mut rest = monomial.clone();
                let position = rest
                    .iter()
                    .position(|candidate| candidate == edge)
                    .ok_or_else(|| OracleError::invalid("polynomial monomial lost an edge"))?;
                rest.remove(position);
                let mut term = Map::new();
                term.insert("monomial_size".to_string(), Value::from(monomial.len()));
                term.insert(
                    "coefficient".to_string(),
                    Value::String(crate::rational::wire(coefficient)),
                );
                term.insert(
                    "partners".to_string(),
                    Value::from(monomial.len().saturating_sub(1)),
                );
                term.insert(
                    "partner_edges".to_string(),
                    Value::Array(
                        rest.iter()
                            .map(|edge| surface.describe(edge.mask, Some(edge.output)))
                            .collect(),
                    ),
                );
                contexts
                    .entry((*edge, *mask, *output))
                    .or_default()
                    .push(Value::Object(term));
            }
        }
    }
    let missing: Vec<Edge> = support_consumers
        .keys()
        .copied()
        .filter(|edge| !planned.contains(edge))
        .collect();
    let mut report = Map::new();
    report.insert("schema".to_string(), Value::String(SCHEMA.to_string()));
    report.insert("status".to_string(), Value::String("ready".to_string()));
    report.insert("semantics".to_string(), Value::String(
        "exact symbolic propagation over original edges; support of fully reduced polynomials is the unique minimal language because corner values are independent".to_string(),
    ));
    report.insert(
        "axes".to_string(),
        Value::Array(surface.axes.iter().cloned().map(Value::String).collect()),
    );
    report.insert("readout_width".to_string(), Value::from(surface.width));
    report.insert("trace".to_string(), Value::Array(trace));
    report.insert(
        "targets".to_string(),
        Value::Array(
            wanted
                .iter()
                .map(|(mask, output)| {
                    let mut row = surface.describe(*mask, None);
                    row.as_object_mut()
                        .unwrap()
                        .insert("output".to_string(), Value::from(*output));
                    row
                })
                .collect(),
        ),
    );
    let minimal = support_consumers
        .iter()
        .map(|(edge, consumers)| {
            let mut row = Map::new();
            row.insert(
                "edge".to_string(),
                surface.describe(edge.mask, Some(edge.output)),
            );
            row.insert(
                "needed_by".to_string(),
                Value::Array(
                    consumers
                        .iter()
                        .map(|(mask, output)| {
                            let mut target = surface.describe(*mask, None);
                            target
                                .as_object_mut()
                                .unwrap()
                                .insert("output".to_string(), Value::from(*output));
                            target
                        })
                        .collect(),
                ),
            );
            let explanation = contexts
                .iter()
                .filter(|((candidate, _, _), _)| candidate == edge)
                .map(|((_, mask, output), terms)| {
                    let mut item = Map::new();
                    let mut target = surface.describe(*mask, None);
                    target
                        .as_object_mut()
                        .unwrap()
                        .insert("output".to_string(), Value::from(*output));
                    item.insert("target".to_string(), target);
                    item.insert("terms".to_string(), Value::Array(terms.clone()));
                    Value::Object(item)
                })
                .collect();
            row.insert("explanation".to_string(), Value::Array(explanation));
            Value::Object(row)
        })
        .collect();
    report.insert("minimal_language".to_string(), Value::Array(minimal));
    report.insert(
        "language_size".to_string(),
        Value::from(support_consumers.len()),
    );

    if request.inputs.contains_key("plan") {
        let mut plan_report = Map::new();
        plan_report.insert("edges".to_string(), Value::from(planned.len()));
        plan_report.insert("decisive".to_string(), Value::Bool(missing.is_empty()));
        plan_report.insert(
            "missing_edges".to_string(),
            Value::Array(
                missing
                    .iter()
                    .map(|edge| surface.describe(edge.mask, Some(edge.output)))
                    .collect(),
            ),
        );
        report.insert("plan".to_string(), Value::Object(plan_report));
    }

    let witness = request
        .inputs
        .get("witness")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if witness && !support_consumers.is_empty() {
        let edge = missing
            .first()
            .copied()
            .or_else(|| support_consumers.keys().next().copied())
            .unwrap();
        let table = initial_table(&surface);
        let epsilon = BigRational::from_integer(BigInt::from(1));
        let mut perturbed = table.clone();
        perturbed[edge.mask][edge.output] += &epsilon;
        let base_eval = evaluate_cells(&cells, &table);
        let alt_eval = evaluate_cells(&cells, &perturbed);
        let mut differences = Vec::new();
        for (mask, output) in &wanted {
            let gap = &alt_eval[*mask][*output] - &base_eval[*mask][*output];
            if gap != BigRational::from_integer(BigInt::from(0)) {
                let mut row = Map::new();
                row.insert(
                    "mask".to_string(),
                    surface.describe(*mask, None)["mask"].clone(),
                );
                row.insert("output".to_string(), Value::from(*output));
                row.insert(
                    "source".to_string(),
                    Value::String(crate::rational::wire(&base_eval[*mask][*output])),
                );
                row.insert(
                    "perturbed".to_string(),
                    Value::String(crate::rational::wire(&alt_eval[*mask][*output])),
                );
                row.insert(
                    "difference".to_string(),
                    Value::String(crate::rational::wire(&gap)),
                );
                differences.push(Value::Object(row));
            }
        }
        let mut counterexample = Map::new();
        counterexample.insert(
            "edge".to_string(),
            surface.describe(edge.mask, Some(edge.output)),
        );
        counterexample.insert(
            "epsilon".to_string(),
            Value::String(crate::rational::wire(&epsilon)),
        );
        counterexample.insert("construction".to_string(), Value::String(
            "one complete model is the measured table; the other agrees on every edge except the perturbed one, so any plan without that edge cannot separate them".to_string(),
        ));
        counterexample.insert(
            "conclusion_differences".to_string(),
            Value::Array(differences.clone()),
        );
        counterexample.insert(
            "decisive_gap".to_string(),
            Value::Bool(!differences.is_empty()),
        );
        let summary = if differences.is_empty() {
            "none".to_string()
        } else {
            differences
                .iter()
                .take(3)
                .map(|difference| {
                    let mask = difference["mask"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect::<Vec<_>>();
                    format!(
                        "at mask {} output {}: {} vs {}",
                        python_list(&mask),
                        difference["output"],
                        difference["source"].as_str().unwrap(),
                        difference["perturbed"].as_str().unwrap()
                    )
                })
                .collect::<Vec<_>>()
                .join("; ")
        };
        let reading = format!(
            "model A is the measured surface; model B is identical everywhere except edge {}/output{}, where it differs by {}. Any measurement plan that does not include that edge reads the two models as the same model, yet their conclusions differ: {}. The gap is exactly coefficient times epsilon, so no cleverness in the analysis can rescue the missing measurement.",
            mask_list(&surface, edge.mask), edge.output, crate::rational::wire(&epsilon), summary,
        );
        counterexample.insert("reading".to_string(), Value::String(reading));
        report.insert("counterexample".to_string(), Value::Object(counterexample));
    }
    Ok(Value::Object(report))
}
