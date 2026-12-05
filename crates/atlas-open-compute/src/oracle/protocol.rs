//! 协议层：步骤序列、目标集合、计划边、样本求值表与错误报告。
//!
//! 这一层只做「请求 → 报告形状」的装配；算术在 [`super::polynomial`]，研究主体在
//! [`super::study`]。缺失项不折叠：未声明的目标 / 计划照协议报错或照实为空集。

use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::{Map, Value};

use crate::contract::{ComputeRequest, ComputeResult, ComputeStatus};

use super::error::{ErrorKind, OracleError};
use super::limits::Limits;
use super::polynomial::{Edge, Polynomial};
use super::surface::Surface;
use super::SCHEMA;

pub(super) fn sequence(
    raw: &Value,
    operators: &Map<String, Value>,
    limits: &Limits,
) -> Result<Vec<(String, usize)>, OracleError> {
    if operators.is_empty() {
        return Err(OracleError::invalid(
            "oracle studies need named operators and a nonempty step sequence",
        ));
    }
    let steps = raw.as_array().ok_or_else(|| {
        OracleError::invalid("oracle studies need named operators and a nonempty step sequence")
    })?;
    if steps.is_empty() {
        return Err(OracleError::invalid(
            "oracle studies need named operators and a nonempty step sequence",
        ));
    }
    let mut out = Vec::new();
    let mut total = 0usize;
    for step in steps {
        let (name, repeat) = if let Some(name) = step.as_str() {
            (name, 1usize)
        } else if let Some(record) = step.as_object() {
            if record
                .keys()
                .any(|key| key != "operator" && key != "repeat")
            {
                return Err(OracleError::invalid(
                    "steps are operator names or operator/repeat records",
                ));
            }
            let name = record
                .get("operator")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    OracleError::invalid("steps are operator names or operator/repeat records")
                })?;
            let repeat = match record.get("repeat") {
                Some(value) => value.as_u64().ok_or_else(|| {
                    OracleError::invalid("operator repeat must be a positive integer")
                })? as usize,
                None => 1,
            };
            (name, repeat)
        } else {
            return Err(OracleError::invalid(
                "steps are operator names or operator/repeat records",
            ));
        };
        if !operators.contains_key(name) {
            return Err(OracleError::invalid(format!("unknown operator {name:?}")));
        }
        if repeat < 1 {
            return Err(OracleError::invalid(
                "operator repeat must be a positive integer",
            ));
        }
        total = total.saturating_add(repeat);
        out.push((name.to_string(), repeat));
    }
    if total > limits.max_steps {
        return Err(OracleError::budget("max_steps", total, limits.max_steps));
    }
    Ok(out)
}

pub(super) fn targets(raw: Option<&Value>, surface: &Surface) -> Result<Vec<(usize, usize)>, OracleError> {
    let Some(raw) = raw else {
        return Ok((0..surface.points())
            .flat_map(|mask| (0..surface.width).map(move |output| (mask, output)))
            .collect());
    };
    let entries = raw
        .as_array()
        .ok_or_else(|| OracleError::invalid("targets are masks or mask/outputs records"))?;
    let mut wanted = BTreeSet::new();
    for entry in entries {
        if let Some(active) = entry.as_array() {
            let mask = surface.mask(&Value::Array(active.clone()))?;
            for output in 0..surface.width {
                wanted.insert((mask, output));
            }
        } else if let Some(record) = entry.as_object() {
            if record.len() != 2 || !record.contains_key("mask") || !record.contains_key("outputs")
            {
                return Err(OracleError::invalid(
                    "targets are masks or mask/outputs records",
                ));
            }
            let mask = surface.mask(&record["mask"])?;
            let outputs = record["outputs"].as_array().ok_or_else(|| {
                OracleError::invalid("target outputs must be valid readout indices")
            })?;
            if outputs.is_empty()
                || outputs.iter().any(|output| {
                    output
                        .as_u64()
                        .map(|output| output as usize >= surface.width)
                        .unwrap_or(true)
                })
            {
                return Err(OracleError::invalid(
                    "target outputs must be valid readout indices",
                ));
            }
            for output in outputs {
                wanted.insert((mask, output.as_u64().unwrap() as usize));
            }
        } else {
            return Err(OracleError::invalid(
                "targets are masks or mask/outputs records",
            ));
        }
    }
    Ok(wanted.into_iter().collect())
}

pub(super) fn plan(raw: Option<&Value>, surface: &Surface) -> Result<BTreeSet<Edge>, OracleError> {
    let Some(raw) = raw else {
        return Ok(BTreeSet::new());
    };
    let entries = raw
        .as_array()
        .ok_or_else(|| OracleError::invalid("plan entries are masks or mask/outputs records"))?;
    let mut edges = BTreeSet::new();
    for entry in entries {
        if let Some(active) = entry.as_array() {
            let mask = surface.mask(&Value::Array(active.clone()))?;
            for output in 0..surface.width {
                edges.insert(Edge { mask, output });
            }
        } else if let Some(record) = entry.as_object() {
            if record.len() != 2 || !record.contains_key("mask") || !record.contains_key("outputs")
            {
                return Err(OracleError::invalid(
                    "plan entries are masks or mask/outputs records",
                ));
            }
            let mask = surface.mask(&record["mask"])?;
            let outputs = record["outputs"].as_array().ok_or_else(|| {
                OracleError::invalid("plan outputs must be valid readout indices")
            })?;
            for output in outputs {
                let output = output.as_u64().ok_or_else(|| {
                    OracleError::invalid("plan outputs must be valid readout indices")
                })? as usize;
                if output >= surface.width {
                    return Err(OracleError::invalid(
                        "plan outputs must be valid readout indices",
                    ));
                }
                edges.insert(Edge { mask, output });
            }
        } else {
            return Err(OracleError::invalid(
                "plan entries are masks or mask/outputs records",
            ));
        }
    }
    Ok(edges)
}

pub(super) fn initial_table(surface: &Surface) -> Vec<Vec<BigRational>> {
    (0..surface.points())
        .map(|mask| {
            let mut values = vec![BigRational::from_integer(BigInt::from(0)); surface.width];
            for (term, coefficient) in &surface.coefficients {
                if *term & mask == *term {
                    for (value, coefficient) in values.iter_mut().zip(coefficient) {
                        *value += coefficient;
                    }
                }
            }
            values
        })
        .collect()
}

pub(super) fn evaluate_cells(cells: &[Vec<Polynomial>], table: &[Vec<BigRational>]) -> Vec<Vec<BigRational>> {
    cells
        .iter()
        .map(|row| {
            row.iter()
                .map(|poly| {
                    let mut total = BigRational::from_integer(BigInt::from(0));
                    for (monomial, coefficient) in poly {
                        let mut value = coefficient.clone();
                        for edge in monomial {
                            value *= &table[edge.mask][edge.output];
                        }
                        total += value;
                    }
                    total
                })
                .collect()
        })
        .collect()
}

pub(super) fn python_list(strings: &[String]) -> String {
    let rendered = strings
        .iter()
        .map(|value| {
            let escaped = value.replace('\\', "\\\\").replace('\'', "\\'");
            format!("'{escaped}'")
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{rendered}]")
}

pub(super) fn mask_list(surface: &Surface, mask: usize) -> String {
    python_list(
        &surface
            .axes
            .iter()
            .enumerate()
            .filter(|(index, _)| mask & (1usize << index) != 0)
            .map(|(_, axis)| axis.clone())
            .collect::<Vec<_>>(),
    )
}

pub(super) fn error_report(error: &OracleError) -> Value {
    let mut report = Map::new();
    report.insert("schema".to_string(), Value::String(SCHEMA.to_string()));
    match error.kind {
        ErrorKind::Invalid => {
            report.insert("status".to_string(), Value::String("invalid".to_string()));
            report.insert("error".to_string(), Value::String(error.message.clone()));
        }
        ErrorKind::Budget { actual, allowed } => {
            let limit = error
                .message
                .split_whitespace()
                .next()
                .unwrap_or("budget")
                .to_string();
            let mut budget = Map::new();
            budget.insert("limit".to_string(), Value::String(limit));
            budget.insert("actual".to_string(), Value::from(actual));
            budget.insert("allowed".to_string(), Value::from(allowed));
            report.insert(
                "status".to_string(),
                Value::String("budget_exceeded".to_string()),
            );
            report.insert("budget".to_string(), Value::Object(budget));
        }
    }
    Value::Object(report)
}

pub(super) fn failure_result(request: &ComputeRequest, error: OracleError) -> ComputeResult {
    let report = error_report(&error);
    let (status, kind) = match error.kind {
        ErrorKind::Invalid => (ComputeStatus::NeedsInput, "invalid_input"),
        ErrorKind::Budget { .. } => (ComputeStatus::Undetermined, "budget_exceeded"),
    };
    let mut result = request.issue("atlas.structural.oracle", status, kind, error.message);
    result.issues[0]
        .details
        .insert("report".to_string(), report);
    result
}

pub(super) fn support(poly: &Polynomial) -> BTreeSet<Edge> {
    poly.keys()
        .flat_map(|monomial| monomial.iter().copied())
        .collect()
}
