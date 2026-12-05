//! The Rust-side recomputation of the standing instrument gate.
//!
//! The gate itself runs in Python, which owns the specimen constructors and the exact
//! rational arithmetic the readings need. This module recomputes the same verdict from
//! the same construction spec with a second implementation: the truth is derived from
//! the spec, the readings are measured by this workspace's own kernels, and a reading
//! must agree with the truth it was measured against. A verdict therefore exists only
//! when two independent implementations agree on it.

use std::collections::{BTreeMap, BTreeSet};

use atlas_open_compute::wire_rational;
use num_rational::BigRational;

use super::instrument_dag::{parse_text, zero, Graph};
use super::instrument_measure::{
    build_dag, constant_of, first_active_axis, independence_holds, inert_axis, mentioned_axes,
    oracle_active_language, shapley_closed_form, shapley_definition, value,
};
use super::instrument_standard::{
    CalibrationStandard, DagAxis, ExpectedReading, MultilinearSpecimen,
};

/// One recomputed reading: an exact rational or a named fact.
#[derive(Debug, Clone, PartialEq)]
pub enum Reading {
    /// An exact rational measurement.
    Rational(BigRational),
    /// A named structural fact.
    Fact(String),
}

impl Reading {
    /// The reading as the text the verdict reports.
    pub fn text(&self) -> String {
        match self {
            Reading::Rational(value) => wire_rational(value),
            Reading::Fact(name) => name.clone(),
        }
    }
}

/// One placebo reading of the recomputed verdict.
#[derive(Debug, Clone, PartialEq)]
pub struct PlaceboRow {
    /// The locked question the row answers.
    pub question: String,
    /// What the Rust instrument read.
    pub observed: String,
    /// Whether the reading is exactly zero.
    pub exactly_zero: bool,
}

/// The recomputed verdict of the standing instrument gate.
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    /// `pass` or `fail`.
    pub status: String,
    /// Every reason the verdict is not a pass; empty on a pass.
    pub violations: Vec<String>,
    /// The readings the Rust instruments produced, keyed by locked question.
    pub readings: BTreeMap<String, String>,
    /// The truth the construction spec implies, keyed by locked question.
    pub recomputed_truth: BTreeMap<String, String>,
    /// The placebo readings, one row per locked placebo question.
    pub placebo: Vec<PlaceboRow>,
    /// The virtuality kind every classified axis was read as.
    pub classifications: BTreeMap<String, String>,
}

/// One measurement a locked question names.
#[derive(Debug, Clone, PartialEq)]
enum Measurement {
    /// The exact derivative of the continuous substrate with respect to an axis.
    DagDerivative { axis: String },
    /// Whether the continuous substrate structurally depends on an axis.
    DagSupport { axis: String },
    /// The exact derivative after the axis weight is replaced by the declared probe.
    DagWeightProbe { axis: String },
    /// Whether the minimal language of the active question needs an inert edge.
    OracleActiveLanguage,
    /// The effect of the inert axis on the multilinear value function.
    OraclePlaceboEffect,
    /// The Shapley value of one axis.
    Shapley { axis: String },
    /// The sum of the Shapley values, against the efficiency identity.
    ShapleyEfficiency,
}

/// Everything the readings and the truth are derived from.
struct Context<'a> {
    standard: &'a CalibrationStandard,
    dag: Graph,
    dag_output: usize,
    specimen: &'a MultilinearSpecimen,
    inert: Option<String>,
    active: Option<String>,
}

/// Recompute the standing instrument gate verdict from the standard's construction.
pub fn recompute(standard: &CalibrationStandard) -> Verdict {
    let mut violations = Vec::new();
    let digest = standard.recomputed_truth_digest();
    if digest != standard.truth_digest {
        violations.push(format!(
            "the digest carried by the standard does not name the truth it carries: recomputed {digest}, carried {}",
            standard.truth_digest
        ));
    }
    let specimen = &standard.construction.multilinear;
    let mentioned = mentioned_axes(specimen);
    let inert = match inert_axis(specimen, &mentioned) {
        Ok(axis) => Some(axis),
        Err(message) => {
            violations.push(message);
            None
        }
    };
    let active = match first_active_axis(specimen, &mentioned) {
        Ok(axis) => Some(axis),
        Err(message) => {
            violations.push(message);
            None
        }
    };
    let (dag, dag_output) = match build_dag(&standard.construction.continuous_dag, None) {
        Ok(built) => built,
        Err(message) => {
            violations.push(message);
            return verdict(violations, BTreeMap::new(), BTreeMap::new(), Vec::new(), BTreeMap::new());
        }
    };
    let context = Context {
        standard,
        dag,
        dag_output,
        specimen,
        inert,
        active,
    };

    let mut readings = BTreeMap::new();
    let mut recomputed_truth = BTreeMap::new();
    let mut placebo = Vec::new();
    let placebo_questions: BTreeSet<&str> = standard
        .truth
        .placebo_questions
        .iter()
        .map(String::as_str)
        .collect();

    for (question, expected) in &standard.truth.readings {
        let measurement = match resolve(
            question,
            &standard.construction.continuous_dag.axes,
            &specimen.axes,
        ) {
            Ok(measurement) => measurement,
            Err(message) => {
                violations.push(format!("{question}: {message}"));
                continue;
            }
        };
        let reading = match context.read(&measurement) {
            Ok(reading) => reading,
            Err(message) => {
                violations.push(format!("{question}: {message}"));
                continue;
            }
        };
        let derived = match context.derive(&measurement) {
            Ok(derived) => derived,
            Err(message) => {
                violations.push(format!("{question}: {message}"));
                continue;
            }
        };
        if reading != derived {
            violations.push(format!(
                "{question}: the instrument read {} and the construction implies {}",
                reading.text(),
                derived.text()
            ));
        }
        if let Err(message) = agrees(expected, &reading) {
            violations.push(format!("{question}: {message}"));
        }
        if let Err(message) = agrees(expected, &derived) {
            violations.push(format!(
                "{question}: the truth the construction implies is not the locked truth: {message}"
            ));
        }
        let observed = reading.text();
        readings.insert(question.clone(), observed.clone());
        recomputed_truth.insert(question.clone(), derived.text());
        if placebo_questions.contains(question.as_str()) {
            let exactly_zero = matches!(&reading, Reading::Rational(value) if *value == zero());
            if !exactly_zero {
                violations.push(format!(
                    "{question}: a placebo reading must be exactly zero, observed {observed}"
                ));
            }
            placebo.push(PlaceboRow {
                question: question.clone(),
                observed,
                exactly_zero,
            });
        }
    }
    for question in &standard.truth.placebo_questions {
        if !standard.truth.readings.contains_key(question) {
            violations.push(format!(
                "the standard names the placebo question {question:?}, which its locked truth does not define"
            ));
        }
    }

    let mut classifications = BTreeMap::new();
    let mut derived_classifications = BTreeMap::new();
    for axis in &standard.construction.continuous_dag.axes {
        if axis.role != "placebo" {
            continue;
        }
        let in_support = context.dag.support(context.dag_output).contains(&axis.name);
        let read_kind = if !in_support {
            "structural_zero".to_string()
        } else {
            match context.probe_derivative(&axis.name) {
                Ok(value) if value != zero() => "weight_zero".to_string(),
                Ok(_) => "structural_zero".to_string(),
                Err(message) => {
                    violations.push(format!("classification of {}: {message}", axis.name));
                    continue;
                }
            }
        };
        classifications.insert(axis.name.clone(), read_kind);
        let derived_kind = match axis.coefficient.as_deref() {
            None => "structural_zero".to_string(),
            Some(_) => match parse_text(&standard.construction.continuous_dag.weight_probe) {
                Ok(probe) if probe != zero() => "weight_zero".to_string(),
                Ok(_) => {
                    violations.push(format!(
                        "classification of {}: the declared weight probe is zero, so the construction cannot decide a weight-level zero",
                        axis.name
                    ));
                    continue;
                }
                Err(message) => {
                    violations.push(format!("classification of {}: {message}", axis.name));
                    continue;
                }
            },
        };
        derived_classifications.insert(axis.name.clone(), derived_kind);
    }
    for (axis, derived) in &derived_classifications {
        if let Some(read) = classifications.get(axis) {
            if read != derived {
                violations.push(format!(
                    "classification of {axis}: the instrument read {read:?} and the construction implies {derived:?}"
                ));
            }
        }
        match standard.truth.classifications.get(axis) {
            Some(carried) if carried == derived => {}
            Some(carried) => violations.push(format!(
                "classification of {axis}: the locked truth expects {carried:?} and the construction implies {derived:?}"
            )),
            None => violations.push(format!(
                "classification of {axis}: the locked truth classifies no such axis"
            )),
        }
    }
    for axis in standard.truth.classifications.keys() {
        if !derived_classifications.contains_key(axis) {
            violations.push(format!(
                "the locked truth classifies {axis:?}, which the continuous construction does not declare as a placebo axis"
            ));
        }
    }

    verdict(
        violations,
        readings,
        recomputed_truth,
        placebo,
        classifications,
    )
}

/// Assemble a verdict from its parts.
fn verdict(
    violations: Vec<String>,
    readings: BTreeMap<String, String>,
    recomputed_truth: BTreeMap<String, String>,
    placebo: Vec<PlaceboRow>,
    classifications: BTreeMap<String, String>,
) -> Verdict {
    Verdict {
        status: if violations.is_empty() {
            "pass".to_string()
        } else {
            "fail".to_string()
        },
        violations,
        readings,
        recomputed_truth,
        placebo,
        classifications,
    }
}

impl Context<'_> {
    fn axis(&self, name: &str) -> Result<&DagAxis, String> {
        self.standard
            .construction
            .continuous_dag
            .axes
            .iter()
            .find(|axis| axis.name == name)
            .ok_or_else(|| format!("the continuous construction declares no axis named {name:?}"))
    }

    fn probe_derivative(&self, axis: &str) -> Result<BigRational, String> {
        let probe = self.standard.construction.continuous_dag.weight_probe.clone();
        let (graph, output) = build_dag(
            &self.standard.construction.continuous_dag,
            Some((axis, probe.as_str())),
        )?;
        let (derivative, node) = graph.derivative(output, axis);
        constant_of(&derivative, node)
    }

    /// What an instrument measures.
    fn read(&self, measurement: &Measurement) -> Result<Reading, String> {
        match measurement {
            Measurement::DagDerivative { axis } => {
                let (derivative, node) = self.dag.derivative(self.dag_output, axis);
                Ok(Reading::Rational(constant_of(&derivative, node)?))
            }
            Measurement::DagSupport { axis } => Ok(Reading::Fact(
                if self.dag.support(self.dag_output).contains(axis) {
                    "present"
                } else {
                    "absent"
                }
                .to_string(),
            )),
            Measurement::DagWeightProbe { axis } => {
                Ok(Reading::Rational(self.probe_derivative(axis)?))
            }
            Measurement::OracleActiveLanguage => {
                let active = self
                    .active
                    .as_deref()
                    .ok_or_else(|| "the multilinear construction declares no active axis".to_string())?;
                let inert = self
                    .inert
                    .as_deref()
                    .ok_or_else(|| {
                        "the multilinear construction does not determine a unique inert axis"
                            .to_string()
                    })?;
                Ok(Reading::Fact(oracle_active_language(
                    self.specimen,
                    active,
                    inert,
                )?))
            }
            Measurement::OraclePlaceboEffect => {
                let inert = self
                    .inert
                    .as_deref()
                    .ok_or_else(|| {
                        "the multilinear construction does not determine a unique inert axis"
                            .to_string()
                    })?;
                let mut with = BTreeSet::new();
                with.insert(inert.to_string());
                Ok(Reading::Rational(
                    value(self.specimen, &with)? - value(self.specimen, &BTreeSet::new())?,
                ))
            }
            Measurement::Shapley { axis } => {
                Ok(Reading::Rational(shapley_definition(self.specimen, axis)?))
            }
            Measurement::ShapleyEfficiency => {
                let mut total = zero();
                for axis in &self.specimen.axes {
                    total += shapley_definition(self.specimen, axis)?;
                }
                Ok(Reading::Rational(total))
            }
        }
    }

    /// What the construction spec implies, derived without consulting an instrument.
    fn derive(&self, measurement: &Measurement) -> Result<Reading, String> {
        match measurement {
            Measurement::DagDerivative { axis } => {
                let declared = self.axis(axis)?;
                let coefficient = declared.coefficient.as_deref().ok_or_else(|| {
                    format!(
                        "the continuous construction declares no coefficient for axis {axis:?}: it never enters the graph, so no derivative truth exists"
                    )
                })?;
                Ok(Reading::Rational(parse_text(coefficient)?))
            }
            Measurement::DagSupport { axis } => {
                let declared = self.axis(axis)?;
                Ok(Reading::Fact(
                    if declared.coefficient.is_some() {
                        "present"
                    } else {
                        "absent"
                    }
                    .to_string(),
                ))
            }
            Measurement::DagWeightProbe { axis } => {
                self.axis(axis)?;
                Ok(Reading::Rational(parse_text(
                    &self.standard.construction.continuous_dag.weight_probe,
                )?))
            }
            Measurement::OracleActiveLanguage => {
                let inert = self
                    .inert
                    .as_deref()
                    .ok_or_else(|| {
                        "the multilinear construction does not determine a unique inert axis"
                            .to_string()
                    })?;
                if !independence_holds(self.specimen, inert)? {
                    return Err(format!(
                        "the value function still depends on {inert:?}: no minimal-language truth can be derived"
                    ));
                }
                Ok(Reading::Fact("absent".to_string()))
            }
            Measurement::OraclePlaceboEffect => {
                let inert = self
                    .inert
                    .as_deref()
                    .ok_or_else(|| {
                        "the multilinear construction does not determine a unique inert axis"
                            .to_string()
                    })?;
                if !independence_holds(self.specimen, inert)? {
                    return Err(format!(
                        "the value function still depends on {inert:?}: no placebo-effect truth can be derived"
                    ));
                }
                Ok(Reading::Rational(zero()))
            }
            Measurement::Shapley { axis } => Ok(Reading::Rational(shapley_closed_form(
                self.specimen,
                axis,
            )?)),
            Measurement::ShapleyEfficiency => {
                let full: BTreeSet<String> = self.specimen.axes.iter().cloned().collect();
                Ok(Reading::Rational(
                    value(self.specimen, &full)? - value(self.specimen, &BTreeSet::new())?,
                ))
            }
        }
    }
}

/// The measurement a locked question names.
fn resolve(
    question: &str,
    dag_axes: &[DagAxis],
    specimen_axes: &[String],
) -> Result<Measurement, String> {
    let dag_names = || dag_axes.iter().map(|axis| axis.name.as_str());
    if let Some(rest) = question.strip_prefix("dag.derivative.") {
        return Ok(Measurement::DagDerivative {
            axis: axis_suffix(rest, dag_names())?,
        });
    }
    if let Some(rest) = question.strip_prefix("dag.support.") {
        return Ok(Measurement::DagSupport {
            axis: axis_suffix(rest, dag_names())?,
        });
    }
    if let Some(rest) = question.strip_prefix("dag.weight_probe.") {
        return Ok(Measurement::DagWeightProbe {
            axis: axis_suffix(rest, dag_names())?,
        });
    }
    if question == "oracle.active_language_contains_placebo" {
        return Ok(Measurement::OracleActiveLanguage);
    }
    if question == "oracle.placebo_effect" {
        return Ok(Measurement::OraclePlaceboEffect);
    }
    if let Some(rest) = question.strip_prefix("shapley.") {
        if rest == "efficiency" {
            return Ok(Measurement::ShapleyEfficiency);
        }
        return Ok(Measurement::Shapley {
            axis: axis_suffix(rest, specimen_axes.iter().map(String::as_str))?,
        });
    }
    Err(format!(
        "the locked question {question:?} names no measurement this recomputation performs"
    ))
}

/// The declared axis a question suffix names, as the longest declared axis it ends with.
fn axis_suffix<'a>(
    rest: &str,
    axes: impl Iterator<Item = &'a str>,
) -> Result<String, String> {
    axes.filter(|axis| rest.ends_with(axis))
        .max_by_key(|axis| axis.len())
        .map(str::to_string)
        .ok_or_else(|| format!("the question suffix {rest:?} names no declared axis"))
}

/// Whether a recomputed reading is the reading the locked truth expects.
fn agrees(expected: &ExpectedReading, value: &Reading) -> Result<(), String> {
    match expected.mode.as_str() {
        "fact" => match value {
            Reading::Fact(name) if *name == expected.expected => Ok(()),
            other => Err(format!(
                "the locked truth expects the fact {:?}, recomputed {}",
                expected.expected,
                other.text()
            )),
        },
        "exact_rational" => {
            let want = parse_text(&expected.expected)?;
            match value {
                Reading::Rational(got) if *got == want => Ok(()),
                other => Err(format!(
                    "the locked truth expects the exact rational {}, recomputed {}",
                    expected.expected,
                    other.text()
                )),
            }
        }
        mode => Err(format!(
            "the locked truth declares the unknown reading mode {mode:?}"
        )),
    }
}

