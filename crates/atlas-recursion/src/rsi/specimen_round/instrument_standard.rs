//! The F3 calibration standard as the Rust side reads it.
//!
//! The standard is a Python-owned artifact: `atlas_runtime/specimens/instrument_check.py`
//! builds it, locks its truth at construction from the construction spec alone, and lets
//! the truth travel with the specimen so a gate run in another process compares against
//! the same locked truth. This module is the typed reading of that artifact plus the
//! canonical digest the truth is named by, so the Rust side can recompute a verdict
//! instead of trusting the shape of a receipt.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::Digest;

/// The artifact the standing instrument gate is run against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationStandard {
    /// Schema id of the artifact.
    pub schema: String,
    /// Identity of the standard; a certificate names the standard it was checked against.
    pub standard_id: String,
    /// The document that defines the strata vocabulary the standard is written in.
    pub contract: String,
    /// The construction spec the truth and the readings are both derived from.
    pub construction: Construction,
    /// The truth locked at construction.
    pub truth: Truth,
    /// Digest naming the locked truth, as `sha256:<hex>`.
    pub truth_digest: String,
    /// What the artifact means, carried verbatim.
    pub semantics: String,
}

/// The construction spec of the standard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Construction {
    /// The continuous substrate: a constant plus one weighted term per wired axis.
    pub continuous_dag: DagConstruction,
    /// The finite substrate: a multilinear value function over declared axes.
    pub multilinear: MultilinearSpecimen,
}

/// The continuous substrate: an exact linear form over named knob symbols.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagConstruction {
    /// Substrate name.
    pub substrate: String,
    /// The constant the terms are added to, as exact rational text.
    pub constant: String,
    /// Every declared axis, wired or not.
    pub axes: Vec<DagAxis>,
    /// The weight a probe replaces a wired axis's coefficient with.
    pub weight_probe: String,
}

/// One declared axis of the continuous substrate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DagAxis {
    /// Symbol name.
    pub name: String,
    /// The weight the axis enters the graph with; `None` means it never enters.
    pub coefficient: Option<String>,
    /// Declared role of the axis.
    pub role: String,
    /// Declared virtuality kind of a placebo axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// The locked question this axis answers, when it answers one.
    pub question: Option<String>,
}

/// The finite substrate: a multilinear value function over declared axes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultilinearSpecimen {
    /// Specimen format id.
    pub format: String,
    /// Declared axes, in declaration order.
    pub axes: Vec<String>,
    /// The terms of the value function.
    pub terms: Vec<MultilinearTerm>,
    /// Readout declaration, handed to the oracle verbatim.
    pub readout: Value,
    /// Reference declaration, handed to the oracle verbatim.
    pub reference: Value,
}

/// One term of the multilinear value function.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultilinearTerm {
    /// The axes the term is active on; an empty list is the constant term.
    pub axes: Vec<String>,
    /// One coefficient per readout output, as exact rational text.
    pub coefficient: Vec<String>,
}

/// The truth locked at construction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Truth {
    /// The expected reading of every locked question.
    pub readings: BTreeMap<String, ExpectedReading>,
    /// The questions whose reading must be exactly zero.
    pub placebo_questions: Vec<String>,
    /// The virtuality kind every classified axis must be reported as.
    pub classifications: BTreeMap<String, String>,
    /// The planted-truth rows, in the foundry vocabulary.
    pub rows: Vec<TruthRow>,
}

/// The expected reading of one locked question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpectedReading {
    /// `exact_rational` or `fact`.
    pub mode: String,
    /// The expected value, as exact rational text or as a fact name.
    pub expected: String,
    /// Why the construction makes this the expected value.
    pub basis: String,
}

/// One planted-truth row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TruthRow {
    /// The quantity the row pins.
    pub quantity: String,
    /// Where the quantity lives.
    pub location: String,
    /// The pinned value; an exact truth declares no interval.
    pub expected_value: String,
    /// Why the value is exact rather than bounded.
    pub tolerance_source: String,
    /// How the value follows from the construction.
    pub derivation: String,
}

/// The calibration standard this crate recomputes against, embedded from the artifact the
/// Python gate builds; `atlas_runtime/tests/test_instrument_standard_export.py` holds the
/// artifact equal to `build_standard()`.
pub const STANDARD_JSON: &str =
    include_str!("../../../../../atlas_runtime/data/f3_calibration_standard.json");

impl CalibrationStandard {
    /// Read the standard from its JSON artifact.
    pub fn from_json(text: &str) -> Result<Self, String> {
        serde_json::from_str(text)
            .map_err(|error| format!("the calibration standard is not readable: {error}"))
    }

    /// The locked truth as the JSON object its digest is taken over.
    pub fn truth_value(&self) -> Value {
        serde_json::to_value(&self.truth).unwrap_or(Value::Null)
    }

    /// The digest the locked truth is named by, recomputed from the truth itself.
    pub fn recomputed_truth_digest(&self) -> String {
        truth_digest_of(&self.truth_value())
    }
}

/// The embedded standard, parsed once per process.
pub fn embedded() -> Result<&'static CalibrationStandard, String> {
    static PARSED: OnceLock<Result<CalibrationStandard, String>> = OnceLock::new();
    PARSED
        .get_or_init(|| CalibrationStandard::from_json(STANDARD_JSON))
        .as_ref()
        .map_err(Clone::clone)
}

/// The digest naming a truth object: sha256 over its canonical JSON encoding.
pub fn truth_digest_of(truth: &Value) -> String {
    let mut canonical = String::new();
    write_canonical(truth, &mut canonical);
    format!(
        "sha256:{}",
        hex::encode(sha2::Sha256::digest(canonical.as_bytes()))
    )
}

/// Append the canonical JSON encoding of a value: sorted keys, `", "` and `": "`
/// separators, and raw UTF-8 outside the escapes every JSON writer must emit.
fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => write_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(members) => {
            let mut keys: Vec<&String> = members.keys().collect();
            keys.sort();
            out.push('{');
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_string(key, out);
                out.push_str(": ");
                write_canonical(&members[*key], out);
            }
            out.push('}');
        }
    }
}

/// Append a JSON string literal.
fn write_string(text: &str, out: &mut String) {
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            character if (character as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", character as u32));
            }
            character => out.push(character),
        }
    }
    out.push('"');
}
