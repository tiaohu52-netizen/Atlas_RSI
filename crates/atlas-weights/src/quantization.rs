//! Explicit quantized-code dequantization and error reporting.
//!
//! This module is a pure numerical kernel: it consumes caller-supplied codes and
//! metadata and never reads tensors, files, or models.
use serde::{Deserialize, Serialize};

#[cfg(feature = "schema")]
use schemars::JsonSchema;

/// Declared rounding convention used when the codes were produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RoundingMode {
    /// Round exact halfway cases to the nearest even integer.
    TiesToEven,
    /// Round exact halfway cases away from zero.
    HalfAwayFromZero,
}

/// Explicit request for interpreting integer quantized codes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct QuantizationRequest {
    /// Input contract.
    pub schema: String,
    /// Explicit request kind.
    pub kind: String,
    /// Signed integer codes, in caller-provided order.
    pub codes: Vec<i64>,
    /// Linear dequantization scale; must be finite and positive.
    pub scale: f64,
    /// Explicit integer zero point.
    pub zero_point: i64,
    /// Inclusive representable integer code range.
    pub code_min: i64,
    /// Inclusive representable integer code range.
    pub code_max: i64,
    /// Rounding convention declared by the caller.
    pub rounding: RoundingMode,
    /// Optional original values aligned one-to-one with `codes`.
    #[serde(default)]
    pub original: Option<Vec<f64>>,
}

/// One code's explicit dequantized value and optional observed error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct QuantizedElement {
    /// Original integer code.
    pub code: i64,
    /// Linear dequantized value `(code - zero_point) * scale`.
    pub dequantized: f64,
    /// Signed `dequantized - original` error, available only with original input.
    pub actual_error: Option<f64>,
    /// Absolute observed error, available only with original input.
    pub actual_absolute_error: Option<f64>,
    /// Per-element half-step bound; absent for a saturation-edge code.
    pub error_bound: Option<f64>,
    /// Whether the actual error is `ready` or `actual_unavailable`.
    pub actual_error_status: String,
    /// Whether the half-step bound is `finite` or `incomplete_unbounded`.
    pub error_bound_status: String,
}

/// Dequantization report with observed errors kept distinct from theoretical bounds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct QuantizationResult {
    /// Output contract.
    pub schema: String,
    /// Output kind.
    pub kind: String,
    /// Explicit quantization parameters echoed from the request.
    pub scale: f64,
    /// Explicit zero point echoed from the request.
    pub zero_point: i64,
    /// Declared rounding convention.
    pub rounding: RoundingMode,
    /// Per-code results in input order.
    pub elements: Vec<QuantizedElement>,
    /// Maximum observed absolute error; absent without original values or codes.
    pub actual_max_absolute_error: Option<f64>,
    /// `ready`, `actual_unavailable`, or `not_applicable`.
    pub actual_error_status: String,
    /// Maximum half-step bound, available only when no code is at a saturation edge.
    pub error_bound: Option<f64>,
    /// `ready`, `actual_unavailable`, or `incomplete_unbounded`.
    pub error_bound_status: String,
}

/// Invalid explicit request, returned without guessing defaults.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantizationError {
    /// Scale must be finite and positive, and the code range must be ordered.
    InvalidParameters,
    /// A code falls outside the declared representable range.
    CodeOutOfRange {
        /// Index of the code that lies outside the declared representable range.
        index: usize,
    },
    /// Original values must match the code count and be finite.
    InvalidOriginal,
    /// Dequantization or error arithmetic overflowed to a non-finite value.
    NonFiniteResult {
        /// Index of the value that overflowed to a non-finite result.
        index: usize,
    },
}

/// Dequantize explicit codes and report observed errors and quantization bounds.
pub fn analyze_quantized_codes(
    request: &QuantizationRequest,
) -> Result<QuantizationResult, QuantizationError> {
    if request.schema != crate::schema::SCHEMA_WEIGHT_QUANTIZATION_REQUEST
        || request.kind != "weight_quantization_request"
        || !request.scale.is_finite()
        || request.scale <= 0.0
        || request.code_min > request.code_max
        || request.zero_point < request.code_min
        || request.zero_point > request.code_max
    {
        return Err(QuantizationError::InvalidParameters);
    }
    if let Some(original) = &request.original {
        if original.len() != request.codes.len() || !original.iter().all(|value| value.is_finite()) {
            return Err(QuantizationError::InvalidOriginal);
        }
    }

    let mut elements = Vec::with_capacity(request.codes.len());
    let mut actual_max_absolute_error: Option<f64> = None;
    let mut has_saturation_edge = false;
    for (index, &code) in request.codes.iter().enumerate() {
        if code < request.code_min || code > request.code_max {
            return Err(QuantizationError::CodeOutOfRange { index });
        }
        let dequantized = ((code as i128 - request.zero_point as i128) as f64) * request.scale;
        if !dequantized.is_finite() {
            return Err(QuantizationError::NonFiniteResult { index });
        }
        let actual_error = request.original.as_ref().map(|values| dequantized - values[index]);
        let actual_absolute_error = actual_error.map(f64::abs);
        if let Some(error) = actual_absolute_error {
            if !error.is_finite() {
                return Err(QuantizationError::NonFiniteResult { index });
            }
            actual_max_absolute_error = Some(actual_max_absolute_error.map_or(error, |max| max.max(error)));
        }
        let at_edge = code == request.code_min || code == request.code_max;
        has_saturation_edge |= at_edge;
        elements.push(QuantizedElement {
            code,
            dequantized,
            actual_error,
            actual_absolute_error,
            error_bound: (!at_edge).then_some(request.scale * 0.5),
            actual_error_status: if request.original.is_some() {
                "ready".into()
            } else {
                "actual_unavailable".into()
            },
            error_bound_status: if at_edge { "incomplete_unbounded".into() } else { "finite".into() },
        });
    }
    let has_codes = !request.codes.is_empty();
    let error_bound = (has_codes && !has_saturation_edge).then_some(request.scale * 0.5);
    Ok(QuantizationResult {
        schema: crate::schema::SCHEMA_WEIGHT_QUANTIZATION.to_string(),
        kind: "weight_quantization".into(),
        scale: request.scale,
        zero_point: request.zero_point,
        rounding: request.rounding,
        elements,
        actual_max_absolute_error,
        actual_error_status: if !has_codes {
            "not_applicable".into()
        } else if request.original.is_some() {
            "ready".into()
        } else {
            "actual_unavailable".into()
        },
        error_bound,
        error_bound_status: if !has_codes {
            "not_applicable".into()
        } else if has_saturation_edge {
            "incomplete_unbounded".into()
        } else {
            "finite".into()
        },
    })
}

#[cfg(test)]
mod tests;
