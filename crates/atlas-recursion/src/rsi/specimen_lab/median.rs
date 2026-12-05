//! One named spectral question per matrix, not coverage by a set of programs.
//! The constructor and the scorer know the planted spectrum. Programs only receive A.

use std::collections::BTreeSet;

use atlas_formula::Value;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::surface::{Answer, Hypothesis, Question, Trial};
use crate::rsi::substrate::{MEDIAN_LOWER, MEDIAN_MEAN, MEDIAN_UPPER};
use crate::rsi::tasks::{RsiProgram, RsiTensor, TASK_MEDIAN_EIGEN, TASK_TOP_EIGEN};

/// Convention naming which combination of the middle pair is the planted answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MedianRule {
    /// Lower middle eigenvalue of the sorted spectrum.
    MedianLower,
    /// Arithmetic mean of the two middle eigenvalues.
    MedianMean,
    /// Upper middle eigenvalue of the sorted spectrum.
    MedianUpper,
}

impl MedianRule {
    fn name(self) -> &'static str {
        match self {
            Self::MedianLower => MEDIAN_LOWER,
            Self::MedianMean => MEDIAN_MEAN,
            Self::MedianUpper => MEDIAN_UPPER,
        }
    }

    // Independent construction truth: no formula, measured eigenvalue or prediction.
    fn planted(self, spectrum: &[f64]) -> f64 {
        let mut sorted = spectrum.to_vec();
        sorted.sort_by(f64::total_cmp);
        let lower = sorted[(sorted.len() - 1) / 2];
        let upper = sorted[sorted.len() / 2];
        match self {
            Self::MedianLower => lower,
            Self::MedianUpper => upper,
            Self::MedianMean => {
                let sum = lower + upper;
                if sum.is_finite() {
                    sum / 2.0
                } else {
                    lower / 2.0 + upper / 2.0
                }
            }
        }
    }
}

/// Declared matrix construction plus the median rule and the candidate programs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MedianCase {
    /// Unsorted, signed eigenvalues with multiplicities, in the column order of Q.
    pub spectrum: Vec<f64>,
    /// No implicit convention for the middle pair.
    pub median_rule: MedianRule,
    /// Optional orthogonal Q, given by rows. A = Q diag(spectrum) Qᵀ must be non-diagonal.
    /// Without Q use the fixed orthogonal mixing construction in `construct`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotation: Option<Vec<Vec<f64>>>,
    /// Exact arena theory IDs: RSI formula names joined with `|`, or the named controls.
    /// No programs means no hypotheses; it never enables a correct program implicitly.
    #[serde(default)]
    pub programs: Vec<String>,
}

impl MedianCase {
    /// Identity of the observed physical instance, not of its recipe, task or theory pool.
    pub(super) fn condition_digest(&self) -> Result<String, String> {
        let matrix = construct(&self.spectrum, self.rotation.as_deref())?;
        super::digest(&("median", matrix.rows, &matrix.data))
    }
}

/// Evidence on the matrix, independent of the requested median rule and candidate list.
/// `matrix.data` is row-major. The planted answer lives in `Trial`, not in this reading.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MedianReading {
    /// The constructed symmetric matrix; row-major data of `rows * cols` entries.
    pub matrix: RsiTensor,
    /// Ascending signed eigenvalues actually recovered by the Atlas `spectrum` formula.
    pub measured_spectrum: Option<Vec<f64>>,
    /// Why the Atlas spectrum formula produced no finite eigenvalue vector; absent on success.
    pub spectrum_error: Option<String>,
    /// Mean of the measured spectrum, or an abstention when it was not measured.
    pub spectral_mean: Answer,
    /// Lower middle entry of the measured spectrum, or an abstention.
    pub median_lower: Answer,
    /// Arithmetic mean of the two middle measured entries, or an abstention.
    pub median_mean: Answer,
    /// Upper middle entry of the measured spectrum, or an abstention.
    pub median_upper: Answer,
}

fn construct(spectrum: &[f64], rotation: Option<&[Vec<f64>]>) -> Result<RsiTensor, String> {
    let n = spectrum.len();
    if n < 2 || spectrum.iter().any(|x| !x.is_finite()) {
        return Err("spectrum needs at least two finite signed eigenvalues".into());
    }
    let size = n.checked_mul(n).ok_or("matrix dimension overflow")?;
    if let Some(q) = rotation {
        if q.len() != n
            || q.iter()
                .any(|r| r.len() != n || r.iter().any(|x| !x.is_finite()))
        {
            return Err("rotation must be a finite n-by-n matrix in spectrum column order".into());
        }
        // A dot product of n binary64 coordinates incurs O(n ε) rounding error.
        // This checks construction precision, not whether a prediction wins in the arena.
        let roundoff = 8.0 * n as f64 * f64::EPSILON;
        for i in 0..n {
            for j in i..n {
                let dot: f64 = q.iter().map(|row| row[i] * row[j]).sum();
                let identity = if i == j { 1.0 } else { 0.0 };
                if !dot.is_finite() || (dot - identity).abs() > roundoff {
                    return Err(format!("rotation is not orthogonal at QᵀQ[{i},{j}]"));
                }
            }
        }
    }
    let q = |i: usize, k: usize| {
        if let Some(rows) = rotation {
            rows[i][k]
        } else if n == 2 {
            // In 2D the all-ones Householder would only permute the eigenvalues.
            [[0.6, -0.8], [0.8, 0.6]][i][k]
        } else {
            // Householder reflector I - 2·11ᵀ/n: dense, deterministic, no random fit.
            (if i == k { 1.0 } else { 0.0 }) - 2.0 / n as f64
        }
    };
    // Rotating only inside a repeated eigenspace (or permuting axes) is not mixing,
    // even if floating-point summation later produces an off-diagonal rounding residue.
    let mixes = (0..n).any(|i| {
        let mut support = (0..n).filter(|&k| q(i, k) != 0.0);
        support
            .next()
            .is_some_and(|first| support.any(|k| spectrum[k] != spectrum[first]))
    });
    if !mixes {
        return Err("construction must mix at least two distinct eigenvalues".into());
    }
    let mut data = Vec::new();
    data.try_reserve_exact(size)
        .map_err(|e| format!("matrix allocation: {e}"))?;
    data.resize(size, 0.0);
    let mut non_diagonal = false;
    for i in 0..n {
        for j in i..n {
            let a: f64 = (0..n).map(|k| q(i, k) * spectrum[k] * q(j, k)).sum();
            if !a.is_finite() {
                return Err(format!("non-finite constructed matrix entry [{i},{j}]"));
            }
            // A different spelling of a structural zero is not a different real matrix.
            let a = if a == 0.0 { 0.0 } else { a };
            data[i * n + j] = a;
            data[j * n + i] = a;
            non_diagonal |= i != j && a != 0.0;
        }
    }
    if !non_diagonal {
        return Err("constructed matrix has no representable off-diagonal entry".into());
    }
    Ok(RsiTensor {
        name: "specimen.matrix".into(),
        rows: n,
        cols: n,
        data,
    })
}

impl MedianReading {
    fn measure(matrix: RsiTensor) -> Self {
        let n = matrix.rows;
        let result = atlas_compute::eval_vector(
            "spectrum",
            &[Value::Matrix {
                rows: n,
                cols: n,
                data: matrix.data.clone(),
            }],
        );
        let (spectrum, spectrum_error) = match result {
            Ok(v) if v.len() == n && v.iter().all(|x| x.is_finite()) => {
                (Some(Value::Vector(v)), None)
            }
            Err(e) => (None, Some(e.reason().to_string())),
            Ok(_) => (
                None,
                Some("spectrum did not return a finite eigenvalue vector".into()),
            ),
        };
        let reduce = |name: &str| {
            let value = spectrum
                .as_ref()
                .map(|v| atlas_compute::eval_scalar(name, std::slice::from_ref(v)));
            match value {
                Some(Ok(x)) if x.is_finite() => Answer::Value(x),
                _ => Answer::Abstain,
            }
        };
        let spectral_mean = reduce("estimator_mean");
        let median_mean = reduce("estimator_median");
        let measured_spectrum = match spectrum {
            Some(Value::Vector(v)) => Some(v),
            _ => None,
        };
        let rank = |k: usize| {
            measured_spectrum
                .as_ref()
                .map_or(Answer::Abstain, |v| Answer::Value(v[k]))
        };
        Self {
            matrix,
            spectral_mean,
            median_mean,
            median_lower: rank((n - 1) / 2),
            median_upper: rank(n / 2),
            measured_spectrum,
            spectrum_error,
        }
    }

    fn predict(&self, theory: &str) -> Answer {
        // The four controls below were evaluated on THIS matrix. Other formulas and
        // whole unary chains go straight to RSI; no successful-candidate search here.
        let chain = match theory {
            "spectral_mean" => return self.spectral_mean,
            MEDIAN_LOWER => return self.median_lower,
            MEDIAN_MEAN => return self.median_mean,
            MEDIAN_UPPER => return self.median_upper,
            TASK_TOP_EIGEN => "principal_energy",
            name => name,
        };
        RsiProgram {
            formulas: chain.split('|').map(str::to_owned).collect(),
        }
        .eval(&self.matrix)
        .map_or(Answer::Abstain, Answer::Value)
    }
}

/// Produce one named question; only the scorer receives its independent construction truth.
/// Neither the target convention nor the planted spectrum is an argument to `predict`.
pub fn study(spec: &MedianCase) -> Result<(MedianReading, Vec<Trial>), String> {
    let mut names = BTreeSet::new();
    for name in &spec.programs {
        if name
            .split('|')
            .any(|f| f.trim().is_empty() || f.trim() != f)
            || !names.insert(name)
        {
            return Err(format!("duplicate or malformed median program `{name}`"));
        }
    }
    let reading = MedianReading::measure(construct(&spec.spectrum, spec.rotation.as_deref())?);
    let question = Question {
        target: format!("{TASK_MEDIAN_EIGEN}/{}", spec.median_rule.name()),
        hypotheses: spec
            .programs
            .iter()
            .map(|name| Hypothesis {
                theory: name.clone(),
                prediction: reading.predict(name),
            })
            .collect(),
    };
    let trial = Trial {
        question,
        truth: Answer::Value(spec.median_rule.planted(&spec.spectrum)),
    };
    Ok((reading, vec![trial]))
}

#[cfg(test)]
mod tests;
