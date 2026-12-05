//! The F3 instrument certificate: the precondition a round's effect claim must carry.
//!
//! Atlas has a standing instrument gate (atlas_runtime/specimens/instrument_check.py):
//! every measurement instrument is checked against the F3 calibration standard, whose
//! truth was locked at construction and travels with the specimen. The certificate is
//! the receipt of that check.
//!
//! A round that carries a certificate had an instrument that passed. A round that
//! carries none has an effect claim with no instrument backing -- and that must be
//! visible, not silent. The gate itself is Python-side (it needs exact rational
//! arithmetic and the specimen constructors); this module is the Rust-side contract for
//! the receipt: what a certificate must contain, and which combinations are refused.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use super::instrument_recompute;
use super::instrument_standard;

/// schema id of the certificate.
pub const SCHEMA_INSTRUMENT_CERTIFICATE: &str = "atlas.instrument_certificate/1";

/// The canonical exact zero. A placebo reading is written as this string and nothing
/// else: "0.0", "0e0" and "1e-15" are refusals, not spellings of zero.
pub const EXACT_ZERO: &str = "0";

/// The only verdict a usable certificate carries.
pub const VERDICT_PASS: &str = "pass";

/// The receipt of a standing instrument gate run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InstrumentCertificate {
    /// The calibration standard the instrument was checked against.
    pub standard_id: String,
    /// Digest of the standard's locked truth. The truth travels with the specimen, so
    /// the digest names the exact truth the readings were compared against.
    pub truth_digest: String,
    /// Which instrument produced the readings.
    pub instrument_id: String,
    /// Placebo readings, one per virtual axis and instrument. Every one must be exactly
    /// zero: a placebo reading that is merely small is a wrong reading.
    pub placebo_readings: BTreeMap<String, String>,
    /// The gate's verdict. Only "pass" is admissible.
    pub verdict: String,
}

impl InstrumentCertificate {
    /// The structural violations of this receipt. Empty means the receipt is internally
    /// consistent and may back a round. This is not a re-run of the gate: it says the
    /// receipt is well formed, and it says nothing the gate did not already say.
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.standard_id.trim().is_empty() {
            out.push("instrument certificate must name the calibration standard".into());
        }
        if !(self.truth_digest.starts_with("sha256:") && self.truth_digest.len() > 8) {
            out.push(
                "instrument certificate must carry the sha256 digest of the locked truth".into(),
            );
        }
        if self.instrument_id.trim().is_empty() {
            out.push("instrument certificate must name the instrument".into());
        }
        if self.verdict != VERDICT_PASS {
            out.push(format!(
                "instrument certificate verdict must be {VERDICT_PASS:?}, got {:?}",
                self.verdict
            ));
        }
        if self.placebo_readings.is_empty() {
            out.push("instrument certificate must carry at least one placebo reading".into());
        }
        for (question, reading) in &self.placebo_readings {
            if reading != EXACT_ZERO {
                out.push(format!(
                    "placebo reading {question:?} must be exactly zero, got {reading:?}"
                ));
            }
        }
        out
    }

    /// Whether this receipt may back a round's effect claim.
    pub fn admits(&self) -> bool {
        self.violations().is_empty()
    }

    /// Whether the receipt carries a reading for a locked question, under its own key or
    /// under an `<instrument>/<question>` key.
    pub fn covers(&self, question: &str) -> bool {
        self.placebo_readings
            .keys()
            .any(|key| key == question || key.ends_with(&format!("/{question}")))
    }
}

/// The structural violations of a certificate, as a free function (the shape this crate
/// uses for its other recomputation kernels).
pub fn certificate_violations(certificate: &InstrumentCertificate) -> Vec<String> {
    certificate.violations()
}

/// The violations of a certificate measured against the calibration standard it names.
///
/// The structural rules are the receipt's own. On top of them the standard's construction
/// is recomputed and must reach a passing verdict, the receipt must name that standard and
/// that truth, and the receipt must carry a zero reading for every placebo question the
/// standard defines.
pub fn certificate_violations_against(certificate: &InstrumentCertificate) -> Vec<String> {
    let mut out = certificate.violations();
    let standard = match instrument_standard::embedded() {
        Ok(standard) => standard,
        Err(message) => {
            out.push(format!(
                "the embedded calibration standard is unreadable: {message}"
            ));
            return out;
        }
    };
    if certificate.standard_id != standard.standard_id {
        out.push(format!(
            "instrument certificate names the standard {:?}, which this build does not carry (it carries {:?})",
            certificate.standard_id, standard.standard_id
        ));
    }
    if certificate.truth_digest != standard.truth_digest {
        out.push(format!(
            "instrument certificate names the truth digest {:?}, which is not the digest of the locked truth",
            certificate.truth_digest
        ));
    }
    let verdict = instrument_recompute::recompute(standard);
    if verdict.status != "pass" {
        out.push(format!(
            "the calibration standard does not recompute to a passing verdict: {}",
            verdict.violations.join("; ")
        ));
        return out;
    }
    for row in &verdict.placebo {
        if !certificate.covers(&row.question) {
            out.push(format!(
                "instrument certificate carries no placebo reading for the locked question {:?}",
                row.question
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passing() -> InstrumentCertificate {
        InstrumentCertificate {
            standard_id: "f3.calibration_standard.v1".into(),
            truth_digest:
                "sha256:926d81070b4ca4978f9959960a2f6802c6657b54b137f6cb052ad2e7ac759f58".into(),
            instrument_id: "atlas.fictional_model_gate".into(),
            placebo_readings: [
                ("gate/dag.derivative.placebo_k_v2".to_string(), "0".to_string()),
                ("gate/oracle.placebo_effect".to_string(), "0".to_string()),
                ("gate/shapley.placebo_z".to_string(), "0".to_string()),
            ]
            .into_iter()
            .collect(),
            verdict: VERDICT_PASS.into(),
        }
    }

    #[test]
    fn a_passing_certificate_is_admissible() {
        let certificate = passing();
        assert!(certificate.violations().is_empty());
        assert!(certificate.admits());
        assert!(certificate_violations_against(&certificate).is_empty());
    }

    #[test]
    fn a_nonzero_placebo_reading_convicts_the_certificate() {
        let mut certificate = passing();
        certificate
            .placebo_readings
            .insert("gate/shapley.placebo_z".into(), "1e-15".into());
        let problems = certificate.violations();
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("must be exactly zero"));
        assert!(!certificate.admits());
    }

    #[test]
    fn a_failed_verdict_is_refused() {
        let mut certificate = passing();
        certificate.verdict = "fail".into();
        assert!(!certificate.admits());
    }

    #[test]
    fn a_certificate_without_placebo_readings_proves_nothing() {
        let mut certificate = passing();
        certificate.placebo_readings.clear();
        assert!(!certificate.admits());
    }
}
