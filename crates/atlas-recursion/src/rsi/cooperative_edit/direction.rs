use super::formula;
use atlas_formula::Value;
use atlas_nla_core::svd::svd_vectors;
use atlas_weights::edit::RankOneTerm;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Measured loss gradient and protected activations in a single rectangular weight block.
pub const SCHEMA_DIRECTION_REQUEST: &str = "atlas.cooperative_direction_request/1";
/// Factorized descent proposal in the same row and column coordinates.
pub const SCHEMA_DIRECTION: &str = "atlas.cooperative_direction/1";

/// Inputs for a constrained first-order edit proposal on one rectangular region.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionRequest {
    /// Must equal `atlas.cooperative_direction_request/1`.
    pub schema: String,
    /// Region identity from the originating study.
    pub region: String,
    /// Measured derivative of the fit loss with respect to this block, output rows by input columns.
    pub gradient: Vec<Vec<f64>>,
    /// Observed inputs restricted to the editable columns of this operator.
    pub preserve_rows: Vec<Vec<f64>>,
    /// Maximum rank of the update.
    pub rank: usize,
    /// Relative singular cutoff for the anchor span and relative gradient resolution.
    pub relative_cutoff: f64,
}

/// Whether a descent component survives the declared cutoff.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DirectionStatus {
    /// At least one retained singular direction.
    Ready,
    /// The measured projected gradient supplies no resolved direction.
    NoDirection,
}

/// Local edit factors and the numerical evidence from their construction.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
pub struct Direction {
    /// Result schema ID.
    pub schema: String,
    /// Measured region from the request.
    pub region: String,
    /// Availability of a resolved update.
    pub status: DirectionStatus,
    /// Sum of coefficient * u * v^T at unit step. Negative coefficients descend the fit loss.
    pub terms: Vec<RankOneTerm>,
    /// Output rows and input columns in the bounded block.
    pub shape: [usize; 2],
    /// Number of measured retained inputs used in the projection.
    pub protected_rows: usize,
    /// Norm of the measured gradient before protection.
    pub gradient_frobenius: f64,
    /// Norm after anchor projection, before rank truncation.
    pub projected_frobenius: f64,
    /// Maximum absolute output change over supplied anchor activations at unit step.
    pub max_abs_protected_response: Option<f64>,
    /// Digest of all supplied gradient, anchor and numerical inputs.
    pub request_digest: String,
    /// Comparison update.
    pub reference: String,
    /// Scope and limitations of the numerical proposal.
    pub uncertainty: String,
}

fn valid_matrix(rows: &[Vec<f64>], width: usize) -> bool {
    rows.iter()
        .all(|row| row.len() == width && row.iter().all(|v| v.is_finite()))
}

fn matrix(rows: &[Vec<f64>], width: usize) -> Value {
    Value::Matrix {
        rows: rows.len(),
        cols: width,
        data: rows.iter().flatten().copied().collect(),
    }
}

fn anchor_response(
    terms: &[RankOneTerm],
    anchors: &[Vec<f64>],
    height: usize,
) -> Result<Option<f64>, String> {
    if anchors.is_empty() {
        return Ok(None);
    }
    if terms.is_empty() {
        return Ok(Some(0.));
    }
    let mut worst = 0.0_f64;
    let mut change = vec![0.; height];
    for anchor in anchors {
        change.fill(0.);
        for term in terms {
            let coefficient =
                term.coefficient * term.v.iter().zip(anchor).map(|(v, h)| v * h).sum::<f64>();
            for (out, u) in change.iter_mut().zip(&term.u) {
                *out += coefficient * u;
            }
        }
        for &value in &change {
            if !value.is_finite() {
                return Err("predicted anchor response exceeds numerical range".into());
            }
            worst = worst.max(value.abs());
        }
    }
    Ok(Some(worst))
}

impl Direction {
    /// Remeasure a reported update's unit-step response on retained input rows.
    pub fn protected_response(&self, anchors: &[Vec<f64>]) -> Result<Option<f64>, String> {
        let [height, width] = self.shape;
        if height == 0
            || width == 0
            || !valid_matrix(anchors, width)
            || self.terms.iter().any(|t| {
                t.u.len() != height
                    || t.v.len() != width
                    || !t.coefficient.is_finite()
                    || t.u.iter().chain(&t.v).any(|n| !n.is_finite())
            })
        {
            return Err("invalid dimensions or factors for retained response".into());
        }
        anchor_response(&self.terms, anchors, height)
    }
}

fn factors(
    projected: &[f64],
    height: usize,
    width: usize,
    rank: usize,
    threshold: f64,
) -> Result<Vec<RankOneTerm>, String> {
    let svd = svd_vectors(projected, height, width).map_err(|e| e.to_string())?;
    let stride = svd.values.len();
    let mut terms = Vec::new();
    for (i, &s) in svd.values.iter().take(rank).enumerate() {
        if !s.is_finite() {
            return Err("singular value exceeds numerical range".into());
        }
        if s <= threshold {
            break;
        }
        let term = RankOneTerm {
            coefficient: -s,
            u: svd.left.chunks_exact(stride).map(|row| row[i]).collect(),
            v: svd.right.chunks_exact(stride).map(|row| row[i]).collect(),
        };
        if !term.u.iter().chain(&term.v).all(|v| v.is_finite()) {
            return Err("nonfinite factor returned by decomposition".into());
        }
        terms.push(term);
    }
    Ok(terms)
}

/// Project the local measured gradient off the observed anchor span, then truncate its SVD.
pub fn direction(req: &DirectionRequest) -> Result<Direction, String> {
    if req.schema != SCHEMA_DIRECTION_REQUEST || req.region.trim().is_empty() {
        return Err("direction requires the declared schema and a region identity".into());
    }
    let height = req.gradient.len();
    let width = req.gradient.first().map_or(0, Vec::len);
    if height == 0
        || width == 0
        || !valid_matrix(&req.gradient, width)
        || !valid_matrix(&req.preserve_rows, width)
    {
        return Err(
            "gradient and protected inputs must have the same finite local column frame".into(),
        );
    }
    if req.rank == 0 || !(0.0..1.0).contains(&req.relative_cutoff) {
        return Err("rank must be positive and relative_cutoff must lie in [0,1)".into());
    }
    let gradient = matrix(&req.gradient, width);
    let norm = |g: &[f64]| g.iter().copied().fold(0., f64::hypot);
    let gradient_norm = norm(gradient.elements());
    let projected = if req.preserve_rows.is_empty() || gradient_norm == 0.0 {
        gradient
    } else {
        formula(
            "readout_span_residual",
            &[
                matrix(&req.preserve_rows, width),
                gradient,
                Value::Scalar(req.relative_cutoff),
            ],
        )?
    };
    let projected_norm = norm(projected.elements());
    if !gradient_norm.is_finite() || !projected_norm.is_finite() {
        return Err("gradient norm exceeds numerical range".into());
    }
    // No singular value can exceed the Frobenius norm. This also avoids allocating
    // singular vectors for a zero residual when the observed rows span the block.
    let threshold = req.relative_cutoff * gradient_norm;
    let terms = if projected_norm <= threshold {
        Vec::new()
    } else {
        factors(projected.elements(), height, width, req.rank, threshold)?
    };
    Ok(Direction {
        schema: SCHEMA_DIRECTION.into(),
        region: req.region.clone(),
        status: if terms.is_empty() { DirectionStatus::NoDirection } else { DirectionStatus::Ready },
        max_abs_protected_response: anchor_response(&terms, &req.preserve_rows, height)?,
        terms,
        shape: [height, width],
        protected_rows: req.preserve_rows.len(),
        gradient_frobenius: gradient_norm,
        projected_frobenius: projected_norm,
        request_digest: atlas_capability::cooperation::digest(req)?,
        reference: "zero update on the measured block".into(),
        uncertainty: "Local first-order descent in f64; anchor-span cutoff and rank truncation apply. Model and stored-dtype effects require a measured trial.".into(),
    })
}
