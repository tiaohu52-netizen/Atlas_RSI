//! Coordinate ascent on the dual of a regularized, convex quadratically constrained fit.
//! The Gram matrices come from measured, finite parameter perturbations. Feasibility here
//! is a prediction; the Worker must check the actual rounded multi-block write.
use atlas_attribution::attribution::solve_damped;
use atlas_formula::Value;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Schema id of the joint-step request.
pub const JOINT_REQUEST: &str = "atlas.joint_step_request/1";
/// Schema id of the joint-step result.
pub const JOINT_RESULT: &str = "atlas.joint_step/1";
type Gram = Vec<Vec<f64>>;

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
/// Basis, Gram matrices and tolerance for one coordinate-ascent joint step.
pub struct JointRequest {
    /// Schema id this request is written under; equals JOINT_REQUEST.
    pub schema: String,
    /// Named coordinate axes, one name per coefficient.
    pub basis: Vec<String>,
    /// Augmented Gram matrix of [residual, change_1, ..., change_k].
    pub objective: Gram,
    /// One matrix per protected context in the same coordinates.
    pub guards: Vec<Gram>,
    /// Largest per-context predicted drift an accepted candidate may reach.
    pub drift_limit: f64,
    /// Ridge relative to the mean basis curvature; keeps the damped solve well posed.
    pub relative_ridge: f64,
    /// Upper bound on dual coordinate sweeps before the ascent stops.
    pub sweeps: usize,
}

#[derive(Serialize, Deserialize, JsonSchema, Clone)]
pub struct JointCandidate {
    pub coefficients: Vec<f64>,
    pub predicted_loss: f64,
    pub predicted_max_drift: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Best joint candidate and best single-coordinate candidate found for one request.
pub struct JointResult {
    /// Schema id this result is written under; equals JOINT_RESULT.
    pub schema: String,
    /// Coordinate axes the coefficients are expressed in, copied from the request.
    pub basis: Vec<String>,
    /// Best candidate the ascent accepted, seeded from the best single-coordinate candidate; absent when no candidate met the guards.
    pub joint: Option<JointCandidate>,
    /// Lowest predicted loss among the candidates that move a single coordinate.
    pub best_single: Option<JointCandidate>,
    /// Dual sweeps actually used before the ascent stopped.
    pub sweeps: usize,
    /// Digest of the request this result was computed from.
    pub request_digest: String,
}

fn check_gram(g: &Gram, n: usize) -> Result<(), String> {
    if g.len() != n
        || g.iter()
            .any(|r| r.len() != n || !r.iter().all(|v| v.is_finite()))
    {
        return Err("invalid augmented Gram shape or values".into());
    }
    let scale = g.iter().flatten().fold(1_f64, |s, x| s.max(x.abs()));
    if (0..n).any(|i| (0..i).any(|j| (g[i][j] - g[j][i]).abs() > 1e-12 * scale)) {
        return Err("Gram matrix is not symmetric".into());
    }
    let matrix = Value::Matrix {
        rows: n,
        cols: n,
        data: g.iter().flatten().copied().collect(),
    };
    let eig = super::formula("spectrum", &[matrix])?;
    if eig
        .elements()
        .iter()
        .any(|v| !v.is_finite() || *v < -1e-10 * scale)
    {
        return Err("Gram matrix is not positive semidefinite".into());
    }
    Ok(())
}

fn value(g: &Gram, x: &[f64]) -> f64 {
    g[0][0]
        + x.iter()
            .enumerate()
            .map(|(i, a)| {
                a * (2. * g[0][i + 1]
                    + x.iter()
                        .enumerate()
                        .map(|(j, b)| g[i + 1][j + 1] * b)
                        .sum::<f64>())
            })
            .sum::<f64>()
}

fn assess(req: &JointRequest, x: Vec<f64>) -> Option<JointCandidate> {
    if x.iter().any(|v| !v.is_finite() || v.abs() > 1. + 1e-8) {
        return None;
    }
    let x: Vec<_> = x.iter().map(|v| v.clamp(-1., 1.)).collect();
    let loss = value(&req.objective, &x);
    let mut drift = 0_f64;
    for g in &req.guards {
        let v = value(g, &x);
        if !v.is_finite() {
            return None;
        }
        drift = drift.max(v);
    }
    (loss.is_finite() && drift.is_finite() && drift <= req.drift_limit * (1. + 1e-7) + 1e-12)
        .then_some(JointCandidate {
            coefficients: x,
            predicted_loss: loss,
            predicted_max_drift: drift,
        })
}

fn best(best: &mut Option<JointCandidate>, candidate: Option<JointCandidate>) {
    if let Some(c) = candidate {
        if best
            .as_ref()
            .is_none_or(|old| c.predicted_loss < old.predicted_loss)
        {
            *best = Some(c);
        }
    }
}

/// A finite dual budget may finish just outside a guard. Convexity gives a feasible
/// segment from the best known point. Take the lowest-loss coordinate on that segment.
fn along_feasible(req: &JointRequest, current: &mut Option<JointCandidate>, proposed: Vec<f64>) {
    if let Some(candidate) = assess(req, proposed.clone()) {
        best(current, Some(candidate));
        return;
    }
    let Some(start) = current.as_ref() else {
        return;
    };
    let start = start.coefficients.clone();
    let line = |t: f64| {
        start
            .iter()
            .zip(&proposed)
            .map(|(a, b)| a + t * (b - a))
            .collect::<Vec<_>>()
    };
    let (mut lo, mut hi) = (0., 1.);
    for _ in 0..30 {
        let mid = (lo + hi) * 0.5;
        if assess(req, line(mid)).is_some() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let f0 = value(&req.objective, &start);
    let f1 = value(&req.objective, &proposed);
    let fm = value(&req.objective, &line(0.5));
    let a = 2. * (f1 + f0 - 2. * fm);
    let optimum = if a > 0. {
        (-(f1 - f0 - a) / (2. * a)).clamp(0., lo)
    } else {
        lo
    };
    best(current, assess(req, line(optimum)));
}

fn single(req: &JointRequest, j: usize, ridge: f64) -> Option<JointCandidate> {
    let (mut lo, mut hi) = (-1_f64, 1_f64);
    for g in &req.guards {
        let (a, b, c) = (g[j + 1][j + 1], g[0][j + 1], g[0][0] - req.drift_limit);
        if a > 0. {
            let discriminant = b * b - a * c;
            if discriminant < 0. {
                return None;
            }
            let root = discriminant.sqrt();
            lo = lo.max((-b - root) / a);
            hi = hi.min((-b + root) / a);
        } else if b > 0. {
            hi = hi.min(-c / (2. * b));
        } else if b < 0. {
            lo = lo.max(-c / (2. * b));
        } else if c > 0. {
            return None;
        }
    }
    if lo > hi {
        return None;
    }
    let mut x = vec![0.; req.basis.len()];
    x[j] = (-req.objective[0][j + 1] / (req.objective[j + 1][j + 1] + ridge)).clamp(lo, hi);
    assess(req, x)
}

/// Run the coordinate ascent, reporting the lowest-loss feasible joint candidate and the best single-coordinate candidate.
/// Rejects a request whose Gram matrices are malformed, asymmetric or not positive semidefinite.
pub fn joint_step(req: &JointRequest) -> Result<JointResult, String> {
    let k = req.basis.len();
    if req.schema != JOINT_REQUEST
        || k == 0
        || req.guards.is_empty()
        || req.sweeps == 0
        || req.basis.iter().any(|v| v.trim().is_empty())
        || req.basis.iter().collect::<BTreeSet<_>>().len() != k
        || !(req.drift_limit.is_finite()
            && req.drift_limit > 0.
            && req.relative_ridge.is_finite()
            && req.relative_ridge > 0.)
    {
        return Err("invalid joint-step basis, tolerance or solve budget".into());
    }
    for g in std::iter::once(&req.objective).chain(&req.guards) {
        check_gram(g, k + 1)?;
    }
    let ridge = req.relative_ridge * (1..=k).map(|i| req.objective[i][i]).sum::<f64>().max(1e-12)
        / k as f64;
    let mut one = None;
    for j in 0..k {
        best(&mut one, single(req, j, ridge));
    }
    let mut joint = one.clone();
    best(&mut joint, assess(req, vec![0.; k]));
    let mut constraints = req.guards.clone();
    let mut caps = vec![req.drift_limit; constraints.len()];
    for j in 0..k {
        let mut g = vec![vec![0.; k + 1]; k + 1];
        g[j + 1][j + 1] = 1.;
        constraints.push(g);
        caps.push(1.);
    }
    let solve = |dual: &[f64]| {
        let mut h: Vec<Vec<_>> = req.objective[1..].iter().map(|r| r[1..].to_vec()).collect();
        let mut rhs: Vec<_> = req.objective[0][1..].iter().map(|x| -x).collect();
        for (g, mult) in constraints.iter().zip(dual).filter(|(_, a)| **a != 0.) {
            for i in 0..k {
                rhs[i] -= mult * g[0][i + 1];
                for j in 0..k {
                    h[i][j] += mult * g[i + 1][j + 1];
                }
            }
        }
        solve_damped(&h, &rhs, ridge)
    };
    let mut dual = vec![0.; constraints.len()];
    along_feasible(req, &mut joint, solve(&dual)?);
    let mut used = 0;
    for sweep in 0..req.sweeps {
        used = sweep + 1;
        let old = dual.clone();
        for (i, (g, cap)) in constraints.iter().zip(&caps).enumerate() {
            dual[i] = 0.;
            if value(g, &solve(&dual)?) <= *cap {
                continue;
            }
            let (mut low, mut high) = (0., old[i].max(1.));
            dual[i] = high;
            // For fixed other coordinates the constrained value is nonincreasing in its multiplier.
            for _ in 0..18 {
                if value(g, &solve(&dual)?) <= *cap {
                    break;
                }
                low = high;
                high *= 4.;
                dual[i] = high;
            }
            if value(g, &solve(&dual)?) > *cap {
                continue;
            }
            for _ in 0..27 {
                let mid = (low + high) / 2.;
                dual[i] = mid;
                if value(g, &solve(&dual)?) > *cap {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            dual[i] = high;
        }
        along_feasible(req, &mut joint, solve(&dual)?);
        if dual
            .iter()
            .zip(old)
            .all(|(a, b)| (a - b).abs() <= 1e-7 * (1. + a.abs()))
        {
            break;
        }
    }
    Ok(JointResult {
        schema: JOINT_RESULT.into(),
        basis: req.basis.clone(),
        joint,
        best_single: one,
        sweeps: used,
        request_digest: atlas_capability::cooperation::digest(req)?,
    })
}
