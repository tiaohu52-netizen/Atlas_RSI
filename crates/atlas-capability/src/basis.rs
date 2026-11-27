//! Minimal L1 measurement basis over declared operation ports.
//!
//! A measurement basis answers one question: given a caller-declared set of
//! measurement taps (L1 schemas) and a set of wanted schemas (Q), which minimal
//! tap subset still covers every want through L2 derivation only?
//!
//! L1 is a *declared* measurement schema; L2 is any read-only, deterministic
//! catalog operation. The algorithm never invents a tap, never treats a derived
//! value as a measurement, and never claims optimality it did not prove: small
//! instances are solved exactly, large instances use greedy set cover and carry
//! the `H(max_cover)` approximation bound as data.

use crate::plan::{constraints_hold, plan_with_preferences, CapabilityPlan};
use crate::plan::OperationSpec;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Measurement basis contract id.
pub const SCHEMA_MEASUREMENT_BASIS: &str = "atlas.measurement_basis/1";

/// Measurement basis request contract id.
pub const SCHEMA_MEASUREMENT_BASIS_REQUEST: &str = "atlas.measurement_basis_request/1";

/// A basis request: declared taps, declared wants, and the declared operation surface.
///
/// `operations` is data, not a catalog lookup: the CLI injects the current catalog's
/// read-only deterministic surface so the answer stays replayable from the artifact alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementBasisRequest {
    /// Schema id; must equal [`SCHEMA_MEASUREMENT_BASIS_REQUEST`].
    pub schema: String,
    /// L1 schemas the caller is willing to measure.
    pub candidates: Vec<String>,
    /// Wanted schemas the basis must cover.
    pub targets: Vec<String>,
    /// Declared operation surface; empty means nothing is derivable, which is reported
    /// as gaps rather than guessed from a hidden catalog.
    #[serde(default)]
    pub operations: Vec<OperationSpec>,
    /// Candidate count above which exact subset search is skipped for greedy coverage.
    pub exact_limit: usize,
}

/// Solve the basis carried by `request`.
pub fn measurement_basis_from(request: &MeasurementBasisRequest) -> MeasurementBasis {
    let candidates: Vec<&str> = request.candidates.iter().map(String::as_str).collect();
    let targets: Vec<&str> = request.targets.iter().map(String::as_str).collect();
    let mut basis = measurement_basis(
        &request.operations,
        &candidates,
        &targets,
        request.exact_limit,
    );
    basis
        .meta
        .insert("request_schema".into(), Value::from(request.schema.as_str()));
    basis
}

/// One wanted schema that the basis does not cover, with the reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BasisGap {
    /// Wanted schema left uncovered.
    pub schema: String,
    /// `no_producer_chain`, `greedy_local_optimum` or `exact_search_limit`.
    pub reason: String,
}

/// How the basis was computed and what guarantee it carries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Approximation {
    /// `exact` or `greedy`.
    pub method: String,
    /// Largest number of wants any single candidate tap covers.
    pub max_cover: usize,
    /// Symbolic bound; `H(max_cover)` for greedy, `1` for exact.
    pub ratio_symbol: String,
    /// Numeric value of the bound (harmonic number for greedy, 1.0 for exact).
    pub ratio_value: f64,
    /// Candidate count above which exact search is skipped.
    pub exact_limit: usize,
}

/// Minimal (or bounded-approximate) L1 measurement basis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasurementBasis {
    /// Schema id; must equal [`SCHEMA_MEASUREMENT_BASIS`].
    pub schema: String,
    /// Chosen L1 measurement schemas.
    pub required_l1: Vec<String>,
    /// Wants covered from `required_l1` through L2 derivation.
    pub covered_q: Vec<String>,
    /// Wants left uncovered, each with a reason.
    pub uncovered_q: Vec<BasisGap>,
    /// True when every want is covered.
    pub complete: bool,
    /// Computation guarantee.
    pub approximation: Approximation,
    /// One derivation plan per covered want, from `required_l1` to that want.
    pub plan: BTreeMap<String, CapabilityPlan>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Schemas reachable from `seeds` using read-only deterministic operations.
pub(crate) fn closure(operations: &[OperationSpec], seeds: &BTreeSet<String>) -> BTreeSet<String> {
    let mut available = seeds.clone();
    loop {
        let mut added = false;
        for operation in operations {
            if !operation.read_only || !operation.deterministic {
                continue;
            }
            if available.contains(&operation.output_schema) {
                continue;
            }
            let mut bound = BTreeSet::new();
            let mut runnable = true;
            for port in &operation.inputs {
                if available.contains(&port.schema) {
                    bound.insert(port.role.clone());
                } else if port.required {
                    runnable = false;
                    break;
                }
            }
            if runnable && constraints_hold(&operation.constraints, &bound) {
                available.insert(operation.output_schema.clone());
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    available
}

/// Harmonic number `H(n)`, the greedy set-cover approximation factor.
pub fn harmonic(n: usize) -> f64 {
    (1..=n).map(|index| 1.0 / index as f64).sum()
}

/// Count how many targets a seed set covers.
pub(crate) fn covered_count(
    operations: &[OperationSpec],
    seeds: &BTreeSet<String>,
    targets: &BTreeSet<String>,
) -> usize {
    let reachable = closure(operations, seeds);
    targets.iter().filter(|target| reachable.contains(*target)).count()
}

fn sorted_targets(targets: &[&str]) -> BTreeSet<String> {
    targets
        .iter()
        .map(|target| target.to_string())
        .collect()
}

/// Exact subset search over at most 12 candidates.
///
/// Returns the smallest subset with maximal coverage: a basis that covers every
/// reachable want whenever one exists, and otherwise the best partial basis.
/// Ties are broken lexicographically so the result is deterministic.
fn exact_basis(
    operations: &[OperationSpec],
    candidates: &[String],
    targets: &BTreeSet<String>,
) -> Option<Vec<String>> {
    if candidates.is_empty() {
        return None;
    }
    let mut best: Option<(usize, Vec<String>)> = None;
    for mask in 1u32..(1u32 << candidates.len()) {
        let chosen: Vec<String> = candidates
            .iter()
            .enumerate()
            .filter(|(index, _)| mask & (1 << index) != 0)
            .map(|(_, candidate)| candidate.clone())
            .collect();
        let seeds: BTreeSet<String> = chosen.iter().cloned().collect();
        let coverage = covered_count(operations, &seeds, targets);
        let chosen_len = chosen.len();
        let better = match &best {
            None => true,
            Some((best_coverage, best_chosen)) => {
                coverage > *best_coverage
                    || (coverage == *best_coverage
                        && (chosen_len < best_chosen.len()
                            || (chosen_len == best_chosen.len() && chosen < *best_chosen)))
            }
        };
        if better {
            best = Some((coverage, chosen.clone()));
        }
        if coverage == targets.len() && chosen_len == 1 {
            break;
        }
    }
    best.map(|(_, chosen)| chosen)
}

/// Greedy set cover with a deterministic tie-break on schema name.
fn greedy_basis(
    operations: &[OperationSpec],
    candidates: &[String],
    targets: &BTreeSet<String>,
) -> Vec<String> {
    let mut chosen: Vec<String> = Vec::new();
    let mut seeds: BTreeSet<String> = BTreeSet::new();
    let mut covered = 0usize;
    loop {
        let mut best: Option<(usize, String)> = None;
        for candidate in candidates {
            if chosen.iter().any(|item| item == candidate) {
                continue;
            }
            let mut trial = seeds.clone();
            trial.insert(candidate.clone());
            let count = covered_count(operations, &trial, targets);
            if count <= covered {
                continue;
            }
            let better = match &best {
                None => true,
                Some((best_count, best_name)) => {
                    count > *best_count || (count == *best_count && candidate < best_name)
                }
            };
            if better {
                best = Some((count, candidate.clone()));
            }
        }
        let Some((count, candidate)) = best else {
            break;
        };
        seeds.insert(candidate.clone());
        chosen.push(candidate);
        covered = count;
        if covered == targets.len() {
            break;
        }
    }
    chosen
}

/// Compute the minimal L1 measurement basis for `targets`.
///
/// `candidates` are schemas the caller is willing to measure (L1). `exact_limit`
/// is the candidate count above which the exact subset search is skipped in
/// favour of greedy coverage; the chosen limit is echoed in the result.
pub fn measurement_basis(
    operations: &[OperationSpec],
    candidates: &[&str],
    targets: &[&str],
    exact_limit: usize,
) -> MeasurementBasis {
    let candidates: Vec<String> = {
        let set: BTreeSet<String> = candidates
            .iter()
            .map(|candidate| candidate.to_string())
            .collect();
        set.into_iter().collect()
    };
    let targets = sorted_targets(targets);
    let candidate_set: BTreeSet<String> = candidates.iter().cloned().collect();
    let all_closure = closure(operations, &candidate_set);

    let max_cover = candidates
        .iter()
        .map(|candidate| {
            covered_count(
                operations,
                &BTreeSet::from([candidate.clone()]),
                &targets,
            )
        })
        .max()
        .unwrap_or(0);

    let exact_possible = !candidates.is_empty()
        && candidates.len() <= exact_limit
        && candidates.len() <= 12;
    let (method, required_l1, ratio_symbol, ratio_value) = if exact_possible {
        let chosen = exact_basis(operations, &candidates, &targets);
        match chosen {
            Some(chosen) => ("exact".to_string(), chosen, "1".to_string(), 1.0),
            None => (
                "exact".to_string(),
                Vec::new(),
                "1".to_string(),
                1.0,
            ),
        }
    } else if candidates.is_empty() {
        ("exact".to_string(), Vec::new(), "1".to_string(), 1.0)
    } else {
        let chosen = greedy_basis(operations, &candidates, &targets);
        (
            "greedy".to_string(),
            chosen,
            "H(max_cover)".to_string(),
            harmonic(max_cover.max(1)),
        )
    };

    let seed_refs: Vec<&str> = required_l1.iter().map(String::as_str).collect();
    let reachable = closure(
        operations,
        &required_l1.iter().cloned().collect::<BTreeSet<_>>(),
    );
    let mut covered_q = Vec::new();
    let mut uncovered_q = Vec::new();
    let mut plan = BTreeMap::new();
    for target in &targets {
        if reachable.contains(target) {
            let derivation = plan_with_preferences(operations, &seed_refs, target, &[]);
            if derivation.complete {
                covered_q.push(target.clone());
                plan.insert(target.clone(), derivation);
            } else {
                uncovered_q.push(BasisGap {
                    schema: target.clone(),
                    reason: "plan_incomplete".to_string(),
                });
            }
        } else {
            let reason = if !all_closure.contains(target) {
                "no_producer_chain"
            } else if method == "greedy" {
                "greedy_local_optimum"
            } else {
                "exact_search_limit"
            };
            uncovered_q.push(BasisGap {
                schema: target.clone(),
                reason: reason.to_string(),
            });
        }
    }
    let complete = uncovered_q.is_empty();
    let mut meta = Map::new();
    meta.insert("candidates".into(), Value::from(candidates.len() as u64));
    meta.insert("targets".into(), Value::from(targets.len() as u64));
    meta.insert("reachable".into(), Value::from(all_closure.len() as u64));
    meta.insert(
        "rule".into(),
        Value::from("L1 taps are declared measurements; every covered want has an explicit L2 derivation plan"),
    );
    MeasurementBasis {
        schema: SCHEMA_MEASUREMENT_BASIS.into(),
        required_l1,
        covered_q,
        uncovered_q,
        complete,
        approximation: Approximation {
            method,
            max_cover,
            ratio_symbol,
            ratio_value,
            exact_limit,
        },
        plan,
        meta,
    }
}

#[cfg(test)]
mod tests;
