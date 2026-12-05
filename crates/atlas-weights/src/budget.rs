//! Explicit tensor-metadata storage, logical, activation, and route budget estimates.
//!
//! All roles, packing factors, scale relationships, and routing evidence are supplied
//! by the caller. This module does not inspect tensor names or model identities.
use serde::{Deserialize, Serialize};

#[cfg(feature = "schema")]
use schemars::JsonSchema;

/// One caller-labeled tensor and its explicit metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct BudgetTensor {
    /// Stable caller-assigned tensor identifier.
    pub id: String,
    /// Shape dimensions in the caller's declared order.
    pub shape: Vec<u64>,
    /// Optional bytes per stored element; absent means storage bytes are unknown.
    #[serde(default)]
    pub dtype_bytes: Option<u64>,
    /// Inclusive lower and upper logical element counts represented by one stored element.
    /// Use [1, 1] for unpacked data. Values are declarations, not inferred from dtype.
    pub logical_packing: [u64; 2],
    /// Caller-defined role label; never interpreted from the tensor identifier.
    pub role: String,
    /// Optional caller-defined route expert/bin key for histogram-based gating.
    #[serde(default)]
    pub route_key: Option<String>,
    /// Whether this tensor is active for the provided route histogram/top-k estimate.
    /// None means activation cannot be determined from routing evidence.
    #[serde(default)]
    pub route_gated: Option<bool>,
    /// Optional explicit block shape used to report alignment requirements.
    #[serde(default)]
    pub block_shape: Option<Vec<u64>>,
}

/// Explicit pairing constraint, usually for a scale tensor required by a data tensor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct PairingRule {
    /// Identifier of the tensor whose use requires the paired tensor.
    pub tensor_id: String,
    /// Identifier of the required paired tensor.
    pub paired_tensor_id: String,
}

/// Observed route counts for explicitly named route bins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct RouteHistogram {
    /// Route bin or expert identifier to observed selection count.
    pub counts: std::collections::BTreeMap<String, u64>,
    /// Total number of observed routing decisions. Must be >= sum(counts).
    pub total: u64,
    /// Caller-declared maximum selected bins per decision (top-k).
    pub top_k: u64,
}

/// Input contract for explicit metadata budget analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct BudgetRequest {
    /// Input contract identifier.
    pub schema: String,
    /// Explicit operation kind.
    pub kind: String,
    /// Caller-supplied tensor metadata.
    pub tensors: Vec<BudgetTensor>,
    /// Explicit closure requirements such as data-to-scale pairing.
    #[serde(default)]
    pub pairing_rules: Vec<PairingRule>,
    /// Optional route evidence. Without it the route-gated upper bound is unavailable.
    #[serde(default)]
    pub route_histogram: Option<RouteHistogram>,
}

/// Per-tensor deterministic storage and logical interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct TensorBudget {
    /// Caller-supplied tensor identifier and role.
    pub id: String,
    /// Caller-supplied role label.
    pub role: String,
    /// Product of shape dimensions, if representable.
    pub storage_numel: Option<u64>,
    /// Stored bytes, absent when dtype bytes were not supplied or arithmetic overflowed.
    pub storage_bytes: Option<u64>,
    /// Inclusive logical element interval represented by the tensor.
    pub logical_numel: [u64; 2],
    /// Whether all shape dimensions align to the explicitly declared block shape.
    pub block_aligned: Option<bool>,
}

/// A budget report, with evidence-dependent estimates kept explicitly optional.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub struct BudgetResult {
    /// Output contract identifier.
    pub schema: String,
    /// Output kind.
    pub kind: String,
    /// Per-tensor storage and logical metrics.
    pub tensors: Vec<TensorBudget>,
    /// Sum of known storage element counts; None if any tensor product overflowed.
    pub storage_numel: Option<u64>,
    /// Sum of known storage bytes; None unless every tensor has known bytes and sums fit.
    pub storage_bytes: Option<u64>,
    /// Sum of inclusive logical element lower and upper bounds.
    pub logical_numel: [u64; 2],
    /// Expected active logical elements, absent without usable route evidence.
    pub activated_expected: Option<f64>,
    /// Inclusive conservative active logical element interval.
    pub activated_range: Option<[u64; 2]>,
    /// IDs in the transitive closure of explicitly required pairings.
    pub pairing_closure: Vec<String>,
    /// Route-gated upper bound; deliberately None without a route histogram.
    pub route_gated_upper_bound: Option<u64>,
    /// `ready` or `needs_route_evidence`.
    pub route_status: String,
}

/// Invalid explicit metadata input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BudgetError {
    /// Request schema or kind does not match this operation.
    InvalidContract,
    /// Tensor identifier is empty or duplicated.
    InvalidTensorId,
    /// Shape is empty or contains a zero dimension.
    InvalidShape {
        /// Tensor whose shape declaration was rejected.
        tensor_id: String,
    },
    /// Logical packing interval is zero or reversed.
    InvalidPacking {
        /// Tensor that declared the unusable packing interval.
        tensor_id: String,
    },
    /// Block shape is empty, has a zero dimension, or differs in rank from shape.
    InvalidBlockShape {
        /// Tensor that declared the unusable block shape.
        tensor_id: String,
    },
    /// Pairing references an absent tensor or has an empty identifier.
    InvalidPairing,
    /// Route evidence has an invalid total or top-k declaration.
    InvalidRouteHistogram,
    /// A route key is absent from the declared histogram.
    UnknownRouteKey {
        /// Tensor whose route histogram lacks a declared route key.
        tensor_id: String,
    },
    /// Checked logical/activation arithmetic overflowed.
    ArithmeticOverflow,
}

/// Analyze only explicit tensor metadata and caller-provided route evidence.
pub fn analyze_tensor_budget(request: &BudgetRequest) -> Result<BudgetResult, BudgetError> {
    if request.schema != crate::schema::SCHEMA_WEIGHT_BUDGET_REQUEST
        || request.kind != "weight_budget_request"
    {
        return Err(BudgetError::InvalidContract);
    }

    let mut ids = std::collections::BTreeSet::new();
    for tensor in &request.tensors {
        if tensor.id.trim().is_empty() || !ids.insert(tensor.id.as_str()) {
            return Err(BudgetError::InvalidTensorId);
        }
        if tensor.shape.is_empty() || tensor.shape.contains(&0) {
            return Err(BudgetError::InvalidShape { tensor_id: tensor.id.clone() });
        }
        if tensor.logical_packing[0] == 0 || tensor.logical_packing[0] > tensor.logical_packing[1] {
            return Err(BudgetError::InvalidPacking { tensor_id: tensor.id.clone() });
        }
        if let Some(block) = &tensor.block_shape {
            if block.is_empty() || block.len() != tensor.shape.len() || block.contains(&0) {
                return Err(BudgetError::InvalidBlockShape { tensor_id: tensor.id.clone() });
            }
        }
    }
    for rule in &request.pairing_rules {
        if rule.tensor_id.is_empty() || rule.paired_tensor_id.is_empty()
            || !ids.contains(rule.tensor_id.as_str()) || !ids.contains(rule.paired_tensor_id.as_str())
        { return Err(BudgetError::InvalidPairing); }
    }
    if let Some(hist) = &request.route_histogram {
        let selected = hist.counts.values().try_fold(0u64, |sum, n| sum.checked_add(*n))
            .ok_or(BudgetError::InvalidRouteHistogram)?;
        let route_capacity = hist.total.checked_mul(hist.top_k).ok_or(BudgetError::InvalidRouteHistogram)?;
        if hist.total == 0 || hist.top_k == 0 || selected > route_capacity || hist.top_k > hist.counts.len() as u64
            || hist.counts.values().any(|count| *count > hist.total)
        {
            return Err(BudgetError::InvalidRouteHistogram);
        }
        for tensor in &request.tensors {
            if let Some(key) = &tensor.route_key {
                if !hist.counts.contains_key(key) { return Err(BudgetError::UnknownRouteKey { tensor_id: tensor.id.clone() }); }
            }
        }
    }

    let mut per_tensor = Vec::with_capacity(request.tensors.len());
    let mut storage_numel = Some(0u64);
    let mut storage_bytes = Some(0u64);
    let mut logical_lower = 0u64;
    let mut logical_upper = 0u64;
    let mut activated_min = 0u64;
    let mut activated_max = 0u64;
    let mut activated_expected = 0.0f64;
    let mut expected_ready = true;

    for tensor in &request.tensors {
        let numel = tensor.shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d));
        let logical = match numel {
            Some(n) => [n.checked_mul(tensor.logical_packing[0]), n.checked_mul(tensor.logical_packing[1])],
            None => [None, None],
        };
        let lo = logical[0].ok_or(BudgetError::ArithmeticOverflow)?;
        let hi = logical[1].ok_or(BudgetError::ArithmeticOverflow)?;
        logical_lower = logical_lower.checked_add(lo).ok_or(BudgetError::ArithmeticOverflow)?;
        logical_upper = logical_upper.checked_add(hi).ok_or(BudgetError::ArithmeticOverflow)?;
        storage_numel = match (storage_numel, numel) { (Some(a), Some(b)) => a.checked_add(b), _ => None };
        let bytes = numel.zip(tensor.dtype_bytes).and_then(|(n, b)| n.checked_mul(b));
        storage_bytes = match (storage_bytes, bytes) { (Some(a), Some(b)) => a.checked_add(b), _ => None };
        let block_aligned = tensor.block_shape.as_ref().map(|block| tensor.shape.iter().zip(block).all(|(d, b)| d % b == 0));

        let (active, fraction) = if tensor.route_gated == Some(false) {
            (Some(true), Some(1.0))
        } else if tensor.route_gated == Some(true) {
            match (&request.route_histogram, &tensor.route_key) {
                (Some(hist), Some(key)) => {
                    let count = hist.counts.get(key).copied().unwrap_or(0);
                    (Some(count > 0), Some((count as f64 / hist.total as f64).min(1.0)))
                }
                _ => { expected_ready = false; (None, None) }
            }
        } else {
            expected_ready = false;
            (None, None)
        };
        match active {
            Some(false) => {},
            Some(true) => {
                activated_max = activated_max.checked_add(hi).ok_or(BudgetError::ArithmeticOverflow)?;
                if fraction.unwrap_or(1.0) >= 1.0 {
                    activated_min = activated_min.checked_add(lo).ok_or(BudgetError::ArithmeticOverflow)?;
                }
                activated_expected += (lo as f64 + hi as f64) * 0.5 * fraction.unwrap_or(1.0);
            }
            None => {
                activated_max = activated_max.checked_add(hi).ok_or(BudgetError::ArithmeticOverflow)?;
            }
        }
        per_tensor.push(TensorBudget { id: tensor.id.clone(), role: tensor.role.clone(), storage_numel: numel, storage_bytes: bytes, logical_numel: [lo, hi], block_aligned });
    }

    let mut closure = std::collections::BTreeSet::new();
    for rule in &request.pairing_rules { closure.insert(rule.tensor_id.as_str()); closure.insert(rule.paired_tensor_id.as_str()); }
    let mut changed = true;
    while changed {
        changed = false;
        for rule in &request.pairing_rules {
            if closure.contains(rule.tensor_id.as_str()) && closure.insert(rule.paired_tensor_id.as_str()) { changed = true; }
            if closure.contains(rule.paired_tensor_id.as_str()) && closure.insert(rule.tensor_id.as_str()) { changed = true; }
        }
    }
    let closure: Vec<String> = closure.into_iter().map(str::to_string).collect();
    let route_evidence_ready = request.route_histogram.is_some()
        && request.tensors.iter().all(|tensor| tensor.route_gated.is_some());
    let route_gated_upper_bound = route_evidence_ready.then(|| request.route_histogram.as_ref().expect("checked route evidence")).map(|hist| {
        request.tensors.iter().filter(|t| t.route_gated == Some(true) && t.route_key.as_ref().and_then(|k| hist.counts.get(k)).copied().unwrap_or(0) > 0)
            .try_fold(0u64, |sum, t| {
                let item = t.shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d))?
                    .checked_mul(t.logical_packing[1])?;
                sum.checked_add(item)
            })
    }).flatten();
    if request.route_histogram.is_some() && route_gated_upper_bound.is_none() && request.tensors.iter().any(|t| t.route_gated == Some(true)) {
        return Err(BudgetError::ArithmeticOverflow);
    }
    let (activated_expected, activated_range) = if expected_ready {
        (Some(activated_expected), Some([activated_min, activated_max]))
    } else { (None, None) };
    Ok(BudgetResult {
        schema: crate::schema::SCHEMA_WEIGHT_BUDGET.to_string(), kind: "weight_budget".into(), tensors: per_tensor,
        storage_numel, storage_bytes, logical_numel: [logical_lower, logical_upper], activated_expected, activated_range,
        pairing_closure: closure, route_gated_upper_bound,
        route_status: if route_evidence_ready { "ready" } else { "needs_route_evidence" }.into(),
    })
}

#[cfg(test)]
mod tests;
