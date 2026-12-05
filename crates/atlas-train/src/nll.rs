//! Atlas aggregation of frozen validation NLL readings.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::receipt::{seal, ReceiptCarrier};
use crate::{aggregate_status, MeasuredInput, TrainReceipt, TrainState,
    SCHEMA_TRAIN_NLL, SCHEMA_TRAIN_NLL_REQUEST};

/// One frozen validation case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NllCase {
    /// Stable case identity.
    pub id: String,
    /// Measured mean NLL for the case.
    pub nll: MeasuredInput<f64>,
    /// Measured target-token count for the case.
    pub tokens: MeasuredInput<u64>,
}

/// Request for token-weighted validation NLL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NllRequest {
    /// Frozen validation cases.
    pub cases: Vec<NllCase>,
}

/// One case state retained in the aggregate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NllCaseResult {
    /// Stable case identity.
    pub id: String,
    /// Case state.
    pub status: TrainState,
    /// Measured mean NLL when available.
    pub nll: Option<f64>,
    /// Measured target-token count when available.
    pub tokens: Option<u64>,
}

/// Token-weighted frozen validation NLL.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NllResult {
    /// Result schema id.
    pub schema: String,
    /// Aggregate state.
    pub status: TrainState,
    /// Observed target-token count.
    pub total_tokens: u64,
    /// Number of observed cases.
    pub n_observed: usize,
    /// Number of missing cases.
    pub n_missing: usize,
    /// Token-weighted mean NLL over observed cases.
    pub weighted_mean_nll: Option<f64>,
    /// Per-case states.
    pub cases: Vec<NllCaseResult>,
    /// Aggregate reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Replay receipt.
    pub receipt: TrainReceipt,
}

impl ReceiptCarrier for NllResult {
    fn receipt_mut(&mut self) -> &mut TrainReceipt {
        &mut self.receipt
    }
}

/// Aggregate frozen validation NLL without imputing missing cases.
pub fn evaluate_nll(request: &NllRequest) -> NllResult {
    let input_sources = request.cases.iter().flat_map(|case| {
        [case.nll.source.clone(), case.tokens.source.clone()].into_iter().flatten()
    }).collect();
    let mut result = NllResult {
        schema: SCHEMA_TRAIN_NLL.into(),
        status: TrainState::Ready,
        total_tokens: 0,
        n_observed: 0,
        n_missing: 0,
        weighted_mean_nll: None,
        cases: Vec::new(),
        reason: None,
        receipt: TrainReceipt::new(
            "train.nll",
            SCHEMA_TRAIN_NLL_REQUEST,
            SCHEMA_TRAIN_NLL,
            request,
            vec!["train_weighted_mean".into()],
            Vec::new(),
            json!({
                "cases": request.cases.iter().map(|case| json!({"id": case.id, "nll": case.nll.value, "tokens": case.tokens.value})).collect::<Vec<_>>()
            }),
            input_sources,
        ),
    };
    let mut values = Vec::new();
    let mut weights = Vec::new();
    for case in &request.cases {
        let status = aggregate_status([case.nll.state(), case.tokens.state()]);
        if status == TrainState::Ready {
            let nll = case.nll.value.unwrap();
            let tokens = case.tokens.value.unwrap();
            if !nll.is_finite() || tokens == 0 {
                result.cases.push(NllCaseResult { id: case.id.clone(), status: TrainState::Undetermined, nll: None, tokens: None });
                result.n_missing += 1;
                continue;
            }
            result.total_tokens = result.total_tokens.saturating_add(tokens);
            result.n_observed += 1;
            values.push(nll);
            weights.push(tokens as f64);
            result.cases.push(NllCaseResult { id: case.id.clone(), status: TrainState::Ready, nll: Some(nll), tokens: Some(tokens) });
        } else {
            result.n_missing += 1;
            result.cases.push(NllCaseResult { id: case.id.clone(), status, nll: case.nll.value, tokens: case.tokens.value });
        }
    }
    if !values.is_empty() {
        match atlas_compute::eval_finite_scalar(
            "train_weighted_mean",
            &[atlas_formula::Value::Vector(values), atlas_formula::Value::Vector(weights)],
        ) {
            Ok(value) => result.weighted_mean_nll = Some(value),
            Err(error) => {
                result.status = TrainState::Undetermined;
                result.reason = Some(error.to_string());
            }
        }
    } else {
        result.status = TrainState::Missing;
        result.reason = Some("no observed validation cases".into());
    }
    if result.n_missing > 0 && result.status == TrainState::Ready {
        result.status = TrainState::Undetermined;
        result.reason = Some(format!("{} validation cases are missing or undetermined", result.n_missing));
    }
    seal(&mut result);
    result
}
