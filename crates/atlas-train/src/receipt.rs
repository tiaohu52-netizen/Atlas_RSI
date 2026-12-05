//! Replayable receipts for deterministic training measurements.

use serde::Serialize;
use serde_json::Value;

use crate::{EvidenceRef, SCHEMA_TRAIN_RECEIPT};

/// Digest and method identity sufficient to replay one computation.
#[derive(Debug, Clone, PartialEq, Serialize, serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainReceipt {
    /// Receipt schema id.
    pub schema: String,
    /// Public operation name.
    pub operation: String,
    /// Request schema id.
    pub request_schema: String,
    /// Result schema id.
    pub result_schema: String,
    /// Implementation identity.
    pub implementation: String,
    /// Digest of the canonical request value.
    pub request_digest: String,
    /// Digest of the canonical result with `receipt` removed.
    pub result_digest: String,
    /// Scope used for `result_digest`.
    pub digest_scope: String,
    /// Formula names used by the computation.
    pub formulas: Vec<String>,
    /// Non-formula algorithm names used by the computation.
    pub algorithms: Vec<String>,
    /// Explicit estimator and sampling parameters.
    pub parameters: Value,
    /// Source identities supplied by the caller.
    pub input_sources: Vec<EvidenceRef>,
}

impl TrainReceipt {
    pub(crate) fn new<T: Serialize>(
        operation: &str,
        request_schema: &str,
        result_schema: &str,
        request: &T,
        formulas: Vec<String>,
        algorithms: Vec<String>,
        parameters: Value,
        input_sources: Vec<EvidenceRef>,
    ) -> Self {
        Self {
            schema: SCHEMA_TRAIN_RECEIPT.into(),
            operation: operation.into(),
            request_schema: request_schema.into(),
            result_schema: result_schema.into(),
            implementation: "atlas-train/1".into(),
            request_digest: digest_json(request),
            result_digest: String::new(),
            digest_scope: "result_without_receipt".into(),
            formulas,
            algorithms,
            parameters,
            input_sources,
        }
    }
}

pub(crate) trait ReceiptCarrier {
    fn receipt_mut(&mut self) -> &mut TrainReceipt;
}

pub(crate) fn digest_json<T: Serialize>(value: &T) -> String {
    let bytes = serde_json::to_vec(value).expect("train receipt value is JSON serializable");
    atlas_digest::sha256_prefixed(&bytes)
}

pub(crate) fn seal<T: Serialize + ReceiptCarrier>(result: &mut T) {
    let mut value = serde_json::to_value(&*result).expect("train result is JSON serializable");
    value.as_object_mut().expect("train result is an object").remove("receipt");
    let digest = digest_json(&value);
    result.receipt_mut().result_digest = digest;
}
