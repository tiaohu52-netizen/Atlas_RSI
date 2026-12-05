//! Atlas-owned ordering and selection of measured chapter directions.

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::receipt::{seal, ReceiptCarrier};
use crate::{aggregate_status, MeasuredInput, TrainReceipt, TrainState,
    SCHEMA_TRAIN_RANK_DIRECTIONS, SCHEMA_TRAIN_RANK_DIRECTIONS_REQUEST};

/// One measured direction alignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionRankInput {
    /// Stable chapter or group identity.
    pub id: String,
    /// Measured alignment.
    pub value: MeasuredInput<f64>,
}

/// Request for deterministic direction ranking and selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RankDirectionsRequest {
    /// Measured directions to order.
    pub items: Vec<DirectionRankInput>,
    /// Optional number of leading items to select.
    pub select: Option<u64>,
    /// Whether to split the ordered items into top and bottom halves.
    pub split_half: Option<bool>,
}

/// One ranked direction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DirectionRank {
    /// Stable chapter or group identity.
    pub id: String,
    /// Measured alignment.
    pub value: f64,
}

/// Ranking result with explicit selection state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RankDirectionsResult {
    /// Result schema id.
    pub schema: String,
    /// Aggregate state.
    pub status: TrainState,
    /// All items ordered by descending alignment, then ascending id.
    pub ranking: Vec<DirectionRank>,
    /// Selected leading ids when requested.
    pub selected: Vec<String>,
    /// Top half when requested.
    pub top_half: Vec<String>,
    /// Bottom half when requested.
    pub bottom_half: Vec<String>,
    /// Reason when the request cannot produce a ranking or selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Replay receipt.
    pub receipt: TrainReceipt,
}

impl ReceiptCarrier for RankDirectionsResult {
    fn receipt_mut(&mut self) -> &mut TrainReceipt {
        &mut self.receipt
    }
}

/// Rank measured directions without imputing missing alignments.
pub fn rank_directions(request: &RankDirectionsRequest) -> RankDirectionsResult {
    let input_sources = request.items.iter().filter_map(|item| item.value.source.clone()).collect();
    let mut result = RankDirectionsResult {
        schema: SCHEMA_TRAIN_RANK_DIRECTIONS.into(),
        status: TrainState::Ready,
        ranking: Vec::new(),
        selected: Vec::new(),
        top_half: Vec::new(),
        bottom_half: Vec::new(),
        reason: None,
        receipt: TrainReceipt::new(
            "train.rank_directions",
            SCHEMA_TRAIN_RANK_DIRECTIONS_REQUEST,
            SCHEMA_TRAIN_RANK_DIRECTIONS,
            request,
            Vec::new(),
            Vec::new(),
            json!({
                "items": request.items.iter().map(|item| json!({"id": item.id, "value": item.value.value})).collect::<Vec<_>>(),
                "select": request.select,
                "split_half": request.split_half,
            }),
            input_sources,
        ),
    };
    if request.items.is_empty() {
        result.status = TrainState::Missing;
        result.reason = Some("no measured directions were supplied".into());
        seal(&mut result);
        return result;
    }
    result.status = aggregate_status(request.items.iter().map(|item| item.value.state()));
    if result.status != TrainState::Ready {
        result.reason = Some("every direction alignment must be measured".into());
        seal(&mut result);
        return result;
    }
    let mut ranking = request.items.iter().map(|item| DirectionRank {
        id: item.id.clone(),
        value: item.value.value.unwrap(),
    }).collect::<Vec<_>>();
    if ranking.iter().any(|item| !item.value.is_finite()) {
        result.status = TrainState::Undetermined;
        result.reason = Some("direction alignments must be finite".into());
        seal(&mut result);
        return result;
    }
    ranking.sort_by(|left, right| right.value.total_cmp(&left.value).then_with(|| left.id.cmp(&right.id)));
    if request.split_half.unwrap_or(false) {
        let half = (ranking.len() / 2).max(1);
        result.top_half = ranking[..half].iter().map(|item| item.id.clone()).collect();
        result.bottom_half = ranking[half..].iter().map(|item| item.id.clone()).collect();
    }
    if let Some(count) = request.select {
        if count > ranking.len() as u64 {
            result.status = TrainState::Missing;
            result.reason = Some(format!("only {} directed chapters are available; {count} are required", ranking.len()));
            seal(&mut result);
            return result;
        }
        result.selected = ranking[..count as usize].iter().map(|item| item.id.clone()).collect();
    }
    result.ranking = ranking;
    seal(&mut result);
    result
}
