//! RSI 生命周期事件与只读观察器。
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;

pub const SCHEMA_RSI_EVENT: &str = "atlas.rsi_event/1";
pub const SCHEMA_RSI_TRIGGER_PROPOSAL: &str = "atlas.rsi_trigger_proposal/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RsiEventKind {
    DebtsInventoried,
    FactorsGathered,
    FactorsScored,
    VirtualEditProposed,
    VirtualEditObserved,
    SpecimenProposed,
    CoevolutionCompleted,
    FormulaDiscoveryCompleted,
    JumpEvaluated,
    LabDispatchRequested,
    LabArtifactsObserved,
    RoundFeedback,
    LoopCompleted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiEvent {
    pub schema: String,
    pub kind: RsiEventKind,
    pub run_digest: String,
    pub round: Option<u32>,
    pub parent_digest: Option<String>,
    pub model_digest: Option<String>,
    pub status: String,
    pub precision: Option<String>,
    pub authority: String,
    pub provenance: String,
    pub payload_digest: String,
}

impl RsiEvent {
    pub fn new(
        kind: RsiEventKind,
        run_digest: impl Into<String>,
        round: Option<u32>,
        payload: &impl Serialize,
    ) -> Self {
        let payload_digest = sha256_text(&canonical(payload));
        Self {
            schema: SCHEMA_RSI_EVENT.into(),
            kind,
            run_digest: run_digest.into(),
            round,
            parent_digest: None,
            model_digest: None,
            status: "observed".into(),
            precision: None,
            authority: "proposal".into(),
            provenance: "rsi.lifecycle".into(),
            payload_digest,
        }
    }
}

pub trait RsiObserver: Send + Sync {
    fn observe(&self, event: &RsiEvent);
}

#[derive(Debug, Default, Clone)]
pub struct EventLogObserver {
    events: Arc<Mutex<Vec<RsiEvent>>>,
}

impl EventLogObserver {
    pub fn events(&self) -> Vec<RsiEvent> {
        self.events
            .lock()
            .expect("event log mutex poisoned")
            .clone()
    }
}

impl RsiObserver for EventLogObserver {
    fn observe(&self, event: &RsiEvent) {
        self.events
            .lock()
            .expect("event log mutex poisoned")
            .push(event.clone());
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiTriggerProposal {
    pub schema: String,
    pub source_event_digest: String,
    pub policy: String,
    pub reason: String,
    pub request_digest: String,
    pub authority: String,
}

impl RsiTriggerProposal {
    pub fn from_event(
        event: &RsiEvent,
        policy: impl Into<String>,
        reason: impl Into<String>,
        request_digest: impl Into<String>,
    ) -> Result<Self, RsiError> {
        if event.schema != SCHEMA_RSI_EVENT {
            return Err(RsiError::Invalid("trigger 的来源事件 schema 不正确".into()));
        }
        Ok(Self {
            schema: SCHEMA_RSI_TRIGGER_PROPOSAL.into(),
            source_event_digest: sha256_text(&canonical(event)),
            policy: policy.into(),
            reason: reason.into(),
            request_digest: request_digest.into(),
            authority: "proposal".into(),
        })
    }
}

#[derive(Debug, Default)]
pub struct RsiTriggerDeduper {
    seen: BTreeSet<String>,
}

impl RsiTriggerDeduper {
    pub fn propose_once(
        &mut self,
        event: &RsiEvent,
        policy: impl Into<String>,
        reason: impl Into<String>,
        request_digest: impl Into<String>,
    ) -> Result<Option<RsiTriggerProposal>, RsiError> {
        let proposal = RsiTriggerProposal::from_event(event, policy, reason, request_digest)?;
        if !self.seen.insert(proposal.source_event_digest.clone()) {
            return Ok(None);
        }
        Ok(Some(proposal))
    }
}

pub fn emit(observers: &[Arc<dyn RsiObserver>], event: RsiEvent) {
    for observer in observers {
        observer.observe(&event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observer_records_replayable_events() {
        let observer = EventLogObserver::default();
        let event = RsiEvent::new(RsiEventKind::FactorsGathered, "run", Some(1), &"payload");
        observer.observe(&event);
        assert_eq!(observer.events(), vec![event]);
    }

    #[test]
    fn trigger_source_event_is_deduplicated() {
        let event = RsiEvent::new(RsiEventKind::LoopCompleted, "run", None, &"payload");
        let mut deduper = RsiTriggerDeduper::default();
        assert!(deduper.propose_once(&event, "complete", "reason", "request").unwrap().is_some());
        assert!(deduper.propose_once(&event, "complete", "reason", "request").unwrap().is_none());
    }

    #[test]
    fn trigger_is_a_proposal_not_execution() {
        let event = RsiEvent::new(RsiEventKind::LoopCompleted, "run", None, &"payload");
        let proposal =
            RsiTriggerProposal::from_event(&event, "on_completion", "new evidence", "request")
                .unwrap();
        assert_eq!(proposal.authority, "proposal");
        assert_eq!(proposal.schema, SCHEMA_RSI_TRIGGER_PROPOSAL);
    }
}
