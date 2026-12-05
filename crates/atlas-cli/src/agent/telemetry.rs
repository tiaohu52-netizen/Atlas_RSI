//! A read-only projection of acknowledged resident-model events for independent viewers.

mod cooperation;
mod generation;
mod journal;
pub(crate) use generation::GenerationRelay;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use atlas_core::dynamics::{
    DynamicsBatch, DynamicsFrame, EditMark, LayerSample, MechanismReading, NarrationReading, TokenLogit,
};
use atlas_formula::Value as FormulaValue;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::task::now_ms;
use journal::Journal;

// Presentation budgets only. Saved scientific task receipts have their own lifetime.
const WINDOW: usize = 2048;
pub(super) const BATCH: usize = 128;
const MAX_WAIT: Duration = Duration::from_secs(12);

#[derive(Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Cursor {
    pub stream: Option<String>,
    pub after: u64,
    pub wait_ms: u64,
}

struct State {
    events: VecDeque<DynamicsFrame>,
    journal: Option<Journal>,
    recording_error: Option<String>,
}

pub(super) struct DynamicsFeed {
    stream: String,
    state: Mutex<State>,
    changed: Condvar,
}

impl DynamicsFeed {
    fn with_state(stream: String, state: State) -> Self {
        Self {
            stream,
            state: Mutex::new(state),
            changed: Condvar::new(),
        }
    }

    #[cfg(test)]
    pub fn memory(stream: String) -> Self {
        Self::with_state(
            stream,
            State {
                events: VecDeque::new(),
                journal: None,
                recording_error: None,
            },
        )
    }

    pub fn open(root: &Path, stream: String) -> Self {
        let mut events = VecDeque::new();
        let (journal, recording_error) = match Journal::open(root, &mut events) {
            Ok(journal) => (Some(journal), None),
            Err(error) => (None, Some(error.to_string())),
        };
        Self::with_state(
            stream,
            State {
                events,
                journal,
                recording_error,
            },
        )
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|err| err.into_inner())
    }

    pub fn record(&self, action: &str, state: &Value) {
        self.push(project(action, state));
    }

    pub(super) fn push(&self, mut frame: DynamicsFrame) {
        let mut state = self.lock();
        frame.seq = state.events.back().map_or(1, |last| last.seq + 1);
        if let Some(journal) = &mut state.journal {
            if let Err(error) = journal.append(&frame) {
                // The model operation has already happened. Its receipt remains successful.
                state.recording_error = Some(error.to_string());
                state.journal = None;
            }
        }
        retain(&mut state.events, frame);
        self.changed.notify_all();
    }

    pub fn read(&self, cursor: &Cursor) -> DynamicsBatch {
        let same = cursor.stream.as_deref() == Some(&self.stream);
        let wait = Duration::from_millis(cursor.wait_ms).min(MAX_WAIT);
        let (state, _) = self
            .changed
            .wait_timeout_while(self.lock(), wait, |s| {
                same && s.events.back().map_or(0, |event| event.seq) == cursor.after
            })
            .unwrap_or_else(|err| err.into_inner());
        let first = state.events.front().map_or(1, |event| event.seq);
        let last = state.events.back().map_or(0, |event| event.seq);
        let lost = (cursor.stream.is_some() && !same)
            || cursor.after > last
            || cursor.after.saturating_add(1) < first;
        let from = if lost {
            first.saturating_sub(1)
        } else {
            cursor.after
        };
        let skip = from.saturating_add(1).saturating_sub(first) as usize;
        let events: Vec<_> = state
            .events
            .iter()
            .skip(skip)
            .take(BATCH)
            .cloned()
            .collect();
        DynamicsBatch {
            stream: self.stream.clone(),
            first_available: first,
            lost,
            cursor: events.last().map_or(last, |event| event.seq),
            recording_error: state.recording_error.clone(),
            events,
        }
    }
}

fn retain(events: &mut VecDeque<DynamicsFrame>, frame: DynamicsFrame) {
    if events.len() == WINDOW {
        events.pop_front();
    }
    events.push_back(frame);
}

fn project(action: &str, state: &Value) -> DynamicsFrame {
    // ResidentWorker has verified the session, revision, prefix and token before publication.
    let string = |key: &str| state[key].as_str().map(str::to_owned);
    let mut note = string("layer_note");
    let mut layers = Vec::new();
    for item in state["activation_moments"].as_array().into_iter().flatten() {
        let reading = (|| {
            let name = item["name"].as_str()?;
            let count = item["elements"].as_u64().filter(|n| *n > 0)?;
            let sum = item["sum_sq"]
                .as_f64()
                .filter(|sum| *sum >= 0.0 && sum.is_finite())?;
            let args = [
                FormulaValue::Scalar(sum),
                FormulaValue::Scalar(count as f64),
            ];
            let FormulaValue::Scalar(rms) = atlas_formula::library()
                .eval("root_mean_of_sum_sq", &args)?
                .ok()?
            else {
                return None;
            };
            rms.is_finite().then(|| LayerSample {
                name: name.to_owned(),
                rms,
            })
        })();
        if let Some(reading) = reading {
            layers.push(reading);
        } else {
            note.get_or_insert_with(|| "部分模块缺少可复算的激活矩".into());
        }
    }
    let top_logits = state["top_logits"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| {
            Some(TokenLogit {
                token: v["token"].as_u64()?,
                logit: v["logit"].as_f64()?,
            })
        })
        .collect();
    let edits = match action {
        "edit" | "adopt" | "restore" => state["edits"].as_array(),
        "research" if state["research"]["committed"] == true => {
            state["research"]["edits"].as_array()
        }
        _ => None,
    }
    .into_iter()
    .flatten()
    .filter_map(|v| {
        Some(EditMark {
            parameter: v["parameter"].as_str()?.into(),
            op: v["op"]
                .as_str()
                .or_else(|| state["research"]["method"].as_str())?
                .into(),
            block: serde::Deserialize::deserialize(v).ok(),
        })
    })
    .collect();
    DynamicsFrame {
        time_ms: now_ms(),
        source: "worker.live".into(),
        session: string("session").unwrap_or_default(),
        model: string("model").unwrap_or_default(),
        base_model_digest: string("base_model_digest"),
        prompt_length: state["prompt_length"].as_u64(),
        action: action.into(),
        revision: state["revision"].as_u64().expect("validated live revision"),
        position: state["position"].as_u64().expect("validated live position"),
        token: state["token"].as_u64(),
        execution_program_id: string("execution_program_id"),
        token_source: string("token_source"),
        reference_nll_nats: state["reference_nll_nats"].as_f64(),
        execution_counters: state["execution_operators"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, op)| {
                Some((
                    name.clone(),
                    op["calls"]
                        .as_object()?
                        .iter()
                        .filter_map(|(k, n)| Some((k.clone(), n.as_u64()?)))
                        .collect(),
                ))
            })
            .collect(),
        device: string("device"),
        forward: string("forward"),
        elapsed_ms: state["elapsed_ms"].as_f64(),
        layers,
        layer_note: note,
        top_logits,
        edits,
        cooperation: (action == "cooperate")
            .then(|| cooperation::project(&state["cooperation"]))
            .flatten(),
        mechanism: state
            .get("mechanism")
            .and_then(|raw| (!raw.is_null()).then(|| serde_json::from_value::<MechanismReading>(raw.clone()).ok()))
            .flatten(),
        narration: state
            .get("narration")
            .and_then(|raw| (!raw.is_null()).then(|| serde_json::from_value::<NarrationReading>(raw.clone()).ok()))
            .flatten(),
        adopted_proposal: string("adopted_proposal"),
        restored_patch: string("restored_patch"),
        restored_proposal: string("restored_proposal"),
        weight_chain: string("weight_chain"),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests;
