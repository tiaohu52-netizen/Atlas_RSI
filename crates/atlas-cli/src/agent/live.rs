//! Local inference sessions. Each handle owns one Worker and one model instance.

mod receipt;
mod worker;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, TryLockError};

use atlas_core::cooperative_edit::CooperativeStudy;
use atlas_core::cooperative_patch::CooperativePatch;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::task::runtime;
use super::telemetry::DynamicsFeed;
use crate::Fault;
use std::path::Path;
use worker::{ResidentWorker, WorkerFailure};

/// Zero, scale or set a named floating-point parameter, optionally over a flat range.
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct LiveEdit {
    parameter: String,
    /// The Worker's parameter_edit operator name.
    op: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    value: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    start: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<usize>,
}

/// Optional taps on the same forward that produces the sampled token.
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct ObservationRequest {
    /// Exact named modules with [1, sequence, features] outputs.
    #[serde(default)]
    modules: Vec<String>,
    /// Count of highest raw logits to retain. By default only the chosen logit is read.
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<usize>,
    /// Maximum number of vocabulary entries in a distribution reduction tile.
    #[serde(skip_serializing_if = "Option::is_none")]
    vocab_chunk_size: Option<usize>,
    /// Request only the next position when the model declares this feature.
    #[serde(skip_serializing_if = "Option::is_none")]
    last_position_only: Option<bool>,
}

/// Controls for a resident model. Position counts generated and externally supplied steps.
#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum LiveCall<
    Handle = String,
    Boundary = u64,
    Study = CooperativeStudy,
    Patch = CooperativePatch,
> {
    /// Enumerate sessions in this Atlas host.
    List,
    /// Load a dedicated model instance and start from the supplied prompt token IDs.
    Open {
        model: String,
        input_ids: Vec<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        device: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        eos_token_id: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        use_cache: Option<bool>,
        /// Compute a full checkpoint fingerprint with this maximum chunk size in bytes.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 1))]
        fingerprint_chunk_bytes: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        observe: Option<ObservationRequest>,
    },
    Status {
        session: Handle,
    },
    /// Inspect parameter names, shapes and dtypes on the loaded instance.
    Parameters {
        session: Handle,
    },
    /// Observe scores at this boundary; a subsequent step can consume the same forward.
    Peek {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        /// If supplied, observe only this version of the separate terminal readout.
        #[serde(skip_serializing_if = "Option::is_none")]
        expected_readout_revision: Option<Boundary>,
        #[serde(skip_serializing_if = "Option::is_none")]
        include_logits: Option<bool>,
        #[serde(skip_serializing_if = "Option::is_none")]
        reference_token: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        hash_logits: Option<bool>,
        /// Capture a CPU score row, compare it at this same boundary, or release it.
        #[serde(skip_serializing_if = "Option::is_none")]
        distribution_reference: Option<String>,
    },
    /// Run an explicitly requested resident study, retaining its measured commit outcome.
    Research {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        study: Value,
    },
    /// Run a calibrated paper/diff-certification diagnostic probe at this boundary without mutating state.
    Probe {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        probe: Value,
    },
    /// Advance one position with either an observed reference token or the model's selected token.
    Step {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        /// If supplied, advance only under this version of the separate terminal readout.
        #[serde(skip_serializing_if = "Option::is_none")]
        expected_readout_revision: Option<Boundary>,
        #[serde(skip_serializing_if = "Option::is_none")]
        include_logits: Option<bool>,
        /// Advance with an externally recorded token and measure its probability.
        #[serde(skip_serializing_if = "Option::is_none")]
        reference_token: Option<u64>,
        /// Return a digest of the complete next-token logits.
        #[serde(skip_serializing_if = "Option::is_none")]
        hash_logits: Option<bool>,
    },
    /// Change a measured loop handoff at the acknowledged token boundary.
    Handoff {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        /// A frozen handoff recipe. Null restores the provider's stream reduction.
        program: Value,
    },
    /// Apply the edits before the next token. Successful edits advance the revision.
    Edit {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        edits: Vec<LiveEdit>,
        metric_inline_limit: usize,
        /// Store the original weight bits on disk and bound each rollback transfer in bytes.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schemars(range(min = 1))]
        journal_chunk_bytes: Option<usize>,
    },
    /// Measure candidate edits at this boundary and restore the resident weights after each trial.
    Cooperate {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        study: Study,
    },
    /// Apply exactly the eligible trial identified by this receipt at the original boundary.
    Adopt {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        proposal: Handle,
        /// Save the exact adopted weight bytes for another compatible resident instance.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        save_patch: bool,
    },
    /// Restore an adopted program against its original fingerprint and exact parent chain.
    Restore {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
        patch: Patch,
        /// Maximum decoded tensor bytes authorized for this restore.
        #[schemars(range(min = 1))]
        max_bytes: usize,
    },
    Close {
        session: Handle,
        expected_revision: Boundary,
        expected_position: Boundary,
    },
}

type Session = Arc<Mutex<Option<ResidentWorker>>>;

/// The registry lock protects only handle lookup. Inference is serialized per session.
pub(super) struct LiveRuntime {
    sessions: Mutex<BTreeMap<String, Session>>,
    pub feed: Arc<DynamicsFeed>,
}

impl LiveRuntime {
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self {
            sessions: Mutex::default(),
            feed: Arc::new(DynamicsFeed::memory("test".into())),
        }
    }

    pub(super) fn recorded(root: &Path) -> Result<Self, Fault> {
        Ok(Self {
            sessions: Mutex::default(),
            feed: Arc::new(DynamicsFeed::open(root, session_id()?)),
        })
    }

    pub(super) fn call(&self, request: LiveCall) -> Result<Value, Fault> {
        if matches!(
            &request,
            LiveCall::Open {
                fingerprint_chunk_bytes: Some(0),
                ..
            } | LiveCall::Restore { max_bytes: 0, .. }
        ) {
            return Err(Fault::Usage("指纹分块和补丁恢复的字节预算必须为正".into()));
        }
        if let LiveCall::Cooperate { study, .. } = &request {
            if study.schema != atlas_core::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_STUDY {
                return Err(Fault::Usage("协同研究的 schema 不匹配".into()));
            }
        }
        if let LiveCall::Research { study, .. } = &request {
            if !study.is_object() {
                return Err(Fault::Usage("驻留研究需要 JSON 对象形式的 study".into()));
            }
        }
        if let LiveCall::Probe { probe, .. } = &request {
            if !probe.is_object() {
                return Err(Fault::Usage("驻留探针需要 JSON 对象形式的 probe".into()));
            }
        }
        if let LiveCall::Adopt { proposal, .. } = &request {
            if !receipt::is_proposal_id(proposal) {
                return Err(Fault::Usage("采纳需要试算回执中的 SHA-256 提案标识".into()));
            }
        }
        let id = match &request {
            LiveCall::List => return self.list(),
            LiveCall::Open {
                model,
                input_ids,
                device,
                ..
            } => {
                if model.trim().is_empty() || input_ids.is_empty() {
                    return Err(Fault::Usage("打开会话需要模型与非空提示 token".into()));
                }
                let id = session_id()?;
                let mut worker = ResidentWorker::start(device.as_deref())?;
                let state = worker
                    .call(&request, &id)
                    .map_err(WorkerFailure::into_fault)?;
                let slot = Arc::new(Mutex::new(Some(worker)));
                let mut sessions = self.sessions.lock().map_err(runtime)?;
                sessions.insert(id, slot);
                self.feed.record("open", &state);
                return Ok(state);
            }
            LiveCall::Status { session }
            | LiveCall::Parameters { session }
            | LiveCall::Peek { session, .. }
            | LiveCall::Research { session, .. }
            | LiveCall::Probe { session, .. }
            | LiveCall::Step { session, .. }
            | LiveCall::Edit { session, .. }
            | LiveCall::Handoff { session, .. }
            | LiveCall::Cooperate { session, .. }
            | LiveCall::Adopt { session, .. }
            | LiveCall::Restore { session, .. }
            | LiveCall::Close { session, .. } => session,
        };
        let missing = || Fault::Usage(format!("在线会话不存在或已关闭：{id}"));
        let slot = self
            .sessions
            .lock()
            .map_err(runtime)?
            .get(id)
            .cloned()
            .ok_or_else(missing)?;
        let mut session = slot.lock().map_err(runtime)?;
        let worker = session.as_mut().ok_or_else(missing)?;
        let result = worker.call(&request, id);
        if let Ok(state) = &result {
            match &request {
                LiveCall::Step {
                    reference_token: Some(_),
                    ..
                } => self.feed.record("reference", state),
                LiveCall::Step { .. } => self.feed.record("step", state),
                LiveCall::Research { .. } => self.feed.record("research", state),
                LiveCall::Probe { .. } => self.feed.record("probe", state),
                LiveCall::Edit { .. } => self.feed.record("edit", state),
                LiveCall::Handoff { .. } => self.feed.record("handoff", state),
                LiveCall::Cooperate { .. } => self.feed.record("cooperate", state),
                LiveCall::Adopt { .. } => self.feed.record("adopt", state),
                LiveCall::Restore { .. } => self.feed.record("restore", state),
                LiveCall::Close { .. } => self.feed.record("close", state),
                _ => {}
            }
        }
        let closed = result.is_ok() && matches!(&request, LiveCall::Close { .. });
        if closed || matches!(&result, Err(WorkerFailure::Lost(_))) {
            // Callers that already acquired this slot must also see that the handle is gone.
            let child = session.take();
            drop(session);
            self.sessions.lock().map_err(runtime)?.remove(id);
            drop(child);
        }
        result.map_err(WorkerFailure::into_fault)
    }

    fn list(&self) -> Result<Value, Fault> {
        let entries = self.sessions.lock().map_err(runtime)?.clone();
        let mut ids = Vec::new();
        for (id, slot) in entries {
            match slot.try_lock() {
                Ok(mut session) => {
                    if let Some(worker) = session.as_mut() {
                        if worker.is_running()? {
                            ids.push(id);
                            continue;
                        }
                    }
                    session.take();
                    self.sessions.lock().map_err(runtime)?.remove(&id);
                }
                Err(TryLockError::WouldBlock) => ids.push(id),
                Err(TryLockError::Poisoned(error)) => return Err(runtime(error)),
            };
        }
        Ok(json!({ "sessions": ids }))
    }
}

fn session_id() -> Result<String, Fault> {
    let mut bytes = [0_u8; 32];
    getrandom::fill(&mut bytes).map_err(runtime)?;
    Ok(hex::encode(bytes))
}

#[cfg(test)]
mod tests;
