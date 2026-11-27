use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdout, Command, Stdio};

use atlas_core::{worker_protocol_version, WorkerResponse};
use serde::Serialize;
use serde_json::{json, Value};

use super::receipt::{Boundary, Pending};
use super::{runtime, LiveCall};
use crate::{worker, Args, Fault};

#[derive(Debug)]
pub(super) enum WorkerFailure {
    /// A complete error reply leaves the pipe aligned for the caller's next action.
    Rejected(String),
    /// A broken transport or invalid reply makes the effect of an outstanding write unknown.
    Lost(String),
}

impl WorkerFailure {
    pub(super) fn into_fault(self) -> Fault {
        match self {
            Self::Rejected(reason) => Fault::Runtime(reason),
            Self::Lost(reason) => Fault::Runtime(format!("在线会话已失效：{reason}")),
        }
    }

    fn transport(error: impl std::fmt::Display) -> Self {
        Self::Lost(format!("Worker 通信失败：{error}"))
    }
}

pub(super) struct ResidentWorker {
    child: Child,
    output: BufReader<ChildStdout>,
    acknowledged: Option<Boundary>,
    pending: Option<Pending>,
}

impl ResidentWorker {
    pub(super) fn start(device: Option<&str>) -> Result<Self, Fault> {
        let python = worker::python_command(None);
        let script = worker::locate_worker(None)?;
        let mut command = Command::new(&python);
        command.arg(&script);
        let options = device
            .map(|value| vec!["--device".into(), value.into()])
            .unwrap_or_default();
        worker::attach_runtime_flags(&mut command, &Args::parse(&options, &[])?);
        worker::configure_worker_environment(&mut command)?;
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                Fault::Runtime(format!(
                    "启动在线 Worker 失败（{python} {}）：{e}",
                    script.display()
                ))
            })?;
        let output = BufReader::new(child.stdout.take().expect("piped Worker stdout"));
        Ok(Self {
            child,
            output,
            acknowledged: None,
            pending: None,
        })
    }

    pub(super) fn call(
        &mut self,
        request: &LiveCall,
        session: &str,
    ) -> Result<Value, WorkerFailure> {
        if self
            .acknowledged
            .as_ref()
            .is_some_and(|b| !b.accepts(request))
        {
            return Err(WorkerFailure::Rejected(
                "请求中的 expected_position 或 expected_revision 已过期，可从 status 读取当前边界"
                    .into(),
            ));
        }
        if self
            .acknowledged
            .as_ref()
            .is_some_and(|b| !b.permits_durable(request))
        {
            return Err(WorkerFailure::Rejected(
                "持久补丁需要匹配的完整模型指纹及父权重链".into(),
            ));
        }
        if let LiveCall::Restore {
            patch, max_bytes, ..
        } = request
        {
            atlas_check::cooperative_patch::verify(patch, *max_bytes)
                .map_err(WorkerFailure::Rejected)?;
        }
        if let LiveCall::Adopt { proposal, .. } = request {
            if !self.pending.as_ref().is_some_and(|p| p.matches(proposal)) {
                return Err(WorkerFailure::Rejected(
                    "该会话在此边界没有匹配的可采纳提案".into(),
                ));
            }
        } else if matches!(request, LiveCall::Cooperate { .. }) {
            self.pending = None;
        }
        let input = self.child.stdin.as_mut().expect("piped Worker stdin");
        let state = exchange(input, &mut self.output, request, session)?;
        if matches!(
            request,
            LiveCall::Adopt {
                save_patch: true,
                ..
            }
        ) && !self
            .acknowledged
            .as_ref()
            .is_some_and(|p| p.confirms_parent(&state["patch"]))
        {
            return Err(WorkerFailure::Lost(
                "导出的补丁未绑定到写入前的权重链".into(),
            ));
        }
        let next = Boundary::from_receipt(&state);
        if self.acknowledged.as_ref().is_some_and(|b| {
            !b.can_advance(request, &next)
                || (matches!(request, LiveCall::Research { .. })
                    && state["research"]["committed"] == true
                    && !b.confirms_research_writes(&state))
        }) {
            return Err(WorkerFailure::Lost(
                "Worker 回执与上次已确认的模型、前缀或修订不一致".into(),
            ));
        }
        match request {
            LiveCall::Cooperate { .. } => {
                atlas_check::cooperative_edit::replay(&state["cooperation"]).map_err(|reason| {
                    WorkerFailure::Rejected(format!("协同回执未通过独立复算：{reason}"))
                })?;
                self.pending = Pending::from_trial(&state);
            }
            LiveCall::Adopt { .. } if !self.pending.take().is_some_and(|p| p.confirms(&state)) => {
                return Err(WorkerFailure::Lost(
                    "Worker 的实际写入与试算通过的参数范围或字节不一致".into(),
                ));
            }
            LiveCall::Handoff { .. } if state["handoff"]["changed"] == true => self.pending = None,
            LiveCall::Research { .. } if state["research"]["committed"] == true => {
                self.pending = None
            }
            LiveCall::Step { .. }
            | LiveCall::Edit { .. }
            | LiveCall::Restore { .. }
            | LiveCall::Close { .. } => self.pending = None,
            _ => {}
        }
        self.acknowledged = Some(next);
        Ok(state)
    }

    pub(super) fn is_running(&mut self) -> Result<bool, Fault> {
        self.child
            .try_wait()
            .map(|status| status.is_none())
            .map_err(runtime)
    }
}

impl Drop for ResidentWorker {
    fn drop(&mut self) {
        self.child.stdin.take();
        // Close is acknowledged after the Worker releases the model. An interrupted
        // exchange can also land here, while the Worker is stalled in a backend.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub(super) fn exchange(
    mut input: impl Write,
    mut output: impl BufRead,
    request: &LiveCall,
    session: &str,
) -> Result<Value, WorkerFailure> {
    if matches!(request, LiveCall::Open { .. }) {
        let mut message = serde_json::to_value(request).map_err(WorkerFailure::transport)?;
        message
            .as_object_mut()
            .expect("tagged control object")
            .remove("device");
        message["session"] = json!(session);
        message["op"] = json!("live");
        message["version"] = json!(worker_protocol_version());
        serde_json::to_writer(&mut input, &message).map_err(WorkerFailure::transport)?;
    } else {
        // Existing-session requests already carry the handle. Stream the data panel
        // or patch directly to the pipe instead of duplicating it as a JSON tree.
        #[derive(Serialize)]
        struct WorkerRequest<'a> {
            op: &'static str,
            version: &'static str,
            #[serde(flatten)]
            request: &'a LiveCall,
        }
        let message = WorkerRequest {
            op: "live",
            version: worker_protocol_version(),
            request,
        };
        serde_json::to_writer(&mut input, &message).map_err(WorkerFailure::transport)?;
    }
    input
        .write_all(b"\n")
        .and_then(|()| input.flush())
        .map_err(WorkerFailure::transport)?;

    let mut line = String::new();
    loop {
        line.clear();
        if output
            .read_line(&mut line)
            .map_err(WorkerFailure::transport)?
            == 0
        {
            return Err(WorkerFailure::Lost(
                "Worker 已退出，没有返回本次操作的回执".into(),
            ));
        }
        if !line.trim().is_empty() {
            break;
        }
    }
    let mut doc: Value = serde_json::from_str(&line).map_err(WorkerFailure::transport)?;
    let live = doc
        .get_mut("done")
        .and_then(Value::as_object_mut)
        .and_then(|done| done.remove("live"));
    let response: WorkerResponse = serde_json::from_value(doc).map_err(WorkerFailure::transport)?;
    if response.stream_refs().and_then(|r| r.version.as_deref()) != Some(worker_protocol_version())
    {
        return Err(WorkerFailure::Lost("Worker 回执缺少匹配的协议版本".into()));
    }
    match response {
        WorkerResponse::Error(error) => {
            let message = format!("{}：{}", error.error_type, error.message);
            if error.error_type == "LiveSessionLost" {
                Err(WorkerFailure::Lost(message))
            } else {
                Err(WorkerFailure::Rejected(message))
            }
        }
        WorkerResponse::Done(done) if done.n_errors == Some(0) => {
            let mut state =
                live.ok_or_else(|| WorkerFailure::Lost("Worker 未返回本次操作的会话状态".into()))?;
            if !valid_state(&state, request, session) {
                return Err(WorkerFailure::Lost(
                    "Worker 的状态回执与会话或 token 边界不符".into(),
                ));
            }
            if let Some(seconds) = done
                .elapsed_sec
                .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
            {
                state["elapsed_ms"] = json!(seconds * 1000.0);
            }
            Ok(state)
        }
        _ => Err(WorkerFailure::Lost(
            "Worker 未返回有效的在线操作回执".into(),
        )),
    }
}

fn valid_state(state: &Value, request: &LiveCall, session: &str) -> bool {
    let (Some(tokens), Some(prompt_length), Some(position), Some(revision)) = (
        state["tokens"].as_array(),
        state["prompt_length"].as_u64(),
        state["position"].as_u64(),
        state["revision"].as_u64(),
    ) else {
        return false;
    };
    if state["session"] != session
        || (state.get("readout_revision").is_some() && !state["readout_revision"].is_u64())
        || state["model"].as_str().map_or(true, str::is_empty)
        || !state["finished"].is_boolean()
        || prompt_length == 0
        || prompt_length.checked_add(position) != Some(tokens.len() as u64)
        || !tokens.iter().all(Value::is_u64)
    {
        return false;
    }
    match request {
        LiveCall::Open {
            model,
            input_ids,
            fingerprint_chunk_bytes,
            ..
        } => {
            revision == 0
                && state["readout_revision"]
                    .as_u64()
                    .is_none_or(|rev| rev == 0)
                && position == 0
                && state["model"].as_str() == Some(model.as_str())
                && (fingerprint_chunk_bytes.is_none()
                    || (state["weight_digest_kind"] == "torch_state_sha256"
                        && state["base_model_digest"]
                            .as_str()
                            .is_some_and(super::receipt::is_proposal_id)
                        && state["weight_chain"] == state["base_model_digest"]))
                && tokens
                    .iter()
                    .map(Value::as_u64)
                    .eq(input_ids.iter().copied().map(Some))
        }
        LiveCall::Edit {
            expected_position,
            expected_revision,
            edits,
            ..
        } => {
            position == *expected_position
                && expected_revision.checked_add(1) == Some(revision)
                && state["effective_position"].as_u64() == Some(position)
                && state["edits"]
                    .as_array()
                    .is_some_and(|applied| applied.len() == edits.len())
        }
        LiveCall::Research {
            expected_position,
            expected_revision,
            ..
        } => state["research"]["committed"]
            .as_bool()
            .is_some_and(|committed| {
                position == *expected_position
                    && expected_revision.checked_add(u64::from(committed)) == Some(revision)
                    && state["research"]["prediction_invalidated"].as_bool() == Some(committed)
                    && (!committed
                        || state["weight_chain"]
                            .as_str()
                            .is_some_and(super::receipt::is_proposal_id))
            }),
        LiveCall::Probe {
            expected_position,
            expected_revision,
            ..
        } => {
            position == *expected_position
                && revision == *expected_revision
                && state["probe"].is_object()
        }
        LiveCall::Peek {
            expected_position,
            expected_revision,
            expected_readout_revision,
            include_logits,
            hash_logits,
            reference_token,
            distribution_reference,
            ..
        } => {
            let dist = &state["distribution"];
            let token = state["token"].as_u64();
            let vocab = dist["vocabulary_size"].as_u64();
            position == *expected_position
                && revision == *expected_revision
                && expected_readout_revision.map_or(true, |r| state["readout_revision"].as_u64() == Some(r))
                && state["token_advanced"] == false
                && token.zip(vocab).is_some_and(|(t, v)| t < v)
                && dist["selected_token"] == state["token"]
                && dist["entropy_nats"].as_f64().is_some_and(f64::is_finite)
                && dist["selected_nll_nats"]
                    .as_f64()
                    .is_some_and(f64::is_finite)
                && (reference_token.is_none() || token == *reference_token)
                && (distribution_reference.as_deref() != Some("compare")
                    || dist["kl_reference_to_current_nats"]
                        .as_f64()
                        .is_some_and(|v| v.is_finite() && v >= 0.0))
                && (*hash_logits != Some(true)
                    || state["full_logits_sha256"]
                        .as_str()
                        .is_some_and(|v| v.len() == 64 && v.bytes().all(|c| c.is_ascii_hexdigit())))
                && (*include_logits != Some(true)
                    || state["logits"].as_array().is_some_and(|a| {
                        Some(a.len() as u64) == vocab && a.iter().all(Value::is_number)
                    }))
        }
        LiveCall::Cooperate {
            expected_revision,
            expected_position,
            study,
            ..
        } => {
            position == *expected_position
                && revision == *expected_revision
                && super::receipt::valid_cooperation(state, study)
        }
        LiveCall::Adopt {
            expected_revision,
            expected_position,
            proposal,
            save_patch,
            ..
        } => {
            position == *expected_position
                && expected_revision.checked_add(1) == Some(revision)
                && state["effective_position"].as_u64() == Some(position)
                && state["adopted_proposal"].as_str() == Some(proposal)
                && super::receipt::is_proposal_id(proposal)
                && state["edits"].as_array().is_some_and(|rows| {
                    !rows.is_empty()
                        && rows.iter().all(|row| {
                            row["parameter"]
                                .as_str()
                                .is_some_and(|name| !name.trim().is_empty())
                                && row["op"] == "low_rank"
                        })
                })
                && if *save_patch {
                    serde_json::from_value::<atlas_core::cooperative_patch::CooperativePatch>(
                        state["patch"].clone(),
                    )
                    .is_ok_and(|patch| {
                        patch.proposal == *proposal
                            && atlas_check::cooperative_patch::matches_writes(state, &patch)
                            && atlas_check::cooperative_patch::verify(&patch, usize::MAX).is_ok()
                    })
                } else {
                    state["patch"].is_null()
                }
        }
        LiveCall::Restore {
            expected_position,
            expected_revision,
            patch,
            ..
        } => {
            position == *expected_position
                && expected_revision.checked_add(1) == Some(revision)
                && state["effective_position"].as_u64() == Some(position)
                && state["restored_patch"] == patch.id
                && state["restored_proposal"] == patch.proposal
                && atlas_check::cooperative_patch::matches_writes(state, patch)
        }
        LiveCall::Handoff {
            expected_position,
            expected_revision,
            program,
            ..
        } => {
            let changed = state["handoff"]["changed"].as_bool();
            changed.is_some()
                && state["handoff"]["changed_weight_storage"].is_boolean()
                && position == *expected_position
                && expected_revision.checked_add(u64::from(changed == Some(true))) == Some(revision)
                && state["effective_position"] == position
                && state["handoff"]["after"] == state["execution_program_id"]
                && state["execution_program_id"] == program["id"]
        }
        LiveCall::Step {
            expected_position,
            expected_revision,
            expected_readout_revision,
            include_logits,
            reference_token,
            hash_logits,
            ..
        } => {
            expected_position.checked_add(1) == Some(position)
                && revision == *expected_revision
                && expected_readout_revision.map_or(true, |r| state["readout_revision"].as_u64() == Some(r))
                && tokens.last() == state.get("token")
                && (reference_token.is_none()
                    || (state["token"].as_u64() == *reference_token
                        && state["token_source"] == "external_reference"
                        && state["reference_nll_nats"]
                            .as_f64()
                            .is_some_and(f64::is_finite)))
                && (*hash_logits != Some(true)
                    || (state["full_logits_sha256"].as_str().is_some_and(|s| {
                        s.len() == 64 && s.bytes().all(|x| x.is_ascii_hexdigit())
                    }) && state["vocabulary_size"].as_u64().is_some_and(|n| n > 0)))
                && (include_logits != &Some(true)
                    || state["logits"].as_array().is_some_and(|logits| {
                        !logits.is_empty() && logits.iter().all(Value::is_number)
                    }))
        }
        LiveCall::Close {
            expected_position,
            expected_revision,
            ..
        } => {
            position == *expected_position
                && revision == *expected_revision
                && state["closed"] == true
        }
        LiveCall::Parameters { .. } => state["parameters"].is_array(),
        LiveCall::Status { .. } => true,
        LiveCall::List => false,
    }
}
