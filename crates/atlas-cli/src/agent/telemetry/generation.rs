//! Mirror observed one-shot generation events into a running workspace, preserving raw stdout.

use crate::agent::{local_host, task::now_ms, task_root};
use atlas_core::dynamics::{DynamicsFrame, TokenLogit};
use serde_json::Value;
use std::path::Path;
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::thread::{self, JoinHandle};

pub(crate) struct GenerationRelay {
    sender: Option<SyncSender<DynamicsFrame>>,
    writer: Option<JoinHandle<()>>,
    id: String,
    model: String,
    prompt: Option<u64>,
    skipped: usize,
}

impl GenerationRelay {
    pub fn start(request: &Value, explicit: Option<&Path>) -> Option<Self> {
        if request["op"] != "generate" {
            return None;
        }
        let root = match explicit {
            Some(path) => path.to_owned(),
            None => task_root(&std::env::current_dir().ok()?, None),
        };
        local_host::address(&root)?;
        let model = request["model"].as_str()?.to_owned();
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).ok()?;
        let (sender, rx) = mpsc::sync_channel::<DynamicsFrame>(super::BATCH);
        let writer = thread::spawn(move || {
            while let Ok(first) = rx.recv() {
                let batch: Vec<_> = std::iter::once(first)
                    .chain(rx.try_iter().take(super::BATCH - 1))
                    .collect();
                if let Err(error) =
                    local_host::post::<_, Value>(&root, "/api/dynamics/generation", &batch)
                {
                    eprintln!("Atlas 动态观察流：{error}");
                    break;
                }
            }
        });
        Some(Self {
            sender: Some(sender),
            writer: Some(writer),
            id: format!("generate-{}", hex::encode(nonce)),
            model,
            prompt: request["input_ids"].as_array().map(|ids| ids.len() as u64),
            skipped: 0,
        })
    }

    pub fn observe(&mut self, line: &str) {
        let Ok(doc) = serde_json::from_str::<Value>(line) else {
            return;
        };
        let (action, position, token, phase, logits, elapsed) =
            if let Some(row) = doc.get("observe") {
                if row["event"] != "token" || row["status"] != "ok" {
                    return;
                }
                let (Some(position), Some(token)) =
                    (row["total_tokens"].as_u64(), row["token"].as_u64())
                else {
                    return;
                };
                let logits = row["selected_logit"]
                    .as_f64()
                    .map(|logit| TokenLogit { token, logit })
                    .into_iter()
                    .collect();
                (
                    "step",
                    position,
                    Some(token),
                    row["phase"].as_str().map(str::to_owned),
                    logits,
                    None,
                )
            } else if let Some(done) = doc.get("done") {
                let Some(position) = done["n_new_tokens"].as_u64() else {
                    return;
                };
                (
                    "close",
                    position,
                    None,
                    None,
                    Vec::new(),
                    done["elapsed_sec"].as_f64().map(|sec| sec * 1000.0),
                )
            } else {
                return;
            };
        let mut note = "本次生成未提供模块 RMS".to_owned();
        if self.skipped > 0 {
            note.push_str(&format!("。显示队列漏过了 {} 条回执", self.skipped));
        }
        let frame = DynamicsFrame {
            time_ms: now_ms(),
            source: "worker.generate".into(),
            session: self.id.clone(),
            model: self.model.clone(),
            action: action.into(),
            position,
            token,
            forward: phase,
            top_logits: logits,
            elapsed_ms: elapsed,
            prompt_length: self.prompt,
            layer_note: Some(note),
            device: doc["done"]["device"].as_str().map(str::to_owned),
            base_model_digest: doc["done"]["model_digest"].as_str().map(str::to_owned),
            ..Default::default()
        };
        if let Some(sender) = &self.sender {
            match sender.try_send(frame) {
                Ok(()) => self.skipped = 0,
                Err(TrySendError::Full(_)) => self.skipped += 1,
                Err(TrySendError::Disconnected(_)) => self.sender = None,
            }
        }
    }
}

impl Drop for GenerationRelay {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(writer) = self.writer.take() {
            let _ = writer.join();
        }
        if self.skipped > 0 {
            eprintln!("Atlas 动态观察队列未显示最后 {} 条回执", self.skipped);
        }
    }
}
