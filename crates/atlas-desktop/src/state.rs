use crate::MonitorUpdate;
use atlas_core::dynamics::DynamicsFrame;
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

// Limit presentation memory, independently of the host's evidence retention.
const WINDOW_HISTORY: usize = 2048;

#[derive(Default)]
pub(crate) struct ViewState {
    stream: Option<String>,
    history: VecDeque<Arc<DynamicsFrame>>,
    session: Option<String>,
    held: Option<(Vec<Arc<DynamicsFrame>>, usize)>,
    pub connected: bool,
    pub error: Option<String>,
    pub recording_error: Option<String>,
    pub has_gap: bool,
    pub layer_offset: usize,
    pub selected_layer: Option<String>,
    pub selected_candidate: Option<String>,
    pub details_open: bool,
    pub shared_scale: bool,
}

pub(crate) struct View<'a> {
    pub frames: Vec<&'a DynamicsFrame>,
    pub index: usize,
}

impl View<'_> {
    pub fn selected(&self) -> Option<&DynamicsFrame> {
        self.frames.get(self.index).copied()
    }
}

impl ViewState {
    pub fn update(&mut self, update: MonitorUpdate) -> bool {
        let batch = match update {
            MonitorUpdate::Disconnected(error) => {
                let changed = self.connected || self.error.as_ref() != Some(&error);
                self.connected = false;
                self.error = Some(error);
                return changed;
            }
            MonitorUpdate::Batch(batch) => batch,
        };
        let reset = self.stream.as_ref() != Some(&batch.stream);
        if reset {
            *self = Self {
                stream: Some(batch.stream),
                ..Self::default()
            };
        }
        let mut changed = reset
            || !self.connected
            || (batch.lost && !self.has_gap)
            || self.recording_error != batch.recording_error;
        self.connected = true;
        self.error = None;
        self.recording_error = batch.recording_error;
        self.has_gap |= batch.lost;
        for event in batch.events {
            if self
                .history
                .back()
                .is_some_and(|last| last.seq >= event.seq)
            {
                continue;
            }
            if self.history.len() == WINDOW_HISTORY {
                if let Some(old) = self.history.pop_front() {
                    changed |= self.following() && self.session.as_ref() == Some(&old.session);
                }
            }
            changed |=
                self.following() && self.session.as_ref().map_or(true, |s| *s == event.session);
            self.history.push_back(Arc::new(event));
        }
        changed
    }

    pub fn following(&self) -> bool {
        self.held.is_none()
    }

    fn latest_session(&self) -> Option<&str> {
        self.session
            .as_deref()
            .or_else(|| self.history.back().map(|f| f.session.as_str()))
    }

    fn matching(&self) -> impl Iterator<Item = &Arc<DynamicsFrame>> {
        let session = self.latest_session();
        self.history
            .iter()
            .filter(move |f| Some(f.session.as_str()) == session)
    }

    pub fn view(&self) -> View<'_> {
        if let Some((frames, index)) = &self.held {
            return View {
                frames: frames.iter().map(Arc::as_ref).collect(),
                index: *index,
            };
        }
        let frames: Vec<_> = self.matching().map(Arc::as_ref).collect();
        View {
            index: frames.len().saturating_sub(1),
            frames,
        }
    }

    pub fn sessions(&self) -> Vec<(String, String)> {
        let mut seen = HashSet::new();
        self.history
            .iter()
            .rev()
            .filter(|f| seen.insert(f.session.as_str()))
            .map(|f| (f.session.clone(), f.model.clone()))
            .collect()
    }

    pub fn explicit_session(&self) -> Option<&str> {
        self.session.as_deref()
    }

    pub fn select_session(&mut self, session: Option<String>) {
        self.session = session;
        self.held = None;
        self.layer_offset = 0;
        self.selected_layer = None;
        self.selected_candidate = None;
    }

    fn hold(&mut self) {
        if self.held.is_none() {
            let frames: Vec<_> = self.matching().cloned().collect();
            if !frames.is_empty() {
                let index = frames.len() - 1;
                self.held = Some((frames, index));
            }
        }
    }

    pub fn toggle_follow(&mut self) {
        if self.held.is_some() {
            self.held = None;
            self.selected_candidate = None;
        } else {
            self.hold();
        }
    }

    pub fn move_cursor(&mut self, delta: isize) {
        self.hold();
        if let Some((frames, index)) = &mut self.held {
            *index = index.saturating_add_signed(delta).min(frames.len() - 1);
            self.selected_candidate = None;
        }
    }

    pub fn select_frame(&mut self, seq: u64, layer: Option<String>) {
        if self.held.is_none() {
            // A different session may have published between painting the cell and clicking it.
            let Some(event) = self.history.iter().find(|frame| frame.seq == seq) else {
                return;
            };
            let frames = self
                .history
                .iter()
                .filter(|frame| frame.session == event.session)
                .cloned()
                .collect();
            self.held = Some((frames, 0));
        }
        if let Some((frames, index)) = &mut self.held {
            if let Some(found) = frames.iter().position(|f| f.seq == seq) {
                *index = found;
                self.selected_layer = layer;
                self.selected_candidate = None;
            }
        }
    }

    pub fn select_candidate(&mut self, seq: u64, id: String) {
        self.select_frame(seq, None);
        if self.view().selected().is_some_and(|f| {
            f.seq == seq
                && f.cooperation.as_ref().is_some_and(|study| {
                    study.candidates.iter().any(|candidate| candidate.id == id)
                })
        }) {
            self.selected_candidate = Some(id);
            self.details_open = true;
        }
    }
}

#[cfg(test)]
mod tests;
