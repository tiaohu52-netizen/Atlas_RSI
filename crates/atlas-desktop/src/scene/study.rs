//! Measured validation panel at an unchanged weight revision.

use super::*;
use atlas_core::dynamics::{CandidateReading, CooperativeReading};

pub(super) fn number(n: f64) -> String {
    if n != 0.0 && n.abs() < 0.001 {
        format!("{n:.2e}")
    } else {
        value(n)
    }
}

pub(super) fn selected<'a>(
    state: &ViewState,
    study: &'a CooperativeReading,
) -> Option<&'a CandidateReading> {
    state
        .selected_candidate
        .as_ref()
        .and_then(|id| study.candidates.iter().find(|a| a.id == *id))
        .or_else(|| {
            study
                .validation_selected
                .as_ref()
                .and_then(|id| study.candidates.iter().find(|a| a.id == *id))
        })
        .or_else(|| study.candidates.first())
}

pub(super) fn candidates(
    s: &mut Scene,
    r: Rect,
    state: &ViewState,
    seq: u64,
    study: &CooperativeReading,
) {
    s.panel(r);
    let x = r.x + 16;
    let w = r.w - 32;
    s.text(
        Rect::new(x, r.y + 9, w / 2, 25),
        "候选验证",
        Face::Strong,
        18,
        WHITE,
    );
    let (outcome, accent) = if study.eligible {
        ("可采纳", MINT)
    } else if study.audit.is_some() && study.validation_selected.is_some() {
        ("留出审计未通过", AMBER)
    } else {
        ("无可采纳候选", LABEL)
    };
    s.right_text(
        Rect::new(x + w / 2, r.y + 10, w / 2, 24),
        outcome,
        Face::Strong,
        13,
        accent,
    );
    s.text(
        Rect::new(x, r.y + 37, w, 20),
        &study.study_id,
        Face::Mono,
        12,
        LABEL,
    );
    let id_w = w * 42 / 100;
    let gain_w = (w - id_w) / 2;
    let last = x + id_w + gain_w;
    s.text(
        Rect::new(x, r.y + 67, id_w - 4, 20),
        "候选",
        Face::Body,
        12,
        LABEL,
    );
    s.right_text(
        Rect::new(x + id_w, r.y + 67, gain_w - 8, 20),
        "目标增益 / nat",
        Face::Body,
        12,
        LABEL,
    );
    s.right_text(
        Rect::new(last, r.y + 67, w - id_w - gain_w - 3, 20),
        "最坏保留回退 / nat",
        Face::Body,
        12,
        LABEL,
    );
    let rows = ((r.h - 122) / 27).max(0) as usize;
    let limit = study.candidates.len().saturating_sub(rows);
    let offset = state.layer_offset.min(limit);
    s.layer_limit = limit;
    s.heat_area = Some(r);
    let choice = selected(state, study).map(|c| c.id.as_str());
    for (i, a) in study.candidates.iter().skip(offset).take(rows).enumerate() {
        let y = r.y + 93 + i as i32 * 27;
        let rect = Rect::new(x - 3, y, w + 6, 25);
        if choice == Some(&a.id) {
            s.fill(rect, TILE);
        }
        let color = if a.eligible { MINT } else { LABEL };
        s.dot(x + 2, y + 9, 6, color);
        s.text(
            Rect::new(x + 16, y, id_w - 20, 24),
            &a.id,
            Face::Mono,
            12,
            WHITE,
        );
        s.right_text(
            Rect::new(x + id_w, y, gain_w - 8, 24),
            number(a.gain),
            Face::Mono,
            12,
            WHITE,
        );
        s.right_text(
            Rect::new(last, y, w - id_w - gain_w - 3, 24),
            number(a.worst_retention),
            Face::Mono,
            12,
            WHITE,
        );
        s.hits.push((rect, Action::Candidate(seq, a.id.clone())));
    }
    let count = if study.candidate_count > study.candidates.len() {
        format!(
            "此帧收录 {} / {} 项 · 完整结果见任务回执",
            study.candidates.len(),
            study.candidate_count
        )
    } else {
        format!(
            "{} 项候选  ·  {} 次前向  ·  {} 次反向",
            study.candidate_count, study.forwards, study.backwards
        )
    };
    s.text(
        Rect::new(x, r.bottom() - 26, w, 19),
        count,
        Face::Body,
        11,
        LABEL,
    );
}
