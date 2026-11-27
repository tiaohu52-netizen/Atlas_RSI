//! Coordinates and stored-byte identities of acknowledged writes.

use super::*;
use atlas_core::dynamics::DynamicsFrame;

pub(super) fn regions(s: &mut Scene, r: Rect, state: &ViewState, frame: &DynamicsFrame) {
    s.panel(r);
    let x = r.x + 16;
    let w = r.w - 32;
    s.text(
        Rect::new(x, r.y + 9, w * 2 / 3, 26),
        "已写入的权重区域",
        Face::Strong,
        18,
        WHITE,
    );
    s.right_text(
        Rect::new(x + w * 2 / 3, r.y + 12, w / 3, 22),
        format!("{} 项写入", frame.edits.len()),
        Face::Body,
        13,
        AMBER,
    );
    let row_height = if frame.edits.iter().any(|e| e.block.is_some()) {
        116
    } else {
        59
    };
    let rows = ((r.h - 56) / row_height).max(1) as usize;
    let limit = frame.edits.len().saturating_sub(rows);
    s.heat_area = Some(r);
    s.layer_limit = limit;
    for (i, edit) in frame
        .edits
        .iter()
        .skip(state.layer_offset.min(limit))
        .take(rows)
        .enumerate()
    {
        let y = r.y + 48 + i as i32 * row_height;
        if y + 42 > r.bottom() {
            break;
        }
        s.fill(Rect::new(x, y + 3, 3, 16), AMBER);
        s.text(
            Rect::new(x + 12, y, w - 14, 22),
            &edit.parameter,
            Face::Mono,
            14,
            WHITE,
        );
        let Some(block) = &edit.block else {
            s.text(
                Rect::new(x + 12, y + 24, w - 14, 18),
                &edit.op,
                Face::Mono,
                12,
                LABEL,
            );
            continue;
        };
        s.text(
            Rect::new(x + 12, y + 26, w - 14, 20),
            format!(
                "{}  ·  {}  ·  {} 个参数",
                block.id,
                block.dtype.trim_start_matches("torch."),
                block.numel
            ),
            Face::Body,
            13,
            WHITE,
        );
        s.text(
            Rect::new(x + 12, y + 49, w - 14, 20),
            format!(
                "行 [{}, {})     列 [{}, {})",
                block.rows[0], block.rows[1], block.cols[0], block.cols[1]
            ),
            Face::Mono,
            13,
            WHITE,
        );
        let digest = |s: &str| {
            s.trim_start_matches("sha256:")
                .chars()
                .take(16)
                .collect::<String>()
        };
        s.text(
            Rect::new(x + 12, y + 74, w - 14, 20),
            format!(
                "写前 {}     →     写后 {}",
                digest(&block.before_digest),
                digest(&block.after_digest)
            ),
            Face::Mono,
            12,
            LABEL,
        );
        if i + 1 < rows.min(frame.edits.len()) {
            s.line(x, y + 103, x + w, y + 103, EDGE, 1);
        }
    }
}
