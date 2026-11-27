use super::*;
use atlas_core::dynamics::DynamicsFrame;
use std::collections::{HashMap, HashSet};

fn bounded_window(length: usize, index: usize, capacity: usize) -> std::ops::Range<usize> {
    let width = capacity.max(1).min(length);
    let start = index.saturating_sub(width / 2).min(length - width);
    start..start + width
}

fn shade(ratio: f64) -> Color {
    const RAMP: [Color; 5] = [0x183333, 0x235550, 0x397d68, 0x72ac7e, 0xd8e59b];
    let t = ratio.clamp(0.0, 1.0) * 4.0;
    let i = (t as usize).min(3);
    let f = t - i as f64;
    let channel = |shift: u32| {
        let a = ((RAMP[i] >> shift) & 255) as f64;
        let b = ((RAMP[i + 1] >> shift) & 255) as f64;
        (a + (b - a) * f).round() as u32
    };
    (channel(16) << 16) | (channel(8) << 8) | channel(0)
}

pub(super) fn heatmap(s: &mut Scene, r: Rect, state: &ViewState, v: &View<'_>) {
    s.panel(r);
    let body = Rect::new(r.x + 16, r.y + 59, r.w - 32, r.h - 92);
    s.text(
        Rect::new(r.x + 16, r.y + 10, r.w - 32, 26),
        "层激活",
        Face::Strong,
        18,
        WHITE,
    );
    s.text(
        Rect::new(r.x + 16, r.y + 35, r.w - 32, 19),
        "各 token 前缀末位的 RMS",
        Face::Body,
        12,
        LABEL,
    );
    let steps: Vec<_> = v
        .frames
        .iter()
        .copied()
        .filter(|e| matches!(e.action.as_str(), "step" | "reference"))
        .collect();
    let selected_seq = v.selected().map_or(0, |f| f.seq);
    let step_idx = steps
        .partition_point(|f| f.seq <= selected_seq)
        .saturating_sub(1);
    let name_w = (r.w / 5).clamp(80, 152);
    let grid = Rect::new(body.x + name_w, body.y, (body.w - name_w).max(0), body.h);
    let window = bounded_window(steps.len(), step_idx, (grid.w / 15).max(2) as usize);
    let columns = &steps[window];
    let mut seen = HashSet::new();
    let mut names = Vec::new();
    for frame in columns {
        for layer in &frame.layers {
            if seen.insert(layer.name.as_str()) {
                names.push(layer.name.as_str());
            }
        }
    }
    if names.is_empty() || grid.h < 16 || grid.w < 20 {
        let reason = columns.iter().rev().find_map(|f| f.layer_note.as_deref());
        let text = if columns.is_empty() {
            "等待生成步骤"
        } else {
            "本区间未取得层读数"
        };
        let y = body.y + body.h / 2;
        s.line(body.x, y - 18, body.right(), y - 18, EDGE, 1);
        s.text(
            Rect::new(body.x, y - 12, body.w, 26),
            text,
            Face::Strong,
            16,
            LABEL,
        );
        if let Some(reason) = reason {
            s.text(
                Rect::new(body.x, y + 15, body.w, 23),
                reason,
                Face::Body,
                12,
                LABEL,
            );
        }
        return;
    }
    let mut ranges: HashMap<&str, (f64, f64)> = HashMap::new();
    let mut maximum = 0.0_f64;
    for layer in columns
        .iter()
        .flat_map(|f| &f.layers)
        .filter(|l| l.rms.is_finite() && l.rms >= 0.0)
    {
        let range = ranges.entry(&layer.name).or_insert((layer.rms, layer.rms));
        range.0 = range.0.min(layer.rms);
        range.1 = range.1.max(layer.rms);
        maximum = maximum.max(layer.rms);
    }
    s.button(
        Rect::new(r.right() - 107, r.y + 11, 91, 26),
        if state.shared_scale {
            "统一色阶 R"
        } else {
            "逐层色阶 R"
        },
        Action::ColorScale,
        false,
    );
    if r.w >= 490 {
        let x = r.right() - 228;
        s.text(
            Rect::new(x - 27, r.y + 16, 25, 19),
            if state.shared_scale { "0" } else { "最小" },
            Face::Body,
            11,
            LABEL,
        );
        for n in 0..48 {
            s.fill(Rect::new(x + n, r.y + 23, 1, 6), shade(n as f64 / 47.0));
        }
        s.text(
            Rect::new(x + 54, r.y + 16, 62, 19),
            if state.shared_scale {
                value(maximum)
            } else {
                "最大".into()
            },
            Face::Body,
            11,
            LABEL,
        );
    }
    let max_rows = (grid.h / 18).max(1) as usize;
    let start = state.layer_offset.min(names.len().saturating_sub(max_rows));
    let end = (start + max_rows).min(names.len());
    s.heat_area = Some(Rect::new(body.x, body.y, body.w, body.h));
    s.layer_limit = names.len().saturating_sub(max_rows);
    let visible = &names[start..end];
    let prefix = common_path(&names);
    let row_h = (grid.h / visible.len() as i32).min(42);
    let occupied_h = row_h * visible.len() as i32;
    let column_count = columns.len() as i32;
    for (row, name) in visible.iter().enumerate() {
        let y = grid.y + row as i32 * row_h;
        let selected = state.selected_layer.as_deref() == Some(*name);
        s.text(
            Rect::new(body.x, y, name_w - 4, row_h),
            name.strip_prefix(prefix).unwrap_or(name),
            Face::Mono,
            12,
            if selected { MINT } else { LABEL },
        );
    }
    for (i, frame) in columns.iter().enumerate() {
        let left = grid.x + grid.w * i as i32 / column_count;
        let right = grid.x + grid.w * (i + 1) as i32 / column_count;
        let readings: HashMap<_, _> = frame
            .layers
            .iter()
            .map(|l| (l.name.as_str(), l.rms))
            .collect();
        for (row, name) in visible.iter().enumerate() {
            let y = grid.y + row as i32 * row_h;
            let cell = Rect::new(left, y, (right - left - 2).max(1), row_h - 2);
            if let Some(n) = readings.get(name).filter(|n| n.is_finite() && **n >= 0.0) {
                let (minimum, highest) = if state.shared_scale {
                    (0.0, maximum)
                } else {
                    ranges[name]
                };
                let ratio = if highest > minimum {
                    (*n - minimum) / (highest - minimum)
                } else {
                    0.5
                };
                s.fill(cell, shade(ratio));
                if cell.w > 65 && cell.h >= 22 {
                    s.text(
                        Rect::new(left + 6, y, cell.w - 8, cell.h),
                        value(*n),
                        Face::Mono,
                        12,
                        if ratio > 0.62 { BACK } else { WHITE },
                    );
                }
            } else {
                s.fill(cell, TILE);
                s.text(
                    Rect::new(left + 4, y, cell.w - 5, cell.h),
                    "—",
                    Face::Mono,
                    11,
                    LABEL,
                );
            }
            if frame.seq == selected_seq && state.selected_layer.as_deref() == Some(*name) {
                s.outline(cell, WHITE);
            }
            s.hits
                .push((cell, Action::Focus(frame.seq, Some((*name).to_owned()))));
        }
        if i > 0 && frame.revision != columns[i - 1].revision {
            s.fill(Rect::new(left - 2, grid.y, 2, occupied_h), AMBER);
        }
        let spacing = (column_count * 40 / grid.w.max(1) + 1) as usize;
        if i % spacing == 0
            && (i + 1 == columns.len() || right + 29 < grid.right() || column_count < 4)
        {
            s.text(
                Rect::new(
                    left,
                    grid.y + occupied_h + 1,
                    (grid.right() - left).min(65),
                    17,
                ),
                format!("#{}", frame.position),
                Face::Mono,
                10,
                LABEL,
            );
        }
        if frame.seq == selected_seq {
            s.fill(
                Rect::new(left, grid.y - 3, (right - left - 2).max(1), 2),
                MINT,
            );
        }
    }
    let footer_y = r.bottom() - 26;
    let profile_y = grid.y + occupied_h + 28;
    if footer_y - profile_y >= 76 {
        let name = state
            .selected_layer
            .as_deref()
            .filter(|n| names.contains(n))
            .unwrap_or(visible[0]);
        profile(
            s,
            Rect::new(body.x, profile_y, body.w, footer_y - profile_y),
            columns,
            name,
        );
    }
    let range = format!(
        "生成位置 {}–{}",
        columns[0].position,
        columns[columns.len() - 1].position
    );
    s.text(
        Rect::new(body.x, footer_y, body.w - 83, 20),
        range,
        Face::Body,
        12,
        LABEL,
    );
    if names.len() > max_rows {
        s.right_text(
            Rect::new(r.right() - 143, footer_y, 70, 20),
            format!("{}–{} / {}", start + 1, end, names.len()),
            Face::Mono,
            11,
            LABEL,
        );
        let up = Rect::new(r.right() - 66, footer_y, 22, 20);
        let down = Rect::new(r.right() - 40, footer_y, 22, 20);
        s.text(up, "▲", Face::Body, 12, if start > 0 { MINT } else { EDGE });
        s.text(
            down,
            "▼",
            Face::Body,
            12,
            if end < names.len() { MINT } else { EDGE },
        );
        s.hits.push((up, Action::LayerPage(-(max_rows as isize))));
        s.hits.push((down, Action::LayerPage(max_rows as isize)));
    }
}

fn common_path<'a>(names: &[&'a str]) -> &'a str {
    let Some(&first) = names.first() else {
        return "";
    };
    if names.len() < 2 {
        return "";
    }
    for (i, _) in first.rmatch_indices('.') {
        let prefix = &first[..i + 1];
        if names.iter().all(|n| n.starts_with(prefix)) {
            return prefix;
        }
    }
    ""
}

// Use spare space on small models to show the selected, named module over the window.
// A missing sample or weight change breaks the connecting line.
fn profile(s: &mut Scene, r: Rect, frames: &[&DynamicsFrame], name: &str) {
    let samples: Vec<_> = frames
        .iter()
        .map(|f| {
            f.layers
                .iter()
                .find(|l| l.name == name)
                .map(|l| l.rms)
                .filter(|n| n.is_finite() && *n >= 0.0)
        })
        .collect();
    let Some(maximum) = samples.iter().flatten().copied().reduce(f64::max) else {
        return;
    };
    s.line(r.x, r.y, r.right(), r.y, EDGE, 1);
    s.text(
        Rect::new(r.x, r.y + 4, r.w - 96, 23),
        format!("RMS 轨迹  ·  {name}"),
        Face::Body,
        12,
        LABEL,
    );
    s.right_text(
        Rect::new(r.right() - 92, r.y + 4, 92, 23),
        value(maximum),
        Face::Mono,
        11,
        LABEL,
    );
    let plot = Rect::new(r.x + 4, r.y + 34, r.w - 8, r.h - 45);
    let floor = plot.bottom();
    s.line(plot.x, floor, plot.right(), floor, EDGE, 1);
    let mut previous = None;
    for (i, (f, v)) in frames.iter().zip(samples).enumerate() {
        let Some(n) = v else {
            previous = None;
            continue;
        };
        let x = plot.x + ((i as f64 + 0.5) * plot.w as f64 / frames.len() as f64) as i32;
        let y = floor
            - if maximum > 0.0 {
                (n / maximum * plot.h as f64).round() as i32
            } else {
                0
            };
        if let Some((px, py, revision, position)) = previous {
            if f.revision == revision && f.position.checked_sub(1) == Some(position) {
                s.line(px, py, x, y, MINT, 1);
            }
        }
        s.dot(x - 3, y - 3, 6, MINT);
        s.hits.push((
            Rect::new(x - 6, y - 6, 12, 12),
            Action::Focus(f.seq, Some(name.into())),
        ));
        previous = Some((x, y, f.revision, f.position));
    }
}

pub(super) fn timeline(s: &mut Scene, r: Rect, v: &View<'_>) {
    s.panel(r);
    s.text(
        Rect::new(r.x + 16, r.y + 9, r.w / 2, 25),
        "事件轨迹",
        Face::Strong,
        17,
        WHITE,
    );
    let area = Rect::new(r.x + 81, r.y + 40, r.w - 100, r.h - 52);
    let window = bounded_window(v.frames.len(), v.index, (area.w / 11).max(1) as usize);
    let frames = &v.frames[window];
    let trials = frames.iter().any(|f| f.action == "cooperate");
    let tracks = if trials { 4 } else { 3 };
    let row_h = (area.h / tracks).max(12);
    let token_y = area.y + row_h / 2;
    let latency_y = area.y + row_h * 2 - 4;
    let trial_y = area.y + row_h * 2 + row_h / 2;
    let edit_y = area.y + row_h * (tracks - 1) + row_h / 2;
    let trial_track = trials.then_some(("候选试算", trial_y));
    for (label, y) in [("生成", token_y), ("生成耗时", latency_y - 5)]
        .into_iter()
        .chain(trial_track)
        .chain([("权重写入", edit_y)])
    {
        s.text(
            Rect::new(r.x + 16, y - 10, 61, 20),
            label,
            Face::Body,
            12,
            LABEL,
        );
        s.line(area.x, y, area.right(), y, EDGE, 1);
    }
    if frames.is_empty() {
        return;
    }
    s.right_text(
        Rect::new(r.x + r.w / 2, r.y + 10, r.w / 2 - 16, 22),
        format!(
            "事件序号  {} – {}",
            frames[0].seq,
            frames[frames.len() - 1].seq
        ),
        Face::Mono,
        11,
        LABEL,
    );
    let max_latency = frames
        .iter()
        .filter(|f| matches!(f.action.as_str(), "step" | "reference"))
        .filter_map(|f| f.elapsed_ms)
        .filter(|t| t.is_finite() && *t >= 0.0)
        .fold(0.0, f64::max);
    if max_latency > 0.0 && r.w >= 560 {
        s.text(
            Rect::new(r.x + 127, r.y + 10, r.w / 2 - 121, 22),
            format!("峰值耗时 {} ms", value(max_latency)),
            Face::Body,
            11,
            LABEL,
        );
    }
    let count = frames.len() as i32;
    for (i, f) in frames.iter().enumerate() {
        let left = area.x + area.w * i as i32 / count;
        let right = area.x + area.w * (i + 1) as i32 / count;
        let x = (left + right) / 2;
        let selected = Some(f.seq) == v.selected().map(|e| e.seq);
        if selected {
            s.fill(Rect::new(x - 1, area.y - 4, 2, area.h + 5), 0x709d8b);
        }
        match f.action.as_str() {
            "step" | "reference" => {
                s.dot(x - 3, token_y - 3, 7, action_color(f));
                if right - left >= 48 {
                    if let Some(token) = f.token {
                        s.text(
                            Rect::new(x + 6, token_y - 11, (right - x - 5).max(0), 21),
                            token.to_string(),
                            Face::Mono,
                            11,
                            WHITE,
                        );
                    }
                }
                if let Some(t) = f.elapsed_ms.filter(|t| t.is_finite() && *t >= 0.0) {
                    let h = if max_latency > 0.0 {
                        (t / max_latency * (row_h - 3) as f64).round() as i32
                    } else {
                        0
                    };
                    let bar = ((right - left) / 3).clamp(3, 19);
                    s.fill(Rect::new(x - bar / 2, latency_y - h, bar, h.max(1)), BLUE);
                }
            }
            "cooperate" | "probe" => {
                s.outline(Rect::new(x - 4, trial_y - 4, 9, 9), BLUE);
            }
            "edit" | "adopt" | "restore" | "handoff" => {
                s.fill(Rect::new(x - 3, edit_y - 5, 7, 11), AMBER);
                if right - left >= 52 {
                    s.text(
                        Rect::new(x + 6, edit_y - 10, right - x - 5, 20),
                        format!("r{}", f.revision),
                        Face::Mono,
                        11,
                        AMBER,
                    );
                }
            }
            _ => s.dot(x - 2, token_y - 2, 5, LABEL),
        }
        s.hits.push((
            Rect::new(left, area.y, right - left, area.h),
            Action::Focus(f.seq, None),
        ));
    }
}

pub(super) fn action_color(f: &DynamicsFrame) -> Color {
    match f.action.as_str() {
        "edit" | "adopt" | "restore" | "handoff" => AMBER,
        "cooperate" | "reference" | "probe" => BLUE,
        "step" => MINT,
        _ => LABEL,
    }
}
