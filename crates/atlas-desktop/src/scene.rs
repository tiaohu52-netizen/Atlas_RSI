//! Device-independent layout in 96-DPI pixels. Only measured values become marks.

mod inspector;
mod study;
#[cfg(test)]
mod tests;
mod tracks;
mod writes;

#[cfg(test)]
mod contract;

use crate::state::{View, ViewState};

pub type Color = u32; // 0xRRGGBB
const BACK: Color = 0x101819;
const PANEL: Color = 0x162021;
const TILE: Color = 0x1c292a;
const EDGE: Color = 0x344445;
const LABEL: Color = 0xa8b8b5;
const WHITE: Color = 0xe4eeea;
const MINT: Color = 0x8ee5bf;
const AMBER: Color = 0xf2bd74;
const BLUE: Color = 0x82c2d5;
const RED: Color = 0xe07a72;

#[derive(Clone, Copy)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    fn new(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self {
            x,
            y,
            w: w.max(0),
            h: h.max(0),
        }
    }
    pub fn right(self) -> i32 {
        self.x + self.w
    }
    pub fn bottom(self) -> i32 {
        self.y + self.h
    }
    pub fn contains(self, x: i32, y: i32) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }
}

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
pub enum Face {
    Body,
    Strong,
    Mono,
    Display,
}

pub enum Draw {
    Fill(Rect, Color),
    Dot(Rect, Color),
    Line(i32, i32, i32, i32, Color, i32),
    Text(Rect, String, Face, i32, Color, bool),
}

#[derive(Clone)]
pub enum Action {
    Follow,
    Sessions,
    Details,
    Copy,
    ColorScale,
    Focus(u64, Option<String>),
    Candidate(u64, String),
    LayerPage(isize),
}

#[derive(Default)]
pub struct Scene {
    pub draws: Vec<Draw>,
    pub hits: Vec<(Rect, Action)>,
    pub heat_area: Option<Rect>,
    pub layer_limit: usize,
}

impl Scene {
    fn fill(&mut self, r: Rect, c: Color) {
        self.draws.push(Draw::Fill(r, c));
    }
    fn line(&mut self, x1: i32, y1: i32, x2: i32, y2: i32, c: Color, width: i32) {
        self.draws.push(Draw::Line(x1, y1, x2, y2, c, width));
    }
    fn dot(&mut self, x: i32, y: i32, size: i32, c: Color) {
        self.draws.push(Draw::Dot(Rect::new(x, y, size, size), c));
    }
    fn outline(&mut self, r: Rect, c: Color) {
        self.fill(Rect::new(r.x, r.y, r.w, 1), c);
        self.fill(Rect::new(r.x, r.bottom() - 1, r.w, 1), c);
        self.fill(Rect::new(r.x, r.y, 1, r.h), c);
        self.fill(Rect::new(r.right() - 1, r.y, 1, r.h), c);
    }
    fn text(&mut self, r: Rect, s: impl Into<String>, face: Face, size: i32, c: Color) {
        self.draws
            .push(Draw::Text(r, s.into(), face, size, c, false));
    }
    fn right_text(&mut self, r: Rect, s: impl Into<String>, face: Face, size: i32, c: Color) {
        self.draws
            .push(Draw::Text(r, s.into(), face, size, c, true));
    }
    fn button(&mut self, r: Rect, label: &str, action: Action, active: bool) {
        self.fill(r, if active { 0x234037 } else { TILE });
        self.outline(r, if active { 0x4a775e } else { EDGE });
        self.text(
            Rect::new(r.x + 12, r.y, r.w - 19, r.h),
            label,
            Face::Strong,
            13,
            if active { MINT } else { WHITE },
        );
        self.hits.push((r, action));
    }
    fn panel(&mut self, r: Rect) {
        self.fill(r, PANEL);
        self.outline(r, EDGE);
    }
}

pub fn render(width: i32, height: i32, state: &ViewState) -> Scene {
    let mut s = Scene::default();
    s.fill(Rect::new(0, 0, width, height), BACK);
    let margin = if width < 800 { 18 } else { 30 };
    let view = state.view();
    header(&mut s, width, margin, state, &view);
    let compact = width < 900;
    let bottom = height - 34;
    let top = 139;
    let available = (bottom - top - 14).max(0);
    let timeline_h = (available / 3).clamp(108, 166);
    let panel_w = width - 2 * margin;
    let inspector_w = if compact {
        0
    } else {
        (panel_w / 4).clamp(238, 310)
    };
    let space = if compact { 0 } else { 14 };
    let left_w = panel_w - inspector_w - space;
    let heat = Rect::new(margin, top, left_w, available - timeline_h - 12);
    let timeline = Rect::new(margin, heat.bottom() + 12, left_w, timeline_h);
    if compact && state.details_open {
        inspector::render(
            &mut s,
            Rect::new(margin, top, panel_w, available),
            state,
            &view,
        );
    } else {
        if let Some((frame, trial)) = view
            .selected()
            .and_then(|f| f.cooperation.as_ref().map(|t| (f, t)))
        {
            study::candidates(&mut s, heat, state, frame.seq, trial);
        } else if let Some(frame) = view
            .selected()
            .filter(|f| matches!(f.action.as_str(), "adopt" | "restore") && !f.edits.is_empty())
        {
            writes::regions(&mut s, heat, state, frame);
        } else {
            tracks::heatmap(&mut s, heat, state, &view);
        }
        tracks::timeline(&mut s, timeline, &view);
        if !compact {
            inspector::render(
                &mut s,
                Rect::new(heat.right() + space, top, inspector_w, available),
                state,
                &view,
            );
        }
    }
    s.fill(Rect::new(0, bottom, width, 1), EDGE);
    let status = state
        .error
        .as_deref()
        .map(|e| format!("连接中断  ·  {e}"))
        .or_else(|| {
            state
                .recording_error
                .as_deref()
                .map(|e| format!("写入观测记录失败  ·  {e}"))
        })
        .unwrap_or_else(|| {
            if state.has_gap {
                "部分早期事件已超出宿主保留范围".to_owned()
            } else {
                format!("当前会话可回看 {} 帧", view.frames.len())
            }
        });
    s.text(
        Rect::new(margin, bottom + 2, width / 2, 30),
        status,
        Face::Body,
        12,
        LABEL,
    );
    if compact {
        s.button(
            Rect::new(width - margin - 88, bottom + 3, 88, 27),
            if state.details_open {
                "返回图谱"
            } else {
                "帧详情  I"
            },
            Action::Details,
            state.details_open,
        );
    } else {
        s.right_text(
            Rect::new(width / 2, bottom + 1, width / 2 - margin, 31),
            "← → 逐帧     空格 跟随 / 定格     F2 会话",
            Face::Body,
            12,
            LABEL,
        );
    }
    s
}

pub fn notice(s: &mut Scene, width: i32, height: i32, text: &str) {
    let area = Rect::new(16, height - 32, width / 2 - 20, 30);
    s.fill(area, BACK);
    s.text(area, text, Face::Body, 12, MINT);
}

fn header(s: &mut Scene, w: i32, m: i32, state: &ViewState, view: &View<'_>) {
    s.fill(Rect::new(0, 0, w, 49), PANEL);
    s.fill(Rect::new(0, 48, w, 1), EDGE);
    // Three strokes form the Atlas mark; this is independent of the observation data.
    s.line(m + 1, 33, m + 10, 15, MINT, 3);
    s.line(m + 10, 15, m + 20, 33, MINT, 3);
    s.line(m + 7, 27, m + 14, 27, MINT, 2);
    s.text(
        Rect::new(m + 29, 2, 68, 43),
        "Atlas",
        Face::Display,
        24,
        WHITE,
    );
    s.fill(Rect::new(m + 95, 16, 1, 18), EDGE);
    s.text(
        Rect::new(m + 109, 4, 155, 39),
        "模型动态",
        Face::Strong,
        15,
        LABEL,
    );
    let connection = if state.connected {
        "已连接宿主"
    } else if state.error.is_some() {
        "连接中断"
    } else {
        "正在连接"
    };
    s.dot(
        w - m - 87,
        21,
        7,
        if state.connected { MINT } else { AMBER },
    );
    s.right_text(
        Rect::new(w - m - 82, 3, 82, 42),
        connection,
        Face::Body,
        13,
        LABEL,
    );
    let actions_w = 211;
    let name_w = w - 2 * m - actions_w - 20;
    let frame = view.selected();
    let name = frame
        .map(|f| model_title(&f.model))
        .unwrap_or_else(|| "等待模型会话".into());
    s.text(Rect::new(m, 60, name_w, 39), name, Face::Strong, 27, WHITE);
    let descriptor = frame
        .map(|f| {
            let id = f.session.chars().take(12).collect::<String>();
            let device = f.device.as_deref().unwrap_or("设备未记录");
            format!(
                "{device}   /   会话 {id}   /   修订 {}      {}",
                f.revision, f.model
            )
        })
        .unwrap_or_else(|| "模型产生观测后，此处会自动显示。".into());
    s.text(
        Rect::new(m, 99, name_w, 26),
        descriptor,
        Face::Body,
        13,
        LABEL,
    );
    s.button(
        Rect::new(w - m - actions_w, 78, 99, 32),
        "选择会话  ▾",
        Action::Sessions,
        false,
    );
    s.button(
        Rect::new(w - m - 100, 78, 100, 32),
        if state.following() {
            "●  实时跟随"
        } else {
            "▷  恢复跟随"
        },
        Action::Follow,
        state.following(),
    );
}

pub fn short_model(model: &str) -> &str {
    model
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(model)
}

pub fn model_title(model: &str) -> String {
    let last = short_model(model);
    if matches!(last.len(), 40 | 64) && last.bytes().all(|ch| ch.is_ascii_hexdigit()) {
        if let Some((parent, _)) = model.trim_end_matches(['/', '\\']).rsplit_once(['/', '\\']) {
            return format!("{}  ·  {}", short_model(parent), &last[..8]);
        }
    }
    last.to_owned()
}

fn value(number: f64) -> String {
    if number != 0.0 && (number.abs() < 0.001 || number.abs() >= 100_000.0) {
        return format!("{number:.2e}");
    }
    let s = format!("{number:.3}");
    s.trim_end_matches('0').trim_end_matches('.').to_owned()
}

fn kind(action: &str) -> &str {
    match action {
        "open" => "会话打开",
        "step" => "生成 token",
        "reference" => "语料 token",
        "handoff" => "切换循环交接",
        "edit" => "权重编辑",
        "cooperate" => "候选试算",
        "probe" => "机理探针",
        "adopt" => "采纳并写入",
        "restore" => "恢复补丁",
        "close" => "会话关闭",
        "lost" => "会话中断",
        _ => action,
    }
}
