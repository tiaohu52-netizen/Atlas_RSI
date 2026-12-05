//! Contract checks for the paint model that the native window backend consumes.

use super::*;
use crate::MonitorUpdate;
use atlas_core::dynamics::{DynamicsBatch, DynamicsFrame, LayerSample};
use std::collections::HashSet;

const WIDTH: i32 = 1150;
const HEIGHT: i32 = 750;
const NOTICE: &str = "已复制观测帧 JSON";

fn layers(count: usize) -> Vec<LayerSample> {
    (0..count)
        .map(|index| LayerSample {
            name: format!("tower.{index:02}.mlp"),
            rms: 0.25 + index as f64 / 10.0,
        })
        .collect()
}

fn frame(seq: u64, session: &str, model: &str, sampled: Vec<LayerSample>) -> DynamicsFrame {
    DynamicsFrame {
        seq,
        time_ms: seq,
        session: session.into(),
        model: model.into(),
        action: "step".into(),
        revision: 0,
        position: seq,
        token: Some(seq),
        layers: sampled,
        ..Default::default()
    }
}

fn state_of(events: Vec<DynamicsFrame>) -> ViewState {
    let mut state = ViewState::default();
    state.update(MonitorUpdate::Batch(DynamicsBatch {
        cursor: events.last().map_or(0, |event| event.seq),
        first_available: events.first().map_or(0, |event| event.seq),
        events,
        ..Default::default()
    }));
    state
}

/// A click resolves against the newest region first; the backend walks hits in reverse.
fn hit_at(scene: &Scene, x: i32, y: i32) -> Option<Action> {
    scene
        .hits
        .iter()
        .rev()
        .find(|(rect, _)| rect.contains(x, y))
        .map(|(_, action)| action.clone())
}

fn opaque(color: Color) -> bool {
    color & 0xff00_0000 == 0
}

#[test]
fn every_mark_carries_a_usable_geometry_and_an_opaque_rgb() {
    let scene = render(
        WIDTH,
        HEIGHT,
        &state_of(vec![frame(1, "alpha", "model-a", layers(3))]),
    );
    let mut fills = 0;
    let mut dots = 0;
    let mut lines = 0;
    let mut texts = 0;
    let mut faces = HashSet::new();
    let mut aligned_right = 0;
    let mut aligned_left = 0;
    for mark in &scene.draws {
        match mark {
            Draw::Fill(rect, color) => {
                fills += 1;
                assert!(rect.w >= 0 && rect.h >= 0, "填充宽高不能为负: {} {}", rect.w, rect.h);
                assert!(opaque(*color), "填充色必须是 0xRRGGBB: {color:#x}");
            }
            Draw::Dot(rect, color) => {
                dots += 1;
                assert_eq!(rect.w, rect.h, "圆点必须是正方形: {} {}", rect.w, rect.h);
                assert!(rect.w >= 1, "圆点边长必须为正: {}", rect.w);
                assert!(opaque(*color), "圆点色必须是 0xRRGGBB: {color:#x}");
            }
            Draw::Line(x1, y1, x2, y2, color, pen) => {
                lines += 1;
                assert!(opaque(*color), "线条色必须是 0xRRGGBB: {color:#x}");
                assert!((1..=4).contains(pen), "笔宽必须在 1..=4: {pen}");
                for (x, y) in [(*x1, *y1), (*x2, *y2)] {
                    assert!(
                        (0..WIDTH).contains(&x) && (0..HEIGHT).contains(&y),
                        "线条端点越出画布: ({x}, {y})"
                    );
                }
            }
            Draw::Text(rect, text, face, size, color, right) => {
                texts += 1;
                assert!(rect.w >= 0 && rect.h >= 0, "文本宽高不能为负: {} {}", rect.w, rect.h);
                assert!(!text.is_empty(), "文本内容不能为空");
                assert!((10..=30).contains(size), "字号必须在 10..=30: {size}");
                assert!(opaque(*color), "文本色必须是 0xRRGGBB: {color:#x}");
                faces.insert(*face);
                if *right {
                    aligned_right += 1;
                } else {
                    aligned_left += 1;
                }
            }
        }
    }
    assert!(
        fills > 0 && dots > 0 && lines > 0 && texts > 0,
        "四种标记都要出现: fill={fills} dot={dots} line={lines} text={texts}"
    );
    assert_eq!(faces.len(), 4, "四种字形都要出现在同一帧里");
    assert!(
        aligned_right > 0 && aligned_left > 0,
        "右对齐与左对齐文本都要出现: {aligned_right} {aligned_left}"
    );
}

#[test]
fn hit_regions_are_half_open_and_return_the_newest_action() {
    let scene = render(
        WIDTH,
        HEIGHT,
        &state_of(vec![frame(1, "alpha", "model-a", layers(4))]),
    );
    let button = scene
        .hits
        .iter()
        .find(|(_, action)| matches!(*action, Action::Follow))
        .map(|(rect, _)| *rect)
        .expect("跟随按钮必须存在");
    assert!(button.contains(button.x, button.y));
    assert!(button.contains(button.right() - 1, button.bottom() - 1));
    assert!(!button.contains(button.right(), button.y));
    assert!(!button.contains(button.x, button.bottom()));
    assert!(!button.contains(button.x - 1, button.y));
    assert!(!button.contains(button.x, button.y - 1));
    assert!(matches!(
        hit_at(&scene, button.x + button.w / 2, button.y + button.h / 2),
        Some(Action::Follow)
    ));
}

#[test]
fn the_layer_pager_carries_one_symmetric_page_step() {
    let paged = render(
        WIDTH,
        HEIGHT,
        &state_of(vec![frame(1, "alpha", "model-a", layers(24))]),
    );
    let steps: Vec<isize> = paged
        .hits
        .iter()
        .filter_map(|(_, action)| match action {
            Action::LayerPage(step) => Some(*step),
            _ => None,
        })
        .collect();
    assert_eq!(steps.len(), 2, "超出可视行数时只提供上一页与下一页: {steps:?}");
    let up = *steps.iter().min().expect("上一页");
    let down = *steps.iter().max().expect("下一页");
    assert!(up < 0 && down > 0, "上一页为负、下一页为正: {up} {down}");
    assert_eq!(up, -down, "翻页步长必须对称: {up} {down}");
    assert!(down >= 1 && down as usize <= 24, "翻页步长落在一页行数内: {down}");
    let single = render(
        WIDTH,
        HEIGHT,
        &state_of(vec![frame(1, "alpha", "model-a", layers(3))]),
    );
    assert!(
        !single
            .hits
            .iter()
            .any(|(_, action)| matches!(*action, Action::LayerPage(_))),
        "行数未超过可视范围时没有翻页按钮"
    );
}

#[test]
fn the_notice_overlay_paints_a_mint_line_in_the_status_band() {
    let mut scene = render(
        WIDTH,
        HEIGHT,
        &state_of(vec![frame(1, "alpha", "model-a", layers(3))]),
    );
    let hits_before = scene.hits.len();
    notice(&mut scene, WIDTH, HEIGHT, NOTICE);
    let painted = scene
        .draws
        .iter()
        .find_map(|mark| match mark {
            Draw::Text(rect, text, _, _, color, right) if text.as_str() == NOTICE => {
                Some((*rect, *color, *right))
            }
            _ => None,
        })
        .expect("提示必须落在画布上");
    assert_eq!(scene.hits.len(), hits_before, "提示不产生点击区域");
    let (rect, color, right) = painted;
    assert!(!right, "提示为左对齐");
    assert_eq!(color, MINT, "提示使用主题薄荷色");
    assert!(rect.x >= 0 && rect.right() <= WIDTH, "{} {}", rect.x, rect.right());
    assert!(
        rect.y >= HEIGHT - 40 && rect.bottom() <= HEIGHT,
        "{} {}",
        rect.y,
        rect.bottom()
    );
}

#[test]
fn the_session_menu_lists_each_session_once_newest_first() {
    let mut state = ViewState::default();
    state.update(MonitorUpdate::Batch(DynamicsBatch {
        stream: "menus".into(),
        cursor: 4,
        first_available: 1,
        events: vec![
            frame(1, "alpha", "model-a", layers(1)),
            frame(2, "alpha", "model-a", layers(1)),
            frame(3, "beta", "model-b", layers(1)),
            frame(4, "alpha", "model-a", layers(1)),
        ],
        ..Default::default()
    }));
    assert_eq!(
        state.sessions(),
        vec![
            ("alpha".to_string(), "model-a".to_string()),
            ("beta".to_string(), "model-b".to_string()),
        ],
        "菜单按最近活动排序且同一会话只出现一次"
    );
    assert_eq!(state.explicit_session(), None);
    state.select_session(Some("beta".into()));
    assert_eq!(state.explicit_session(), Some("beta"));
    state.select_session(None);
    assert_eq!(state.explicit_session(), None);
}
