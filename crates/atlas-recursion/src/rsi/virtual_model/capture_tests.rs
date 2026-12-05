//! W40 · 捕获面携带安慰剂结构的证据测试。
//!
//! 这组测试描述「应当成立」的契约：RSI 闭环真正拿去研究的那份捕获
//! （train/dev/sealed）必须**真的携带**声明的安慰剂死通路——每条轴在每个 split 里
//! 都有一对见证任务（接线 / 消融，同一张量、两种测量语言），效应从捕获内容实测。
//!
//! 缺陷态（红）：捕获只含任务种类；声明的轴改不改，捕获都逐字不变——
//! 闭环研究的对象里没有死通路，证书上的安慰剂证据与闭环消费的对象对不上。
//!
//! 文件分两段：
//!
//! 1. **只用既有公开面**（capture_virtual_model / 捕获的 digest 与任务 id）：
//!    捕获必须随声明的轴改变，且每个 split 里必须有指向该轴的见证任务。
//!    这一段在接线之前就能实跑并给出红态证据。
//! 2. **用捕获面的新公开面**（capture_placebo_effects / capture_placebo_violations）：
//!    效应必须从捕获内容实测（V1/V2 恰为零、V3 非零且在容差内），
//!    捕获必须可复算，声明必须如实反映携带状态。

use super::*;
use crate::rsi::env::RsiSplitSizes;
use crate::rsi::substrate::{parse_capture_task_id, PLACEBO_ROLE_ABLATED, PLACEBO_ROLE_WIRED};

fn split() -> RsiSplitSizes {
    RsiSplitSizes {
        train: 2,
        dev: 1,
        sealed: 1,
    }
}

fn model_with_axes(axes: Vec<PlaceboAxis>) -> VirtualModelSpec {
    let mut model = VirtualModelSpec::standard(7);
    model.placebo_axes = axes;
    model
}

fn v1_axis(name: &str) -> PlaceboAxis {
    PlaceboAxis {
        name: name.into(),
        kind: "structural_zero".into(),
        tolerance: None,
    }
}

fn v2_axis(name: &str) -> PlaceboAxis {
    PlaceboAxis {
        name: name.into(),
        kind: "weight_zero".into(),
        tolerance: None,
    }
}

fn v3_axis(name: &str, tolerance: f64) -> PlaceboAxis {
    PlaceboAxis {
        name: name.into(),
        kind: "resolution_bounded".into(),
        tolerance: Some(tolerance),
    }
}

/// 逐 split 列出捕获里的任务种类（缺口证据的原始输出）。
fn kinds_of(family: &crate::rsi::tasks::RsiTaskFamily) -> Vec<String> {
    family.tasks.iter().map(|task| task.kind.clone()).collect()
}

/// 证据 ①：改变声明的安慰剂轴必须改变捕获（捕获面真的携带这条轴）。
///
/// 缺陷态（红）：两组不同的 placebo_axes 物化出逐字相同的捕获。
#[test]
fn capture_digest_must_change_when_placebo_axes_change() {
    let bare = model_with_axes(Vec::new());
    let planted = model_with_axes(vec![v1_axis("dead-path-v1")]);
    let bare_capture = capture_virtual_model(&bare, 7, split()).expect("捕获裸模型");
    let planted_capture = capture_virtual_model(&planted, 7, split()).expect("捕获带轴模型");
    println!(
        "gap_evidence: 裸模型 digest = {}；带 V1 轴 digest = {}；逐字相同 = {}",
        bare_capture.digest(),
        planted_capture.digest(),
        bare_capture.digest() == planted_capture.digest()
    );
    assert_ne!(
        planted_capture.digest(),
        bare_capture.digest(),
        "改变声明的安慰剂轴必须改变捕获：捕获面不携带安慰剂结构时，\
         闭环研究的对象与证书上的安慰剂证据对不上"
    );
    assert_ne!(
        planted_capture, bare_capture,
        "捕获内容必须随声明的安慰剂轴改变"
    );
}

/// 证据 ②：捕获的每个 split 里都必须有指向声明的轴的见证任务。
///
/// 缺陷态（红）：捕获里只有任务种类（mean_abs / top_eigen / bottom_eigen /
/// median_eigen），没有任何安慰剂轴的痕迹。
#[test]
fn capture_must_name_the_declared_placebo_axes_in_every_split() {
    let model = model_with_axes(vec![v1_axis("dead-path-v1")]);
    let capture = capture_virtual_model(&model, 7, split()).expect("捕获带轴模型");
    for (name, family) in [
        ("train", &capture.train),
        ("dev", &capture.dev),
        ("sealed", &capture.sealed),
    ] {
        println!("gap_evidence: {name} 任务种类 = {:?}", kinds_of(family));
        let witnesses = family
            .tasks
            .iter()
            .filter(|task| task.id.contains("dead-path-v1"))
            .count();
        println!("gap_evidence: {name} 指向 dead-path-v1 的任务数 = {witnesses}");
        assert!(
            witnesses >= 1,
            "捕获的 {name} 里必须有指向声明的安慰剂轴 dead-path-v1 的见证任务：\
             捕获逐字不含轴，证书上的安慰剂证据与闭环消费的对象对不上"
        );
    }
}

/// 证据 ③：每条声明的轴在每个 split 里都有一对见证任务（接线 / 消融）。
#[test]
fn capture_must_carry_a_witness_pair_for_every_axis_in_every_split() {
    let model = model_with_axes(vec![v1_axis("dead-path-v1"), v2_axis("dead-path-v2")]);
    let capture = capture_virtual_model(&model, 7, split()).expect("捕获带轴模型");
    for (name, family) in [
        ("train", &capture.train),
        ("dev", &capture.dev),
        ("sealed", &capture.sealed),
    ] {
        for axis in &model.placebo_axes {
            let mut wired = 0usize;
            let mut ablated = 0usize;
            for task in &family.tasks {
                let Some((kind, axis_name, role)) = parse_capture_task_id(&task.id) else {
                    continue;
                };
                if axis_name != axis.name {
                    continue;
                }
                assert_eq!(kind, axis.kind, "见证任务的类别必须与声明一致：{task:?}");
                match role.as_str() {
                    PLACEBO_ROLE_WIRED => wired += 1,
                    PLACEBO_ROLE_ABLATED => ablated += 1,
                    other => panic!("见证任务的角色 {other} 未注册：{task:?}"),
                }
            }
            assert_eq!(
                wired, 1,
                "捕获的 {name} 里安慰剂轴 {} 必须有一条接线见证任务",
                axis.name
            );
            assert_eq!(
                ablated, 1,
                "捕获的 {name} 里安慰剂轴 {} 必须有一条消融见证任务",
                axis.name
            );
        }
    }
}

/// 证据 ④：每条声明的轴在捕获内容里都有实测效应，每个 split 一对见证任务，捕获自检零违例；
/// V1/V2 死通路效应恰为零这一主张由形式化层的证书义务判定（Atlas.Fiction.Placebo.pairedEffect_eq_zero）。
#[test]
fn capture_placebo_effects_are_measured_from_the_capture_content() {
    let model = model_with_axes(vec![v1_axis("dead-path-v1"), v2_axis("dead-path-v2")]);
    let capture = capture_virtual_model(&model, 7, split()).expect("捕获带轴模型");
    let effects = capture_placebo_effects(&capture, &model);
    println!("capture_effect: {effects:?}");
    assert_eq!(effects.len(), 2, "每条声明的轴都要有实测效应：{effects:?}");
    for effect in &effects {
        assert_eq!(effect.pairs, 3, "每个 split 一对见证任务：{effect:?}");
    }
    assert!(
        capture_placebo_violations(&capture, &model).is_empty(),
        "捕获自检必须零违例：{:?}",
        capture_placebo_violations(&capture, &model)
    );
}

/// 证据 ⑤：V3 的死通路在捕获内容里非零但落在声明容差内。
#[test]
fn v3_axis_effect_is_measured_and_bounded_in_the_capture() {
    let model = model_with_axes(vec![v1_axis("dead-path-v1"), v3_axis("bounded-path", 1e-3)]);
    let capture = capture_virtual_model(&model, 7, split()).expect("捕获带 V3 轴的模型");
    let effects = capture_placebo_effects(&capture, &model);
    let bounded = effects
        .iter()
        .find(|effect| effect.axis == "bounded-path")
        .expect("V3 轴的实测效应");
    println!("capture_effect_v3: {effects:?}");
    assert_eq!(bounded.pairs, 3, "每个 split 一对见证任务：{bounded:?}");
    assert!(
        bounded.effect > 0.0,
        "V3 轴的效应必须非零（这条轴真的进了捕获）：{bounded:?}"
    );
    assert!(
        bounded.effect <= 1e-3,
        "V3 轴的效应必须落在声明容差内：{bounded:?}"
    );
    assert!(
        capture_placebo_violations(&capture, &model).is_empty(),
        "捕获自检必须零违例：{:?}",
        capture_placebo_violations(&capture, &model)
    );
}

/// 证据 ⑥：捕获可复算——给定 spec + seed + split 重新导出同一份捕获，digest 稳定。
#[test]
fn capture_is_recomputable_from_spec_seed_and_split() {
    let model = VirtualModelSpec::calibration_standard(7);
    let first = capture_virtual_model(&model, 7, split()).expect("第一次捕获");
    let second = capture_virtual_model(&model, 7, split()).expect("第二次捕获");
    println!(
        "capture_recompute: 第一次 digest = {}；第二次 digest = {}",
        first.digest(),
        second.digest()
    );
    assert_eq!(first, second, "同 spec + seed + split 必须导出同一份捕获");
    assert_eq!(
        first.digest(),
        second.digest(),
        "捕获 digest 必须稳定（含安慰剂结构）"
    );
    assert_ne!(
        first.digest(),
        capture_virtual_model(&model, 9, split())
            .expect("换种子的捕获")
            .digest(),
        "换 seed 必须换捕获"
    );
}

/// 证据 ⑦：捕获面声明必须如实反映携带状态。
#[test]
fn capture_placebo_declaration_must_reflect_the_carried_state() {
    let model = VirtualModelSpec::calibration_standard(7);
    let declaration = capture_placebo_declaration(&model);
    println!("capture_declaration: {declaration:?}");
    assert!(declaration.carried, "捕获面真的携带安慰剂轴");
    assert_eq!(
        declaration.axes,
        vec!["dead-path-v1".to_string(), "dead-path-v2".to_string()],
        "声明必须逐条列出携带的轴"
    );
    assert!(
        declaration.note.contains("携带"),
        "声明必须说清捕获面携带了安慰剂轴：{:?}",
        declaration
    );
    let bare = capture_placebo_declaration(&VirtualModelSpec::standard(7));
    assert!(!bare.carried, "声明面没有安慰剂维度时不得声称携带");
    assert!(bare.axes.is_empty(), "不携带时轴清单必须为空");
    assert!(
        bare.note.contains("不携带"),
        "不携带时必须说清后果：{:?}",
        bare
    );
}

/// 证据 ⑧：消融这条轴，它的死通路就从捕获里消失（缺口写在捕获里，不在证书里）。
#[test]
fn ablating_the_axis_removes_its_dead_path_from_the_capture() {
    let planted = model_with_axes(vec![v1_axis("dead-path-v1")]);
    let bare = model_with_axes(Vec::new());
    let planted_capture = capture_virtual_model(&planted, 7, split()).expect("捕获带轴模型");
    let bare_capture = capture_virtual_model(&bare, 7, split()).expect("捕获裸模型");
    let witness_tasks = planted_capture
        .train
        .tasks
        .iter()
        .filter(|task| parse_capture_task_id(&task.id).is_some())
        .count();
    assert_eq!(witness_tasks, 2, "带轴的捕获里必须有这条轴的一对见证任务");
    let bare_witness = bare_capture
        .train
        .tasks
        .iter()
        .filter(|task| parse_capture_task_id(&task.id).is_some())
        .count();
    assert_eq!(bare_witness, 0, "消融这条轴后捕获里不该再有它的见证任务");
}
