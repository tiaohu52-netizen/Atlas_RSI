//! 发现靶子的真值与基线不可解性测试。
//!
//! 这里不调用生成器内部的真值分支：测试按张量数据独立重建谱，再按三个新靶子的
//! 定义重算一遍，避免生成器与测试共享同一段计算而互相掩盖错误。

use std::collections::BTreeSet;

use super::*;

const SEED: u64 = 0x5EED_2A17;

fn discovery_family(seed: u64, difficulty: u32, size: usize) -> RsiTaskFamily {
    generate_family_kinds(seed, difficulty, size, &BTreeSet::new(), &DISCOVERY_KINDS)
}

fn is_new_kind(kind: &str) -> bool {
    kind == TASK_QUADRATIC_RESPONSE || kind == TASK_POLARIZATION || kind == TASK_HARMONIC_GAP
}

/// 从对称块矩阵的数据独立重建有序谱：每个 2×2 块给出一对 `center ± tilt`，
/// 尾对角元单独入谱；不调用 [`planted`]。
fn spectrum_from_tensor(tensor: &RsiTensor) -> Vec<f64> {
    assert_eq!(tensor.rows, tensor.cols, "任务张量必须是方阵");
    let d = tensor.rows;
    let mut spectrum = Vec::with_capacity(d);
    for block in 0..(d - 1) / 2 {
        let row = block * 2;
        let center = tensor.data[row * d + row];
        let tilt = tensor.data[row * d + row + 1];
        spectrum.push(center - tilt);
        spectrum.push(center + tilt);
    }
    let last = d - 1;
    spectrum.push(tensor.data[last * d + last]);
    spectrum.sort_by(f64::total_cmp);
    spectrum
}

/// 按靶子定义从有序谱重算真值。
fn expected_truth(kind: &str, spectrum: &[f64]) -> f64 {
    let d = spectrum.len();
    let mean = spectrum.iter().sum::<f64>() / d as f64;
    match kind {
        TASK_SPECTRAL_GAP => spectrum[d - 1] - spectrum[0],
        TASK_QUADRATIC_RESPONSE => mean * mean,
        TASK_POLARIZATION => (mean - spectrum[d / 2]).abs(),
        TASK_HARMONIC_GAP => {
            let high = spectrum[d - 1];
            let low = spectrum[0];
            (high * low) / (high.abs() + low.abs() + 1.0)
        }
        other => panic!("测试未覆盖的发现种类 `{other}`"),
    }
}

#[test]
fn discovery_kind_truths_match_independent_recomputation() {
    let family = discovery_family(SEED, 2, 24);
    let mut seen = BTreeSet::new();
    for task in &family.tasks {
        assert!(
            DISCOVERY_KINDS.contains(&task.kind.as_str()),
            "发现族里混入了非靶子种类 `{}`",
            task.kind
        );
        let spectrum = spectrum_from_tensor(&task.tensor);
        let expected = expected_truth(&task.kind, &spectrum);
        assert_eq!(
            task.truth, expected,
            "任务 {} 的 `{}` 真值与独立重算不一致",
            task.id, task.kind
        );
        seen.insert(task.kind.as_str());
    }
    for kind in DISCOVERY_KINDS {
        assert!(seen.contains(kind), "发现族没有覆盖靶子 `{kind}`");
    }
}

#[test]
fn baseline_programs_cannot_solve_new_discovery_targets() {
    let family = discovery_family(SEED ^ 0x9E37_79B9, 2, 24);
    let targets: Vec<&RsiTask> = family
        .tasks
        .iter()
        .filter(|task| is_new_kind(&task.kind))
        .collect();
    let covered: BTreeSet<&str> = targets.iter().map(|task| task.kind.as_str()).collect();
    assert_eq!(covered.len(), 3, "dev 任务应覆盖全部三种新靶子");

    for program in atlas_programs() {
        for task in &targets {
            assert!(
                !program_solves(program, task),
                "基线程序 `{}` 意外解出 {} 的 `{}`",
                program.name(),
                task.id,
                task.kind
            );
        }
    }
}

#[test]
fn new_discovery_truths_are_finite_across_difficulties() {
    for difficulty in 1..=4u32 {
        let family = discovery_family(SEED, difficulty, 16);
        let mut covered = BTreeSet::new();
        for task in &family.tasks {
            if !is_new_kind(&task.kind) {
                continue;
            }
            assert!(
                task.truth.is_finite(),
                "难度 {} 的任务 {} 真值非有限：{}",
                difficulty,
                task.id,
                task.truth
            );
            covered.insert(task.kind.as_str());
        }
        assert_eq!(covered.len(), 3, "难度 {difficulty} 未覆盖全部三种新靶子");
    }
}

#[test]
fn new_discovery_ids_are_unique_and_prompts_cover_them() {
    let family = discovery_family(SEED, 2, 24);
    let ids: BTreeSet<&str> = family.tasks.iter().map(|task| task.id.as_str()).collect();
    assert_eq!(ids.len(), family.tasks.len(), "同一族内任务 id 不得重复");

    let prompts = family.prompts();
    assert_eq!(prompts.len(), family.tasks.len(), "同族张量名应互不相同");

    let mut covered = BTreeSet::new();
    for task in &family.tasks {
        if is_new_kind(&task.kind) {
            covered.insert(task.kind.as_str());
            assert!(
                prompts.contains(&task.tensor.name),
                "prompts() 未覆盖新种类任务 `{}` 的张量",
                task.id
            );
        }
    }
    assert_eq!(covered.len(), 3, "族里应覆盖全部三种新靶子");
}
