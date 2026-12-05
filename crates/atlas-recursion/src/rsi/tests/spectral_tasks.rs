//! 谱任务与候选空间的测试：mean_abs 真值、特征值任务承载、谱与非谱候选。

use super::*;

#[test]
fn mean_abs_truth_is_the_mean_row_magnitude() {
    let capture = RsiCapture::capture(7, 3, split()).expect("捕获失败");
    let mut checked = 0;
    for task in capture
        .dev
        .tasks
        .iter()
        .filter(|task| task.kind == TASK_MEAN_ABS)
    {
        let d = task.tensor.rows;
        let mut magnitudes = Vec::new();
        for row in 0..d {
            let entries = &task.tensor.data[row * d..(row + 1) * d];
            let magnitude = entries[0].abs();
            assert!(
                entries
                    .iter()
                    .all(|value| (value.abs() - magnitude).abs() <= 1e-12),
                "{} 同一行的绝对值必须相同",
                task.id
            );
            magnitudes.push(magnitude);
        }
        let mean = magnitudes.iter().sum::<f64>() / d as f64;
        assert!(
            (mean - task.truth).abs() <= 1e-12 * (1.0 + task.truth.abs()),
            "{} 的真值必须是各行幅度的均值",
            task.id
        );
        assert!(
            magnitudes
                .windows(2)
                .any(|pair| (pair[0] - pair[1]).abs() > 1e-12),
            "{} 各行幅度必须不同，否则退化成恒定绝对值",
            task.id
        );
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn eigen_tasks_are_carried_by_off_diagonal_blocks() {
    let capture = RsiCapture::capture(7, 3, split()).expect("捕获失败");
    let mut checked = 0;
    for family in [&capture.train, &capture.dev, &capture.sealed] {
        for task in &family.tasks {
            if task.kind == TASK_MEAN_ABS {
                continue;
            }
            let d = task.tensor.rows;
            let has_off_diagonal = (0..d).any(|row| {
                (0..d).any(|column| row != column && task.tensor.data[row * d + column] != 0.0)
            });
            assert!(has_off_diagonal, "{} 的谱必须由非对角块承载", task.id);
            for index in 0..d {
                let diagonal = task.tensor.data[index * d + index];
                assert!(
                    (diagonal - task.truth).abs() > 1e-9 * (1.0 + task.truth.abs()),
                    "{} 的真值不能等于某个对角元（否则不用求谱）",
                    task.id
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn spectral_programs_are_in_the_candidate_space() {
    let names: std::collections::BTreeSet<String> =
        atlas_programs().iter().map(RsiProgram::name).collect();
    for expected in [
        "principal_energy",
        "spectrum|estimator_max",
        "spectrum|estimator_min",
        "spectrum|estimator_median",
    ] {
        assert!(
            names.contains(expected),
            "候选空间缺谱程序 `{expected}`（共 {} 条）",
            names.len()
        );
    }
}

#[test]
fn non_spectral_programs_cannot_solve_the_eigen_tasks() {
    let capture = RsiCapture::capture(7, 3, split()).expect("捕获失败");
    let instrument = RsiInstrument {
        enabled: atlas_programs()
            .iter()
            .filter(|program| !is_spectral(program))
            .map(RsiProgram::name)
            .collect(),
        memorized: BTreeMap::new(),
    };
    let score = score_instrument(&instrument, &capture.sealed.tasks);
    assert!(
        score.correct < score.total,
        "不启用任何谱程序也应漏掉特征值任务，实际 {score:?}"
    );
    let eigen_failures = capture
        .sealed
        .tasks
        .iter()
        .filter(|task| task.kind != TASK_MEAN_ABS)
        .count();
    assert!(
        score.total - score.correct >= eigen_failures,
        "非谱程序不应回收任何特征值任务：漏 {} / {}",
        score.total - score.correct,
        eigen_failures
    );
}
