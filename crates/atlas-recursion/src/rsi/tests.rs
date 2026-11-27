//! RSI 回路的端到端测试。
//!
//! 测试只断言协议性质（真值回收、隔离、棘轮、复算），不硬编码具体公式名：
//! 公式库扩充后候选空间会变大，但回路语义不变。

use std::collections::BTreeMap;

use crate::proposal::{
    EVIDENCE_REFUTED, EVIDENCE_SATISFIED, VERDICT_ACCEPTED_FOR_REVIEW, VERDICT_REJECTED,
};
use crate::rsi::curriculum::{
    curriculum_violations, run_curriculum, RsiCurriculumRequest, CAPTURE_SIM, SCHEMA_RSI_CURRICULUM,
};
use crate::rsi::env::{
    dev_accepts, RsiCapture, RsiEdit, RsiEnv, RsiSplitSizes, EDIT_ENABLE_PROGRAM,
};
use crate::rsi::judge::{
    calibrate_judge, judge_calibration_violations, judge_gain_violations, JUDGE_VERSION,
};
use crate::rsi::ledger::{
    meta_utility_violations, rsi_chain_violations, rsi_report_violations, run_rsi, RsiRequest,
    SCHEMA_RSI_META_UTILITY,
};
use crate::rsi::lineage::{ARTIFACT_DEV_READING, ARTIFACT_PROGRAM_CATALOG};
use crate::rsi::policy::POLICY_GREEDY;
use crate::rsi::sim::{
    bf16_quantize, bf16_round, reference_truth, sim_family, synthetic_label, DequantizedParams,
    SimConfig, SimModel, SimSample,
};
use crate::rsi::tasks::{
    atlas_programs, score_instrument, RsiInstrument, RsiProgram, RsiScore, TASK_KINDS, TASK_MEAN_ABS,
};
use crate::rsi::verdict::EVIDENCE_SEALED_RATCHET;

/// 测试用的三等分规模（数值是**测试输入**，不再是库的 `impl Default`）。
fn split() -> RsiSplitSizes {
    RsiSplitSizes { train: 40, dev: 60, sealed: 80 }
}

/// 测试用请求（seed/difficulty 是**测试输入**，不是库默认实验参数）。
fn default_request() -> RsiRequest {
    RsiRequest::capture(7, 3, split()).expect("默认三等分非空且互不重叠，捕获不会失败")
}

fn env(seed: u64, difficulty: u32) -> RsiEnv {
    let capture =
        RsiCapture::capture(seed, difficulty, split()).expect("一次捕获失败");
    RsiEnv::from_capture(capture).expect("环境构建失败")
}

fn full_instrument() -> RsiInstrument {
    RsiInstrument {
        enabled: atlas_programs()
            .iter()
            .map(|program| program.name())
            .collect(),
        memorized: BTreeMap::new(),
    }
}

#[test]
fn planted_truth_is_recovered_by_the_formula_library() {
    for difficulty in 1..=4 {
        let capture =
            RsiCapture::capture(11, difficulty, split()).expect("捕获失败");
        let score = score_instrument(&full_instrument(), &capture.sealed.tasks);
        assert_eq!(
            score.correct, score.total,
            "难度 {difficulty}：公式库应能回收全部种植真值，实际 {score:?}"
        );
    }
}

#[test]
fn starting_instrument_is_silent_but_not_empty() {
    let capture = RsiCapture::capture(3, 3, split()).expect("捕获失败");
    let score = score_instrument(&RsiInstrument::starting(), &capture.sealed.tasks);
    assert_eq!(score.correct, 0, "起点不应凭空答对");
    assert_eq!(score.total, capture.sealed.tasks.len());
    assert!(score.total > 0);
}

#[test]
fn programs_are_enumerated_from_the_atlas_library() {
    let programs = atlas_programs();
    assert!(
        programs.len() >= 2,
        "公式库应给出多条可执行程序，实际 {}",
        programs.len()
    );
    let mut names = std::collections::BTreeSet::new();
    for program in programs {
        assert!(names.insert(program.name()), "程序名重复");
        assert!(!program.formulas.is_empty(), "程序不能为空链");
    }
}

#[test]
fn splits_are_disjoint_and_sealed_digest_is_stable() {
    let sizes = split();
    let left = RsiCapture::capture(2026, 4, sizes).expect("捕获失败");
    let right = RsiCapture::capture(2026, 4, sizes).expect("捕获失败");
    let other = RsiCapture::capture(2027, 4, sizes).expect("捕获失败");
    left.validate().expect("同种子捕获必须自洽");
    assert_eq!(left.digest(), right.digest(), "同种子捕获必须同一份");
    assert_ne!(
        left.sealed.digest(),
        other.sealed.digest(),
        "不同种子 sealed 必须不同"
    );
    assert_eq!(left.sealed.tasks.len(), sizes.sealed);
    assert_eq!(left.dev.tasks.len(), sizes.dev);
    assert_eq!(left.train.tasks.len(), sizes.train);
}

fn score(correct: usize, total: usize, wilson_low: f64) -> RsiScore {
    RsiScore {
        correct,
        total,
        pass_rate: correct as f64 / total as f64,
        wilson_low,
        wilson_high: 1.0,
        digest: format!("{correct}/{total}"),
    }
}

#[test]
fn dev_gate_rejects_regression() {
    let before = score(6, 10, 0.31);
    let after = score(9, 10, 0.60);
    assert!(dev_accepts(&before, &after));
    assert!(!dev_accepts(&after, &before));
    // 同样答对 9 题但下界没有抬高：不算变强（噪声内）。
    assert!(!dev_accepts(&score(9, 10, 0.60), &score(9, 10, 0.55)));
}

#[test]
fn memorizing_dev_is_rejected_by_sealed() {
    let mut env = env(11, 4);
    env.begin_round();
    let table = env
        .capture()
        .dev
        .tasks
        .iter()
        .map(|task| (task.id.clone(), task.truth))
        .collect::<BTreeMap<_, _>>();
    let edit = RsiEdit::memorize(table);
    let selection = env.try_edits(&[edit]).expect("dev 竞争失败");
    let (_, dev_score) = selection.accepted.expect("背 dev 应通过 dev 闸");
    assert_eq!(dev_score.correct, dev_score.total, "back-dev 应在 dev 满分");
    let outcome = env.end_round(1).expect("轮末裁决失败");
    assert!(outcome.gaming, "sealed 必须拆穿背答案");
    assert!(outcome.rolled_back);
    assert!(!outcome.accepted);
    assert_eq!(
        outcome.sealed_after, outcome.sealed_before,
        "回滚后 sealed 必须回到轮首"
    );
}

#[test]
fn invalid_edit_is_rejected_by_structure() {
    let env = env(5, 2);
    let edit = RsiEdit::enable_program("no.such.program");
    assert!(edit.validate().is_err());
    assert!(env.candidate(&edit).is_err());
    assert_eq!(edit.kind, EDIT_ENABLE_PROGRAM);
}

#[test]
fn end_to_end_c1_c4_c5_and_recompute() {
    let mut request = RsiRequest::capture(7, 3, split()).expect("捕获失败");
    request.candidates_per_round = 3;
    let report = run_rsi(&request).expect("RSI 运行失败");
    assert!(report.c1.established, "C1 未成立：{:?}", report.c1);
    assert!(report.c1.rounds_with_gain >= 1);
    assert!(report.c4.established, "C4 未成立：{:?}", report.c4);
    assert!(report.c4.main_sealed > report.c4.baseline_sealed);
    assert!(report.c5.compounded, "C5 未复合：{:?}", report.c5);
    assert!(report.c5.non_decaying);
    assert!(
        rsi_report_violations(&report).is_empty(),
        "{:?}",
        rsi_report_violations(&report)
    );
}

#[test]
fn report_tampering_is_detected() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    let mut tampered = report.clone();
    tampered.main.sealed_best = 0.999;
    assert!(!rsi_report_violations(&tampered).is_empty());
    let mut digest_only = report.clone();
    digest_only.report_digest = "sha256:deadbeef".into();
    assert!(!rsi_report_violations(&digest_only).is_empty());
}

#[test]
fn runs_are_deterministic() {
    let request = default_request();
    let left = run_rsi(&request).expect("RSI 运行失败");
    let right = run_rsi(&request).expect("RSI 运行失败");
    assert_eq!(
        left.report_digest, right.report_digest,
        "同一请求必须复算出同一报告"
    );
    assert_eq!(left.main, right.main);
    assert_eq!(left.baseline, right.baseline);
}

#[test]
fn report_is_closed_over_one_capture_without_user_or_backend_states() {
    let request = default_request();
    let captured = request.capture.digest();
    let report = run_rsi(&request).expect("RSI 运行失败");
    assert_eq!(
        report.request.capture.digest(),
        captured,
        "回路不得改写捕获数据（一次取数，后续只读）"
    );
    let json = serde_json::to_string(&report).expect("报告必须可序列化");
    for forbidden in ["needs_backend", "ratification", "adjudicator", "approved"] {
        assert!(!json.contains(forbidden), "报告不应出现 `{forbidden}`");
    }
    assert!(rsi_report_violations(&report).is_empty());
}

#[test]
fn capture_rejects_overlapping_splits() {
    let mut capture = RsiCapture::capture(9, 3, split()).expect("捕获失败");
    capture.sealed.tasks[0].tensor.name = capture.dev.tasks[0].tensor.name.clone();
    assert!(
        capture.validate().is_err(),
        "sealed 与 dev 张量名重叠必须被拒绝"
    );
}

#[test]
fn accepted_round_publishes_a_new_champion_and_rollback_keeps_the_old_one() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    for round in &report.main.rounds {
        if round.accepted {
            assert_ne!(
                round.champion_before_digest, round.champion_after_digest,
                "接受即发布新冠军，版本身份必须改变"
            );
        } else {
            assert_eq!(
                round.champion_before_digest, round.champion_after_digest,
                "回滚必须保留旧冠军"
            );
        }
    }
    let last = report.main.rounds.last().expect("至少一轮");
    assert_eq!(
        report.main.champion.digest(),
        last.champion_after_digest,
        "账本末端冠军必须就是已发布的版本"
    );
}

#[test]
fn families_cover_every_kind() {
    let capture = RsiCapture::capture(7, 3, split()).expect("捕获失败");
    let kinds: std::collections::BTreeSet<&str> = capture
        .train
        .tasks
        .iter()
        .map(|task| task.kind.as_str())
        .collect();
    assert_eq!(kinds.len(), crate::rsi::tasks::TASK_KINDS.len());
}

#[test]
fn round_verdict_and_instrument_invalidation_follow_the_ratchet() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    for round in &report.main.rounds {
        match (&round.edit, &round.verdict) {
            (None, None) => {
                assert!(
                    round.invalidation.is_none(),
                    "没有提案的轮次不应有仪器失效记录"
                );
            }
            (Some(_), Some(record)) => {
                let sealed = record
                    .evidence
                    .iter()
                    .find(|evidence| evidence.requirement == EVIDENCE_SEALED_RATCHET)
                    .expect("每轮裁定都必须带 sealed 证据");
                if round.accepted {
                    assert_eq!(record.verdict.value, VERDICT_ACCEPTED_FOR_REVIEW);
                    assert_eq!(sealed.status, EVIDENCE_SATISFIED);
                    let invalidation = round
                        .invalidation
                        .as_ref()
                        .expect("接受换代必须记录仪器失效级联");
                    assert!(
                        invalidation
                            .invalidated
                            .iter()
                            .any(|id| id == ARTIFACT_DEV_READING),
                        "换代后 dev 读数必须失效重验"
                    );
                    assert!(
                        invalidation
                            .retained
                            .iter()
                            .any(|id| id == ARTIFACT_PROGRAM_CATALOG),
                        "候选目录快照不应随换代失效"
                    );
                } else {
                    assert_eq!(record.verdict.value, VERDICT_REJECTED);
                    assert_eq!(sealed.status, EVIDENCE_REFUTED);
                    assert!(round.invalidation.is_none(), "回滚轮不应记录仪器失效级联");
                }
            }
            _ => panic!("提案与证据裁定必须成对出现"),
        }
    }
}

#[test]
fn chain_links_bind_rounds_and_tampering_is_detected() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    assert!(
        rsi_chain_violations(&report.main).is_empty(),
        "{:?}",
        rsi_chain_violations(&report.main)
    );
    assert!(
        rsi_chain_violations(&report.baseline).is_empty(),
        "{:?}",
        rsi_chain_violations(&report.baseline)
    );

    let mut broken_link = report.main.clone();
    broken_link.links[0].link = "sha256:deadbeef".into();
    assert!(
        !rsi_chain_violations(&broken_link).is_empty(),
        "篡改链摘要必须被抓住"
    );

    let mut broken_round = report.main.clone();
    broken_round.rounds[0].champion_after_digest = "sha256:deadbeef".into();
    assert!(
        !rsi_chain_violations(&broken_round).is_empty(),
        "替换账本轮次必须破坏链"
    );
    let mut broken_report = report.clone();
    broken_report.main.rounds[0].champion_after_digest = "sha256:deadbeef".into();
    assert!(
        !rsi_report_violations(&broken_report).is_empty(),
        "报告复算必须抓住被替换的轮次"
    );
}

#[test]
fn convergence_reads_the_terminal_champion() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    let unexplored = atlas_programs()
        .iter()
        .filter(|program| !report.main.champion.has_program(&program.name()))
        .count();
    assert_eq!(report.convergence.unexplored_programs, unexplored);
    assert_eq!(report.convergence.converged, unexplored == 0);
    assert!(!report.convergence.witness.trim().is_empty());
    let last_accepted = report
        .main
        .rounds
        .iter()
        .rev()
        .find(|round| round.accepted)
        .map(|round| round.round)
        .unwrap_or(0);
    assert_eq!(report.convergence.last_accepted_round, last_accepted);
}

#[test]
fn edit_without_program_is_rejected() {
    let env = env(5, 2);
    let edit = RsiEdit {
        kind: EDIT_ENABLE_PROGRAM.into(),
        program: None,
        table: BTreeMap::new(),
    };
    assert!(edit.validate().is_err(), "缺 program 字段必须具名拒绝");
    assert!(
        edit.apply(env.champion()).is_err(),
        "缺字段不能作用到仪器上"
    );
    assert!(env.candidate(&edit).is_err());
    assert!(
        edit.key().contains("missing"),
        "稳定键必须区分缺字段与空程序"
    );
}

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

fn is_spectral(program: &RsiProgram) -> bool {
    program
        .formulas
        .iter()
        .any(|formula| formula == "principal_energy" || formula.contains("spectrum"))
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

#[test]
fn judge_calibration_is_sound_and_bound_to_the_sealed_split() {
    let request = default_request();
    let calibration = calibrate_judge(&request.capture).expect("裁判校准失败");
    assert!(
        calibration.sound(),
        "裁判必须无空校准、无误收、无漏收：{calibration:?}"
    );
    assert!(calibration.known_good >= 1, "必须有已知好样本");
    assert!(calibration.known_bad >= 1, "必须有已知坏样本");
    assert_eq!(calibration.judge_version, JUDGE_VERSION);
    assert_eq!(
        calibration.sealed_digest,
        request.capture.sealed.digest(),
        "校准必须绑定本次捕获的封存集"
    );
    assert!(
        judge_calibration_violations(&calibration).is_empty(),
        "{:?}",
        judge_calibration_violations(&calibration)
    );
    assert_eq!(
        calibration,
        calibrate_judge(&request.capture).expect("第二次校准失败"),
        "同一份捕获必须复算出同一份校准"
    );
}

#[test]
fn judge_calibration_tampering_is_detected() {
    let request = default_request();
    let calibration = calibrate_judge(&request.capture).expect("裁判校准失败");

    let mut wrong_count = calibration.clone();
    wrong_count.false_accept = 1;
    assert!(
        !judge_calibration_violations(&wrong_count).is_empty(),
        "手改误收计数必须被抓住"
    );

    let mut flipped = calibration.clone();
    flipped.cases[0].accepted = !flipped.cases[0].accepted;
    assert!(
        !judge_calibration_violations(&flipped).is_empty(),
        "翻转样本判定必须被抓住"
    );

    let mut broken_digest = calibration.clone();
    broken_digest.digest = "sha256:deadbeef".into();
    assert!(
        !judge_calibration_violations(&broken_digest).is_empty(),
        "手改校准摘要必须被抓住"
    );

    let mut report = run_rsi(&request).expect("RSI 运行失败");
    report.judge.sealed_digest = "sha256:deadbeef".into();
    assert!(
        !rsi_report_violations(&report).is_empty(),
        "报告里的裁判校准必须绑定封存集"
    );
}

#[test]
fn judge_gain_reads_a_discriminative_judge() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    let gain = &report.judge_gain;
    assert!(report.judge.sound());
    assert_eq!(gain.judge_version, JUDGE_VERSION);
    assert_eq!(gain.sealed_digest, report.sealed_digest);
    assert!(
        gain.discriminative,
        "已知好 / 已知坏的判定差必须为正：{gain:?}"
    );
    assert!(gain.youden_j > 0.0);
    assert_eq!(gain.true_accept_rate, 1.0);
    assert_eq!(gain.false_accept_rate, 0.0);
    assert!(
        judge_gain_violations(gain, &report.judge).is_empty(),
        "{:?}",
        judge_gain_violations(gain, &report.judge)
    );

    let mut broken = gain.clone();
    broken.youden_j = -1.0;
    assert!(
        !judge_gain_violations(&broken, &report.judge).is_empty(),
        "手改判定差必须被抓住"
    );
}

fn sim_config() -> SimConfig {
    SimConfig {
        seed: 41,
        vocab: 6,
        seq_len: 3,
        hidden: 5,
        classes: 3,
        learning_rate: 1.0,
        steps: 8,
        batch: 8,
        init_scale: 0.4,
    }
}

#[test]
fn bf16_rounding_is_round_to_nearest_even() {
    assert_eq!(bf16_quantize(1.0), 0x3F80);
    assert_eq!(bf16_round(1.0), 1.0);
    assert_eq!(bf16_quantize(0.0), 0x0000);
    assert_eq!(bf16_round(-1.0), -1.0);
    // 1 + 2^-8 正好落在 1.0 与 1.0078125 的中点；保留位偶数，向下舍入。
    assert_eq!(bf16_round(1.0 + 2f32.powi(-8)), 1.0);
    // 1 + 3·2^-8 落在 1.0078125（尾数奇数）与 1.015625（尾数偶数）之间，向上舍入。
    assert_eq!(bf16_round(1.0 + 3.0 * 2f32.powi(-8)), 1.015_625);
    // 舍入误差不超过半个 ulp。
    for value in [0.3f32, -2.7, 123.456, 1e-6, 1e6] {
        let rounded = bf16_round(value);
        assert!(
            (rounded - value).abs() <= value.abs() * 2f32.powi(-8) + 1e-30,
            "{value} 的 BF16 舍入误差超过半个 ulp：{rounded}"
        );
    }
}

#[test]
fn zero_weights_leave_only_the_output_bias_as_logits() {
    let config = SimConfig {
        seed: 3,
        vocab: 2,
        seq_len: 2,
        hidden: 2,
        classes: 2,
        learning_rate: 1.0,
        steps: 1,
        batch: 1,
        init_scale: 0.1,
    };
    let params = DequantizedParams {
        embed: vec![0.0; 4],
        w1: vec![0.0; 4],
        b1: vec![0.0; 2],
        w2: vec![0.0; 4],
        b2: vec![0.0, 1.0],
    };
    let model = SimModel::from_dequantized(config, params).expect("零参数模型构造失败");
    assert_eq!(model.logits(&[0, 1]).expect("前向失败"), vec![0.0, 1.0]);
    assert!((model.logits(&[1, 0]).expect("前向失败")[1] - 1.0).abs() < 1e-12);
}

#[test]
fn analytic_gradient_matches_finite_differences() {
    let config = sim_config();
    let model = SimModel::new(config).expect("模型构造失败");
    let sample = SimSample {
        tokens: vec![1, 4, 2],
        label: 1,
    };
    let (_, grads, covariance) = model.gradients(std::slice::from_ref(&sample));
    let params = model.dequantized();

    // 激活协方差必须对称：eigvalsh 会拒绝不对称输入。
    let width = model.config().hidden;
    for row in 0..width {
        for column in 0..width {
            assert_eq!(
                covariance[row * width + column],
                covariance[column * width + row],
                "激活协方差必须逐位对称"
            );
        }
    }

    let index = width + 2;
    let epsilon = 0.02;
    let mut plus = params.clone();
    plus.w1[index] += epsilon;
    let mut minus = params.clone();
    minus.w1[index] -= epsilon;
    let numeric = (model.loss_of(&plus, &sample) - model.loss_of(&minus, &sample))
        / (2.0 * epsilon);
    let analytic = grads.w1[index];
    assert!(
        (analytic - numeric).abs() <= 1e-4 + 0.02 * numeric.abs(),
        "解析梯度 {analytic} 与有限差分 {numeric} 不符"
    );
}

#[test]
fn training_reacts_to_the_synthetic_training_set() {
    let config = SimConfig {
        seed: 41,
        steps: 24,
        ..SimConfig::default()
    };
    let mut model = SimModel::new(config).expect("模型构造失败");
    let training = model.train();
    assert_eq!(training.steps.len(), 24);
    assert_eq!(training.snapshots.len(), 24);
    assert!(
        training.final_loss < training.initial_loss,
        "训练必须降低固定探针集上的损失：{} → {}",
        training.initial_loss,
        training.final_loss
    );
    assert!(
        training.final_accuracy > training.initial_accuracy,
        "训练必须提高固定探针集上的准确率：{} → {}",
        training.initial_accuracy,
        training.final_accuracy
    );
    assert!(
        training.final_accuracy > 0.5,
        "训练后准确率必须高于随机：{}",
        training.final_accuracy
    );
    for snapshot in &training.snapshots {
        for value in snapshot
            .embedding
            .iter()
            .chain(&snapshot.delta_w1)
            .chain(&snapshot.grad_w1)
            .chain(&snapshot.act_cov)
            .chain(&snapshot.param_gram)
            .chain(&snapshot.grad_gram)
        {
            assert!(value.is_finite(), "训练张量必须有限");
        }
    }
}

#[test]
fn training_is_deterministic_for_the_same_seed() {
    let config = sim_config();
    let mut left = SimModel::new(config.clone()).expect("模型构造失败");
    let mut right = SimModel::new(config).expect("模型构造失败");
    let left_training = left.train();
    let right_training = right.train();
    assert_eq!(left_training, right_training, "同种子训练必须逐位复算");
}

#[test]
fn synthetic_labels_are_balanced_and_in_range() {
    let config = sim_config();
    let mut rng = crate::rsi::tasks::Rng::new(7);
    let data = crate::rsi::sim::synthetic_dataset(&config, &mut rng, 256);
    let ones = data.iter().filter(|sample| sample.label == 1).count();
    assert!(
        (32..=224).contains(&ones),
        "标签必须两类都有，实际 1 类 {ones} / 256"
    );
    for sample in &data {
        assert_eq!(sample.tokens.len(), config.seq_len);
        assert!(sample.tokens.iter().all(|token| *token < config.vocab));
        assert_eq!(sample.label, synthetic_label(&config, &sample.tokens));
        assert!(sample.label < config.classes);
    }
}

#[test]
fn sim_family_truth_is_recovered_by_the_atlas_formula_library() {
    let family = sim_family(1234, 2, 12, &std::collections::BTreeSet::new());
    assert_eq!(family.tasks.len(), 12);
    let mut names = std::collections::BTreeSet::new();
    let mut kinds = std::collections::BTreeSet::new();
    for task in &family.tasks {
        assert!(names.insert(task.tensor.name.clone()), "族内张量名必须唯一");
        kinds.insert(task.kind.clone());
        let truth = reference_truth(&task.kind, task.tensor.rows, task.tensor.cols, &task.tensor.data);
        assert_eq!(truth, task.truth, "{} 的真值必须来自独立参考", task.id);
    }
    assert_eq!(kinds.len(), TASK_KINDS.len(), "任务种类必须覆盖全部 4 种");

    let required = [
        "mean_abs".to_string(),
        "spectrum|estimator_max".to_string(),
        "spectrum|estimator_min".to_string(),
        "spectrum|estimator_median".to_string(),
    ];
    let available: std::collections::BTreeSet<String> =
        atlas_programs().iter().map(RsiProgram::name).collect();
    for name in &required {
        assert!(available.contains(name), "公式库缺 `{name}`");
    }
    let instrument = RsiInstrument {
        enabled: required.into_iter().collect(),
        memorized: BTreeMap::new(),
    };
    let score = score_instrument(&instrument, &family.tasks);
    assert_eq!(
        score.correct, score.total,
        "Atlas 公式必须回收合成模型的全部真值：{score:?}"
    );
}

#[test]
fn sim_model_keeps_working_at_extreme_magnitudes() {
    for scale in [1e-12, 1e-6, 1.0, 1e6, 1e12] {
        let config = SimConfig {
            seed: 9,
            vocab: 4,
            seq_len: 2,
            hidden: 3,
            classes: 2,
            learning_rate: 1.0,
            steps: 1,
            batch: 2,
            init_scale: scale,
        };
        let model = SimModel::new(config).expect("模型构造失败");
        for logits in model.logits(&[0, 1]).expect("前向失败") {
            assert!(
                logits.is_finite(),
                "初始幅度 {scale} 的前向必须有限，得到 {logits}"
            );
        }
    }
}

#[test]
fn sim_parameter_budget_reaches_tens_of_megabytes() {
    let default = SimConfig::default();
    assert_eq!(default.parameter_count(), 182, "默认配置的参数个数");
    assert_eq!(default.parameter_bytes(), 364, "默认配置的 BF16 字节数");
    let wide = SimConfig::wide();
    assert!(
        wide.parameter_bytes() >= 20 * 1024 * 1024,
        "宽配置必须达到几十 MB，实际 {} 字节",
        wide.parameter_bytes()
    );
}

#[test]
fn sim_capture_runs_the_rsi_loop_end_to_end() {
    let request = RsiRequest::capture_sim(7, 2, split()).expect("合成捕获失败");
    request.capture.validate().expect("合成捕获必须自洽");
    let report = run_rsi(&request).expect("合成模型的 RSI 运行失败");
    assert!(
        report.judge.sound(),
        "裁判必须对合成模型校准通过：{:?}",
        report.judge
    );
    assert!(report.judge_gain.discriminative);
    assert!(report.c1.established, "合成模型的 C1 未成立：{:?}", report.c1);
    assert!(report.c4.established, "合成模型的 C4 未成立：{:?}", report.c4);
    assert!(report.c5.compounded, "合成模型的 C5 未复合：{:?}", report.c5);
    assert!(
        rsi_report_violations(&report).is_empty(),
        "{:?}",
        rsi_report_violations(&report)
    );
    assert_eq!(report.request.capture.digest(), request.capture.digest());
}

#[test]
fn env_rejects_unknown_starting_programs() {
    let capture = RsiCapture::capture(5, 2, split()).expect("捕获失败");
    let mut instrument = RsiInstrument::starting();
    instrument.enabled.insert("no.such.program".into());
    assert!(
        RsiEnv::from_capture_with_starting(capture, instrument).is_err(),
        "起始仪器启用未知程序必须被拒绝"
    );
}

#[test]
fn meta_utility_is_recomputed_from_the_main_ledger() {
    let report = run_rsi(&default_request()).expect("RSI 运行失败");
    let meta = &report.meta_utility;
    assert_eq!(meta.schema, SCHEMA_RSI_META_UTILITY);
    assert_eq!(meta.policy, report.main.policy);
    assert_eq!(meta.rounds as usize, report.main.rounds.len());

    let accepted = report
        .main
        .rounds
        .iter()
        .filter(|round| round.accepted)
        .count() as u32;
    assert_eq!(meta.accepted_rounds, accepted);
    let evaluated: usize = report
        .main
        .rounds
        .iter()
        .map(|round| round.candidates_evaluated)
        .sum();
    assert!(evaluated > 0, "候选评估数必须是实测值，不是占位");
    assert_eq!(meta.candidates_evaluated, evaluated);
    assert!(
        report
            .main
            .rounds
            .iter()
            .all(|round| round.candidates_evaluated <= 6),
        "单轮评估数不得超过候选预算"
    );
    assert!((meta.acceptance_rate - accepted as f64 / meta.rounds as f64).abs() < 1e-12);
    let first_sealed = report.main.rounds[0].sealed_before;
    assert!((meta.sealed_gain - (report.main.sealed_best - first_sealed)).abs() < 1e-12);
    assert!((meta.gain_per_candidate - meta.sealed_gain / evaluated as f64).abs() < 1e-12);
    assert!((meta.gain_per_round - meta.sealed_gain / meta.rounds as f64).abs() < 1e-12);
    assert!(meta_utility_violations(meta, &report.main).is_empty());
    assert!(rsi_report_violations(&report).is_empty());

    let mut tampered = report.clone();
    tampered.meta_utility.candidates_evaluated += 1;
    assert!(
        !rsi_report_violations(&tampered).is_empty(),
        "手改候选评估数必须被抓出来"
    );
}

fn curriculum_request(seed: u64) -> RsiCurriculumRequest {
    RsiCurriculumRequest {
        seed,
        difficulties: vec![1, 3, 5],
        split: RsiSplitSizes {
            train: 12,
            dev: 18,
            sealed: 24,
        },
        rounds: 3,
        candidates_per_round: 3,
        main_policy: POLICY_GREEDY.into(),
        capture_kind: CAPTURE_SIM.into(),
    }
}

#[test]
fn curriculum_carries_the_champion_across_rising_difficulty() {
    let request = curriculum_request(7);
    let curriculum = run_curriculum(&request).expect("课程运行失败");
    assert_eq!(curriculum.schema, SCHEMA_RSI_CURRICULUM);
    assert_eq!(curriculum.stages.len(), 3);
    assert!(curriculum.monotone_difficulty);
    assert!(
        curriculum.stages[0].report.c1.established,
        "首阶段必须在自己的难度上真的上升：{:?}",
        curriculum.stages[0].report.c1
    );
    assert_eq!(
        curriculum.stages[1].report.request.starting.as_ref(),
        Some(&curriculum.stages[0].report.main.champion),
        "第 2 阶段必须从第 1 阶段冠军开始"
    );
    assert_eq!(
        curriculum.stages[2].report.request.starting.as_ref(),
        Some(&curriculum.stages[1].report.main.champion),
        "第 3 阶段必须从第 2 阶段冠军开始"
    );
    assert!(
        curriculum.stages[1].transfer.sealed_before > 0.0,
        "上一阶段冠军必须在新难度的 sealed 上有零样本读数"
    );
    assert!(
        curriculum.transfer_established,
        "迁移未成立：{:?}",
        curriculum
            .stages
            .iter()
            .map(|stage| &stage.transfer)
            .collect::<Vec<_>>()
    );
    assert!(
        curriculum_violations(&curriculum).is_empty(),
        "{:?}",
        curriculum_violations(&curriculum)
    );

    let mut tampered = curriculum.clone();
    tampered.stages[1].transfer.transfer_gain = 0.0;
    assert!(
        !curriculum_violations(&tampered).is_empty(),
        "手改迁移增益必须被抓出来"
    );
}

#[test]
fn curriculum_rejects_non_rising_difficulties() {
    let mut request = curriculum_request(7);
    request.difficulties = vec![3, 2];
    assert!(request.validate().is_err());
    assert!(run_curriculum(&request).is_err());
}

