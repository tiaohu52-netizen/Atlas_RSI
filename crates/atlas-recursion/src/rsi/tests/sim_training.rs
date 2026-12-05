//! 合成 BF16 模型的测试：舍入口径、零权重、解析梯度、训练反应、任务族真值与体积预算。

use super::*;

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
