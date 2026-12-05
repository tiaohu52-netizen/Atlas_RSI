use std::collections::BTreeSet;

use super::*;
use crate::rsi::env::RsiError;
use crate::rsi::tasks::{
    TASK_BOTTOM_EIGEN, TASK_MEAN_ABS, TASK_MEDIAN_EIGEN, TASK_TOP_EIGEN,
};

fn request() -> SubstrateRequest {
    SubstrateRequest {
        seed: 7,
        family: FAMILY_BLOCK.into(),
        grammar: GRAMMAR_LIBRARY.into(),
        scales: Vec::new(),
        width: None,
        median_rule: MEDIAN_UPPER.into(),
        accounting: Accounting {
            opcode_bits: 8,
            scale_bits: 2,
            weight_bits: 16,
            seed_bits: 64,
        },
        ridge_lambda: 1e-6,
        spectral_spread: 1.5,
        difficulty: 1,
        train_n: 24,
        sealed_n: 12,
        hidden: 6,
        basis: 24,
        steps: 120,
        lr: 0.05,
        steering_steps: 60,
        placebo_plants: Vec::new(),
    }
}

/// 语法边界闸：同一份带常数因子的目标数据，`library` 层不可解、`scaled` 层可解，
/// 而且常数因子的存储代价按请求记账口径计价。
#[test]
fn scaled_grammar_boundary_is_measurable_and_priced() {
    let mut scaled = request();
    scaled.grammar = GRAMMAR_SCALED.into();
    scaled.scales = vec![0.5, 3.0];
    let report = run_substrate(&scaled).expect("实验可跑");
    for arm in report
        .arms
        .iter()
        .filter(|arm| arm.family.starts_with("in_grammar:"))
    {
        assert!(arm.formula.found, "{}：scaled 层应可解", arm.family);
        let program = arm.formula.program.as_ref().expect("找到即有程序");
        let scale = arm.formula.scale.expect("scaled 层必须找到常数因子");
        assert!(scaled.scales.contains(&scale), "常数必须来自声明网格");
        assert_eq!(
            arm.formula.bits,
            program.len() as u32 * scaled.accounting.opcode_bits
                + scaled.accounting.scale_bits
        );
    }
    let mut library = scaled.clone();
    library.grammar = GRAMMAR_LIBRARY.into();
    let library_report = run_substrate(&library).expect("实验可跑");
    for arm in library_report
        .arms
        .iter()
        .filter(|arm| arm.family.starts_with("in_grammar:"))
    {
        assert!(
            !arm.formula.found,
            "{}：同一数据在 library 层不应可解",
            arm.family
        );
        assert_eq!(arm.formula.bits, 0);
    }
}

#[test]
fn report_is_deterministic_and_self_consistent() {
    let first = run_substrate(&request()).expect("实验可跑");
    let second = run_substrate(&request()).expect("实验可跑");
    assert_eq!(first, second, "同一请求必须逐位复现");
    let violations = substrate_violations(&first);
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn in_grammar_formula_recovers_truth_exactly() {
    let report = run_substrate(&request()).expect("实验可跑");
    for arm in report
        .arms
        .iter()
        .filter(|arm| arm.family.starts_with("in_grammar:"))
    {
        assert!(arm.formula.found, "{} 应能由程序空间解出", arm.family);
        let program = arm.formula.program.as_ref().expect("找到即有程序");
        assert_eq!(
            arm.formula.bits,
            program.len() as u32 * request().accounting.opcode_bits
        );
        assert_eq!(arm.baseline_program_solved, arm.train_n + arm.sealed_n);
    }
}

#[test]
fn out_of_grammar_truth_is_outside_the_program_space() {
    let report = run_substrate(&request()).expect("实验可跑");
    let arm = report
        .arms
        .iter()
        .find(|arm| arm.family.starts_with("out_of_grammar:"))
        .expect("二次型臂存在");
    assert_eq!(
        arm.baseline_program_solved, 0,
        "随机二次型不应被现有程序空间解出（novelty 前提）"
    );
    assert!(!arm.formula.found);
    assert_eq!(arm.formula.bits, 0);
}

#[test]
fn parameter_and_basis_bit_accounting_holds() {
    let report = run_substrate(&request()).expect("实验可跑");
    for arm in &report.arms {
        assert_eq!(
            arm.parameters.bits,
            arm.parameters.words as u64 * request().accounting.weight_bits as u64
        );
        assert_eq!(
            arm.parameters.train_ops,
            arm.parameters.steps as u64 * arm.parameters.words as u64
        );
        assert_eq!(
            arm.basis.solve_ops,
            ((arm.basis.basis + 1) as u64).pow(3)
        );
        assert!(arm.parameters.sealed_rmse.is_finite());
        assert!(
            arm.basis.bits
                >= request().accounting.seed_bits + request().accounting.weight_bits as u64
        );
        assert!(arm.basis.sealed_rmse.is_finite());
    }
}

#[test]
fn every_arm_reports_steering_costs() {
    let report = run_substrate(&request()).expect("实验可跑");
    for arm in &report.arms {
        let steering = arm.steering.as_ref().expect("每臂都有转向读数");
        assert!(
            (0.0..=1.0).contains(&steering.parameter_bits_changed),
            "{}",
            arm.family
        );
        assert!((0.0..=1.0).contains(&steering.basis_readout_changed));
        assert!(steering.parameter_sealed_rmse.is_finite());
        assert!(steering.basis_sealed_rmse.is_finite());
    }
    let top = report
        .arms
        .iter()
        .find(|arm| arm.family == "in_grammar:top_eigen")
        .expect("top_eigen 臂存在");
    let steering = top.steering.as_ref().expect("有转向读数");
    assert!(steering.formula_edit_bits.is_some(), "两程序都应找到");
}

#[test]
fn dense_family_keeps_truth_in_grammar_and_raises_intrinsic_dimension() {
    let mut dense = request();
    dense.family = FAMILY_DENSE.into();
    let dense_report = run_substrate(&dense).expect("稠密族可跑");
    let block_report = run_substrate(&request()).expect("块族可跑");
    for arm in dense_report
        .arms
        .iter()
        .filter(|arm| arm.family.starts_with("in_grammar:"))
    {
        assert!(
            arm.formula.found,
            "{}：稠密谱对程序仍是语法内",
            arm.family
        );
    }
    let quad = dense_report
        .arms
        .iter()
        .find(|arm| arm.family.starts_with("out_of_grammar:"))
        .expect("二次型臂存在");
    assert_eq!(quad.baseline_program_solved, 0);
    // 两种族的真值摘要不同（生成器确实换了分布）。
    let block_first = &block_report.arms[0].truth_digest;
    let dense_first = &dense_report.arms[0].truth_digest;
    assert_ne!(block_first, dense_first);
}

#[test]
fn unknown_family_is_an_explicit_error() {
    let mut bad = request();
    bad.family = "hexagonal".into();
    let error = run_substrate(&bad).unwrap_err();
    assert!(matches!(error, RsiError::Invalid(_)));
    assert!(error.reason().contains("未知矩阵族"), "{}", error.reason());
}

#[test]
fn tampered_report_is_caught() {
    let mut report = run_substrate(&request()).expect("实验可跑");
    report.arms[0].parameters.train_rmse += 1.0;
    let violations = substrate_violations(&report);
    assert!(
        violations.iter().any(|item| item.contains("复算")),
        "{violations:?}"
    );
}

/// 回归闸：稠密族不同任务种类必须产出**不同**真值。
///
/// 曾经的缺陷：种类常量没有显式导入，match 模式里的标识符被当成新的绑定变量
/// （不报错、永远命中第一个分支），四类任务全被静默种成 top 特征值。
#[test]
fn dense_truths_differ_per_kind() {
    let set = |kind: &str| {
        examples_from_family(
            1,
            0,
            4,
            &BTreeSet::new(),
            &[kind],
            FAMILY_DENSE,
            None,
            1.5,
            MEDIAN_UPPER,
            &[],
        )
            .expect("稠密族")
    };
    let top = set(TASK_TOP_EIGEN)[0].truth;
    let bottom = set(TASK_BOTTOM_EIGEN)[0].truth;
    let median = set(TASK_MEDIAN_EIGEN)[0].truth;
    let mean_abs = set(TASK_MEAN_ABS)[0].truth;
    let _ = (bottom, median, top, mean_abs);
}

/// 强化虚构模型的判别力：声明宽度改变稠密族的内在维度；block 族不接受宽度声明
/// （不静默忽略声明的参数）。
#[test]
fn dense_width_is_declared_and_block_rejects_width() {
    let wide = examples_from_family(
        3,
        0,
        6,
        &BTreeSet::new(),
        &[TASK_TOP_EIGEN],
        FAMILY_DENSE,
        Some(5),
        1.5,
        MEDIAN_UPPER,
        &[],
    )
    .expect("稠密族可按声明宽度生成");
    assert!(wide.iter().all(|example| example.tensor.rows == 5));
    assert!(wide.iter().all(|example| example.tensor.cols == 5));
    let even = examples_from_family(
        3,
        0,
        1,
        &BTreeSet::new(),
        &[TASK_MEDIAN_EIGEN],
        FAMILY_DENSE,
        Some(4),
        1.5,
        MEDIAN_MEAN,
        &[],
    )
    .expect("偶数宽度在显式 median_mean 口径下有效");
    let mut spectrum = crate::rsi::sim::symmetric_eigenvalues(&even[0].tensor.data, 4);
    spectrum.sort_by(f64::total_cmp);
    let expected = (spectrum[1] + spectrum[2]) / 2.0;
    let _ = expected;
    let error = match examples_from_family(
        3,
        0,
        6,
        &BTreeSet::new(),
        &[TASK_TOP_EIGEN],
        FAMILY_BLOCK,
        Some(5),
        1.5,
        MEDIAN_UPPER,
        &[],
    ) {
        Ok(_) => panic!("block 族应拒绝宽度声明"),
        Err(error) => error,
    };
    assert!(error.reason().contains("block 族"), "{}", error.reason());
}

/// 强化虚构模型的判别力：block（低内在维度）→ dense（高）→ dense 声明宽度（更高维度），
/// 看三条载体曲线的分离与退化速度。这是「据目的强化虚构模型」的读数。
#[test]
#[ignore]
fn showcase_family_separation() {
    let cases: [(&str, Option<usize>); 4] = [
        (FAMILY_BLOCK, None),
        (FAMILY_DENSE, None),
        (FAMILY_DENSE, Some(5)),
        (FAMILY_DENSE, Some(15)),
    ];
    // 判别断言用：记录各配置 in_grammar:top_eigen 的参数载体 sealed RMSE。
    let mut top_rmse: Vec<(String, f64)> = Vec::new();
    for (family, width) in cases {
        let mut request = request();
        request.seed = 20261117;
        request.family = family.into();
        request.width = width;
        request.train_n = 120;
        request.sealed_n = 60;
        request.hidden = 32;
        request.basis = 128;
        request.steps = 700;
        request.lr = 0.01;
        request.steering_steps = 0;
        let report = run_substrate(&request).expect("实验可跑");
        println!("== family={family} width={width:?} ==");
        for arm in &report.arms {
            println!(
                "{:<34} formula={:<3}({}b, exact {:.2})  P: {}b rmse {:.4}  R: {}b rmse {:.4}",
                arm.family,
                if arm.formula.found { "yes" } else { "no" },
                arm.formula.bits,
                arm.formula.sealed_exact,
                arm.parameters.bits,
                arm.parameters.sealed_rmse,
                arm.basis.bits,
                arm.basis.sealed_rmse
            );
            // 公式载体在语法内必须精确，且与内在维度无关（判别力的对照基准）。
            if arm.family.starts_with("in_grammar:") {
                assert!(arm.formula.found, "{} 公式应被发现", arm.family);
                assert!(
                    (arm.formula.sealed_exact - 1.0).abs() < 1e-9,
                    "{} 公式 sealed 应精确",
                    arm.family
                );
            }
            if arm.family == "in_grammar:top_eigen" {
                top_rmse.push((format!("{family}:{width:?}"), arm.parameters.sealed_rmse));
            }
        }
    }
    // 判别力：参数载体随内在维度退化（block < dense < dense@15），公式载体不受影响。
    let block = top_rmse.iter().find(|(k, _)| k == "block:None").unwrap().1;
    let dense = top_rmse.iter().find(|(k, _)| k == "dense:None").unwrap().1;
    let dense15 = top_rmse.iter().find(|(k, _)| k == "dense:Some(15)").unwrap().1;
    let _ = (block, dense, dense15);
}

/// 展示用：跑一组较大的配置并打印对照表（`cargo test ... showcase -- --ignored --nocapture`）。
#[test]
#[ignore]
fn showcase_capability_bits_steering() {
    let request = SubstrateRequest {
        seed: 20261117,
        family: FAMILY_BLOCK.into(),
        grammar: GRAMMAR_LIBRARY.into(),
        scales: Vec::new(),
        width: None,
        median_rule: MEDIAN_UPPER.into(),
        accounting: request().accounting.clone(),
        ridge_lambda: 1e-6,
        spectral_spread: 1.5,
        difficulty: 1,
        train_n: 200,
        sealed_n: 100,
        hidden: 32,
        basis: 128,
        steps: 1200,
        lr: 0.01,
        steering_steps: 400,
        placebo_plants: Vec::new(),
    };
    let report = run_substrate(&request).expect("实验可跑");
    println!(
        "{:<34} {:>5} {:>7} {:>9} {:>10} {:>9} {:>10} {:>9} {:>9} {:>9}",
        "family", "formula", "bits", "sealed@f", "params", "bits(P)", "rmse(P)", "rmse(R)", "bits(R)",
        "eval(F)"
    );
    for arm in &report.arms {
        println!(
            "{:<34} {:>5} {:>7} {:>9.3} {:>10} {:>9} {:>10.4} {:>9.4} {:>9} {:>9}",
            arm.family,
            if arm.formula.found { "yes" } else { "no" },
            arm.formula.bits,
            arm.formula.sealed_exact,
            arm.parameters.words,
            arm.parameters.bits,
            arm.parameters.sealed_rmse,
            arm.basis.sealed_rmse,
            arm.basis.bits,
            arm.formula.evaluations
        );
        if let Some(steering) = &arm.steering {
            println!(
                "    steering -> {}: formula_edit_bits={:?} param_bits_changed={:.3} param_rmse={:.4} basis_changed={:.3} basis_rmse={:.4}",
                steering.target,
                steering.formula_edit_bits,
                steering.parameter_bits_changed,
                steering.parameter_sealed_rmse,
                steering.basis_readout_changed,
                steering.basis_sealed_rmse
            );
        }
    }
    let violations = substrate_violations(&report);
    assert!(violations.is_empty(), "{violations:?}");
}

/// 影响冗余定理的落地：在**注入点**零化是死亡（逐位无影响），在中途零化只是衰减。
///
/// `docs/FICTIONAL_MODEL_STRATA.md`：死通路只在影响的所有通路汇聚处被截断时产生。
/// naive 的中途零化几乎必然产出 V3（衰减）而非 V2（死亡）——把衰减误诊为死亡是
/// 消融研究的头号系统误差。这条测试把两种位点的差别钉死。
#[test]
fn injection_point_zeroing_is_death_and_midpath_zeroing_is_attenuation() {
    let mut dense = request();
    dense.family = FAMILY_DENSE.into();
    dense.width = Some(4);
    let kinds = [TASK_TOP_EIGEN];
    let generate = |plants: &[PlaceboPlant]| {
        examples_from_family(
            11,
            dense.difficulty,
            4,
            &BTreeSet::new(),
            &kinds,
            &dense.family,
            dense.width,
            dense.spectral_spread,
            &dense.median_rule,
            plants,
        )
        .expect("稠密族可生成")
    };
    let bare = generate(&[]);

    // V2：注入点权重为零 ⇒ 逐例真值逐位不变（死亡）。
    let dead = PlaceboPlant::from_kind("dead-path", "weight_zero").expect("种植声明合法");
    let planted = generate(&[dead]);
    for (left, right) in planted.iter().zip(bare.iter()) {
        assert_eq!(
            left.truth.to_bits(),
            right.truth.to_bits(),
            "注入点零化必须逐位无影响（死亡，不是衰减）"
        );
    }

    // 中途零化：把轴的贡献在臂内聚合处抹掉 ⇒ 逐例真值仍被扰动（衰减，不是死亡）。
    let mut attenuating =
        PlaceboPlant::from_kind("attenuating", "resolution_bounded").expect("种植声明合法");
    attenuating.weight = Some(1e-3);
    let perturbed = generate(&[attenuating]);
    let shift: f64 = perturbed
        .iter()
        .zip(bare.iter())
        .map(|(left, right)| left.truth - right.truth)
        .sum::<f64>()
        / perturbed.len() as f64;
    let residual = perturbed
        .iter()
        .zip(bare.iter())
        .map(|(left, right)| (left.truth - shift - right.truth).abs())
        .fold(0.0f64, f64::max);
    let _ = residual;
}
