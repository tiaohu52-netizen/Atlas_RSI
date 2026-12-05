//! 研究子命令：比较改动、全量枚举、发现新公式、跳转与课程。

use super::*;

fn split_from(args: &Args) -> RsiSplitSizes {
    RsiSplitSizes {
        train: opt_number(args, "train", 40),
        dev: opt_number(args, "dev", 60),
        sealed: opt_number(args, "sealed", 80),
    }
}

fn capture_from(args: &Args) -> Result<RsiCapture, Fault> {
    let seed = opt_number(args, "seed", 7u64);
    let difficulty = opt_number(args, "difficulty", 3u32);
    let split = split_from(args);
    let capture = if args.switch("sim") {
        RsiCapture::capture_sim(seed, difficulty, split)
    } else {
        RsiCapture::capture(seed, difficulty, split)
    };
    capture.map_err(|error| Fault::Runtime(format!("捕获失败：{}", error.reason())))
}

pub(super) fn run_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["sim"])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiRequest, _>(Path::new(path))?
    } else {
        RsiRequest {
            capture: capture_from(&args)?,
            rounds: opt_number(&args, "rounds", 3),
            candidates_per_round: opt_number(&args, "candidates", 6),
            main_policy: args.flag("policy").unwrap_or(POLICY_GREEDY).to_string(),
            starting: None,
        }
    };
    let report =
        run_rsi(&request).map_err(|error| Fault::Runtime(format!("RSI 回路失败：{}", error.reason())))?;
    let violations = rsi_report_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "RSI 报告复算自检失败（Atlas 缺陷，不是输入的错）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi run: C1={} C4={} C5={}；主链 sealed {:.4}；评分候选 {}；裁判 sound={}",
        report.c1.established,
        report.c4.established,
        report.c5.compounded,
        report.main.sealed_best,
        report.meta_utility.candidates_evaluated,
        report.judge.sound(),
    );
    Ok(())
}

pub(super) fn exhaustive_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["sim"])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiExhaustiveRequest, _>(Path::new(path))?
    } else {
        RsiExhaustiveRequest {
            capture: capture_from(&args)?,
        }
    };
    let report = run_exhaustive(&request)
        .map_err(|error| Fault::Runtime(format!("穷尽计算失败：{}", error.reason())))?;
    let violations = exhaustive_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "穷尽计算复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi exhaustive: 程序 {} × 任务 {} = {} 求值，{}ms，零加载；可解 {} / 债务 {}",
        report.programs,
        report.tasks_total,
        report.evaluations,
        report.receipt.elapsed_ms,
        report.solvable.len(),
        report.unsolvable.len(),
    );
    Ok(())
}

pub(super) fn discovery_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiDiscoveryRequest, _>(Path::new(path))?
    } else {
        RsiDiscoveryRequest {
            seed: opt_number(&args, "seed", 7),
            difficulty: opt_number(&args, "difficulty", 3),
            split: split_from(&args),
        }
    };
    let report = run_discovery(&request)
        .map_err(|error| Fault::Runtime(format!("公式发现失败：{}", error.reason())))?;
    let violations = discovery_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "公式发现复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi discovery: 候选 {} 编译 {} 拒绝 {}；发现 {} 条新公式（novelty 基线 {}）",
        report.candidates_enumerated,
        report.candidates_compiled,
        report.candidates_rejected,
        report.discovered.len(),
        report.baseline_program_solved,
    );
    Ok(())
}

pub(super) fn jump_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiJumpRequest, _>(Path::new(path))?
    } else {
        RsiJumpRequest {
            seed: opt_number(&args, "seed", 7),
            difficulty: opt_number(&args, "difficulty", 3),
            split: split_from(&args),
            discovery_seed: opt_number(&args, "discovery-seed", 0x00AB_CDEF_0123_4567u64),
        }
    };
    let report =
        run_jump(&request).map_err(|error| Fault::Runtime(format!("跳跃计算失败：{}", error.reason())))?;
    let violations = jump_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "跳跃复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi jump: 任务面 {} 题，债务 {} → {}，燃烧 {}（C6={}）；sealed {:.4} → {:.4}；新增程序 {}",
        report.surface_tasks,
        report.baseline_unsolvable,
        report.augmented_unsolvable,
        report.debt_burned,
        report.c6.established,
        report.sealed_before,
        report.sealed_after,
        report.new_programs.len(),
    );
    Ok(())
}

pub(super) fn curriculum_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["sim"])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiCurriculumRequest, _>(Path::new(path))?
    } else {
        let difficulties: Vec<u32> = args
            .flag("difficulties")
            .unwrap_or("1,2,3")
            .split(',')
            .filter_map(|item| item.trim().parse().ok())
            .collect();
        RsiCurriculumRequest {
            seed: opt_number(&args, "seed", 7),
            difficulties,
            split: split_from(&args),
            rounds: opt_number(&args, "rounds", 3),
            candidates_per_round: opt_number(&args, "candidates", 6),
            main_policy: args.flag("policy").unwrap_or(POLICY_GREEDY).to_string(),
            capture_kind: if args.switch("sim") {
                CAPTURE_SIM.into()
            } else {
                CAPTURE_PLANTED.into()
            },
        }
    };
    let report = run_curriculum(&request)
        .map_err(|error| Fault::Runtime(format!("课程计算失败：{}", error.reason())))?;
    let violations = curriculum_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "课程复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi curriculum: {} 阶段，难度 {:?}；单调={}；跨阶段迁移成立={}；末端 sealed {:.4}",
        report.stages.len(),
        report.request.difficulties,
        report.monotone_difficulty,
        report.transfer_established,
        // 显式结构默认（discipline 裁定）：尚无阶段 ⇒ 尚无 sealed_best，记 0.0 并由
        // transfer_established=false 声明未确立，该值不参与结论。
        match report.stages.last() {
            Some(stage) => stage.report.main.sealed_best,
            None => 0.0,
        },
    );
    Ok(())
}
