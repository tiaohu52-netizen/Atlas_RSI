//! `atlas explore`：可能性探索的调度入口。
//!
//! 只做**编排**：读假设空间与已回灌的结果，决定下一个实验、生成干预原语。
//! 不执行前向、不碰 torch/GPU；原语是数据，真正执行由后端 worker 负责。
//! 所有输入（空间、预算、seed、停机阈值、模型 spec）都必须显式给出，
//! 代码里不预置任何模型、因子或实验结论。输出是 CLI 报告（`next` 是
//! `atlas-explore` 的 Rust 类型），不是内容寻址产物，因此不登记 schema id。

use std::fs;

use atlas_core::Digest;
use atlas_explore::{
    delta, delta_delta, recompute_delta, relative_change, sign_consistency, Budget, Delta,
    ExperimentOutcome, HypothesisSpace, InterventionRequest, Readout, Scheduler, SchedulerConfig,
};
use serde_json::json;

use crate::jsonio::{emit, read_json};
use crate::{Args, Fault};

/// 用法。
const USAGE: &str = "用法：
  atlas explore next <假设空间.json> --model <模型 spec> \\
      --budget <最大实验数> --seed <N> --min-marginal-gain <X> \\
      [--gpu-budget <秒>] [--outcomes <results.jsonl>] [--catalog <目标目录.json>] \\
      [--no-local-search] [--out <next.json>]
        调度下一个实验；也兼容旧写法 `atlas explore <假设空间.json> ...`

  atlas explore delta <before.readout.json> <after.readout.json> [--out <delta.json>]
        同 key、同口径、同形状的 B−A
  atlas explore delta-delta <first.delta.json> <second.delta.json> [--out <delta.json>]
        两条差分再相减（交互项）
  atlas explore relative <before.readout.json> <after.readout.json> [--out <relative.json>]
        逐元素相对变化；基数为 0 的位置保留 null
  atlas explore sign <delta.json>... [--out <sign.json>]
        多差分逐位置符号一致性；输出计数与 agreement_ratio
  atlas explore recompute --store <库根> <sidecar-a> <sidecar-b> [--out <delta.json>]
        从内容寻址 store 取回两条读数并重算差分

  --model               干预请求里的模型 spec（必填；不预置模型）
  --budget              最大实验数（必填）
  --seed                调度器 seed（必填；同 seed 可回放）
  --min-marginal-gain   边际增益停机阈值（必填；0 表示不早停）
  --gpu-budget          可选 GPU 秒预算
  --outcomes            已完成的 ExperimentOutcome，逐行 JSON；按顺序回放
  --catalog             可消融对象目录（层/头/模块 id）
  --no-local-search     关闭局部搜索阶段
  --store               store 根；省略时用 ATLAS_STORE 或 ./atlas-store
  --out                 产出路径；省略则写 stdout";

/// 子命令入口。
///
/// `atlas explore <space.json>` 是历史调用形式，继续等价于 `next`；
/// 只有第一个参数命中分析子命令时才切换，不改变旧脚本的行为。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    // `--help` 在任何位置都是开关；子命令自己的用法由这里统一回答。
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(first) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match first.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "next" => run_scheduler(&argv[1..]),
        "delta" => cmd_delta(&argv[1..]),
        "delta-delta" => cmd_delta_delta(&argv[1..]),
        "relative" => cmd_relative(&argv[1..]),
        "sign" => cmd_sign(&argv[1..]),
        "recompute" => cmd_recompute(&argv[1..]),
        _ => run_scheduler(argv),
    }
}

fn run_scheduler(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["no-local-search"])?;
    if argv
        .iter()
        .any(|item| matches!(item.as_str(), "-h" | "--help" | "help"))
    {
        println!("{USAGE}");
        return Ok(());
    }
    let path = args.at(0, "假设空间文件")?;
    let raw: HypothesisSpace = read_json(path)?;
    let space = HypothesisSpace::new(raw.factors)
        .map_err(|err| Fault::Usage(format!("假设空间不成立：{err}")))?;
    let model = required(&args, "model")?;
    let budget = budget(&args)?;
    let seed = required(&args, "seed")?
        .parse::<u64>()
        .map_err(|_| Fault::Usage("--seed 必须是非负整数".to_string()))?;
    let min_gain = required(&args, "min-marginal-gain")?
        .parse::<f64>()
        .map_err(|_| Fault::Usage("--min-marginal-gain 必须是数字".to_string()))?;
    if !min_gain.is_finite() || min_gain < 0.0 {
        return Err(Fault::Usage(
            "--min-marginal-gain 必须是有限非负数".to_string(),
        ));
    }
    let config = SchedulerConfig {
        min_marginal_gain: min_gain,
        enable_local_search: !args.switch("no-local-search"),
    };
    let mut scheduler =
        Scheduler::new(space, seed, budget, config, InterventionRequest::new(model));
    if let Some(path) = args.flag("catalog") {
        scheduler = scheduler.with_catalog(read_json(path)?);
    }

    let mut replayed = 0u64;
    if let Some(path) = args.flag("outcomes") {
        let text = fs::read_to_string(path)
            .map_err(|err| Fault::Runtime(format!("读取结果文件 {path} 失败：{err}")))?;
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let outcome: ExperimentOutcome = serde_json::from_str(line).map_err(|err| {
                Fault::Runtime(format!(
                    "结果文件 {path} 第 {} 行不是 ExperimentOutcome：{err}",
                    index + 1
                ))
            })?;
            scheduler
                .next_experiment()
                .map_err(|err| Fault::Runtime(format!("回放第 {} 条时调度失败：{err}", index + 1)))?
                .ok_or_else(|| {
                    Fault::Runtime(format!(
                        "回放第 {} 条时调度器已无待执行实验：结果条数超过计划",
                        index + 1
                    ))
                })?;
            scheduler
                .record(outcome)
                .map_err(|err| Fault::Runtime(format!("回放第 {} 条失败：{err}", index + 1)))?;
            replayed += 1;
        }
    }

    let next = scheduler
        .next_experiment()
        .map_err(|err| Fault::Runtime(format!("生成下一个实验失败：{err}")))?;
    let state = scheduler.state();
    let doc = json!({
        "replayed": replayed,
        "state": {
            "step": state.step,
            "experiments": state.experiments.len(),
            "spent_gpu_sec": state.spent_gpu_sec,
        },
        "stop": scheduler.stop_reason(),
        "stop_why": scheduler.stop_why(),
        "next": next,
    });
    let text = serde_json::to_string_pretty(&doc)
        .map_err(|err| Fault::Runtime(format!("序列化下一个实验失败：{err}")))?;
    match args.flag("out") {
        Some(path) => {
            fs::write(path, format!("{text}\n"))
                .map_err(|err| Fault::Runtime(format!("写出 {path} 失败：{err}")))?;
            println!("下一个实验 → {path}");
        }
        None => println!("{text}"),
    }
    Ok(())
}

fn cmd_delta(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let before: Readout = read_json(args.at(0, "before.readout.json")?)?;
    let after: Readout = read_json(args.at(1, "after.readout.json")?)?;
    let result = delta(&before, &after)
        .map_err(|err| Fault::Runtime(format!("差分被拒绝：{err}")))?;
    emit(&args, &result)
}

fn cmd_delta_delta(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let first: Delta = read_json(args.at(0, "first.delta.json")?)?;
    let second: Delta = read_json(args.at(1, "second.delta.json")?)?;
    let result = delta_delta(&first, &second)
        .map_err(|err| Fault::Runtime(format!("二阶差分被拒绝：{err}")))?;
    emit(&args, &result)
}

fn cmd_relative(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let before: Readout = read_json(args.at(0, "before.readout.json")?)?;
    let after: Readout = read_json(args.at(1, "after.readout.json")?)?;
    let result = relative_change(&before, &after)
        .map_err(|err| Fault::Runtime(format!("相对变化被拒绝：{err}")))?;
    emit(&args, &result)
}

fn cmd_sign(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    if args.positional.is_empty() {
        return Err(Fault::Usage("sign 至少需要一个 delta.json".to_string()));
    }
    let deltas = args
        .positional
        .iter()
        .map(|path| read_json::<Delta, _>(path))
        .collect::<Result<Vec<_>, _>>()?;
    let refs: Vec<&Delta> = deltas.iter().collect();
    let consistency = sign_consistency(&refs)
        .map_err(|err| Fault::Runtime(format!("符号统计被拒绝：{err}")))?;
    let doc = json!({
        "consistency": consistency,
        "agreement_ratio": consistency.agreement_ratio(),
    });
    emit(&args, &doc)
}

fn cmd_recompute(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let store = crate::commands::open_store(args.flag("store"))?;
    let a = Digest(args.at(0, "sidecar-a")?.to_string());
    let b = Digest(args.at(1, "sidecar-b")?.to_string());
    let result = recompute_delta(&store, &a, &b)
        .map_err(|err| Fault::Runtime(format!("从 store 重算差分失败：{err}")))?;
    emit(&args, &result)
}

fn required<'a>(args: &'a Args, name: &str) -> Result<&'a str, Fault> {
    args.flag(name).ok_or_else(|| {
        Fault::Usage(format!(
            "缺 --{name}：探索参数必须由调用方显式给出，不能用 Atlas 默认值"
        ))
    })
}

fn budget(args: &Args) -> Result<Budget, Fault> {
    let max = required(args, "budget")?
        .parse::<u64>()
        .map_err(|_| Fault::Usage("--budget 必须是非负整数".to_string()))?;
    if max == 0 {
        return Err(Fault::Usage("--budget 必须大于 0".to_string()));
    }
    match args.flag("gpu-budget") {
        Some(raw) => {
            let gpu = raw
                .parse::<u64>()
                .map_err(|_| Fault::Usage("--gpu-budget 必须是非负整数".to_string()))?;
            Ok(Budget::with_gpu(max, gpu))
        }
        None => Ok(Budget::new(max)),
    }
}