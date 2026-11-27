//! `atlas rsi` 的实验入口。
//!
//! `run` 比较公式改动，`exhaustive` 用已有数据计算候选与任务，
//! `discovery` 生成并检验公式，`debts` 列出缺项，`report` 复算已有报告。

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use atlas_capability::{CapabilityClosureRequest, SCHEMA_CLOSURE_REQUEST};
use atlas_recursion::{
    active_params, closed_loop_violations, coevolution_violations, curriculum_violations,
    RsiObserver,
    debt_ledger_violations,
    discovery_violations, emergence_violations, exhaustive_violations, import_topology, inventory_debts, jump_violations,
    projection_violations, proposals_violations, read_gguf_index, read_safetensors_index,
    read_sharded_safetensors, run_coevolution, run_curriculum, run_discovery,
    run_emergence, run_exhaustive,
    run_jump, run_projection, run_proposals, run_rsi, run_storage, run_topology_real,
    run_topology_real_with_weights, run_topology_train, rsi_report_violations, seed_caller_roots, storage_violations, structure_from_index,
    topology_real_violations, topology_real_weight_violations, topology_train_violations,
    CoevolutionRequest, EmergenceRequest, ProjectionRequest, RsiCapture, RsiClosedLoopRequest,
    RsiCurriculumRequest, RsiDiscoveryRequest, RsiExhaustiveRequest, RsiJumpRequest,
    RsiProposalsRequest, RsiReport, RsiRequest, RsiSplitSizes, StorageRequest, TopologyRealRequest,
    TopologyTrainRequest, WeightIndex, CAPTURE_PLANTED, CAPTURE_SIM, POLICY_GREEDY,
};
use atlas_recursion::rsi::specimen_round::{
    self, feedback as specimen_round_feedback, RoundRequest as SpecimenRoundRequest,
    SpecimenRound,
};

use crate::{Args, Fault};

const USAGE: &str = "\
用法:
  atlas rsi run [<request.json>] [--seed N] [--difficulty N] [--rounds N] [--candidates N]
        [--policy greedy|random] [--sim] [--train N --dev N --sealed N] [--out <report.json>]
  atlas rsi exhaustive [<request.json>] [--seed N] [--difficulty N] [--sim] [--out <report.json>]
  atlas rsi discovery [<request.json>] [--seed N] [--difficulty N] [--dev N --sealed N] [--out <report.json>]
  atlas rsi jump [<request.json>] [--seed N] [--difficulty N] [--discovery-seed N] [--dev N --sealed N] [--out <report.json>]
  atlas rsi curriculum [<request.json>] [--seed N] [--difficulties 1,2,3] [--rounds N] [--candidates N]
        [--policy greedy|random] [--sim] [--train N --dev N --sealed N] [--out <report.json>]
  atlas rsi coevolve [<request.json>] [--seed N] [--out <report.json>]
  atlas rsi loop [<request.json>] [--seed N] [--rounds N] [--difficulty N] [--rsi-rounds N] [--candidates N]
        [--auto-lab] [--lab-op auto|specimen|paper|transformer|discover] [--lab-artifact <path>] [--promote-methods <manifest.json>]
        [--follow-up-rounds N] [--store <dir>] [--events-out <events.ndjson>] [--out <report.json>]
  atlas rsi specimen-round <request.json> [--prior <feedback.json>] [--observe <observation.json>] [--out <report.json>]
  atlas rsi emerge <request.json> [--out <report.json>]
  atlas rsi storage <request.json> [--out <report.json>]
  atlas rsi project <request.json> [--out <report.json>]
  atlas rsi debts [--available s1,s2,…] [--seed-roots] [--max-depth N] [--max-nodes N] [--out <ledger.json>]
  atlas rsi proposals [<request.json>] [--available s1,s2,…] [--max-depth N] [--max-nodes N] [--out <proposals.json>]
  atlas rsi architecture <config.json> [--source X] [--seed N] [--bytes N] [--weights <safetensors|index.json|dir>] [--top-k N] [--out <report.json>]
  atlas rsi train <config.json> [--source X] [--seed N] [--lr X] [--steps N] [--batch N]
        [--classes N] [--init-scale X] [--out <report.json>]   # 小拓扑（内存受 vocab×hidden 限）
  atlas rsi report <report.json>

run 跑完整 RSI 实验（随机基线 + 主链 + C1/C4/C5 + 元效用 + 裁判校准）。缺省从种子捕获种植模型；
--sim 改用合成 BF16 模型训练快照。exhaustive 一次性穷尽计算（零加载）；discovery 合成新公式；
jump 把发现公式注册进扩展能力空间，在 held-out 封存面裁决多级跳跃与 C6 债务燃烧；
curriculum 跑多难度阶梯（上一阶段冠军带进下一阶段，跨阶段迁移读数）；
coevolve 让虚构模型构造器与 Atlas 双向挑战，dev/sealed 与旧能力回归共同裁决；
emerge 独立跑尺度涌现实验（矩阵族 × 统计目标 × cal/dev/sealed，可带长宽比二阶扫描），不连带存储/共进化；
storage 独立跑复合压缩实验（显式张量 × 候选计划，含低秩 SVD），真实字节载荷与重构误差，不连带涌现/共进化；
project 在动作多重集与终止动作不变的契约内做对称 MH 投影，并执行 bigram SFT；
debts 从活体 catalog 盘点三态债务台账；proposals 把全 catalog 闭包债务排成 improver 可消费的
有序补救提案（工程债先于事实债、高杠杆先做，authority=proposal 动作半环断开）；
architecture 取真实架构拓扑填虚构种植参数（结构读数闭式精确 + 构造真值 + 拓扑真实证书，loss 无关）；
train 在真实拓扑 FFN 栈上跑手写 BF16 反传测逐层梯度动力学（有限差分独立校验，loss 无关，小拓扑）。
每个产物落盘前过复算自检，不过即拒绝。";

/// 子命令入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "run" => run_command(&argv[1..]),
        "exhaustive" => exhaustive_command(&argv[1..]),
        "discovery" => discovery_command(&argv[1..]),
        "jump" => jump_command(&argv[1..]),
        "curriculum" => curriculum_command(&argv[1..]),
        "coevolve" => coevolve_command(&argv[1..]),
        "loop" => loop_command(&argv[1..]),
        "specimen-round" => specimen_round_command(&argv[1..]),
        "emerge" => emerge_command(&argv[1..]),
        "storage" => storage_command(&argv[1..]),
        "project" => project_command(&argv[1..]),
        "debts" => debts_command(&argv[1..]),
        "proposals" => proposals_command(&argv[1..]),
        "architecture" => architecture_command(&argv[1..]),
        "train" => train_command(&argv[1..]),
        "report" => report_command(&argv[1..]),
        other => Err(Fault::Usage(format!("未知 rsi 子命令 `{other}`\n{USAGE}"))),
    }
}

fn opt_number<T: std::str::FromStr>(args: &Args, name: &str, default: T) -> T {
    args.flag(name).and_then(|value| value.parse().ok()).unwrap_or(default)
}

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

fn run_command(argv: &[String]) -> Result<(), Fault> {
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

fn exhaustive_command(argv: &[String]) -> Result<(), Fault> {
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

fn discovery_command(argv: &[String]) -> Result<(), Fault> {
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

fn jump_command(argv: &[String]) -> Result<(), Fault> {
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

fn curriculum_command(argv: &[String]) -> Result<(), Fault> {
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

/// 从当前组件目录 构造能力闭包请求（debts / proposals 共用同一操作面）。
fn closure_from(args: &Args) -> Result<CapabilityClosureRequest, Fault> {
    let (catalog, _approved) = crate::catalog::discover()?;
    let operations = crate::capability::operation_specs(&catalog)?;
    let available: Vec<String> = args
        .flag("available")
        .map(|list| {
            list.split(',')
                .map(|item| item.trim().to_string())
                .filter(|item| !item.is_empty())
                .collect()
        })
        .unwrap_or_default();
    Ok(CapabilityClosureRequest {
        schema: SCHEMA_CLOSURE_REQUEST.into(),
        available,
        operations,
        max_depth: opt_number(args, "max-depth", 64),
        max_nodes: opt_number(args, "max-nodes", 4096),
    })
}

fn proposals_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiProposalsRequest, _>(Path::new(path))?
    } else {
        RsiProposalsRequest {
            closure: closure_from(&args)?,
        }
    };
    let report = run_proposals(&request);
    let violations = proposals_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "排序提案复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    let first = report.proposals.first();
    eprintln!(
        "rsi proposals: {} 条排序提案（动作分布 {:?}）；首提案 `{}` → `{}`（authority=proposal）",
        report.proposals.len(),
        report.counts_by_remedy,
        first.map(|p| p.target_schema.as_str()).unwrap_or("<无>"),
        first.map(|p| p.remedy_action.as_str()).unwrap_or("<无>"),
    );
    Ok(())
}

fn debts_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["seed-roots"])?;
    let mut request = closure_from(&args)?;
    if args.switch("seed-roots") {
        seed_caller_roots(&mut request);
    }
    let ledger = inventory_debts(&request);
    let violations = debt_ledger_violations(&ledger);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "债务台账复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &ledger)?;
    eprintln!(
        "rsi debts: 工单 {}（事实债 {} / 工程债 {} / 参照债 {}）；调用入口 {}；燃烧率 {:.4}；当前可穷尽可达 {}",
        ledger.counts.total,
        ledger.counts.missing,
        ledger.counts.needs_backend,
        ledger.counts.undetermined,
        ledger.entry_ports,
        ledger.burn.burn_rate,
        ledger.counts.reachable,
    );
    Ok(())
}

fn architecture_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    // 纯结构模式：只给 --weights（无 config）→ 直接按真实张量形状输出结构，零 config 依赖。
    if args.positional.is_empty() {
        let weights = args.flag("weights").ok_or_else(|| {
            Fault::Usage("architecture 需要 <config.json>，或 --weights <模型文件/目录> 走纯结构模式".into())
        })?;
        let index = read_weight_index(Path::new(weights))?;
        let structure = structure_from_index(&index);
        let top_k = opt_number(&args, "top-k", 0) as i64;
        let active = active_params(&structure, top_k);
        crate::jsonio::emit(&args, &structure)?;
        eprintln!(
            "rsi architecture (structure-only): {} 层，{} 张量，n_params={}，active_params={}（top-k {}），is_moe={}，n_experts={}，{} 种层型",
            structure.n_layers, index.tensors.len(), structure.n_params, active, top_k,
            structure.is_moe, structure.n_experts, structure.layer_kinds.len(),
        );
        let roles = atlas_recursion::params_by_role(&structure);
        let mut ranked: Vec<(&String, &i64)> = roles.iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(a.1));
        let breakdown = ranked.iter().take(8).map(|(r, p)| format!("{r}={p}")).collect::<Vec<_>>().join("，");
        eprintln!("  按角色分解（top8）：{breakdown}");
        return Ok(());
    }
    let path = args.positional.first().ok_or_else(|| {
        Fault::Usage("architecture 需要 <config.json>（HF 风格架构 config，只读元数据）".into())
    })?;
    let config: serde_json::Value = crate::jsonio::read_json(Path::new(path))?;
    let map = config
        .as_object()
        .ok_or_else(|| Fault::Usage("config.json 必须是 JSON 对象".into()))?
        .clone();
    let request = TopologyRealRequest {
        source: args.flag("source").unwrap_or(path).to_string(),
        config: map,
        seed: opt_number(&args, "seed", 7),
        bytes_per_element: opt_number(&args, "bytes", 2),
    };
    let (report, violations) = match args.flag("weights") {
        Some(weights_path) => {
            let index = read_weight_index(Path::new(weights_path))?;
            let top_k = opt_number(&args, "top-k", 0) as i64;
            let report = run_topology_real_with_weights(&request, &index.tensors, top_k)
                .map_err(|error| Fault::Runtime(format!("形状驱动拓扑失败：{}", error.reason())))?;
            let violations = topology_real_weight_violations(&report, &index.tensors, top_k);
            (report, violations)
        }
        None => {
            let report = run_topology_real(&request)
                .map_err(|error| Fault::Runtime(format!("拓扑真实构造失败：{}", error.reason())))?;
            let violations = topology_real_violations(&report);
            (report, violations)
        }
    };
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "拓扑真实复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    let first = &report.architecture.blocks[0];
    eprintln!(
        "rsi architecture: {} 层 hidden={} heads={}/kv={}；{} 条结构读数；种植 {} 张量；证书 params_mode={} loss_relevance={}",
        report.architecture.blocks.len(),
        first.d_model,
        first.heads,
        first.kv_heads.unwrap_or(first.heads),
        report.readouts.len(),
        report.planted_weights.len(),
        report.certificate.params_mode,
        report.certificate.loss_relevance,
    );
    Ok(())
}

/// 读模型真实结构（张量名→形状，无载荷）：.safetensors / .index.json / 含分片的目录。
/// 目录形态：有 `model.safetensors.index.json` 走分片；否则读其下 `model.safetensors`。
fn read_weight_index(path: &Path) -> Result<WeightIndex, Fault> {
    let name = path.to_string_lossy();
    let index = if name.ends_with(".gguf") {
        read_gguf_index(path)
    } else if path.is_dir() {
        if path.join("model.safetensors.index.json").exists() {
            read_sharded_safetensors(path)
        } else {
            read_safetensors_index(path.join("model.safetensors"))
        }
    } else if name.ends_with(".index.json") {
        read_sharded_safetensors(path)
    } else {
        read_safetensors_index(path)
    };
    index.map_err(|e| Fault::Runtime(format!("读取模型结构失败：{e}")))
}

fn train_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args.positional.first().ok_or_else(|| {
        Fault::Usage("train 需要 <config.json>（HF 风格架构 config；小拓扑，内存受 vocab×hidden 限）".into())
    })?;
    let config: serde_json::Value = crate::jsonio::read_json(Path::new(path))?;
    let map = config
        .as_object()
        .ok_or_else(|| Fault::Usage("config.json 必须是 JSON 对象".into()))?
        .clone();
    let (architecture, _meta) = import_topology(&map, opt_number(&args, "bytes", 2))
        .map_err(|error| Fault::Runtime(format!("拓扑导入失败：{}", error.reason())))?;
    let request = TopologyTrainRequest {
        source: args.flag("source").unwrap_or(path).to_string(),
        architecture,
        seed: opt_number(&args, "seed", 7),
        learning_rate: opt_number(&args, "lr", 0.5),
        steps: opt_number(&args, "steps", 2),
        batch: opt_number(&args, "batch", 4),
        classes: opt_number(&args, "classes", 8),
        init_scale: opt_number(&args, "init-scale", 0.1),
    };
    let report = run_topology_train(&request)
        .map_err(|error| Fault::Runtime(format!("训练动力学测量失败：{}", error.reason())))?;
    let violations = topology_train_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "训练动力学复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi train: {} 层 hidden={} inter={}；loss {:.4} → {:.4}（loss 无关，测梯度结构）；逐层梯度范数 {:?}",
        report.layers,
        report.hidden,
        report.intermediate,
        report.initial_loss,
        report.final_loss,
        report.dynamics.iter().map(|d| d.grad_norm).collect::<Vec<_>>(),
    );
    Ok(())
}

fn coevolve_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<CoevolutionRequest, _>(Path::new(path))?
    } else {
        CoevolutionRequest::standard(opt_number(&args, "seed", 7u64))
    };
    let report = run_coevolution(&request)
        .map_err(|error| Fault::Runtime(format!("共进化失败：{}", error.reason())))?;
    let violations = coevolution_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "共进化复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi coevolve: 有效挑战 {}；Atlas 接受改进 {}；开放缺口 {}；构造投影接受 {}/{}；Atlas 投影接受 {}/{}",
        report.accepted_challenges,
        report.accepted_atlas_improvements,
        report.open_atlas_gaps,
        report.constructor_projection.accepted_transitions,
        report.constructor_projection.attempted_transitions,
        report.atlas_projection.accepted_transitions,
        report.atlas_projection.attempted_transitions,
    );
    Ok(())
}

fn emerge_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args.positional.first().ok_or_else(|| {
        Fault::Usage("emerge 需要 <request.json>（显式声明矩阵族/尺度/目标/扫描）".into())
    })?;
    let request: EmergenceRequest = crate::jsonio::read_json(Path::new(path))?;
    let report = run_emergence(&request)
        .map_err(|error| Fault::Runtime(format!("涌现实验失败：{}", error.reason())))?;
    let violations = emergence_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "涌现复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    let accepted = report
        .conclusions
        .iter()
        .filter(|item| item.status == "accepted_held_out_scaling")
        .count();
    eprintln!(
        "rsi emerge: {} 族 × {} 目标，观测 {}；sealed 接受公式 {}/{}；二阶律 {}；扫描 {}",
        report.request.families.len(),
        report.request.targets.len(),
        report.observations.len(),
        accepted,
        report.conclusions.len(),
        report.exponent_meta_laws.len(),
        report.aspect_scans.len(),
    );
    Ok(())
}

fn storage_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args.positional.first().ok_or_else(|| {
        Fault::Usage("storage 需要 <request.json>（显式张量 + 候选压缩计划）".into())
    })?;
    let request: StorageRequest = crate::jsonio::read_json(Path::new(path))?;
    let report = run_storage(&request)
        .map_err(|error| Fault::Runtime(format!("复合压缩失败：{}", error.reason())))?;
    let violations = storage_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "压缩复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    let measurements: usize = report.tensors.iter().map(|t| t.measurements.len()).sum();
    eprintln!(
        "rsi storage: {} 张量 × 计划，实测 {} 条；digest {}",
        report.tensors.len(),
        measurements,
        report.storage_digest,
    );
    Ok(())
}

fn project_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage("project 需要 <request.json>".into()))?;
    let request: ProjectionRequest = crate::jsonio::read_json(Path::new(path))?;
    let report = run_projection(&request)
        .map_err(|error| Fault::Runtime(format!("轨迹投影失败：{}", error.reason())))?;
    let violations = projection_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "轨迹投影复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi project: base LL {:.6} → projected {:.6}；SFT 后 {:.6}；MH 接受 {}/{}",
        report.expert_base_log_likelihood,
        report.projected_base_log_likelihood,
        report.projected_trained_log_likelihood,
        report.accepted_transitions,
        report.attempted_transitions,
    );
    Ok(())
}

fn report_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage("report 需要 <report.json>".into()))?;
    let report: RsiReport = crate::jsonio::read_json(Path::new(path))?;
    let violations = rsi_report_violations(&report);
    let summary = serde_json::json!({
        "ok": violations.is_empty(),
        "violations": violations,
        "c1": report.c1.established,
        "c4": report.c4.established,
        "c5": report.c5.compounded,
        "main_sealed": report.main.sealed_best,
    });
    crate::jsonio::emit(&args, &summary)?;
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "报告复算自检失败：{}",
            violations.join("；")
        )));
    }
    eprintln!("rsi report: 复算自检通过（主链 {} 轮）", report.main.rounds.len());
    Ok(())
}

fn loop_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["auto-lab"])?;
    let lab_artifact = args.flag("lab-artifact").map(str::to_string);
    let lab_op = args.flag("lab-op").unwrap_or("auto").to_string();
    if !matches!(
        lab_op.as_str(),
        "auto" | "specimen" | "paper" | "transformer" | "discover"
    ) {
        return Err(Fault::Usage(format!(
            "--lab-op 必须是 auto|specimen|paper|transformer|discover，收到 `{lab_op}`"
        )));
    }
    let auto_lab = args.switch("auto-lab") || lab_artifact.is_some() || args.flag("lab-op").is_some();
    let store_path = args.flag("store").map(Path::new);
    let follow_up_rounds: u32 = opt_number(&args, "follow-up-rounds", 0u32);
    let promote_methods_path = args.flag("promote-methods").map(Path::new);

    let mut request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiClosedLoopRequest, _>(Path::new(path))?
    } else {
        let mut req = RsiClosedLoopRequest::standard(
            opt_number(&args, "seed", 7u64),
            opt_number(&args, "rounds", 2u32),
            closure_from(&args)?,
        );
        if args.flag("difficulty").is_some() {
            req.difficulty = opt_number(&args, "difficulty", 2u32);
        }
        if args.flag("rsi-rounds").is_some() {
            req.rsi_rounds = opt_number(&args, "rsi-rounds", 2u32);
        }
        if args.flag("candidates").is_some() {
            req.candidates_per_round = opt_number(&args, "candidates", 4u32);
        }
        req
    };
    if auto_lab {
        request.auto_dispatch_lab = true;
    }

    let lab_dispatcher = if request.auto_dispatch_lab {
        Some(build_loop_lab_dispatcher(store_path, lab_artifact, lab_op))
    } else {
        None
    };

    let event_observer = Arc::new(atlas_recursion::rsi::EventLogObserver::default());
    let observers: Vec<Arc<dyn RsiObserver>> = vec![event_observer.clone()];
    let mut report = atlas_recursion::run_closed_loop_with_lab(
        &request,
        &observers,
        lab_dispatcher.as_ref(),
    )
    .map_err(|error| Fault::Runtime(format!("闭环 RSI 失败：{}", error.reason())))?;

    let mut collected_events: Vec<serde_json::Value> = event_observer
        .events()
        .into_iter()
        .map(serde_json::to_value)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| Fault::Runtime(format!("序列化 RSI 事件失败：{error}")))?;
    let mut all_discovered = report.discovered_formulas();

    let violations = closed_loop_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "闭环 RSI 复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }

    if follow_up_rounds > 0 {
        let mut deduper = atlas_recursion::rsi::RsiTriggerDeduper::default();
        let mut current_req = request.clone();
        for cycle in 1..=follow_up_rounds {
            let events = event_observer.events();
            let Some(completed) = events
                .iter()
                .rev()
                .find(|ev| ev.kind == atlas_recursion::rsi::RsiEventKind::LoopCompleted)
            else {
                break;
            };
            let reason = format!("follow_up_cycle:{cycle}:debts={}", report.catalog_debts_final);
            let next_seed = current_req.seed.wrapping_add(cycle as u64);
            let mut next_req = current_req.clone();
            next_req.seed = next_seed;
            next_req.initial_model = report.final_model.clone();
            for artifact in &report.lab_artifacts {
                if !next_req
                    .lab_artifacts
                    .iter()
                    .any(|existing| existing.digest == artifact.digest && existing.id == artifact.id)
                {
                    next_req.lab_artifacts.push(artifact.clone());
                }
                if !next_req.closure.available.contains(&artifact.schema) {
                    next_req.closure.available.push(artifact.schema.clone());
                }
            }
            next_req.closure.available.sort();
            next_req.closure.available.dedup();

            let req_digest = format!(
                "{}",
                atlas_digest::sha256_prefixed(
                    serde_json::to_vec(&next_req)
                        .map_err(|e| Fault::Runtime(e.to_string()))?
                        .as_slice()
                )
            );
            let Some(trigger) = deduper
                .propose_once(completed, "autonomous_continuation", reason, req_digest)
                .map_err(|e| Fault::Runtime(e.reason().to_string()))?
            else {
                break;
            };
            collected_events.push(
                serde_json::to_value(&trigger)
                    .map_err(|error| Fault::Runtime(format!("序列化触发提案失败：{error}")))?,
            );

            let cycle_observer = Arc::new(atlas_recursion::rsi::EventLogObserver::default());
            let cycle_observers: Vec<Arc<dyn RsiObserver>> = vec![cycle_observer.clone()];
            let next_report = atlas_recursion::run_closed_loop_with_lab(
                &next_req,
                &cycle_observers,
                lab_dispatcher.as_ref(),
            )
            .map_err(|error| Fault::Runtime(format!("续跑闭环 RSI 失败：{}", error.reason())))?;
            let next_violations = closed_loop_violations(&next_report);
            if !next_violations.is_empty() {
                return Err(Fault::Runtime(format!(
                    "续跑闭环 RSI 复算自检失败：{}",
                    next_violations.join("；")
                )));
            }
            for ev in cycle_observer.events() {
                collected_events.push(
                    serde_json::to_value(ev)
                        .map_err(|error| Fault::Runtime(format!("序列化续跑事件失败：{error}")))?,
                );
            }
            for f in next_report.discovered_formulas() {
                if !all_discovered.iter().any(|seen| seen.name == f.name) {
                    all_discovered.push(f);
                }
            }
            current_req = next_req;
            report = next_report;
        }
    }

    if let Some(path) = promote_methods_path {
        let borrowed: Vec<(&str, &str, &str)> = all_discovered
            .iter()
            .map(|f| {
                (
                    f.name.as_str(),
                    f.source.as_str(),
                    f.solves_kinds.first().map(String::as_str).unwrap_or(f.name.as_str()),
                )
            })
            .collect();
        let manifest = atlas_assembly::math_methods::discovered_formulas_manifest(&borrowed)
            .map_err(Fault::Runtime)?;
        crate::jsonio::write_json(path, &manifest)?;
    }

    if let Some(path) = args.flag("events-out") {
        let file = File::create(path)
            .map_err(|error| Fault::Runtime(format!("创建 RSI 事件文件失败：{error}")))?;
        let mut writer = BufWriter::new(file);
        for event in &collected_events {
            serde_json::to_writer(&mut writer, event)
                .map_err(|error| Fault::Runtime(format!("序列化 RSI 事件失败：{error}")))?;
            writer
                .write_all(b"\n")
                .map_err(|error| Fault::Runtime(format!("写入 RSI 事件失败：{error}")))?;
        }
        writer
            .flush()
            .map_err(|error| Fault::Runtime(format!("刷新 RSI 事件文件失败：{error}")))?;
    }

    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi loop: {} 轮闭环，初始目录债务 {}（入口 {}，结束 {}）；有效虚构挑战 {}，Atlas 采纳改进 {}，C6 燃烧任务 {}，认识论分层 {}，实验工件 {}（authority={}）",
        report.rounds.len(),
        report.initial_catalog_debt_tickets,
        report.catalog_entry_ports,
        report.catalog_debts_final,
        report.total_accepted_challenges,
        report.total_accepted_atlas_improvements,
        report.total_debt_burned,
        report.latest_epistemic_level,
        report.lab_artifacts.len(),
        report.authority,
    );
    Ok(())
}

fn run_and_check_lab_call(
    executor: &atlas_assembly::SharedWorkerExecutor,
    call: &atlas_assembly::WorkerCall,
    default_kind: &str,
    ref_id: String,
    fallback_precision: &str,
) -> Result<atlas_capability::ArtifactRef, String> {
    let typed = executor(call)?;
    let report = atlas_check::check_artifact_auto(&typed.value);
    if !report.ok {
        let failed: Vec<String> = report
            .checks
            .iter()
            .filter(|c| !c.ok)
            .map(|c| format!("{}: {}", c.name, c.details.join("; ")))
            .collect();
        return Err(format!("实验室输出未通过 atlas check：{}", failed.join(" | ")));
    }
    if let Some(raw_ref) = typed.value.get("artifact_ref") {
        serde_json::from_value::<atlas_capability::ArtifactRef>(raw_ref.clone())
            .map_err(|e| format!("解析实验室 artifact_ref 失败：{e}"))
    } else {
        let bytes = serde_json::to_vec(&typed.value).map_err(|e| e.to_string())?;
        Ok(atlas_capability::ArtifactRef {
            schema: typed.schema.clone(),
            kind: default_kind.into(),
            level: "L2".into(),
            precision: typed
                .value
                .get("precision")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .or_else(|| Some(fallback_precision.to_string())),
            digest: atlas_digest::sha256_prefixed(&bytes),
            id: ref_id,
        })
    }
}

fn json_worker_call(op: &str, payload: serde_json::Value, output_schema: &str) -> atlas_assembly::WorkerCall {
    atlas_assembly::WorkerCall {
        op: op.into(),
        inputs: std::collections::BTreeMap::from([(
            "request".into(),
            atlas_assembly::TypedValue {
                schema: atlas_assembly::SCHEMA_VALUE_JSON.into(),
                value: payload,
            },
        )]),
        output_schema: output_schema.into(),
    }
}

fn build_loop_lab_dispatcher(
    store_path: Option<&Path>,
    lab_artifact: Option<String>,
    lab_op: String,
) -> atlas_recursion::LabDispatcher {
    let executor = crate::worker::lazy_shared_executor(store_path, None);
    let persist = store_path.is_some();
    let paper_rotation = [
        "G1.1", "G1.2", "G2.1", "G2.2", "G3.1", "G3.2a", "G3.2b", "G3.3", "G3.4",
        "G4.1", "G4.2", "G4.3a", "G4.3b", "G4.4", "G5.1", "G5.2", "G5.3", "G5.4",
        "G5.5", "G5.6", "G6.1", "G6.2", "G6.3", "G6.4", "G6.5",
    ];
    let transformer_rotation = ["rollout", "hybrid_certify", "moe_route", "lifecycle", "zipf_probe"];
    Arc::new(move |dispatch| {
        if let Some(ref artifact_path) = lab_artifact {
            let call = json_worker_call(
                "continuous_equivalence",
                serde_json::json!({
                    "action": "capture_forward",
                    "artifact_path": artifact_path,
                    "tokens": [0, 1, 2, 3],
                    "shadow": ["1/3", "1/7", "5/11", "2/5"],
                    "persist_to_store": persist,
                }),
                "atlas.continuous_equivalence_report/1",
            );
            return Ok(vec![run_and_check_lab_call(
                &executor,
                &call,
                "continuous_equivalence_report",
                format!("lab:r{}:{}", dispatch.round, dispatch.seed),
                &dispatch.epistemic_level,
            )?]);
        }

        let effective_op = if lab_op == "auto" {
            match dispatch.round % 4 {
                0 => "paper",
                1 => "specimen",
                2 => "transformer",
                _ => "discover",
            }
        } else {
            lab_op.as_str()
        };

        if effective_op == "discover" {
            // Autonomous hypothesis -> divergence/refutation -> native parity double check
            let eps = if dispatch.round % 2 == 0 { 1e-5 } else { 0.45 };
            let t_call = json_worker_call(
                "specimen_transformer",
                serde_json::json!({
                    "action": "hybrid_certify",
                    "prompt_tokens": [1, 2, 4],
                    "eps": eps,
                    "steps": 2,
                    "seed": dispatch.seed.saturating_add(u64::from(dispatch.round)),
                    "persist_to_store": persist,
                }),
                "atlas.specimen_operator_report/1",
            );
            let p_call = json_worker_call(
                "paper_gauntlet",
                serde_json::json!({
                    "action": "native_parity",
                    "persist_to_store": persist,
                }),
                "atlas.specimen_operator_report/1",
            );
            let ref_t = run_and_check_lab_call(
                &executor,
                &t_call,
                "specimen_operator_report",
                format!("lab:discover-hybrid:r{}:{}", dispatch.round, dispatch.seed),
                &dispatch.epistemic_level,
            )?;
            let ref_p = run_and_check_lab_call(
                &executor,
                &p_call,
                "specimen_operator_report",
                format!("lab:discover-parity:r{}:{}", dispatch.round, dispatch.seed),
                "P0",
            )?;
            return Ok(vec![ref_t, ref_p]);
        }

        if effective_op == "transformer" {
            let mode = transformer_rotation[(dispatch.round as usize) % transformer_rotation.len()];
            let payload = match mode {
                "rollout" => serde_json::json!({
                    "action": "rollout",
                    "prompt_tokens": [1, 3, 5],
                    "steps": 3,
                    "persist_to_store": persist,
                }),
                "hybrid_certify" => serde_json::json!({
                    "action": "hybrid_certify",
                    "prompt_tokens": [1, 2, 4],
                    "eps": 1e-5,
                    "steps": 2,
                    "persist_to_store": persist,
                }),
                _ => serde_json::json!({
                    "action": mode,
                    "persist_to_store": persist,
                }),
            };
            let call = json_worker_call(
                "specimen_transformer",
                payload,
                "atlas.specimen_operator_report/1",
            );
            return Ok(vec![run_and_check_lab_call(
                &executor,
                &call,
                "specimen_operator_report",
                format!("lab:transformer-{mode}:r{}:{}", dispatch.round, dispatch.seed),
                &dispatch.epistemic_level,
            )?]);
        }

        if effective_op == "paper" {
            let paper_id = paper_rotation[(dispatch.round as usize) % paper_rotation.len()];
            let call = json_worker_call(
                "paper_gauntlet",
                serde_json::json!({
                    "action": "run_paper",
                    "paper_id": paper_id,
                    "persist_to_store": persist,
                }),
                "atlas.specimen_operator_report/1",
            );
            return Ok(vec![run_and_check_lab_call(
                &executor,
                &call,
                "specimen_operator_report",
                format!("lab:r{}:{}", dispatch.round, dispatch.seed),
                &dispatch.epistemic_level,
            )?]);
        }

        let base = serde_json::json!({
            "format": "atlas-multilinear-specimen-v1",
            "axes": ["x", "y"],
            "terms": [
                {"axes": [], "coefficient": [2]},
                {"axes": ["x"], "coefficient": [1]},
                {"axes": ["y"], "coefficient": [3]},
                {"axes": ["x", "y"], "coefficient": [5]},
            ],
            "readout": {"leaves": []},
            "reference": {"active": []},
        });
        let call = json_worker_call(
            "specimen_operator",
            serde_json::json!({
                "source": base,
                "surrogate": base,
                "domain": [[], ["x"]],
                "operators": {"id": [{"probe": {"mask": [], "output": 0}}]},
                "steps": ["id"],
                "persist_to_store": persist,
            }),
            "atlas.specimen_operator_report/1",
        );
        Ok(vec![run_and_check_lab_call(
            &executor,
            &call,
            "specimen_operator_report",
            format!("lab:r{}:{}", dispatch.round, dispatch.seed),
            &dispatch.epistemic_level,
        )?])
    })
}

fn specimen_round_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage("specimen-round 需要 <request.json>".into()))?;
    if let Some(obs_path) = args.flag("observe") {
        let proposal: SpecimenRound = crate::jsonio::read_json(Path::new(path))?;
        let observation: specimen_round_feedback::RoundObservation =
            crate::jsonio::read_json(Path::new(obs_path))?;
        let fb = specimen_round_feedback::observe(&proposal, &observation)
            .map_err(|error| Fault::Runtime(format!("specimen-round 观测反馈失败：{error}")))?;
        let violations = specimen_round_feedback::violations(&fb);
        if !violations.is_empty() {
            return Err(Fault::Runtime(format!(
                "specimen-round 反馈复算自检失败：{}",
                violations.join("；")
            )));
        }
        crate::jsonio::emit(&args, &fb)?;
        eprintln!(
            "rsi specimen-round observe: counterexample_certified={} needs={} next_instrument={:?}",
            fb.value.counterexample_certified,
            fb.value.needs.len(),
            fb.value.next_instrument,
        );
        return Ok(());
    }
    let request: SpecimenRoundRequest = crate::jsonio::read_json(Path::new(path))?;
    let prior: Option<specimen_round_feedback::RoundFeedback> = args
        .flag("prior")
        .map(|p| crate::jsonio::read_json(Path::new(p)))
        .transpose()?;
    let round = specimen_round::propose(&request, prior.as_ref())
        .map_err(|error| Fault::Runtime(format!("specimen-round 提案失败：{error}")))?;
    let violations = specimen_round::violations(&round);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "specimen-round 复算自检失败：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &round)?;
    eprintln!(
        "rsi specimen-round propose: round={} instrument={:?} challenge={:?}",
        round.request.frame.round, round.value.instrument, round.value.challenge
    );
    Ok(())
}