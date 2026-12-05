//! `atlas rsi` 的实验入口。
//!
//! `run` 比较公式改动，`exhaustive` 用已有数据计算候选与任务，
//! `discovery` 生成并检验公式，`debts` 列出缺项，`report` 复算已有报告。
//!
//! 根只留子命令入口与共用的选项解析；每族子命令各自成文件。

mod architecture;
mod cooperation;
mod cycle;
mod lab;
mod specimen_round;
mod storage;
mod study;

use architecture::{architecture_command, coevolve_command, emerge_command, train_command};
use cooperation::{debts_command, proposals_command};
use cycle::loop_command;
use storage::{project_command, report_command, storage_command};
use study::{curriculum_command, discovery_command, exhaustive_command, jump_command, run_command};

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
  atlas rsi specimen-round <request.json> [--prior <feedback.json>] [--certificate <证书.json>]
        [--observe <observation.json>] [--out <report.json>]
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
specimen-round 提议一个标本回合；--certificate 给它带上 F3 仪器证书（判据是 Rust 侧的
InstrumentCertificate::violations，与 Python 侧同一套规则）。没有证书的回合，效果主张就没有
仪器背书——观测端会照实说它没有证书，不会默认补一张；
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
        "specimen-round" => specimen_round::run(&argv[1..]),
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
