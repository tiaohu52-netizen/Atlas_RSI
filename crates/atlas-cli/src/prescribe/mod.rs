//! `atlas prescribe` —— 训练处方的十四个子命令，每个都已注册成组件 operation。
//!
//! 与 `atlas plan`（`atlas.plan/1` 执行流图）**不是同一件事**：
//! `plan` 回答「这个 spec 要跑哪些节点」；`prescribe` 回答「训练前该选什么方法、
//! 预期改变哪些档、哪些结论还测不出」。因此这里是独立子命令，不复用 `plan` 的名字。
//!
//! 各入口各自只做一件事，且都在 `atlas-assembly` 里有同名注册 operation
//! （`component compose` 可以直接拼，不再只有命令表这一条路）：
//! - `profile`：token 流 → `atlas.corpus_profile/1`
//! - `ideal`：probe + token 流 → `atlas.ideal/1`（零训练绝对/类内上限与可达性）
//! - `ideal-traj`：token 流（+ 可选 probe）→ `atlas.ideal_traj/1`
//!   （零训练可接受集合与 R0–R5 档位校准）
//! - `audit`：`atlas.traj_trace/1` + `atlas.ideal_traj/1`（+ `atlas.ideal/1`）
//!   → `atlas.audit/1`（ρ/κ/符号/分叉/饱和/分层）
//! - `screen`：probe + profile（+ 可选 calibration / projection / ideal / ideal-traj）→
//!   `atlas.training_plan/1`
//! - `calibrate`：已有实验矩阵 → `atlas.calibration/1` + LOCO 报告
//! - `verdict`：投影场（+ 可选外部算子注册）→ 逐 run × 算子的 `atlas.verdict/1`
//! - `fitness`：训练后测量 → `atlas.fitness/1`（四门 + 多测度 Pareto）
//! - `null-band`：多个匹配 null run → `atlas.null_band/1`
//! - `projection-problem`：投影问题（+ 可选外部算子注册）→ 预算约束下算子集合覆盖的
//!   `atlas.projection_solution/1`
//! - `fusion`：small/big 投影场 + CKA → `atlas.fusion.plan/1`
//!   （欠能、接桥位置、结构覆盖上限与接口函数类）
//! - `coupling`：联合骨架测量 → `atlas.coupling_solution/1`
//!   （每个 (small_layer,big_tap) 解最优线性连接算子；位置剖面是计算结果，不是候选表）
//! - `coupling-route`：耦合解 → `atlas.coupling_route/1`（把逐格点解拼成可执行的桥路）
//! - `variance`：方差臂 + 审计 → `atlas.variance_decomposition/1`
mod audit;
mod calibrate;
mod coupling;
mod fitness;
mod fusion;
mod ideal;
mod ideal_traj;
mod null_band;
mod profile;
mod projection;
mod screen;
mod variance;
mod verdict;

use std::fs;
use std::path::Path;

use atlas_digest::sha256_hex;

use atlas_prescribe::verdict::{OperatorRegistry, OperatorRegistryFile};

use crate::jsonio::{read_json, write_json};
use crate::{Args, Fault};

const USAGE: &str = "\
atlas prescribe —— 构造训练参照、比较训练结果、提出训练方案

用法：
  atlas prescribe profile --probe <probe.json> --ngram-order N [--stream <bin>]
                          [--chapters-total N] --out <profile.json>
        token 流 → atlas.corpus_profile/1；流哈希必须与 probe 一致
  atlas prescribe ideal (--probe <probe.json> | --profile <profile.json>
                          --weight-hash <hash> --declaration-hash <hash>)
                          [--stream <bin>] --ngram-order N --bootstrap-resamples N --out <ideal.json>
        用语料的 n-gram 统计构造训练前参照，并报告目标 token 的可达性。
        提供 probe 时，还用基座在训练起点的线性近似估计其函数类内的参照。
  atlas prescribe ideal-traj [--probe <probe.json> | --model-id <id>
                          --weight-hash <hash> --declaration-hash <hash>
                          --corpus-id <id> --corpus-path <path>
                          --corpus-fingerprint <hash> --tokenizer-id <id>
                          --train-chapters N --holdout-chapters N]
                          [--stream <bin>] --order N --threshold X --cap N
                          --min-separation X --bootstrap-resamples N --out <ideal_traj.json>
        按训练语料中的后继 token 构造可接受集合，保存训练前的轨迹读数。
        提供 probe 可填入 R0、R2、R5 的测量，无 probe 时这些读数记为 missing。
  atlas prescribe audit --ideal-traj <ideal_traj.json> --trace <trace.json>
                          --probe <probe.json> --bootstrap-resamples N
                          --nll-tolerance X --base-gap-tolerance X
                          [--ideal <ideal.json>] [--stream <bin>] --out <audit.json>
        对比训练检查点的测量与训练前参照。提供 --ideal 时，可用理想模型的读数归一化差距。
  atlas prescribe screen  --probe <probe.json> --profile <profile.json>
                          --target-rungs R0,R2,R5 --reachability-floor X
                          --vram-gib X --minutes X [--must-not-degrade R3,R4]
                          [--calibration <calibration.json>]
                          [--projection <solution.json>]
                          [--ideal <ideal.json>] [--ideal-traj <ideal_traj.json>]
                          --out <plan.json>
        probe + profile（+ 可选 calibration / projection）→ atlas.training_plan/1
        （可达性 → tax → headroom → 剖面 → 可辨识性；投影解作结构前置门）
  atlas prescribe calibrate --analysis <analysis.json> --probe-dir <目录>
                            --profile-dir <目录> --lambda X
                            --min-median-spearman X [--out <calibration.json>]
                            [--report <report.json>]
        用已有实验矩阵拟合先验，并做 leave-one-corpus-out 验收
  atlas prescribe verdict --field <field.json> --struct-floor X --role-floor X
                          --capacity-floor X --capacity-null-gap X
                          --path-conflict-floor X --support-floor X
                          [--profile <profile.json>] [--operator id[,id]]
                          [--registry <registry.json>] [--run <名>]
                          --out <verdicts.json>
  atlas prescribe verdict --field-dir <目录> [--operator id[,id]]
                          [--registry <registry.json>] [阈值参数] --out-dir <目录>
        投影场 → atlas.verdict/1（逐 run × 算子；不训练、不回退默认方法）
  atlas prescribe variance --set <variance_set.json> --out <variance.json>
        跨 A / 多 seed 的 between-arm 与 within-arm 方差分解；
        检验 Var_A(D_traj) > Var_A(D_model)，缺失写 null
  atlas prescribe fitness --measurement <fitness_test.json>
                          --coverage-floor X --capacity-floor X --damage-floor X
                          --generalization-floor X --train-gap-floor X
                          --identifiability-z X
                          [--arm <臂名>[,<臂名>…]] [--registry <registry.json>]
                          [--null-band <null_band.json>] [--run <名>]
                          --out <fitness.json>
  atlas prescribe fitness --dir <目录> [--arm ...] [--null-band <null_band.json>] [阈值参数] --out-dir <目录>
        训练后测量 → atlas.fitness/1（reach → 支撑保持 → 泛化 → 可辨识 → 测度内排序）
       臂名按注册表解析（id / 别名 / `+` 或 `_` 组合）；控制臂不注册别名即不进排序
  atlas prescribe null-band --measurements <a.json,b.json,...> --arm <臂名>
                          --operator <算子id> --content <随机内容口径>
                          --source <来源> --band-source <band来源>
                          --out <null_band.json>
        多个匹配 null run → atlas.null_band/1；同预算、无重复 seed、训练前冻结
  atlas prescribe projection-problem --problem <problem.json> --field <field.json>
                         [--profile <profile.json>] [--registry <registry.json>]
                         [--measurement <fitness_test.json>]
                         --path-conflict-floor X --support-floor X
                         [--run <名>] --out <solution.json>
        投影问题 → atlas.projection_solution/1（结构覆盖 → 预算集合覆盖 → Pareto → ΔΔ）
  atlas prescribe fusion --small-field <field.json> --big-field <field.json>
                         --cka <capture.json> --cka-floor X --probe-floor X
                         --path-floor X --path-veto-floor X
                         --min-tap N --budget N --top N
                         --sensitivity-floors X,X,... --out <plan.json>
        two fields + CKA → atlas.fusion.plan/1（欠能 → 桥位 → 覆盖上限 → 接口类）
  atlas prescribe coupling --problem <problem.json> [--run <名>] [--maps-out <maps.json>]
                          --out <solution.json>
        联合骨架测量 → atlas.coupling_solution/1（逐格点解 W*，谱/秩/位移/路径证书）
        --maps-out 另存 atlas.coupling_maps/1：白化基坐标里的可执行算子（需测量侧基）
  atlas prescribe coupling-route --solution <solution.json> [--keep N]
                                 [--displacement-ceiling X] [--run <名>] --out <route.json>
        逐格点解 → atlas.coupling_route/1（每层至多一个交换、monotone/independent 家族、
        k-best 替代路、注入幅度门与 unconstrained_gain 对照；一阶增益之和不是训练收益）
        逐格点解 → atlas.coupling_route/1（单遍流水线的 k-best 路 + 独立路 + 证书）

所有阈值、预算、估计参数必须显式给出，没有硬编码默认值。
退出码：0 成功 / 1 运行失败（含验收未通过） / 2 用法错
";

/// 入口。
pub fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let cmd = argv.first().ok_or_else(|| {
        Fault::Usage(
            "prescribe 缺子命令（profile/ideal/ideal-traj/audit/screen/calibrate/verdict/fitness/null-band/projection-problem/fusion/coupling/coupling-route/variance）"
                .to_string(),
        )
    })?;
    let rest = &argv[1..];
    match cmd.as_str() {
        "profile" => profile::cmd_profile(rest),
        "ideal" => ideal::cmd_ideal(rest),
        "ideal-traj" => ideal_traj::cmd_ideal_traj(rest),
        "audit" => audit::cmd_audit(rest),
        "screen" => screen::cmd_screen(rest),
        "calibrate" => calibrate::cmd_calibrate(rest),
        "verdict" => verdict::cmd_verdict(rest),
        "variance" => variance::cmd_variance(rest),
        "fitness" => fitness::cmd_fitness(rest),
        "null-band" => null_band::cmd_null_band(rest),
        "projection-problem" => projection::cmd_projection_problem(rest),
        "fusion" => fusion::cmd_fusion(rest),
        "coupling" => coupling::cmd_coupling(rest),
        "coupling-route" => coupling::cmd_route(rest),
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(Fault::Usage(format!("prescribe 未知子命令 {other:?}"))),
    }
}

/// 加载可选外部算子注册表；没有 `--registry` 时只用内建五项。
pub(super) fn load_registry(args: &Args) -> Result<(OperatorRegistry, Option<String>), Fault> {
    match args.flag("registry") {
        None => Ok((OperatorRegistry::builtin(), None)),
        Some(raw) => {
            let path = Path::new(raw);
            let file: OperatorRegistryFile = read_json(path)?;
            let registry = OperatorRegistry::with_external(&file)
                .map_err(|e| Fault::Runtime(format!("注册表 {} 无效：{e}", path.display())))?;
            Ok((registry, Some(file_receipt("registry", path)?)))
        }
    }
}

/// 单 run 名字：显式给名字优先，否则取场文件所在目录名。
pub(super) fn field_run_id(field_path: &Path, explicit: Option<&str>) -> String {
    if let Some(name) = explicit {
        return name.to_string();
    }
    field_path
        .parent()
        .and_then(Path::file_name)
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

/// run 标识：显式 `--run` 优先，否则取测量文件所在目录名。
fn run_id(path: &Path, explicit: Option<&str>) -> String {
    if let Some(name) = explicit {
        return name.to_string();
    }
    path.parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .unwrap_or("unknown")
        .to_string()
}

fn file_receipt(label: &str, path: &Path) -> Result<String, Fault> {
    let bytes =
        fs::read(path).map_err(|e| Fault::Runtime(format!("读 {} 失败：{e}", path.display())))?;
    Ok(format!(
        "sha256:{} {label}={}",
        sha256_hex(&bytes),
        path.display()
    ))
}

/// UTC 时间；不引 chrono，用 civil-from-days 直接格式化。
fn now_iso() -> String {
    stamp(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .ok()
            .map(|d| d.as_secs()),
    )
}

/// 时钟取不到时回执时间戳的显式标记：时间未知，不是 1970-01-01。
const TIME_UNKNOWN: &str = "unknown";

/// 秒 → ISO-8601 字符串；`None` 表示这一刻取不到。
fn stamp(secs: Option<u64>) -> String {
    let Some(secs) = secs else {
        return TIME_UNKNOWN.to_string();
    };
    let secs = secs as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Howard Hinnant 的 days → (year, month, day)，适用于 1970 之后。
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_without_epoch_reading_is_unknown_not_1970() {
        assert_eq!(stamp(None), "unknown");
        assert!(!stamp(None).contains("1970"));
        // 真读到 0 秒时仍然是那个真实时刻，不是未知。
        assert_eq!(stamp(Some(0)), "1970-01-01T00:00:00Z");
        assert_eq!(stamp(Some(1_700_000_000)), "2023-11-14T22:13:20Z");
    }
}
