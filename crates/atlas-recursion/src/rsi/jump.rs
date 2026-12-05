//! 发现 → 跳跃 → 债务燃烧：RSI 消费公式发现成果，产生多级跳跃。
//!
//! [`discovery`] 合成出当前程序空间之外的新公式；本模块把这些公式注册进一个扩展公式库
//! （随二进制分发的源 + 发现源），于是 [`programs_from_library`] 枚举出的候选空间随之扩大。
//! 跳跃不是叙述：在同一份 held-out 封存任务面上，比较「扩展前冠军（全部随带程序）」与
//! 「扩展后冠军（全部扩展程序）」的解出覆盖——
//!
//! - `jump_delta`：解出覆盖的净增（占任务面比例）；
//! - `debt_burned`：从「算不出」变成「算得出」的任务数（任务面债务的燃烧）；
//! - `C6`：债务燃烧判据——`debt_burned > 0` 且覆盖净增为正、封存通过率严格上升、
//!   且每条发现公式都在封存集上超零模型带（Wilson 下界 > 0）。
//!
//! 整个过程零模型加载：任务面一次生成，求值走 Atlas 通用求值器。报告内嵌请求与发现报告，
//! [`jump_violations`] 重跑整条跳跃并逐字段比对——手改任何读数都会被抓出来。

use std::collections::BTreeSet;

use atlas_formula::{library, shipped_sources, Library};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::discovery::{run_discovery, RsiDiscovery, RsiDiscoveryRequest};
use crate::rsi::env::{RsiError, RsiSplitSizes};
use crate::rsi::tasks::{
    atlas_programs, generate_family_kinds, programs_from_library, score_instrument_with,
    RsiInstrument, DISCOVERY_KINDS, TASK_KINDS,
};

/// 跳跃报告契约 id。
pub const SCHEMA_RSI_JUMP: &str = "atlas.rsi_jump/1";
/// Typed port for the existing RsiJumpRequest payload.
pub const SCHEMA_RSI_JUMP_REQUEST: &str = "atlas.rsi_jump_request/1";

/// 一次跳跃实验的请求；跳跃报告只靠它复算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiJumpRequest {
    /// 跳跃任务面种子（与发现种子不同，保证 held-out）。
    pub seed: u64,
    /// 难度旋钮。
    pub difficulty: u32,
    /// dev / sealed 规模（跳跃在 sealed 面上裁决）。
    pub split: RsiSplitSizes,
    /// 公式发现种子（独立于跳跃任务面）。
    pub discovery_seed: u64,
}

impl RsiJumpRequest {
    /// 结构校验。
    pub fn validate(&self) -> Result<(), RsiError> {
        if self.difficulty > 64 {
            return Err(RsiError::Invalid(format!(
                "难度 {} 越界（允许 0..=64）",
                self.difficulty
            )));
        }
        if self.split.dev == 0 || self.split.sealed == 0 {
            return Err(RsiError::Invalid("dev / sealed 都必须非空".into()));
        }
        Ok(())
    }
}

/// C6：债务燃烧判据。三态债务在任务面上的对应物是「算不出的任务」；
/// 发现公式扩展能力空间后，这些任务被算出，债务即被燃烧。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiC6 {
    /// 是否成立。
    pub established: bool,
    /// 燃烧的任务债务数（算不出 → 算得出）。
    pub debt_burned: usize,
    /// 燃烧率 = `debt_burned / baseline_unsolvable`（无债务时为 1）。
    pub burn_rate: f64,
    /// 解出覆盖净增（占任务面比例）。
    pub jump_delta: f64,
    /// 人话见证：由上述读数派生。
    pub witness: String,
}

/// 一份可复算的跳跃报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiJump {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: RsiJumpRequest,
    /// 公式发现报告（跳跃的能力来源）。
    pub discovery: RsiDiscovery,
    /// 扩展空间相对随带空间新增的程序名（排序）。
    pub new_programs: Vec<String>,
    /// 跳跃任务面（sealed）任务总数。
    pub surface_tasks: usize,
    /// 扩展前解出的任务数。
    pub baseline_solvable: usize,
    /// 扩展前算不出的任务数（任务面债务）。
    pub baseline_unsolvable: usize,
    /// 扩展后解出的任务数。
    pub augmented_solvable: usize,
    /// 扩展后算不出的任务数。
    pub augmented_unsolvable: usize,
    /// 扩展前 sealed 通过率。
    pub sealed_before: f64,
    /// 扩展后 sealed 通过率。
    pub sealed_after: f64,
    /// 解出覆盖净增。
    pub jump_delta: f64,
    /// 燃烧的任务债务数。
    pub debt_burned: usize,
    /// C6 债务燃烧判据。
    pub c6: RsiC6,
    /// 跳跃摘要。
    pub jump_digest: String,
}

/// 把发现公式注册进扩展库：随二进制分发的源 + 发现源。
fn extended_library(discovery: &RsiDiscovery) -> Result<Library, RsiError> {
    let mut sources: Vec<String> = shipped_sources().iter().map(|s| s.to_string()).collect();
    for formula in &discovery.discovered {
        sources.push(formula.source.clone());
    }
    let refs: Vec<&str> = sources.iter().map(String::as_str).collect();
    Library::from_sources(&refs)
        .map_err(|error| RsiError::Invalid(format!("扩展公式库编译失败：{error}")))
}

/// 启用空间里全部程序的仪器（冠军 = 当前能力空间的全集）。
fn full_instrument(programs: &[crate::rsi::tasks::RsiProgram]) -> RsiInstrument {
    RsiInstrument {
        enabled: programs.iter().map(|program| program.name()).collect(),
        memorized: Default::default(),
    }
}

/// 跑一次跳跃：发现 → 扩展能力空间 → held-out 封存集裁决覆盖净增与债务燃烧。
pub fn run_jump(request: &RsiJumpRequest) -> Result<RsiJump, RsiError> {
    request.validate()?;
    let discovery = run_discovery(&RsiDiscoveryRequest {
        seed: request.discovery_seed,
        difficulty: request.difficulty,
        split: request.split,
    })?;

    // 跳跃任务面：标准种类 + 发现靶子，dev / sealed 张量名互不重叠。
    let mut kinds: Vec<&str> = TASK_KINDS.to_vec();
    kinds.extend(DISCOVERY_KINDS.iter().copied());
    let dev = generate_family_kinds(
        request.seed ^ 0x2D3E_4F50_6172_8394,
        request.difficulty,
        request.split.dev,
        &BTreeSet::new(),
        &kinds,
    );
    let sealed = generate_family_kinds(
        request.seed ^ 0x3E4F_5061_7283_94A5,
        request.difficulty,
        request.split.sealed,
        &dev.prompts(),
        &kinds,
    );
    let surface = &sealed.tasks;
    let surface_tasks = surface.len();

    let baseline_programs = atlas_programs();
    let baseline_score = score_instrument_with(
        &full_instrument(baseline_programs),
        surface,
        baseline_programs,
        library(),
    );

    let extended = extended_library(&discovery)?;
    let extended_programs = programs_from_library(&extended);
    let augmented_score = score_instrument_with(
        &full_instrument(&extended_programs),
        surface,
        &extended_programs,
        &extended,
    );

    let baseline_names: BTreeSet<String> =
        baseline_programs.iter().map(|program| program.name()).collect();
    let new_programs: Vec<String> = extended_programs
        .iter()
        .map(|program| program.name())
        .filter(|name| !baseline_names.contains(name))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let baseline_solvable = baseline_score.correct;
    let baseline_unsolvable = surface_tasks - baseline_solvable;
    let augmented_solvable = augmented_score.correct;
    let augmented_unsolvable = surface_tasks - augmented_solvable;
    let jump_delta = (augmented_solvable as f64 - baseline_solvable as f64) / surface_tasks as f64;
    let debt_burned = baseline_unsolvable.saturating_sub(augmented_unsolvable);
    let burn_rate = if baseline_unsolvable == 0 {
        1.0
    } else {
        debt_burned as f64 / baseline_unsolvable as f64
    };
    let generalizes = !discovery.discovered.is_empty()
        && discovery.discovered.iter().all(|formula| formula.wilson_low > 0.0);
    let established = debt_burned > 0
        && jump_delta > 0.0
        && augmented_score.pass_rate > baseline_score.pass_rate
        && generalizes;
    let witness = format!(
        "C6 债务燃烧：任务面 {surface_tasks} 题，扩展前算不出 {baseline_unsolvable} 题；发现 {} 条新公式、新增 {} 条程序后燃烧 {debt_burned} 题（燃烧率 {burn_rate:.4}）；sealed 通过率 {:.4} → {:.4}，覆盖净增 {jump_delta:.4}；成立={established}",
        discovery.discovered.len(),
        new_programs.len(),
        baseline_score.pass_rate,
        augmented_score.pass_rate,
    );
    let c6 = RsiC6 {
        established,
        debt_burned,
        burn_rate,
        jump_delta,
        witness,
    };
    let mut jump = RsiJump {
        schema: SCHEMA_RSI_JUMP.into(),
        request: request.clone(),
        discovery,
        new_programs,
        surface_tasks,
        baseline_solvable,
        baseline_unsolvable,
        augmented_solvable,
        augmented_unsolvable,
        sealed_before: baseline_score.pass_rate,
        sealed_after: augmented_score.pass_rate,
        jump_delta,
        debt_burned,
        c6,
        jump_digest: String::new(),
    };
    jump.jump_digest = sha256_text(&canonical(&jump));
    Ok(jump)
}

/// 复算跳跃并逐字段比对；返回所有违规项。
pub fn jump_violations(jump: &RsiJump) -> Vec<String> {
    let mut violations = Vec::new();
    if jump.schema != SCHEMA_RSI_JUMP {
        violations.push(format!("契约 id 不是 {SCHEMA_RSI_JUMP}：{}", jump.schema));
    }
    if let Err(error) = jump.request.validate() {
        violations.push(format!("内嵌请求无效：{}", error.reason()));
    }
    if jump.baseline_solvable + jump.baseline_unsolvable != jump.surface_tasks {
        violations.push("扩展前 solvable + unsolvable 不等于任务面总数".into());
    }
    if jump.augmented_solvable + jump.augmented_unsolvable != jump.surface_tasks {
        violations.push("扩展后 solvable + unsolvable 不等于任务面总数".into());
    }
    if jump.augmented_solvable < jump.baseline_solvable {
        violations.push("扩展能力空间后解出覆盖反而下降（能力必须单调增长）".into());
    }
    let recomputed = match run_jump(&jump.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("重算失败：{}", error.reason()));
            return violations;
        }
    };
    if jump.request != recomputed.request {
        violations.push("内嵌请求与复算请求不一致".into());
    }
    if jump.discovery != recomputed.discovery {
        violations.push("发现报告与复算结果不一致".into());
    }
    if jump.new_programs != recomputed.new_programs {
        violations.push("新增程序与复算结果不一致".into());
    }
    for (label, claimed, truth) in [
        ("surface_tasks", jump.surface_tasks as f64, recomputed.surface_tasks as f64),
        ("baseline_solvable", jump.baseline_solvable as f64, recomputed.baseline_solvable as f64),
        ("baseline_unsolvable", jump.baseline_unsolvable as f64, recomputed.baseline_unsolvable as f64),
        ("augmented_solvable", jump.augmented_solvable as f64, recomputed.augmented_solvable as f64),
        ("augmented_unsolvable", jump.augmented_unsolvable as f64, recomputed.augmented_unsolvable as f64),
        ("sealed_before", jump.sealed_before, recomputed.sealed_before),
        ("sealed_after", jump.sealed_after, recomputed.sealed_after),
        ("jump_delta", jump.jump_delta, recomputed.jump_delta),
        ("debt_burned", jump.debt_burned as f64, recomputed.debt_burned as f64),
    ] {
        if (claimed - truth).abs() > 1e-12 {
            violations.push(format!("{label} 声明 {claimed} 与重算 {truth} 不一致"));
        }
    }
    if jump.c6 != recomputed.c6 {
        violations.push("C6 判据与复算结果不一致".into());
    }
    let mut claimed = jump.clone();
    let digest = std::mem::take(&mut claimed.jump_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("跳跃摘要与内容不一致".into());
    }
    violations
}

#[cfg(test)]
mod tests;
