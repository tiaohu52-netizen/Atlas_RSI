//! 一次性穷尽计算：在一份捕获上批量求值**全部候选程序 × 全部任务**，零模型加载。
//!
//! 宗旨（2026-11-16）：Atlas 要「一次性、最快时间、最少加载甚至不加载地计算一切可穷尽的问题」。
//! 捕获之后数据已在手（[`RsiCapture`]），这里不再生成、不再加载任何东西：把公式库枚举出的
//! 每条程序在每道任务上真跑一次，得到完整的可解性地图。
//!
//! 两类产出：
//! - **可穷尽面**：至少有一条程序解出的任务（`solvable`），及其求解程序（`solved_by`）；
//! - **债务**：没有任何程序解出的任务（`unsolvable`）——它们是公式发现的靶子，
//!   接 [`crate::rsi::debt`] 台账由回路消除。
//!
//! `receipt` 是实测回执（耗时 / 求值数 / 零加载），不是复算量：复算核比对确定性内容
//! （可解性地图 / 计数），耗时只作「最快路径」的证据，不参与摘要相等。

use std::collections::BTreeMap;
use std::time::Instant;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::{RsiCapture, RsiError};
use crate::rsi::tasks::{atlas_programs, program_solves, RsiTask};

/// 穷尽计算报告契约 id。
pub const SCHEMA_RSI_EXHAUSTIVE: &str = "atlas.rsi_exhaustive/1";
/// Typed port for the existing RsiExhaustiveRequest payload.
pub const SCHEMA_RSI_EXHAUSTIVE_REQUEST: &str = "atlas.rsi_exhaustive_request/1";

/// 一次穷尽计算的请求：只需一份捕获。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiExhaustiveRequest {
    /// 一次捕获（train / dev / sealed 全部任务）。
    pub capture: RsiCapture,
}

/// 实测回执：最快路径与零加载的证据（不参与复算摘要相等）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExhaustiveReceipt {
    /// 批量求值挂钟耗时（毫秒）。
    pub elapsed_ms: u128,
    /// 实际求值次数（程序数 × 任务数）。
    pub evaluations: usize,
    /// 每秒求值数。
    pub evaluations_per_sec: f64,
    /// 模型加载次数（恒 0：捕获已在手）。
    pub model_loads: usize,
}

/// 一份可复算的穷尽计算报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiExhaustive {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: RsiExhaustiveRequest,
    /// 候选程序数。
    pub programs: usize,
    /// 任务总数（train + dev + sealed）。
    pub tasks_total: usize,
    /// 求值次数。
    pub evaluations: usize,
    /// 可穷尽面：至少一条程序解出的任务 id（排序）。
    pub solvable: Vec<String>,
    /// 债务：无程序可解的任务 id（排序）——公式发现的靶子。
    pub unsolvable: Vec<String>,
    /// 任务 → 解出它的程序名（排序）。
    pub solved_by: BTreeMap<String, Vec<String>>,
    /// 实测回执。
    pub receipt: ExhaustiveReceipt,
    /// 确定性内容摘要（不含 receipt）。
    pub exhaustive_digest: String,
}

/// 全部任务（train + dev + sealed），按任务 id 排序去重。
fn all_tasks(capture: &RsiCapture) -> Vec<&RsiTask> {
    let mut tasks: Vec<&RsiTask> = capture
        .train
        .tasks
        .iter()
        .chain(capture.dev.tasks.iter())
        .chain(capture.sealed.tasks.iter())
        .collect();
    tasks.sort_by(|left, right| left.id.cmp(&right.id));
    tasks.dedup_by(|left, right| left.id == right.id);
    tasks
}

/// 确定性内容摘要：把 receipt 清零后取摘要（耗时不可复算，不入摘要）。
fn deterministic_digest(report: &RsiExhaustive) -> String {
    let mut claimed = report.clone();
    claimed.receipt = ExhaustiveReceipt {
        elapsed_ms: 0,
        evaluations: 0,
        evaluations_per_sec: 0.0,
        model_loads: 0,
    };
    claimed.exhaustive_digest = String::new();
    sha256_text(&canonical(&claimed))
}

/// 一次性穷尽计算：全部程序 × 全部任务，零加载。
pub fn run_exhaustive(request: &RsiExhaustiveRequest) -> Result<RsiExhaustive, RsiError> {
    request.capture.validate()?;
    let programs = atlas_programs();
    let tasks = all_tasks(&request.capture);
    let mut solved_by: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut evaluations = 0usize;
    let start = Instant::now();
    for task in &tasks {
        let mut solvers: Vec<String> = Vec::new();
        for program in programs {
            evaluations += 1;
            if program_solves(program, task) {
                solvers.push(program.name());
            }
        }
        if !solvers.is_empty() {
            solvers.sort();
            solvers.dedup();
            solved_by.insert(task.id.clone(), solvers);
        }
    }
    let elapsed_ms = start.elapsed().as_millis();
    let mut solvable: Vec<String> = solved_by.keys().cloned().collect();
    solvable.sort();
    let unsolvable: Vec<String> = tasks
        .iter()
        .map(|task| task.id.clone())
        .filter(|id| !solved_by.contains_key(id))
        .collect();
    let tasks_total = tasks.len();
    let evaluations_per_sec = if elapsed_ms == 0 {
        evaluations as f64 * 1000.0
    } else {
        evaluations as f64 * 1000.0 / elapsed_ms as f64
    };
    let mut report = RsiExhaustive {
        schema: SCHEMA_RSI_EXHAUSTIVE.into(),
        request: request.clone(),
        programs: programs.len(),
        tasks_total,
        evaluations,
        solvable,
        unsolvable,
        solved_by,
        receipt: ExhaustiveReceipt {
            elapsed_ms,
            evaluations,
            evaluations_per_sec,
            model_loads: 0,
        },
        exhaustive_digest: String::new(),
    };
    report.exhaustive_digest = deterministic_digest(&report);
    Ok(report)
}

/// 复算报告并比对确定性内容；receipt 是实测回执，只校验求值数与零加载。
pub fn exhaustive_violations(report: &RsiExhaustive) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_RSI_EXHAUSTIVE {
        out.push(format!("契约 id 不是 {SCHEMA_RSI_EXHAUSTIVE}：{}", report.schema));
    }
    if report.evaluations != report.programs * report.tasks_total {
        out.push(format!(
            "求值数 {} 不等于程序数 {} × 任务数 {}",
            report.evaluations, report.programs, report.tasks_total
        ));
    }
    if report.receipt.model_loads != 0 {
        out.push("穷尽计算必须零模型加载".into());
    }
    if report.receipt.evaluations != report.evaluations {
        out.push("回执求值数与报告不一致".into());
    }
    let recomputed = match run_exhaustive(&report.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            out.push(format!("重算失败：{}", error.reason()));
            return out;
        }
    };
    if report.request != recomputed.request {
        out.push("内嵌请求与复算请求不一致".into());
    }
    for (label, claimed, truth) in [
        ("programs", report.programs, recomputed.programs),
        ("tasks_total", report.tasks_total, recomputed.tasks_total),
        ("evaluations", report.evaluations, recomputed.evaluations),
    ] {
        if claimed != truth {
            out.push(format!("{label} 声明 {claimed} 与复算 {truth} 不一致"));
        }
    }
    if report.solvable != recomputed.solvable {
        out.push("可穷尽面与复算不一致".into());
    }
    if report.unsolvable != recomputed.unsolvable {
        out.push("债务（无解任务）与复算不一致".into());
    }
    if report.solved_by != recomputed.solved_by {
        out.push("求解程序映射与复算不一致".into());
    }
    if report.exhaustive_digest != deterministic_digest(report) {
        out.push("确定性摘要与内容不一致".into());
    }
    out
}

#[cfg(test)]
mod tests;
