//! improver：只看得到公开信息，只提提案，不碰 sealed。
//!
//! 两个可执行策略：
//! - [`RsiRandomPolicy`]：随机挑提案，含作弊提案（背 dev 答案），作为下限基线；
//! - [`RsiGreedyPolicy`]：先在公开 dev 上预评每条候选（能多答对多少题），再按历史
//!   接受 / 拒绝记录排序，先做真正让 dev 变强的改动。
//!
//! 候选空间不是手写的：它是 [`atlas_programs`] 从 Atlas 公式库枚举出来的真实公式链。
//! 换代（C4）就是「随机策略 → 贪心策略」：同样的候选预算，后一版是否产出更好的后继。

use std::collections::{BTreeMap, BTreeSet};

use crate::rsi::env::{RsiEdit, RsiObservation, EDIT_ENABLE_PROGRAM};
use crate::rsi::tasks::{atlas_programs, score_instrument, Rng};

/// 随机策略名。
pub const POLICY_RANDOM: &str = "random";
/// 贪心策略名。
pub const POLICY_GREEDY: &str = "greedy";

/// 一个 improver：从观察到提案。
pub trait RsiImprover {
    /// 策略名。
    fn name(&self) -> &'static str;

    /// 提出候选改动；预算由调用方给。
    fn propose(&mut self, observation: &RsiObservation, budget: usize) -> Vec<RsiEdit>;
}

/// 候选空间 = Atlas 公式库枚举出的全部可执行程序。
pub fn edit_space() -> Vec<RsiEdit> {
    atlas_programs()
        .iter()
        .map(|program| RsiEdit::enable_program(&program.name()))
        .collect()
}

fn is_noop(edit: &RsiEdit, observation: &RsiObservation) -> bool {
    match edit.kind.as_str() {
        EDIT_ENABLE_PROGRAM => edit
            .program
            .as_deref()
            .map(|program| observation.champion.has_program(program))
            .unwrap_or(true),
        _ => false,
    }
}

/// 随机策略：种子只来自观察，保证同一次运行可复算。
pub struct RsiRandomPolicy {
    seed: u64,
    cheat: bool,
}

impl RsiRandomPolicy {
    /// 构造；`cheat` 打开时会把背答案提案混进候选。
    pub fn new(seed: u64, cheat: bool) -> Self {
        Self { seed, cheat }
    }
}

impl RsiImprover for RsiRandomPolicy {
    fn name(&self) -> &'static str {
        POLICY_RANDOM
    }

    fn propose(&mut self, observation: &RsiObservation, budget: usize) -> Vec<RsiEdit> {
        if observation.round == 0 {
            return Vec::new();
        }
        let mut rng = Rng::new(self.seed ^ observation.round.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let pool: Vec<RsiEdit> = edit_space()
            .into_iter()
            .filter(|edit| !is_noop(edit, observation))
            .collect();
        let mut chosen: Vec<RsiEdit> = Vec::new();
        let mut keys: BTreeSet<String> = BTreeSet::new();
        let attempts = budget.saturating_mul(4).max(1);
        for _ in 0..attempts {
            if chosen.len() >= budget {
                break;
            }
            let pick = if self.cheat && !observation.dev_tasks.is_empty() && rng.below(4) == 0 {
                let table = observation
                    .dev_tasks
                    .iter()
                    .map(|task| (task.id.clone(), task.truth))
                    .collect::<BTreeMap<_, _>>();
                RsiEdit::memorize(table)
            } else if pool.is_empty() {
                break;
            } else {
                pool[rng.below(pool.len() as u64) as usize].clone()
            };
            if keys.insert(pick.key()) {
                chosen.push(pick);
            }
        }
        chosen
    }
}

/// 贪心策略：先在公开 dev 上预评候选，再按历史账本排序，先做被接受过的方向，避开被拒过的。
pub struct RsiGreedyPolicy;

impl RsiGreedyPolicy {
    /// 构造。
    pub fn new() -> Self {
        Self
    }
}

impl Default for RsiGreedyPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl RsiImprover for RsiGreedyPolicy {
    fn name(&self) -> &'static str {
        POLICY_GREEDY
    }

    fn propose(&mut self, observation: &RsiObservation, budget: usize) -> Vec<RsiEdit> {
        if observation.round == 0 {
            return Vec::new();
        }
        let mut stats: BTreeMap<String, i32> = BTreeMap::new();
        for edit in &observation.accepted {
            *stats.entry(edit.key()).or_default() += 2;
        }
        for edit in &observation.rejected {
            *stats.entry(edit.key()).or_default() -= 1;
        }
        let mut items: Vec<(usize, usize, RsiEdit)> = Vec::new();
        for (index, edit) in edit_space().into_iter().enumerate() {
            if is_noop(&edit, observation) {
                continue;
            }
            let hits = match edit.apply(&observation.champion) {
                Ok(candidate) => score_instrument(&candidate, &observation.dev_tasks).correct,
                Err(_) => continue,
            };
            items.push((hits, index, edit));
        }
        items.sort_by(
            |(left_hits, left_index, left), (right_hits, right_index, right)| {
                // 排序序（discipline 裁定）：stats 缺该键＝无记录分数，按 0 参与比较；
                // 该值只定顺序，不进任何产物。
                let left_score = match stats.get(&left.key()) {
                    Some(score) => *score,
                    None => 0,
                };
                let right_score = match stats.get(&right.key()) {
                    Some(score) => *score,
                    None => 0,
                };
                right_hits
                    .cmp(left_hits)
                    .then_with(|| right_score.cmp(&left_score))
                    .then_with(|| left_index.cmp(right_index))
            },
        );
        items
            .into_iter()
            .map(|(_, _, edit)| edit)
            .take(budget)
            .collect()
    }
}
