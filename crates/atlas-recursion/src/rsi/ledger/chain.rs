use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::instrument::instrument_invalidation_violations;
use crate::proposal::{
    improvement_proposal_violations, improvement_verdict_violations, EVIDENCE_REFUTED,
    EVIDENCE_SATISFIED, VERDICT_ACCEPTED_FOR_REVIEW, VERDICT_REJECTED,
};
use crate::rsi::env::{RsiEnv, RsiError, RsiRoundOutcome};
use crate::rsi::policy::{
    RsiGreedyPolicy, RsiImprover, RsiRandomPolicy, POLICY_GREEDY, POLICY_RANDOM,
};
use crate::rsi::tasks::{program_names, RsiInstrument};
use crate::rsi::verdict::{EVIDENCE_DEV_GATE, EVIDENCE_SEALED_RATCHET};

use super::request::RsiRequest;

/// 一条策略链的完整账本。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiChain {
    /// 策略名。
    pub policy: String,
    /// 逐轮裁决。
    pub rounds: Vec<RsiRoundOutcome>,
    /// 逐轮链摘要：每轮账本摘要挂到上一条链摘要上。
    pub links: Vec<RsiChainLink>,
    /// 链尾摘要（第 1 轮的 `prior_link` 是起始仪器摘要）。
    pub chain_digest: String,
    /// 链首冠军的配置摘要（起点可能是空仪器，也可能是上一阶段冠军）。
    pub starting_champion_digest: String,
    /// 末端冠军（换代产出的可执行测量仪器本体：一组 Atlas 公式链）。
    pub champion: crate::rsi::tasks::RsiInstrument,
    /// 末端冠军的 sealed 通过率。
    pub sealed_best: f64,
}

/// 链上的一环：轮次账本摘要与上一条链摘要的链接。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiChainLink {
    /// 轮次。
    pub round: u64,
    /// 本轮账本摘要（整轮对象的重算值）。
    pub round_digest: String,
    /// 上一条链摘要；第 1 轮是起始仪器摘要。
    pub prior_link: String,
    /// 本条链摘要 = `sha256(prior_link | round_digest)`。
    pub link: String,
}

/// 收敛读数：候选空间是否已被末端冠军完全覆盖。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiConvergence {
    /// 末端冠军已启用全部候选程序 ⇔ 固定点。
    pub converged: bool,
    /// 末端冠军尚未启用的候选程序数。
    pub unexplored_programs: usize,
    /// 最后一次被 sealed 接受的轮次（0 = 从未）。
    pub last_accepted_round: u64,
    /// 链尾连续无增益的轮数。
    pub tail_without_gain: u32,
    /// 人话见证：由账本与冠军配置派生。
    pub witness: String,
}

/// 跑一条策略链。
pub fn run_chain(request: &RsiRequest, policy_name: &str) -> Result<RsiChain, RsiError> {
    request.validate()?;
    if policy_name != POLICY_RANDOM && policy_name != POLICY_GREEDY {
        return Err(RsiError::Invalid(format!("未知策略 `{policy_name}`")));
    }
    let starting = request
        .starting
        .clone()
        .unwrap_or_else(RsiInstrument::starting);
    let mut env =
        RsiEnv::from_capture_with_starting(request.capture.clone(), starting.clone())?;
    let mut improver: Box<dyn RsiImprover> = if policy_name == POLICY_RANDOM {
        Box::new(RsiRandomPolicy::new(request.capture.seed, true))
    } else {
        Box::new(RsiGreedyPolicy::new())
    };
    let mut accepted: Vec<crate::rsi::env::RsiEdit> = Vec::new();
    let mut rejected: Vec<crate::rsi::env::RsiEdit> = Vec::new();
    let mut rounds = Vec::new();
    let mut links = Vec::new();
    let mut prior_link = starting.digest();
    for round in 1..=request.rounds as u64 {
        env.begin_round();
        let observation = env.observation(round, &accepted, &rejected);
        let edits = improver.propose(&observation, request.candidates_per_round as usize);
        let selection = env.try_edits(&edits)?;
        rejected.extend(selection.rejected.clone());
        let outcome = env.end_round(round)?;
        if let Some((edit, _)) = &selection.accepted {
            if outcome.accepted {
                accepted.push(edit.clone());
            } else {
                rejected.push(edit.clone());
            }
        }
        let round_digest = sha256_text(&canonical(&outcome));
        let link = sha256_text(&format!("{prior_link}|{round_digest}"));
        links.push(RsiChainLink {
            round,
            round_digest,
            prior_link: prior_link.clone(),
            link: link.clone(),
        });
        prior_link = link;
        rounds.push(outcome);
    }
    let sealed_best = rounds
        .last()
        .ok_or_else(|| RsiError::Invalid("链至少需要一轮账本".into()))?
        .sealed_after;
    let champion = env.champion().clone();
    Ok(RsiChain {
        policy: policy_name.into(),
        rounds,
        links,
        chain_digest: prior_link,
        starting_champion_digest: starting.digest(),
        champion,
        sealed_best,
    })
}

/// 逐轮校验一条链：轮次连续、账本摘要链接、冠军谱系连续、提案裁定与换代一致。
///
/// 这是 `rsi_report_violations` 的链级前半段，可单独用于只关心账本连续性的调用方
/// （风格与 [`crate::chain`] 的链判定一致：不信摘要，重算后再比对）。
pub fn rsi_chain_violations(chain: &RsiChain) -> Vec<String> {
    let mut out = Vec::new();
    if chain.policy != POLICY_RANDOM && chain.policy != POLICY_GREEDY {
        out.push(format!("未知策略 `{}`", chain.policy));
    }
    let starting = chain.starting_champion_digest.clone();
    if starting.is_empty() {
        out.push("starting_champion_digest 为空：链的起点必须可追溯".into());
    }
    if chain.rounds.is_empty() {
        out.push("rounds 为空：没有逐轮账本就没有递归证据".into());
    }
    for (index, round) in chain.rounds.iter().enumerate() {
        let label = format!("round[{}]", round.round);
        if round.round != index as u64 + 1 {
            out.push(format!("{label}: 轮次必须是 {}（从 1 连续）", index + 1));
        }
        if index == 0 {
            if round.champion_before_digest != starting {
                out.push(format!(
                    "{label}: 第 1 轮轮首必须绑定起始仪器（期望 {starting}）"
                ));
            }
        } else if round.champion_before_digest != chain.rounds[index - 1].champion_after_digest {
            out.push(format!(
                "{label}: 轮首冠军 {} 与上一轮轮末 {} 不一致（冠军谱系断开）",
                round.champion_before_digest,
                chain.rounds[index - 1].champion_after_digest
            ));
        }
        if round.accepted {
            if round.rolled_back {
                out.push(format!("{label}: 接受与回滚不能同时为真"));
            }
            if round.sealed_after <= round.sealed_before {
                out.push(format!("{label}: sealed 接受但通过率没有上升"));
            }
            if round.champion_before_digest == round.champion_after_digest {
                out.push(format!("{label}: sealed 接受但冠军版本身份未变"));
            }
            if (round.sealed_after - round.sealed_measured).abs() > 1e-12 {
                out.push(format!(
                    "{label}: 接受轮的 sealed_after 必须等于实测 sealed_measured"
                ));
            }
        } else {
            if round.gaming != round.rolled_back {
                out.push(format!("{label}: gaming 必须等于 rolled_back"));
            }
            if round.rolled_back != round.edit.is_some() {
                out.push(format!(
                    "{label}: 未接受轮的 rolled_back 必须等于是否有提案"
                ));
            }
            if round.champion_before_digest != round.champion_after_digest {
                out.push(format!("{label}: 未接受轮必须保留旧冠军"));
            }
            if (round.sealed_after - round.sealed_before).abs() > 1e-12 {
                out.push(format!(
                    "{label}: 未接受轮的 sealed_after 必须等于 sealed_before"
                ));
            }
            if round.sealed_measured > round.sealed_before {
                out.push(format!("{label}: 未接受轮却记录到 sealed 实测上升"));
            }
        }
        match (&round.edit, &round.verdict) {
            (None, None) => {}
            (Some(_), None) => out.push(format!("{label}: 有提案却缺证据裁定")),
            (None, Some(_)) => out.push(format!("{label}: 无提案却有证据裁定")),
            (Some(edit), Some(record)) => {
                if let Err(error) = edit.validate() {
                    out.push(format!("{label}: 提案结构无效：{}", error.reason()));
                }
                out.extend(
                    improvement_proposal_violations(&record.proposal)
                        .into_iter()
                        .map(|violation| format!("{label}: 提案：{violation}")),
                );
                out.extend(
                    improvement_verdict_violations(&record.verdict)
                        .into_iter()
                        .map(|violation| format!("{label}: 裁定：{violation}")),
                );
                if record.proposal.target != round.champion_before_digest {
                    out.push(format!("{label}: 提案对象必须是轮首冠军"));
                }
                let expected_id = format!("rsi.round.{}", round.round);
                if record.proposal.id != expected_id {
                    out.push(format!("{label}: 提案 id 必须是 `{expected_id}`"));
                }
                if record.verdict.proposal != record.proposal.id {
                    out.push(format!("{label}: 裁定的提案 id 与提案不一致"));
                }
                let dev = record
                    .evidence
                    .iter()
                    .find(|evidence| evidence.requirement == EVIDENCE_DEV_GATE);
                if dev.map(|evidence| evidence.status.as_str()) != Some(EVIDENCE_SATISFIED) {
                    out.push(format!(
                        "{label}: dev 证据必须是 satisfied（候选已通过 dev 闸）"
                    ));
                }
                let sealed = record
                    .evidence
                    .iter()
                    .find(|evidence| evidence.requirement == EVIDENCE_SEALED_RATCHET);
                let expected_sealed = if round.accepted {
                    EVIDENCE_SATISFIED
                } else {
                    EVIDENCE_REFUTED
                };
                if sealed.map(|evidence| evidence.status.as_str()) != Some(expected_sealed) {
                    out.push(format!(
                        "{label}: sealed 证据必须是 {expected_sealed}（与棘轮裁决同一读数）"
                    ));
                }
                let expected_value = if round.accepted {
                    VERDICT_ACCEPTED_FOR_REVIEW
                } else {
                    VERDICT_REJECTED
                };
                if record.verdict.value != expected_value {
                    out.push(format!(
                        "{label}: 裁定 value 必须是 {expected_value}（证据满足 ⇔ 接受）"
                    ));
                }
            }
        }
        match (&round.invalidation, round.accepted) {
            (None, false) => {}
            (None, true) => out.push(format!("{label}: sealed 接受却缺仪器失效级联")),
            (Some(_), false) => out.push(format!("{label}: 未接受换代却记录仪器失效级联")),
            (Some(invalidation), true) => out.extend(
                instrument_invalidation_violations(invalidation)
                    .into_iter()
                    .map(|violation| format!("{label}: 失效级联：{violation}")),
            ),
        }
    }
    if let Some(last) = chain.rounds.last() {
        if chain.champion.digest() != last.champion_after_digest {
            out.push("末端冠军必须就是最后一轮发布的版本".into());
        }
        if chain.sealed_best != last.sealed_after {
            out.push(format!(
                "sealed_best={} 与最后一轮 sealed_after={} 不一致",
                chain.sealed_best, last.sealed_after
            ));
        }
    }
    if chain.links.len() != chain.rounds.len() {
        out.push(format!(
            "links.len()={} 与 rounds.len()={} 不一致",
            chain.links.len(),
            chain.rounds.len()
        ));
    }
    let mut prior = starting;
    for (index, link) in chain.links.iter().enumerate() {
        let label = format!("link[{}]", link.round);
        let Some(round) = chain.rounds.get(index) else {
            out.push(format!("{label}: 链接没有对应的轮次"));
            continue;
        };
        if link.round != round.round {
            out.push(format!(
                "{label}: round={} 与轮次 {} 不一致",
                link.round, round.round
            ));
        }
        let round_digest = sha256_text(&canonical(round));
        if link.round_digest != round_digest {
            out.push(format!("{label}: round_digest 不是本轮账本的重算摘要"));
        }
        if link.prior_link != prior {
            out.push(format!("{label}: prior_link 必须是上一条链摘要"));
        }
        let expected = sha256_text(&format!("{prior}|{round_digest}"));
        if link.link != expected {
            out.push(format!(
                "{label}: link 不是「上一条链摘要 + 本轮账本摘要」的重算摘要"
            ));
        }
        prior = link.link.clone();
    }
    if chain.chain_digest != prior {
        out.push("chain_digest 必须等于链尾摘要".into());
    }
    out
}

/// 从主链末端冠军算收敛读数：候选空间被完全覆盖才是固定点。
pub fn compute_convergence(chain: &RsiChain) -> RsiConvergence {
    let known = program_names();
    let unexplored = known
        .iter()
        .filter(|name| !chain.champion.has_program(name.as_str()))
        .count();
    // 显式结构默认（discipline 裁定）：尚无被接受轮 ⇒ 记 0（无此轮次），非静默兜底。
    let last_accepted_round = match chain.rounds.iter().rev().find(|round| round.accepted) {
        Some(round) => round.round,
        None => 0,
    };
    let mut tail_without_gain = 0u32;
    for round in chain.rounds.iter().rev() {
        if round.accepted {
            break;
        }
        tail_without_gain += 1;
    }
    let converged = unexplored == 0;
    let last_accepted = chain
        .rounds
        .last()
        .map(|round| round.accepted)
        .unwrap_or(false);
    let witness = format!(
        "末端冠军启用 {} / {} 条候选程序；未探索 {} 条；最后一轮 accepted={}；链尾连续无增益 {} 轮；{}",
        chain.champion.enabled.len(),
        known.len(),
        unexplored,
        last_accepted,
        tail_without_gain,
        if converged {
            "已到达固定点"
        } else {
            "仍有候选未探索"
        },
    );
    RsiConvergence {
        converged,
        unexplored_programs: unexplored,
        last_accepted_round,
        tail_without_gain,
        witness,
    }
}
