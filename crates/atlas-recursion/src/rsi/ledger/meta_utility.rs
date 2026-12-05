use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};

use super::chain::RsiChain;

/// 元效用账本契约 id。
pub const SCHEMA_RSI_META_UTILITY: &str = "atlas.rsi_meta_utility/1";

/// 元效用账本：把「改进本身划不划算」写成可复算读数。
///
/// 对应 STOP 的 meta-utility 与 DGM 的「改进能力」口径：不只看冠军涨了多少，
/// 还看为此评分了多少候选、跑了多少轮。每一项都从主链账本重算，不接受外部数字。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiMetaUtility {
    /// 契约 id。
    pub schema: String,
    /// 被度量的策略链（当前等于主链 policy）。
    pub policy: String,
    /// 轮数。
    pub rounds: u32,
    /// sealed 接受的轮数。
    pub accepted_rounds: u32,
    /// 接受率 = `accepted_rounds / rounds`。
    pub acceptance_rate: f64,
    /// 整条链实际评分的候选总数。
    pub candidates_evaluated: usize,
    /// 首轮轮首到末轮轮末的 sealed 通过率增益。
    pub sealed_gain: f64,
    /// 每个被评分候选贡献的 sealed 增益。
    pub gain_per_candidate: f64,
    /// 每轮贡献的 sealed 增益。
    pub gain_per_round: f64,
    /// 人话见证：全部由账本派生。
    pub witness: String,
    /// 账本摘要。
    pub digest: String,
}

/// 从主链账本算元效用读数；不读任何账本之外的数字。
pub fn compute_meta_utility(chain: &RsiChain) -> RsiMetaUtility {
    let rounds = chain.rounds.len() as u32;
    let accepted_rounds = chain
        .rounds
        .iter()
        .filter(|round| round.accepted)
        .count() as u32;
    let candidates_evaluated: usize = chain
        .rounds
        .iter()
        .map(|round| round.candidates_evaluated)
        .sum();
    // 显式结构默认（discipline 裁定）：空链 ⇒ 尚无基线前值，记 0.0；增益结论由
    // 链级 established/acceptance 位声明，不靠该值成立。
    let sealed_first = match chain.rounds.first() {
        Some(round) => round.sealed_before,
        None => 0.0,
    };
    let sealed_gain = chain.sealed_best - sealed_first;
    let acceptance_rate = if rounds == 0 {
        0.0
    } else {
        accepted_rounds as f64 / rounds as f64
    };
    let gain_per_candidate = if candidates_evaluated == 0 {
        0.0
    } else {
        sealed_gain / candidates_evaluated as f64
    };
    let gain_per_round = if rounds == 0 {
        0.0
    } else {
        sealed_gain / rounds as f64
    };
    let witness = format!(
        "主链 {} 轮，接受 {} 轮（接受率 {acceptance_rate:.4}）；评分候选 {} 个；首轮 sealed {sealed_first:.4} → 末端 {:.4}（增益 {sealed_gain:.4}）；每候选 {gain_per_candidate:.6}，每轮 {gain_per_round:.6}",
        rounds, accepted_rounds, candidates_evaluated, chain.sealed_best,
    );
    let mut meta = RsiMetaUtility {
        schema: SCHEMA_RSI_META_UTILITY.into(),
        policy: chain.policy.clone(),
        rounds,
        accepted_rounds,
        acceptance_rate,
        candidates_evaluated,
        sealed_gain,
        gain_per_candidate,
        gain_per_round,
        witness,
        digest: String::new(),
    };
    meta.digest = sha256_text(&canonical(&meta));
    meta
}

/// 校验元效用账本：每一项都必须能从同一份主链账本重算出来。
pub fn meta_utility_violations(meta: &RsiMetaUtility, chain: &RsiChain) -> Vec<String> {
    let expected = compute_meta_utility(chain);
    let mut out = Vec::new();
    if meta.schema != SCHEMA_RSI_META_UTILITY {
        out.push(format!("schema 不是 `{SCHEMA_RSI_META_UTILITY}`"));
    }
    if meta.policy != expected.policy {
        out.push(format!(
            "policy `{}` 与账本策略 `{}` 不一致",
            meta.policy, expected.policy
        ));
    }
    if meta.rounds != expected.rounds {
        out.push(format!(
            "rounds 声明 {} 与账本 {} 不一致",
            meta.rounds, expected.rounds
        ));
    }
    if meta.accepted_rounds != expected.accepted_rounds {
        out.push(format!(
            "accepted_rounds 声明 {} 与账本 {} 不一致",
            meta.accepted_rounds, expected.accepted_rounds
        ));
    }
    if meta.candidates_evaluated != expected.candidates_evaluated {
        out.push(format!(
            "candidates_evaluated 声明 {} 与账本 {} 不一致",
            meta.candidates_evaluated, expected.candidates_evaluated
        ));
    }
    for (label, claimed, truth) in [
        ("acceptance_rate", meta.acceptance_rate, expected.acceptance_rate),
        ("sealed_gain", meta.sealed_gain, expected.sealed_gain),
        (
            "gain_per_candidate",
            meta.gain_per_candidate,
            expected.gain_per_candidate,
        ),
        ("gain_per_round", meta.gain_per_round, expected.gain_per_round),
    ] {
        if (claimed - truth).abs() > 1e-12 * (1.0 + truth.abs()) {
            out.push(format!("{label} 声明 {claimed} 与账本重算 {truth} 不一致"));
        }
    }
    if meta.witness != expected.witness {
        out.push("witness 不是账本重算文本".into());
    }
    if meta.digest != expected.digest {
        out.push("摘要与账本重算内容不一致".into());
    }
    out
}
