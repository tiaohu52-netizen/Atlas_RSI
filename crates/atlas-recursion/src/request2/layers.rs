//! R1 命题层与 R2 参照层的缺口检测（`next_round_2` 的分层实现）。
//!
//! 从 `next_round_2` 主体拆出：R0/R3/R4 各自短小，R1+R2 的缺口-动作对最长，
//! 且两条层环（T12 构造环 / T20 引擎环、生成环、修正环）在语义上是一组。
//! 与 `crate::round::append_closure_work` 同形：核主体只做分层编排与预算截断。

use std::collections::{BTreeMap, BTreeSet};

use atlas_proposition::{domain_covers, law_implicated, STATUS_REFUTED, STATUS_SUPPORTED};

use crate::contract::{RecursionAction, RecursionGap};
use crate::request2::{
    law_referenceable, proposition_decided, RecursionRequest2, GAP_DECIDABLE_FACE_EXPANDED,
    GAP_LAW_REFUTED, GAP_LAW_UNCRYSTALLIZED, GAP_LAW_UNREFERENCED, GAP_PROPOSITION_UNTESTED,
    GAP_REFERENCE_AVAILABLE,
};

/// 找出尚未检验的命题、已获支持但无规律的命题，以及反例涉及的规律。
pub(crate) fn append_r1_gaps(
    request: &RecursionRequest2,
    gaps: &mut Vec<RecursionGap>,
    actions: &mut Vec<RecursionAction>,
) {
    for proposition in &request.propositions {
        if proposition_decided(proposition) {
            continue;
        }
        gaps.push(RecursionGap {
            kind: GAP_PROPOSITION_UNTESTED.into(),
            subject: format!("proposition:{}", proposition.id),
            detail: format!("命题 `{}` 尚未检验（status=proposed）", proposition.id),
            remedy: format!(
                "在声明域内搜索反例攻击命题 `{}`（proposition.attack），得到 survived/refuted/undetermined",
                proposition.id
            ),
        });
        actions.push(RecursionAction {
            kind: "attack_proposition".into(),
            subject: format!("proposition:{}", proposition.id),
            reason: "命题尚未检验".into(),
            remedy: format!("对命题 `{}` 跑 proposition.attack", proposition.id),
            expected_gain: 0.0,
        });
    }

    // 找出已获支持但尚无规律的命题。按 proposition.crystallize 的命名规则检查
    // law.{proposition_id} 是否存在。
    for proposition in &request.propositions {
        if proposition.status != STATUS_SUPPORTED {
            continue;
        }
        let expected_law_id = format!("law.{}", proposition.id);
        if request.laws.iter().any(|law| law.id == expected_law_id) {
            continue;
        }
        gaps.push(RecursionGap {
            kind: GAP_LAW_UNCRYSTALLIZED.into(),
            subject: format!("proposition:{}", proposition.id),
            detail: format!(
                "命题 `{}` 已幸存（status=supported）但尚未结晶为规律（台账无 `{expected_law_id}`）",
                proposition.id
            ),
            remedy: format!(
                "对命题 `{}` 跑 proposition.crystallize（幸存反例 + 可选迁移）得到 `{expected_law_id}`",
                proposition.id
            ),
        });
        actions.push(RecursionAction {
            kind: "crystallize_law".into(),
            subject: format!("proposition:{}", proposition.id),
            reason: format!("命题 `{}` 已幸存，可结晶为规律", proposition.id),
            remedy: format!(
                "对命题 `{}` 跑 proposition.crystallize，产出 law 回执进台账",
                proposition.id
            ),
            expected_gain: 0.0,
        });
    }

    // —— R1→R2（T20 修正环）：被证伪命题牵连规律 ⇒ 撤回最小承诺集提案 ——
    // 命题 status=refuted 且台账里有公式相同、域覆盖的规律 ⇒ 排一条 revise_law
    // （按命题去重；牵连判据复用 proposition::law_implicated，与修正消费边单一实现）。
    // 这是「规律 → 参照 → 可判面扩张」的反向环：证伪收回承诺。
    for proposition in &request.propositions {
        if proposition.status != STATUS_REFUTED {
            continue;
        }
        let implicated: BTreeSet<&str> = request
            .laws
            .iter()
            .filter(|law| law_implicated(law, proposition))
            .map(|law| law.id.as_str())
            .collect();
        if implicated.is_empty() {
            continue;
        }
        let laws_list = implicated.iter().copied().collect::<Vec<_>>().join(", ");
        gaps.push(RecursionGap {
            kind: GAP_LAW_REFUTED.into(),
            subject: format!("proposition:{}", proposition.id),
            detail: format!(
                "命题 `{}` 被证伪，牵连规律 [{laws_list}]（公式相同且域覆盖）",
                proposition.id
            ),
            remedy: format!(
                "对命题 `{}` 跑 proposition.propose_revision（证伪反例 + 台账），撤回最小承诺集",
                proposition.id
            ),
        });
        actions.push(RecursionAction {
            kind: "revise_law".into(),
            subject: format!("proposition:{}", proposition.id),
            reason: format!("命题被证伪，牵连 {} 条规律", implicated.len()),
            remedy: format!(
                "对命题 `{}` 跑 proposition.propose_revision",
                proposition.id
            ),
            expected_gain: 0.0,
        });
    }
}

/// R2：参照层缺口——规律未可参照、可判面可扩张（T20 引擎环）、新扩张可判面待提命题
/// （T20 生成环）。
pub(crate) fn append_r2_gaps(
    prior: Option<&RecursionRequest2>,
    request: &RecursionRequest2,
    gaps: &mut Vec<RecursionGap>,
    actions: &mut Vec<RecursionAction>,
) {
    for law in &request.laws {
        if law_referenceable(law) {
            continue;
        }
        gaps.push(RecursionGap {
            kind: GAP_LAW_UNREFERENCED.into(),
            subject: format!("law:{}", law.id),
            detail: format!(
                "规律 `{}` 尚不可参照（authority={}，迁移带界={}）",
                law.id,
                law.authority,
                law.transfer.as_ref().and_then(|t| t.uncertainty).is_some()
            ),
            remedy: format!(
                "为规律 `{}` 补锚点迁移测量与不确定度界并取得用户批准，再 proposition.reference",
                law.id
            ),
        });
        actions.push(RecursionAction {
            kind: "crystallize_law".into(),
            subject: format!("law:{}", law.id),
            reason: "规律尚不可参照".into(),
            remedy: format!(
                "对规律 `{}` 补迁移与批准（proposition.transfer / reference）",
                law.id
            ),
            expected_gain: 0.0,
        });
    }

    // —— R2→R1（T20 闭合）：可参照规律覆盖命题域 ⇒ 接纳参照使可判面扩张 ——
    // 每个被覆盖的待判命题产一条 register_reference（按命题去重，取首个覆盖规律，
    // BTreeMap 排序保证复算逐字节稳定）。这是「规律 → 参照 → 可判面扩张」的引擎环。
    let mut covered: BTreeMap<&str, &str> = BTreeMap::new();
    for law in &request.laws {
        if !law_referenceable(law) {
            continue;
        }
        for proposition in &request.propositions {
            if proposition_decided(proposition) {
                continue;
            }
            if domain_covers(&law.domain, &proposition.domain) {
                covered
                    .entry(proposition.id.as_str())
                    .or_insert(law.id.as_str());
            }
        }
    }
    for (proposition_id, law_id) in covered {
        gaps.push(RecursionGap {
            kind: GAP_REFERENCE_AVAILABLE.into(),
            subject: format!("proposition:{proposition_id}"),
            detail: format!(
                "可参照规律 `{law_id}` 覆盖命题 `{proposition_id}` 的域，接纳参照可使可判面扩张"
            ),
            remedy: format!(
                "对命题 `{proposition_id}` 跑 proposition.accept_reference（规律 `{law_id}`）"
            ),
        });
        actions.push(RecursionAction {
            kind: "register_reference".into(),
            subject: format!("proposition:{proposition_id}"),
            reason: format!("规律 `{law_id}` 覆盖命题域，参照可接纳"),
            remedy: format!(
                "对命题 `{proposition_id}` 跑 proposition.accept_reference（规律 `{law_id}`）"
            ),
            expected_gain: 0.0,
        });
    }

    // —— R2→R1（T20 生成环）：新可参照规律扩张可判面 ⇒ 在新可判域内提出新命题 ——
    // 规律本轮新变为可参照（prior 不可参照或无此规律，与 decidability_gain.newly_referenceable_laws
    // 同口径）⇒ 其域是新扩张的可判面，排一条 propose_proposition 动作（按规律去重，BTreeSet 排序），
    // 交 proposition.define 在该域生成新命题。核不发明命题内容，只登记可判面扩张并路由生成者。
    // 第 1 轮无 prior ⇒ 不触发（与增益同口径）；规律一旦在 prior 里已可参照 ⇒ 不再重复触发。
    if let Some(prior) = prior {
        let prior_ref: BTreeSet<&str> = prior
            .laws
            .iter()
            .filter(|law| law_referenceable(law))
            .map(|law| law.id.as_str())
            .collect();
        let mut expanded: BTreeSet<&str> = BTreeSet::new();
        for law in &request.laws {
            if law_referenceable(law) && !prior_ref.contains(law.id.as_str()) {
                expanded.insert(law.id.as_str());
            }
        }
        for law_id in expanded {
            gaps.push(RecursionGap {
                kind: GAP_DECIDABLE_FACE_EXPANDED.into(),
                subject: format!("law:{law_id}"),
                detail: format!(
                    "规律 `{law_id}` 本轮新变为可参照，扩张了可判面：可在其域内提出新命题"
                ),
                remedy: format!("在规律 `{law_id}` 的域内跑 proposition.define 生成新命题"),
            });
            actions.push(RecursionAction {
                kind: "propose_proposition".into(),
                subject: format!("law:{law_id}"),
                reason: format!("规律 `{law_id}` 新扩张可判面"),
                remedy: format!("在规律 `{law_id}` 域内跑 proposition.define"),
                expected_gain: 0.0,
            });
        }
    }
}
