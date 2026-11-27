//! 递归规则：一个递归轮次报告必须能被轮次核复算出来。
//!
//! - `recursion.round_sound`：从内嵌请求重跑核，规范序列化必须与报告**逐字节**
//!   相等；摘要链（request / next_state / report）、预算占用与收敛见证必须成立；
//!   缺口与动作必须在白名单内且每条都有可执行修补。
//! - `recursion.chain_sound`：多轮链的每一轮都必须内嵌完整报告；三个摘要由规则
//!   独立重算，`prior_report` 必须等于上一轮 `report_digest`，`chain_linked` 与
//!   计数必须与重算一致——手改链等于断链。
//!
//! 这两条规则让「递归范式」在 Atlas 里是一个可审计对象：改了任何一个动作、缺口、
//! 收敛标记、摘要或链记录，报告立刻失效。

use crate::report::{violation, Violation};
use atlas_recursion::{
    chain_violations, gate_evidence_collection_violations, improvement_proposal_violations,
    improvement_verdict_violations, instrument_faces_violations,
    instrument_invalidation_violations, instrument_state_violations,
    kernel_improvement_plan_violations, recursion_violations, recursion_violations_2,
    registry_violations, transition_violations, ActionRegistry, GateEvidenceCollection,
    ImprovementProposal, ImprovementVerdict, InstrumentFaces, InstrumentInvalidation,
    InstrumentState, KernelImprovementPlan, RecursionChain, RecursionReport, RecursionReport2,
    StateTransition,
};
use serde_json::Value;

pub(crate) const ID_RECURSION_ROUND_SOUND: &str = "recursion.round_sound";
pub(crate) const TH_RECURSION_ROUND_SOUND: &str =
    "复算必须逐字节相等（差异 0 处）；request/next_state/report 3 个摘要必须重算一致；缺口与动作 100% 在白名单内且每条 remedy 非空；converged ⇔ 缺口数为 0；预算占用不得超过请求预算";
pub(crate) const FIX_RECURSION_ROUND_SOUND: &str =
    "重新运行 `atlas recursion next <request.json>` 生成报告；缺口与动作由状态决定，不要手改，也不要把未观测的轴值写成已观测";

pub(crate) const ID_RECURSION_CHAIN_SOUND: &str = "recursion.chain_sound";
pub(crate) const TH_RECURSION_CHAIN_SOUND: &str =
    "每轮内嵌报告必须齐备（缺失 0 处）；3 个摘要逐轮重算一致（差异 0 处）；prior_report 必须等于上一轮 report_digest（断链 0 处）；chain_linked 与 converged 计数必须与重算一致";
pub(crate) const FIX_RECURSION_CHAIN_SOUND: &str =
    "重新运行 `foundry_fictional.py recurse` 生成 chain.json；链的连续性由报告摘要决定，不要手改摘要、轮次、缺口或 chain_linked";

pub(crate) const ID_RECURSION_TRANSITION_SOUND: &str = "recursion.transition_sound";
pub(crate) const TH_RECURSION_TRANSITION_SOUND: &str =
    "next 状态必须等于 apply(prior, actions, receipts) 重算（差异 0 处）；动作必须等于 next_round(prior).actions（手注入 0 处）；回执与动作一一对应（孤儿/缺失 0 处）；done 回执带 result_ref 与实测结果，failed/skipped 带原因；next.prior_report 等于 prior_report_digest";
pub(crate) const FIX_RECURSION_TRANSITION_SOUND: &str =
    "用真实回执重跑 apply 生成下一轮状态；动作由核从 prior 重算，不要手注入动作、夹带种群/目标篡改或伪造回执";

pub(crate) const ID_RECURSION_REGISTRY_SOUND: &str = "recursion.registry_sound";
pub(crate) const TH_RECURSION_REGISTRY_SOUND: &str =
    "注册表违例数必须 ≤ 0（schema 即种类、entries 非空、每条 kind/category/handler/remedy_schema/rule 非空、category 在白名单、种类不重复、10 个内置动作与 8 个内置缺口全部登记且标 builtin）";
pub(crate) const FIX_RECURSION_REGISTRY_SOUND: &str =
    "用 builtin_registry 补齐内置种类，新种类经 action_registry 登记 handler/remedy_schema/rule；未注册种类是违例，不是待实现";

pub(crate) const ID_INSTRUMENT_STATE_SOUND: &str = "instrument.state_sound";
pub(crate) const TH_INSTRUMENT_STATE_SOUND: &str =
    "仪器状态违例数必须 ≤ 0（schema 即种类、五个内容摘要都是 sha256、kernel_version/code_version 非空）";
pub(crate) const FIX_INSTRUMENT_STATE_SOUND: &str =
    "重跑 selfmeasure.instrument 从采集的仪器面算摘要；不要手填摘要或版本，缺面就如实声明空库";

pub(crate) const ID_INSTRUMENT_FACES_SOUND: &str = "instrument.faces_sound";
pub(crate) const TH_INSTRUMENT_FACES_SOUND: &str =
    "仪器面违例数必须 ≤ 0（schema 即种类、catalog 面非 null、kernel_version/code_version 非空）";
pub(crate) const FIX_INSTRUMENT_FACES_SOUND: &str =
    "采集真实的 catalog/公式/规则/台账/组合面再喂 selfmeasure.instrument；catalog 面不能为空";

pub(crate) const ID_RECURSION_ROUND_SOUND_2: &str = "recursion.round_sound_2";
pub(crate) const TH_RECURSION_ROUND_SOUND_2: &str =
    "跨层报告复算必须逐字节相等（差异 0 处）；layers 非空且在已实现白名单、不重复；轮次/prior_report/内嵌 prior 自洽；decidability_gain.total 等于四项之和；converged ⇔ 声明层级缺口为空";
pub(crate) const FIX_RECURSION_ROUND_SOUND_2: &str =
    "运行 atlas recursion next <request.json>（后续轮用 --prior <previous-report.json>）生成跨层报告；缺口、动作和增益由状态复算";

pub(crate) fn check_recursion_round_sound(value: &Value) -> Vec<Violation> {
    let report: RecursionReport = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_RECURSION_ROUND_SOUND,
                TH_RECURSION_ROUND_SOUND,
                FIX_RECURSION_ROUND_SOUND,
                &format!("无法按 atlas.recursion_report/1 解析：{error}"),
            )]
        }
    };
    recursion_violations(&report)
        .into_iter()
        .map(|message| {
            violation(
                ID_RECURSION_ROUND_SOUND,
                TH_RECURSION_ROUND_SOUND,
                FIX_RECURSION_ROUND_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_recursion_chain_sound(value: &Value) -> Vec<Violation> {
    let chain: RecursionChain = match serde_json::from_value(value.clone()) {
        Ok(chain) => chain,
        Err(error) => {
            return vec![violation(
                ID_RECURSION_CHAIN_SOUND,
                TH_RECURSION_CHAIN_SOUND,
                FIX_RECURSION_CHAIN_SOUND,
                &format!("无法按 atlas.foundry_recursion_chain/1 解析：{error}"),
            )]
        }
    };
    chain_violations(&chain)
        .into_iter()
        .map(|message| {
            violation(
                ID_RECURSION_CHAIN_SOUND,
                TH_RECURSION_CHAIN_SOUND,
                FIX_RECURSION_CHAIN_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_recursion_transition_sound(value: &Value) -> Vec<Violation> {
    let transition: StateTransition = match serde_json::from_value(value.clone()) {
        Ok(transition) => transition,
        Err(error) => {
            return vec![violation(
                ID_RECURSION_TRANSITION_SOUND,
                TH_RECURSION_TRANSITION_SOUND,
                FIX_RECURSION_TRANSITION_SOUND,
                &format!("无法按 atlas.state_transition/1 解析：{error}"),
            )]
        }
    };
    transition_violations(&transition)
        .into_iter()
        .map(|message| {
            violation(
                ID_RECURSION_TRANSITION_SOUND,
                TH_RECURSION_TRANSITION_SOUND,
                FIX_RECURSION_TRANSITION_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_recursion_registry_sound(value: &Value) -> Vec<Violation> {
    let registry: ActionRegistry = match serde_json::from_value(value.clone()) {
        Ok(registry) => registry,
        Err(error) => {
            return vec![violation(
                ID_RECURSION_REGISTRY_SOUND,
                TH_RECURSION_REGISTRY_SOUND,
                FIX_RECURSION_REGISTRY_SOUND,
                &format!("无法按 atlas.action_registry/1 解析：{error}"),
            )]
        }
    };
    registry_violations(&registry)
        .into_iter()
        .map(|message| {
            violation(
                ID_RECURSION_REGISTRY_SOUND,
                TH_RECURSION_REGISTRY_SOUND,
                FIX_RECURSION_REGISTRY_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_instrument_state_sound(value: &Value) -> Vec<Violation> {
    let state: InstrumentState = match serde_json::from_value(value.clone()) {
        Ok(state) => state,
        Err(error) => {
            return vec![violation(
                ID_INSTRUMENT_STATE_SOUND,
                TH_INSTRUMENT_STATE_SOUND,
                FIX_INSTRUMENT_STATE_SOUND,
                &format!("无法按 atlas.instrument_state/1 解析：{error}"),
            )]
        }
    };
    instrument_state_violations(&state)
        .into_iter()
        .map(|message| {
            violation(
                ID_INSTRUMENT_STATE_SOUND,
                TH_INSTRUMENT_STATE_SOUND,
                FIX_INSTRUMENT_STATE_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_instrument_faces_sound(value: &Value) -> Vec<Violation> {
    let faces: InstrumentFaces = match serde_json::from_value(value.clone()) {
        Ok(faces) => faces,
        Err(error) => {
            return vec![violation(
                ID_INSTRUMENT_FACES_SOUND,
                TH_INSTRUMENT_FACES_SOUND,
                FIX_INSTRUMENT_FACES_SOUND,
                &format!("无法按 atlas.instrument_faces/1 解析：{error}"),
            )]
        }
    };
    instrument_faces_violations(&faces)
        .into_iter()
        .map(|message| {
            violation(
                ID_INSTRUMENT_FACES_SOUND,
                TH_INSTRUMENT_FACES_SOUND,
                FIX_INSTRUMENT_FACES_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_recursion_round_sound_2(value: &Value) -> Vec<Violation> {
    let report: RecursionReport2 = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_RECURSION_ROUND_SOUND_2,
                TH_RECURSION_ROUND_SOUND_2,
                FIX_RECURSION_ROUND_SOUND_2,
                &format!("无法按 atlas.recursion_report/2 解析：{error}"),
            )]
        }
    };
    recursion_violations_2(&report)
        .into_iter()
        .map(|message| {
            violation(
                ID_RECURSION_ROUND_SOUND_2,
                TH_RECURSION_ROUND_SOUND_2,
                FIX_RECURSION_ROUND_SOUND_2,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_IMPROVEMENT_PROPOSAL_SOUND: &str = "recursion.improvement_proposal_sound";
pub(crate) const TH_IMPROVEMENT_PROPOSAL_SOUND: &str =
    "改进提案违例数必须 ≤ 0（schema 即种类、id/target/claimed_effect/equivalence_risk/provenance 非空、target_kind 在 kernel/external、authority 必须是 proposal 动作半环断开、evidence_requirements 非空且不重复）";
pub(crate) const FIX_IMPROVEMENT_PROPOSAL_SOUND: &str =
    "按 atlas.improvement_proposal/1 修正提案；声明验证半环要收集的证据需求，authority 永远 proposal，执行由用户裁定后交外部";

pub(crate) fn check_improvement_proposal_sound(value: &Value) -> Vec<Violation> {
    let proposal: ImprovementProposal = match serde_json::from_value(value.clone()) {
        Ok(proposal) => proposal,
        Err(error) => {
            return vec![violation(
                ID_IMPROVEMENT_PROPOSAL_SOUND,
                TH_IMPROVEMENT_PROPOSAL_SOUND,
                FIX_IMPROVEMENT_PROPOSAL_SOUND,
                &format!("无法按 atlas.improvement_proposal/1 解析：{error}"),
            )]
        }
    };
    improvement_proposal_violations(&proposal)
        .into_iter()
        .map(|message| {
            violation(
                ID_IMPROVEMENT_PROPOSAL_SOUND,
                TH_IMPROVEMENT_PROPOSAL_SOUND,
                FIX_IMPROVEMENT_PROPOSAL_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_IMPROVEMENT_VERDICT_SOUND: &str = "recursion.improvement_verdict_sound";
pub(crate) const TH_IMPROVEMENT_VERDICT_SOUND: &str =
    "门控裁定违例数必须 ≤ 0（value 必须由证据三态复算：有反驳 ⇒ rejected、缺证据 ⇒ undetermined、全满足 ⇒ accepted_for_review；satisfied/refuted/missing 互斥且并等于 requirements；authority 必须是 proposal 动作半环留外部；uncertainty 若非缺必非负有限）";
pub(crate) const FIX_IMPROVEMENT_VERDICT_SOUND: &str =
    "重跑 recursion.gate_proposal 让 value 与分区由逐条证据重算；缺证据记 undetermined 不补 0，裁定永远 proposal，不得手改成执行授权";

pub(crate) fn check_improvement_verdict_sound(value: &Value) -> Vec<Violation> {
    let verdict: ImprovementVerdict = match serde_json::from_value(value.clone()) {
        Ok(verdict) => verdict,
        Err(error) => {
            return vec![violation(
                ID_IMPROVEMENT_VERDICT_SOUND,
                TH_IMPROVEMENT_VERDICT_SOUND,
                FIX_IMPROVEMENT_VERDICT_SOUND,
                &format!("无法按 atlas.improvement_verdict/1 解析：{error}"),
            )]
        }
    };
    improvement_verdict_violations(&verdict)
        .into_iter()
        .map(|message| {
            violation(
                ID_IMPROVEMENT_VERDICT_SOUND,
                TH_IMPROVEMENT_VERDICT_SOUND,
                FIX_IMPROVEMENT_VERDICT_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_INSTRUMENT_INVALIDATION_SOUND: &str = "recursion.instrument_invalidation_sound";
pub(crate) const TH_INSTRUMENT_INVALIDATION_SOUND: &str =
    "失效级联违例数必须 ≤ 0（delta 必须等于 instrument_delta 复算；invalidated/retained 必须由工件依赖面与变化面复算：任一依赖面变化即失效；前后快照自洽、工件 id 不重复、requires 非空且引用合法仪器面）";
pub(crate) const FIX_INSTRUMENT_INVALIDATION_SOUND: &str =
    "重跑 recursion.invalidate_instrument 让 delta 与失效/保留集由前后快照+工件依赖声明复算；依赖面由调用方声明（不硬编码），不得手改失效结论";

pub(crate) fn check_instrument_invalidation_sound(value: &Value) -> Vec<Violation> {
    let report: InstrumentInvalidation = match serde_json::from_value(value.clone()) {
        Ok(report) => report,
        Err(error) => {
            return vec![violation(
                ID_INSTRUMENT_INVALIDATION_SOUND,
                TH_INSTRUMENT_INVALIDATION_SOUND,
                FIX_INSTRUMENT_INVALIDATION_SOUND,
                &format!("无法按 atlas.instrument_invalidation/1 解析：{error}"),
            )]
        }
    };
    instrument_invalidation_violations(&report)
        .into_iter()
        .map(|message| {
            violation(
                ID_INSTRUMENT_INVALIDATION_SOUND,
                TH_INSTRUMENT_INVALIDATION_SOUND,
                FIX_INSTRUMENT_INVALIDATION_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_KERNEL_IMPROVEMENT_PLAN_SOUND: &str = "recursion.kernel_improvement_plan_sound";
pub(crate) const TH_KERNEL_IMPROVEMENT_PLAN_SOUND: &str =
    "内核改进回路违例数必须 ≤ 0（stages/next_stage/complete/action_boundary 必须全部由内嵌请求复算：八阶段顺序固定、前序未满足则后续 blocked 且不改写调用方声明、无指针的 satisfied/refuted 降级 missing、code_version 必须不同于当前仪器自述、authority 恒 proposal、executor 非 atlas 的阶段必须列进 action_boundary）";
pub(crate) const FIX_KERNEL_IMPROVEMENT_PLAN_SOUND: &str =
    "重跑 recursion.improve_kernel 让阶段状态与下一步由内嵌提案+仪器自述+逐阶段证据+用户裁定复算；不得手改 stages/next_stage/complete，不得把缺证据写成满足，不得跳过前序阶段，不得把 authority 升成已批准";

pub(crate) fn check_kernel_improvement_plan_sound(value: &Value) -> Vec<Violation> {
    let plan: KernelImprovementPlan = match serde_json::from_value(value.clone()) {
        Ok(plan) => plan,
        Err(error) => {
            return vec![violation(
                ID_KERNEL_IMPROVEMENT_PLAN_SOUND,
                TH_KERNEL_IMPROVEMENT_PLAN_SOUND,
                FIX_KERNEL_IMPROVEMENT_PLAN_SOUND,
                &format!("无法按 atlas.kernel_improvement_plan/1 解析：{error}"),
            )]
        }
    };
    kernel_improvement_plan_violations(&plan)
        .into_iter()
        .map(|message| {
            violation(
                ID_KERNEL_IMPROVEMENT_PLAN_SOUND,
                TH_KERNEL_IMPROVEMENT_PLAN_SOUND,
                FIX_KERNEL_IMPROVEMENT_PLAN_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_GATE_EVIDENCE_COLLECTION_SOUND: &str =
    "recursion.gate_evidence_collection_sound";
pub(crate) const TH_GATE_EVIDENCE_COLLECTION_SOUND: &str =
    "门控证据收集违例数必须 ≤ 0（evidence/uncollected/counts/verdict_preview 必须全部由内嵌请求复算：每条需求恰好一条判定且按提案顺序、任一 source 被反驳 ⇒ refuted、全满足 ⇒ satisfied、否则 missing、无 source ⇒ missing 且指针为空、上游产物必须先过 owning crate 的判定核自证否则降级 missing、envelope 永不产 refuted、counts 与分区一致且守恒、verdict_preview 由 recompute_verdict_value 复算、authority 恒 proposal）";
pub(crate) const FIX_GATE_EVIDENCE_COLLECTION_SOUND: &str =
    "重跑 `atlas recursion collect-evidence <request.json>`（或 recursion.collect_gate_evidence）让逐需求判定、原因、计数与预览由内嵌上游产物复算；不得手改 evidence/uncollected/counts，不得把不自证的上游产物写成满足，不得把 authority 升成执行或批准";

pub(crate) fn check_gate_evidence_collection_sound(value: &Value) -> Vec<Violation> {
    let collection: GateEvidenceCollection = match serde_json::from_value(value.clone()) {
        Ok(collection) => collection,
        Err(error) => {
            return vec![violation(
                ID_GATE_EVIDENCE_COLLECTION_SOUND,
                TH_GATE_EVIDENCE_COLLECTION_SOUND,
                FIX_GATE_EVIDENCE_COLLECTION_SOUND,
                &format!("无法按 atlas.gate_evidence_collection/1 解析：{error}"),
            )]
        }
    };
    gate_evidence_collection_violations(&collection)
        .into_iter()
        .map(|message| {
            violation(
                ID_GATE_EVIDENCE_COLLECTION_SOUND,
                TH_GATE_EVIDENCE_COLLECTION_SOUND,
                FIX_GATE_EVIDENCE_COLLECTION_SOUND,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_RECURSION_TRANSITION_SOUND_2: &str = "recursion.transition_sound_2";
pub(crate) const TH_RECURSION_TRANSITION_SOUND_2: &str =
    "跨层转移复算必须逐字节一致（差异 0 处）；动作必须等于内嵌报告（或核从 prior 结构性重算）的动作（手注入 0 处）；生成环动作（propose_proposition / revalidate_instrument / improve_kernel）必须内嵌该轮 report/2（凭空出现 0 处）；回执与动作一一对应（孤儿/缺失/重复 0 处）；done 回执必须带类型化产物且逐条过 owning crate 违例核（不自证 0 处）；failed/skipped 带原因且不带产物；next 必须等于 apply_transition_2 重算";
pub(crate) const FIX_RECURSION_TRANSITION_SOUND_2: &str =
    "用 `atlas recursion transition`（内嵌本轮 report/2 + 真实回执）生成下一轮状态；动作由核重算，产物由各组件的判定核自证，failed/skipped 如实留痕不带结果";

pub(crate) fn check_recursion_transition_sound_2(value: &Value) -> Vec<Violation> {
    let transition: atlas_recursion::StateTransition2 = match serde_json::from_value(value.clone()) {
        Ok(transition) => transition,
        Err(error) => {
            return vec![violation(
                ID_RECURSION_TRANSITION_SOUND_2,
                TH_RECURSION_TRANSITION_SOUND_2,
                FIX_RECURSION_TRANSITION_SOUND_2,
                &format!("无法按 atlas.state_transition/2 解析：{error}"),
            )]
        }
    };
    atlas_recursion::transition_violations_2(&transition)
        .into_iter()
        .map(|message| {
            violation(
                ID_RECURSION_TRANSITION_SOUND_2,
                TH_RECURSION_TRANSITION_SOUND_2,
                FIX_RECURSION_TRANSITION_SOUND_2,
                &message,
            )
        })
        .collect()
}

pub(crate) const ID_RECURSION_CHAIN_SOUND_2: &str = "recursion.chain_sound_2";
pub(crate) const TH_RECURSION_CHAIN_SOUND_2: &str =
    "跨层链每轮必须内嵌完整 report/2（缺失 0 处）；3 个摘要逐轮重算一致（差异 0 处）；prior_report 必须等于上一轮 report_digest（断链 0 处）；chain_linked 与 converged 计数必须与重算一致";
pub(crate) const FIX_RECURSION_CHAIN_SOUND_2: &str =
    "用 `atlas recursion chain --reports <report/2 文件>` 生成链；链的连续性由报告摘要决定，不要手改摘要、轮次、缺口或 chain_linked";

pub(crate) fn check_recursion_chain_sound_2(value: &Value) -> Vec<Violation> {
    let chain: atlas_recursion::RecursionChain2 = match serde_json::from_value(value.clone()) {
        Ok(chain) => chain,
        Err(error) => {
            return vec![violation(
                ID_RECURSION_CHAIN_SOUND_2,
                TH_RECURSION_CHAIN_SOUND_2,
                FIX_RECURSION_CHAIN_SOUND_2,
                &format!("无法按 atlas.foundry_recursion_chain/2 解析：{error}"),
            )]
        }
    };
    atlas_recursion::chain_violations_2(&chain)
        .into_iter()
        .map(|message| {
            violation(
                ID_RECURSION_CHAIN_SOUND_2,
                TH_RECURSION_CHAIN_SOUND_2,
                FIX_RECURSION_CHAIN_SOUND_2,
                &message,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
