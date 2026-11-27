//! 命题组件规则：四契约 + 迁移测量的可复算判定。
//!
//! - `proposition.sound`：命题结构自洽（域 / falsifier / 状态）。
//! - `counterexample.sound`：反例判定必须等于区间传播复算（同名不证明同一，判定可复算）。
//! - `law.sound`：规律支撑非空、状态与反例自洽。
//! - `law_reference.sound`：参照必须被批准且带不确定度界。
//! - `transfer.sound`：迁移测量的锚点 / 偏差 / 不确定度自洽。
//!
//! 判定核全部复用 atlas-proposition 的违例函数（单一实现），本模块只做解析与包装。

use crate::report::{violation, Violation};
use atlas_proposition::{
    counterexample_violations, law_complete_violations, law_quality_order_violations,
    law_reference_violations, law_revision_violations, proposition_violations,
    reference_acceptance_violations, reference_evidence_violations, transfer_violations,
};
use serde::de::DeserializeOwned;
use serde_json::Value;

pub(crate) const ID_PROPOSITION_SOUND: &str = "proposition.sound";
pub(crate) const TH_PROPOSITION_SOUND: &str =
    "命题违例数必须 ≤ 0（schema 即种类、id/statement/formula 非空、域家族非空、falsifier 方向在白名单、状态在命题状态集）";
pub(crate) const FIX_PROPOSITION_SOUND: &str =
    "按 atlas.proposition/1 修正命题声明；falsifier 方向只用 abs_gt/abs_lt/gt/lt，缺测量不要补默认阈值";

pub(crate) const ID_COUNTEREXAMPLE_SOUND: &str = "counterexample.sound";
pub(crate) const TH_COUNTEREXAMPLE_SOUND: &str =
    "反例违例数必须 ≤ 0（verdict 必须等于区间传播复算，measurement.quantity 等于 falsifier.measurement，非 undetermined 必带不确定度界，artifact_digest 非空）";
pub(crate) const FIX_COUNTEREXAMPLE_SOUND: &str =
    "重跑 proposition.attack 让判定由测量与 falsifier 复算；不要手改 verdict，缺界保留 undetermined";

pub(crate) const ID_LAW_SOUND: &str = "law.sound";
pub(crate) const TH_LAW_SOUND: &str =
    "规律违例数必须 ≤ 0（support 非空、supported 无反例、domain_restricted 有反例、authority 在白名单、迁移测量自洽）";
pub(crate) const FIX_LAW_SOUND: &str =
    "重跑 proposition.crystallize 让支撑/反例分区由攻击记录生成；结晶永远是 proposal，不要手填 authority";

pub(crate) const ID_LAW_REFERENCE_SOUND: &str = "law_reference.sound";
pub(crate) const TH_LAW_REFERENCE_SOUND: &str =
    "参照违例数必须 ≤ 0（authority 必须是 user_ratified、deviation/uncertainty 非负有限、来源规律与域非空）";
pub(crate) const FIX_LAW_REFERENCE_SOUND: &str =
    "先取得用户批准并补锚点迁移不确定度界，再重跑 proposition.reference；未批准或缺界不要产出参照";

pub(crate) const ID_TRANSFER_SOUND: &str = "transfer.sound";
pub(crate) const TH_TRANSFER_SOUND: &str =
    "迁移测量违例数必须 ≤ 0（schema 即种类、anchor 非空、deviation 非负有限、uncertainty 若非缺必非负有限）";
pub(crate) const FIX_TRANSFER_SOUND: &str =
    "重跑 proposition.transfer 让偏差由 |measured − predicted| 算出；缺不确定度界就保留缺省，不要补 0";

pub(crate) const ID_REFERENCE_ACCEPTANCE_SOUND: &str = "proposition.reference_acceptance_sound";
pub(crate) const TH_REFERENCE_ACCEPTANCE_SOUND: &str =
    "接纳违例数必须 ≤ 0（accepted 必须等于域覆盖复算：家族相同且逐轴规律域 ⊇ 命题域；域内接纳、域外不外推；uncertainty 非负有限、两域家族非空、出处非空）";
pub(crate) const FIX_REFERENCE_ACCEPTANCE_SOUND: &str =
    "重跑 proposition.accept_reference 让 accepted 由域覆盖复算；规律域不覆盖命题域时记不接纳，不得外推成接纳";

pub(crate) const ID_LAW_REVISION_SOUND: &str = "proposition.law_revision_sound";
pub(crate) const TH_LAW_REVISION_SOUND: &str =
    "修正违例数必须 ≤ 0（反例须 refuted 且攻击同一命题；implicated 由公式相同+域覆盖复算；retracted/kept 由 tier-leximax 最大一致子集复算；criterion=tier_leximax、authority=proposal、预算非零、内嵌反例/命题/台账自洽）";
pub(crate) const FIX_LAW_REVISION_SOUND: &str =
    "重跑 proposition.propose_revision 让牵连集与撤回集由内嵌反例+台账复算；修正只在 refuted 时触发，authority 恒 proposal，撤回由用户裁定，不得手改 retracted/kept";

pub(crate) const ID_LAW_QUALITY_ORDER_SOUND: &str = "proposition.law_quality_order_sound";
pub(crate) const TH_LAW_QUALITY_ORDER_SOUND: &str =
    "质量序违例数必须 ≤ 0（序报告必须等于从内嵌台账+轴+声明宽度复算的结果；view 在 frontier/antichain/dominance/structure；domain_widths 有限；台账自洽；无标量总分、无排名）";
pub(crate) const FIX_LAW_QUALITY_ORDER_SOUND: &str =
    "重跑 proposition.order_laws 让前沿/反链/支配由序器官从内嵌输入复算；轴方向/量子由调用方声明，域宽度读数由调用方给出（不发明度量），不得手改序报告或塞入总分";

pub(crate) const ID_REFERENCE_EVIDENCE_SOUND: &str = "proposition.reference_evidence_sound";
pub(crate) const TH_REFERENCE_EVIDENCE_SOUND: &str =
    "参照供给违例数必须 ≤ 0（augmented 证据必须由已接纳参照填进缺失的声明统计量复算：value=None、status=referenced、uncertainty 取自接纳；supplied 排序且等于复算；assessment 必须等于 envelope.assess 对增广证据的复算；供给映射由调用方声明、统计量须已声明且不重复、直接测量优先；内嵌接纳自洽）";
pub(crate) const FIX_REFERENCE_EVIDENCE_SOUND: &str =
    "重跑 proposition.reference_evidence 让增广证据/供给集/判定由内嵌声明+证据+接纳复算；参照只供不确定度界不造读数，能否满足要求仍由 envelope 声明的 accepted_statuses/min_precision 判定，不得手改 augmented/supplied/assessment";

fn check_semantic<T: DeserializeOwned>(
    value: &Value,
    id: &str,
    threshold: &str,
    fix: &str,
    schema_label: &str,
    kernel: impl FnOnce(&T) -> Vec<String>,
) -> Vec<Violation> {
    let item: T = match serde_json::from_value(value.clone()) {
        Ok(item) => item,
        Err(error) => {
            return vec![violation(
                id,
                threshold,
                fix,
                &format!("无法按 {schema_label} 解析：{error}"),
            )]
        }
    };
    kernel(&item)
        .into_iter()
        .map(|message| violation(id, threshold, fix, &message))
        .collect()
}

pub(crate) fn check_proposition_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_PROPOSITION_SOUND,
        TH_PROPOSITION_SOUND,
        FIX_PROPOSITION_SOUND,
        "atlas.proposition/1",
        proposition_violations,
    )
}

pub(crate) fn check_counterexample_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_COUNTEREXAMPLE_SOUND,
        TH_COUNTEREXAMPLE_SOUND,
        FIX_COUNTEREXAMPLE_SOUND,
        "atlas.counterexample/1",
        counterexample_violations,
    )
}

pub(crate) fn check_law_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_LAW_SOUND,
        TH_LAW_SOUND,
        FIX_LAW_SOUND,
        "atlas.law/1",
        law_complete_violations,
    )
}

pub(crate) fn check_law_reference_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_LAW_REFERENCE_SOUND,
        TH_LAW_REFERENCE_SOUND,
        FIX_LAW_REFERENCE_SOUND,
        "atlas.law_reference/1",
        law_reference_violations,
    )
}

pub(crate) fn check_transfer_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_TRANSFER_SOUND,
        TH_TRANSFER_SOUND,
        FIX_TRANSFER_SOUND,
        "atlas.transfer/1",
        transfer_violations,
    )
}

pub(crate) fn check_reference_acceptance_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_REFERENCE_ACCEPTANCE_SOUND,
        TH_REFERENCE_ACCEPTANCE_SOUND,
        FIX_REFERENCE_ACCEPTANCE_SOUND,
        "atlas.reference_acceptance/1",
        reference_acceptance_violations,
    )
}

pub(crate) fn check_law_revision_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_LAW_REVISION_SOUND,
        TH_LAW_REVISION_SOUND,
        FIX_LAW_REVISION_SOUND,
        "atlas.law_revision/1",
        law_revision_violations,
    )
}

pub(crate) fn check_law_quality_order_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_LAW_QUALITY_ORDER_SOUND,
        TH_LAW_QUALITY_ORDER_SOUND,
        FIX_LAW_QUALITY_ORDER_SOUND,
        "atlas.law_quality_order/1",
        law_quality_order_violations,
    )
}

pub(crate) fn check_reference_evidence_sound(value: &Value) -> Vec<Violation> {
    check_semantic(
        value,
        ID_REFERENCE_EVIDENCE_SOUND,
        TH_REFERENCE_EVIDENCE_SOUND,
        FIX_REFERENCE_EVIDENCE_SOUND,
        "atlas.reference_evidence/1",
        reference_evidence_violations,
    )
}

#[cfg(test)]
mod tests;