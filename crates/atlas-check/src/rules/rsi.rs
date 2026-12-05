//! RSI 契约规则：旗舰回路产物（报告 / 台账 / 校准 / 涌现 / 整机）必须能被各自的
//! 复算核重算成立。
//!
//! 递归契约由 schema 三张表登记；本模块补上**闸这一层**——相应的
//! `atlas.rsi_* / atlas.debt_* / atlas.machine_* / atlas.substrate_* / atlas.coevolution_* /
//! atlas.projection_* / atlas.specimen_lab_*` 报告在 `atlas check` 时由 atlas-recursion 的
//! 复算核逐字段重算。核的逻辑与测试都在 recursion 侧（R3/R4 轮）；这里只做
//! 「解析 → 委托 → 映射」：解析失败给具名违规，核返回的每条原因映射成一条 Violation。
//!
//! 于是「RSI 是 CLI 第一功能」有了闸的牙齿：手改报告里的计数、摘要、裁决或
//! 账本，`atlas check` 立刻失效——与 recursion/foundry 规则同一待遇。

use crate::report::{violation, Violation};
use atlas_recursion::rsi::dynamic_feedback::readout::{
    violations as readout_step_violations, ReadoutStep, SCHEMA_READOUT_STEP,
};
use atlas_recursion::rsi::dynamic_feedback::{
    dynamic_feedback_violations, DynamicFeedback, SCHEMA_DYNAMIC_FEEDBACK,
};
use atlas_recursion::rsi::specimen_lab::retrieval::feedback::{
    violations as retrieval_feedback_violations, SelectionProposal, SCHEMA_SELECTION_PROPOSAL,
};
use atlas_recursion::rsi::specimen_lab::{
    violations as specimen_lab_violations, LabReport, SCHEMA_SPECIMEN_LAB_REPORT,
};
use atlas_recursion::rsi::specimen_round::{
    violations as specimen_round_violations, SpecimenRound, SCHEMA_ROUND,
};
use atlas_recursion::rsi::specimen_round::feedback::{
    violations as round_feedback_violations, RoundFeedback, SCHEMA_ROUND_FEEDBACK,
};
use atlas_recursion::rsi::{
    closed_loop_violations, coevolution_violations, curriculum_violations, debt_ledger_violations, debt_ticket_violations,
    discovery_violations, emergence_violations, exhaustive_violations,
    judge_calibration_violations, jump_violations, machine_violations, projection_violations,
    proposals_violations, rsi_report_violations, storage_violations, substrate_violations,
    topology_real_violations, CoevolutionReport, DebtLedger, DebtTicket, EmergenceReport,
    MachineReport, ProjectionReport, RsiClosedLoop, RsiCurriculum, RsiDiscovery, RsiExhaustive,
    RsiJudgeCalibration, RsiJump, RsiProposals, RsiReport, StorageReport, SubstrateReport,
    TopologyReal, SCHEMA_RSI_CLOSED_LOOP,
};
use serde_json::Value;
use atlas_recursion::rsi::loop_policy::{audit_violations as loop_audit_violations, Audit as LoopAudit};

pub(crate) const ID_PLACEBO_AXIS_CONSISTENT: &str = "rsi.placebo_axis_consistent";
pub(crate) const TH_PLACEBO_AXIS_CONSISTENT: &str = "V1/V2 不得声明 tolerance；V3 resolution_bounded 必须声明有限且 > 0 的 tolerance";
pub(crate) const FIX_PLACEBO_AXIS_CONSISTENT: &str = "V1/V2 删除 tolerance；V3 提供有限正容差并使用 resolution_bounded";

pub(crate) fn check_trigger_proposal_authority(value: &Value) -> Vec<Violation> {
    if value.get("authority").and_then(Value::as_str) == Some("proposal") {
        Vec::new()
    } else {
        vec![violation(
            ID_TRIGGER_PROPOSAL_AUTHORITY,
            TH_TRIGGER_PROPOSAL_AUTHORITY,
            FIX_TRIGGER_PROPOSAL_AUTHORITY,
            "RSI 触发提案必须保持 authority=proposal，不得升级为执行授权",
        )]
    }
}

pub(crate) const ID_TRIGGER_PROPOSAL_AUTHORITY: &str = "rsi.trigger_proposal_authority";
pub(crate) const TH_TRIGGER_PROPOSAL_AUTHORITY: &str = "authority 必须严格等于 proposal";
pub(crate) const FIX_TRIGGER_PROPOSAL_AUTHORITY: &str = "重新从来源事件构造触发提案，并保持 authority=proposal";

pub(crate) fn check_placebo_axis_consistent(value: &Value) -> Vec<Violation> {
    let mut violations = Vec::new();
    let name = value.get("name").and_then(Value::as_str).unwrap_or("");
    let kind = value.get("kind").and_then(Value::as_str).unwrap_or("");
    let tolerance = value.get("tolerance");
    let invalid = match kind {
        "structural_zero" | "weight_zero" => tolerance.is_some() && !tolerance.unwrap().is_null(),
        "resolution_bounded" => !matches!(tolerance.and_then(Value::as_f64), Some(value) if value.is_finite() && value > 0.0),
        _ => true,
    };
    if invalid {
        violations.push(violation(
            ID_PLACEBO_AXIS_CONSISTENT,
            TH_PLACEBO_AXIS_CONSISTENT,
            FIX_PLACEBO_AXIS_CONSISTENT,
            &format!("安慰剂轴 `{name}` 的 kind 与 tolerance 不满足 V1/V2/V3 约束"),
        ));
    }
    violations
}

macro_rules! rsi_rule {
    (
        $check_name:ident, $id_const:ident, $th_const:ident, $fix_const:ident,
        $kind:expr, $schema_label:expr,
        threshold = $threshold:expr, fix = $fix:expr,
        $core_name:ident, $type:ty
    ) => {
        pub(crate) const $th_const: &str = $threshold;
        pub(crate) const $fix_const: &str = $fix;

        pub(crate) fn $check_name(value: &Value) -> Vec<Violation> {
            let parsed: $type = match serde_json::from_value(value.clone()) {
                Ok(parsed) => parsed,
                Err(error) => {
                    return vec![violation(
                        $id_const,
                        $th_const,
                        $fix_const,
                        &format!("无法按 {} 解析：{error}", $schema_label),
                    )]
                }
            };
            $core_name(&parsed)
                .into_iter()
                .map(|message| violation($id_const, $th_const, $fix_const, &message))
                .collect()
        }
    };
}

pub(crate) const ID_LOOP_AUDIT: &str = "rsi.loop_audit_sound";

rsi_rule!(
    check_loop_audit, ID_LOOP_AUDIT, TH_LOOP_AUDIT, FIX_LOOP_AUDIT,
    "loop_policy_audit", "atlas.loop_policy_audit/1",
    threshold = "配对题目、退化计数、时间、消融对照和裁决的复算违例数必须为 0",
    fix = "检查对应题目的两份自由生成回执以及冻结时的采用条件",
    loop_audit_violations, LoopAudit
);

pub(crate) const ID_RSI_REPORT_SOUND: &str = "rsi.round_sound";

rsi_rule!(
    check_rsi_report_sound, ID_RSI_REPORT_SOUND, TH_RSI_REPORT_SOUND, FIX_RSI_REPORT_SOUND,
    "rsi_report", "atlas.rsi_report/1",
    threshold = "报告复算违例数必须 ≤ 0（C1/C4/C5 计数、链摘要、收敛读数全部从内嵌请求与捕获重算；报告 digest 必须与内容一致）",
    fix = "重新运行 `atlas rsi run` 生成报告；计数、摘要与裁决由账本核重算，不要手改任何字段",
    rsi_report_violations, RsiReport
);

pub(crate) const ID_RSI_JUDGE_CALIBRATION_SOUND: &str = "rsi.judge_calibration_sound";

rsi_rule!(
    check_rsi_judge_calibration_sound, ID_RSI_JUDGE_CALIBRATION_SOUND, TH_RSI_JUDGE_CALIBRATION_SOUND, FIX_RSI_JUDGE_CALIBRATION_SOUND,
    "rsi_judge_calibration", "atlas.rsi_judge_calibration/1",
    threshold = "校准复算违例数必须 ≤ 0（误收 / 漏收计数与率、Wilson 区间、vacuous 标注必须从逐例判定重算；digest 必须一致；judge_version 与 sealed_digest 非空）",
    fix = "重新运行裁判校准（rsi run 内嵌或独立校准入口）；逐例判定是数据，率与区间是重算结果，不要手填",
    judge_calibration_violations, RsiJudgeCalibration
);

pub(crate) const ID_RSI_DISCOVERY_SOUND: &str = "rsi.discovery_sound";

rsi_rule!(
    check_rsi_discovery_sound, ID_RSI_DISCOVERY_SOUND, TH_RSI_DISCOVERY_SOUND, FIX_RSI_DISCOVERY_SOUND,
    "rsi_discovery", "atlas.rsi_discovery/1",
    threshold = "发现报告复算违例数必须 ≤ 0（候选枚举 / 编译 / 拒绝计数守恒、发现判据与 wilson 读数、发现公式源码与 digest 必须从请求重算）",
    fix = "重新运行 `atlas rsi discovery` 生成报告；候选与发现由公式库候选空间重算，不要手填发现公式",
    discovery_violations, RsiDiscovery
);

pub(crate) const ID_RSI_JUMP_SOUND: &str = "rsi.jump_sound";

rsi_rule!(
    check_rsi_jump_sound, ID_RSI_JUMP_SOUND, TH_RSI_JUMP_SOUND, FIX_RSI_JUMP_SOUND,
    "rsi_jump", "atlas.rsi_jump/1",
    threshold = "跳跃报告复算违例数必须 ≤ 0（C6 债务燃烧、能力单调性、discovered_* 公式注册与 sealed 裁决必须从内嵌请求重算）",
    fix = "重新运行 `atlas rsi jump` 生成报告；燃烧与能力增长由账本重算，不要手改",
    jump_violations, RsiJump
);

pub(crate) const ID_RSI_EXHAUSTIVE_SOUND: &str = "rsi.exhaustive_sound";

rsi_rule!(
    check_rsi_exhaustive_sound, ID_RSI_EXHAUSTIVE_SOUND, TH_RSI_EXHAUSTIVE_SOUND, FIX_RSI_EXHAUSTIVE_SOUND,
    "rsi_exhaustive", "atlas.rsi_exhaustive/1",
    threshold = "穷尽回执复算违例数必须 ≤ 0（求值数、耗时与 reachable 计数必须与重算一致）",
    fix = "重新运行 `atlas rsi exhaustive` 生成回执；计数由批量求值重算，不要手填",
    exhaustive_violations, RsiExhaustive
);

pub(crate) const ID_RSI_CURRICULUM_SOUND: &str = "rsi.curriculum_sound";

rsi_rule!(
    check_rsi_curriculum_sound, ID_RSI_CURRICULUM_SOUND, TH_RSI_CURRICULUM_SOUND, FIX_RSI_CURRICULUM_SOUND,
    "rsi_curriculum", "atlas.rsi_curriculum/1",
    threshold = "课程报告复算违例数必须 ≤ 0（阶段难度阶梯、冠军继承、迁移读数与课程级判据必须从请求重算）",
    fix = "重新运行 `atlas rsi curriculum` 生成报告；迁移与换代由账本重算，不要手改",
    curriculum_violations, RsiCurriculum
);

pub(crate) const ID_RSI_DEBT_TICKET_SOUND: &str = "rsi.debt_ticket_sound";

rsi_rule!(
    check_rsi_debt_ticket_sound, ID_RSI_DEBT_TICKET_SOUND, TH_RSI_DEBT_TICKET_SOUND, FIX_RSI_DEBT_TICKET_SOUND,
    "debt_ticket", "atlas.debt_ticket/1",
    threshold = "债务工单复算违例数必须 ≤ 0（三态种类、解决路径、补救动作与 reachable_after 必须在契约白名单内且非空）",
    fix = "重新运行 `atlas rsi debts` 盘点生成工单；种类与补救动作由闭包前沿决定，不要手填",
    debt_ticket_violations, DebtTicket
);

pub(crate) const ID_RSI_DEBT_LEDGER_SOUND: &str = "rsi.debt_ledger_sound";

rsi_rule!(
    check_rsi_debt_ledger_sound, ID_RSI_DEBT_LEDGER_SOUND, TH_RSI_DEBT_LEDGER_SOUND, FIX_RSI_DEBT_LEDGER_SOUND,
    "debt_ledger", "atlas.debt_ledger/1",
    threshold = "债务台账复算违例数必须 ≤ 0（工单结构从闭包重放锁定、status/evidence 是销账 overlay、计数与燃烧率全部重算；空手销账必须被拒）",
    fix = "重新运行 `atlas rsi debts` 重算台账；销账必须经 resolve_ticket 提交证据，不要直接改 status",
    debt_ledger_violations, DebtLedger
);

pub(crate) const ID_RSI_PROPOSALS_SOUND: &str = "rsi.proposals_sound";

rsi_rule!(
    check_rsi_proposals_sound, ID_RSI_PROPOSALS_SOUND, TH_RSI_PROPOSALS_SOUND, FIX_RSI_PROPOSALS_SOUND,
    "rsi_proposals", "atlas.rsi_proposals/1",
    threshold = "排序提案复算违例数必须 ≤ 0（台账与排序从闭包请求重算、registry_handler 与动作注册表一致、rank 连续、authority=proposal、摘要与内容一致）",
    fix = "重新运行 `atlas rsi proposals` 生成提案；排序与处理者由台账与注册表决定，不要手改",
    proposals_violations, RsiProposals
);

pub(crate) const ID_RSI_COEVOLUTION_SOUND: &str = "rsi.coevolution_sound";

rsi_rule!(
    check_rsi_coevolution_sound, ID_RSI_COEVOLUTION_SOUND, TH_RSI_COEVOLUTION_SOUND, FIX_RSI_COEVOLUTION_SOUND,
    "coevolution_report", "atlas.coevolution_report/1",
    threshold = "共进化报告复算违例数必须 ≤ 0（双向棘轮、合法缺口判据、回归门与冠军保留 / 回滚必须从内嵌请求重算）",
    fix = "重新运行 `atlas rsi coevolve` 生成报告；棘轮与换代由核重算，不要手改",
    coevolution_violations, CoevolutionReport
);

pub(crate) const ID_RSI_PROJECTION_SOUND: &str = "rsi.projection_sound";

rsi_rule!(
    check_rsi_projection_sound, ID_RSI_PROJECTION_SOUND, TH_RSI_PROJECTION_SOUND, FIX_RSI_PROJECTION_SOUND,
    "projection_report", "atlas.projection_report/1",
    threshold = "投影报告复算违例数必须 ≤ 0（语义闸、MH 接受率、轨迹似然与 SFT 读数必须从请求重算）",
    fix = "重新运行 `atlas rsi project` 生成报告；投影读数由核重算，不要手改",
    projection_violations, ProjectionReport
);

pub(crate) const ID_RSI_MACHINE_SOUND: &str = "rsi.machine_sound";

rsi_rule!(
    check_rsi_machine_sound, ID_RSI_MACHINE_SOUND, TH_RSI_MACHINE_SOUND, FIX_RSI_MACHINE_SOUND,
    "machine_report", "atlas.machine_report/1",
    threshold = "整机报告复算违例数必须 ≤ 0（存储换代、尺度公式 sealed 裁决、共进化内嵌契约与分类成本必须从请求重算；整机 digest 必须一致）",
    fix = "重新运行 `atlas machine run` 生成报告；三条证据链由核重算，不要手改任何轴",
    machine_violations, MachineReport
);

pub(crate) const ID_RSI_SPECIMEN_LAB_SOUND: &str = "rsi.specimen_lab_sound";

rsi_rule!(
    check_rsi_specimen_lab_sound, ID_RSI_SPECIMEN_LAB_SOUND, TH_RSI_SPECIMEN_LAB_SOUND, FIX_RSI_SPECIMEN_LAB_SOUND,
    "specimen_lab_report", SCHEMA_SPECIMEN_LAB_REPORT,
    threshold = "标本报告与内嵌请求重放不一致的项数必须 ≤ 0（含逐题结果、外部预报与观测的比较、出处和 report_digest；不重新测量外部模型）",
    fix = "用原始请求以及同一份观测重跑 `atlas machine specimen`，不要手改读数或摘要",
    specimen_lab_violations, LabReport
);

pub(crate) const ID_RSI_RETRIEVAL_FEEDBACK_SOUND: &str = "rsi.retrieval_feedback_sound";

rsi_rule!(
    check_rsi_retrieval_feedback_sound, ID_RSI_RETRIEVAL_FEEDBACK_SOUND, TH_RSI_RETRIEVAL_FEEDBACK_SOUND, FIX_RSI_RETRIEVAL_FEEDBACK_SOUND,
    "retrieval_selection_proposal", SCHEMA_SELECTION_PROPOSAL,
    threshold = "选样提案与开发集探测请求复算不一致的项数必须 ≤ 0；不得用封存集作选样依据",
    fix = "用原始开发集探测请求重新调用 recursion.retrieval_feedback；不要手改提案或混入封存集",
    retrieval_feedback_violations, SelectionProposal
);

pub(crate) const ID_RSI_READOUT_STEP_SOUND: &str = "rsi.readout_step_sound";

rsi_rule!(
    check_rsi_readout_step_sound, ID_RSI_READOUT_STEP_SOUND, TH_RSI_READOUT_STEP_SOUND, FIX_RSI_READOUT_STEP_SOUND,
    "readout_step", SCHEMA_READOUT_STEP,
    threshold = "读出步提案必须从内嵌请求复算，包含可行区间、目标极小点、限制项、步长和 logits 预报（手填读数 0 处）",
    fix = "使用同一父检查点的观测与预算重新调用 recursion.readout_step",
    readout_step_violations, ReadoutStep
);

pub(crate) const ID_RSI_DYNAMIC_FEEDBACK_SOUND: &str = "rsi.dynamic_feedback_sound";

rsi_rule!(
    check_rsi_dynamic_feedback_sound, ID_RSI_DYNAMIC_FEEDBACK_SOUND, TH_RSI_DYNAMIC_FEEDBACK_SOUND, FIX_RSI_DYNAMIC_FEEDBACK_SOUND,
    "dynamic_feedback", SCHEMA_DYNAMIC_FEEDBACK,
    threshold = "动态反馈报告与嵌入请求重算不一致的项数必须 ≤ 0；分类、有限步限制、下一观测和 authority 都必须由显式证据复算",
    fix = "用相邻检查点的真实观测重新调用 recursion.dynamic_feedback；不要手改分类、限制锚点或下一观测",
    dynamic_feedback_violations, DynamicFeedback
);

pub(crate) const ID_RSI_SPECIMEN_ROUND_SOUND: &str = "rsi.specimen_round_sound";

rsi_rule!(
    check_rsi_specimen_round_sound, ID_RSI_SPECIMEN_ROUND_SOUND, TH_RSI_SPECIMEN_ROUND_SOUND, FIX_RSI_SPECIMEN_ROUND_SOUND,
    "specimen_round", SCHEMA_ROUND,
    threshold = "出题和探针选择由嵌入的候选窗口、预算与策略复算（手填候选 0 条）",
    fix = "用原始候选窗口及上一轮已完成的反馈重新调用 recursion.specimen_round",
    specimen_round_violations, SpecimenRound
);

pub(crate) const ID_RSI_ROUND_FEEDBACK_SOUND: &str = "rsi.specimen_round_feedback_sound";

rsi_rule!(
    check_rsi_round_feedback_sound, ID_RSI_ROUND_FEEDBACK_SOUND, TH_RSI_ROUND_FEEDBACK_SOUND, FIX_RSI_ROUND_FEEDBACK_SOUND,
    "specimen_round_feedback", SCHEMA_ROUND_FEEDBACK,
    threshold = "反例、逐臂效用、缺失观测与下一策略由同一父态的配对实测复算（手填判断 0 项）",
    fix = "用已承诺的试验和实际分支观测重新调用 recursion.specimen_round_feedback",
    round_feedback_violations, RoundFeedback
);

pub(crate) const ID_RSI_STORAGE_SOUND: &str = "rsi.storage_sound";

rsi_rule!(
    check_rsi_storage_sound, ID_RSI_STORAGE_SOUND, TH_RSI_STORAGE_SOUND, FIX_RSI_STORAGE_SOUND,
    "machine_storage_report", "atlas.machine_storage_report/1",
    threshold = "存储报告复算违例数必须 ≤ 0（候选字节账、payload SHA-256 与重构 digest 必须从请求重算）",
    fix = "重新运行存储实验生成报告；字节账与摘要由编码核重算，不要手填压缩率",
    storage_violations, StorageReport
);

pub(crate) const ID_RSI_EMERGENCE_SOUND: &str = "rsi.emergence_sound";

rsi_rule!(
    check_rsi_emergence_sound, ID_RSI_EMERGENCE_SOUND, TH_RSI_EMERGENCE_SOUND, FIX_RSI_EMERGENCE_SOUND,
    "machine_emergence_report", "atlas.machine_emergence_report/1",
    threshold = "涌现报告复算违例数必须 ≤ 0（calibration/dev/sealed 三段隔离、候选公式 RMSE 与零模型增益、接受 / 拒绝结论必须从观测重算）",
    fix = "重新运行尺度实验生成报告；公式增益由拟合核重算，不要手填指数或增益",
    emergence_violations, EmergenceReport
);

pub(crate) const ID_RSI_SUBSTRATE_SOUND: &str = "rsi.substrate_sound";

rsi_rule!(
    check_rsi_substrate_sound, ID_RSI_SUBSTRATE_SOUND, TH_RSI_SUBSTRATE_SOUND, FIX_RSI_SUBSTRATE_SOUND,
    "substrate_report", "atlas.substrate_report/1",
    threshold = "基座报告复算违例数必须 ≤ 0（公式链 / 全参数 / 随机基座三载体的能力-比特-转向读数与位记账必须从请求重算）",
    fix = "重新运行基座实验生成报告；读数由核重算，不要手改位账",
    substrate_violations, SubstrateReport
);

pub(crate) const ID_RSI_TOPOLOGY_REAL_SOUND: &str = "rsi.topology_real_sound";

rsi_rule!(
    check_rsi_topology_real_sound, ID_RSI_TOPOLOGY_REAL_SOUND, TH_RSI_TOPOLOGY_REAL_SOUND, FIX_RSI_TOPOLOGY_REAL_SOUND,
    "topology_real", "atlas.topology_real/1",
    threshold = "真实拓扑报告复算违例数必须 ≤ 0（参数量 / 活动参数 / 头维等派生量必须从 HF config 重算；缺口与单位一致）",
    fix = "重新运行 `atlas rsi architecture` 生成报告；派生量由核从声明重算，不要手填",
    topology_real_violations, TopologyReal
);

pub(crate) const ID_RSI_CLOSED_LOOP_SOUND: &str = "rsi.closed_loop_sound";

rsi_rule!(
    check_rsi_closed_loop_sound, ID_RSI_CLOSED_LOOP_SOUND, TH_RSI_CLOSED_LOOP_SOUND, FIX_RSI_CLOSED_LOOP_SOUND,
    "rsi_closed_loop", SCHEMA_RSI_CLOSED_LOOP,
    threshold = "闭环 RSI 报告复算违例数必须 ≤ 0（债务台账 / 自适应虚构模型挑战 / 预算筛选 / 共进化 / C6 跳跃 / 配对反馈 / loop_digest 必须从内嵌请求完整重算）",
    fix = "重新运行 `atlas rsi loop` 或 `recursion.closed_loop`；不要手改轮次读数、认识论分级或 digest",
    closed_loop_violations, RsiClosedLoop
);

#[cfg(test)]
mod tests;
