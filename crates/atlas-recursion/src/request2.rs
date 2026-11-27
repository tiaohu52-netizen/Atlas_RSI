//! `atlas.recursion_request/2` / `atlas.recursion_report/2`：作用于整台仪器的递归核。
//!
//! request/1 只作用于模型规格（R0 对象层）。基座要把递归推广到**命题层（R1）与参照层（R2）**，
//! 并把仪器自身（R4）写成状态对象。本模块是新增契约（新 id，不给同 id 第二份形状），
//! 与 request/1 并存：R0 缺口直接复用既有 [`next_round`]，但 R0 投影不携带 R3 闭包；
//! R3 的闭包缺口由本模块按声明层级单独消费，R1/R2 缺口继续叠加。
//!
//! 层级 scope：调用方声明本轮在哪几层求不动点（[`LAYERS`]），核在声明的全部层级上判
//! `converged ⇔ 缺口为空`。R3 以能力闭包为输入，仪器状态 [`InstrumentState`] 作为 R4 状态对象纳入。
//! R4（T4x）：prior→current 仪器经 [`instrument_delta`] 检测自变化，变化 ⇒ 失效重验动作。
//! R3→R4（T34）：缺口种类在相邻两轮反复出现（同核复算 prior 结构性缺口 ∩ 本轮）⇒ improve_kernel 提案。
//!
//! [`DecidabilityGain`] 是「递归是否真在产出知识」的读数：本轮从 undetermined 变为可判的行数
//! （新观测轴值 / 新达标目标 / 新判定命题 / 新可参照规律）。它由 prior→current 纯函数重算，
//! 报告内嵌 prior 使规则可独立复算（与 round_sound 同一纪律）。

use std::collections::{BTreeMap, BTreeSet};

use atlas_capability::{
    measurement_basis_from, CapabilityClosure, MeasurementBasis, MeasurementBasisRequest,
};
use atlas_proposition::{Law, Proposition, AUTHORITY_USER_RATIFIED, STATUS_PROPOSED};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::contract::{canonical, check_object_state, sha256_text};
use crate::{
    instrument_delta, next_round, AxisState, BudgetUsed, Convergence, InstrumentState,
    RecursionAction, RecursionBudget, RecursionGap, RecursionRequest, RecursionScope, SpecState,
    TargetState, SCHEMA_RECURSION_REQUEST,
};

/// 请求契约 id（v2，跨层）。
pub const SCHEMA_RECURSION_REQUEST_2: &str = "atlas.recursion_request/2";
/// 报告契约 id（v2，跨层）。
pub const SCHEMA_RECURSION_REPORT_2: &str = "atlas.recursion_report/2";
/// Catalog operation for a verified cross-layer round.
pub const OP_NEXT_ROUND_2: &str = "recursion.next";

/// R0 对象层。
pub const LAYER_R0: &str = "R0";
/// R1 命题层。
pub const LAYER_R1: &str = "R1";
/// R2 参照层。
pub const LAYER_R2: &str = "R2";
/// R3 能力层。
pub const LAYER_R3: &str = "R3";
/// R4 内核层（仪器自身）。
pub const LAYER_R4: &str = "R4";
/// 已实现缺口生产者的层级。
pub const LAYERS: [&str; 5] = [LAYER_R0, LAYER_R1, LAYER_R2, LAYER_R3, LAYER_R4];

/// R3 已声明，但缺少供复算的能力闭包。
pub const GAP_CLOSURE_MISSING: &str = "closure_missing";
/// R3 未提供按声明目标求解的测量基。
pub const GAP_MEASUREMENT_BASIS_MISSING: &str = "measurement_basis_missing";
/// R3 测量基未覆盖目标或不匹配递归声明。
pub const GAP_MEASUREMENT_BASIS_INCOMPLETE: &str = "measurement_basis_incomplete";
/// R3 补齐测量基的下一轮动作。
pub const ACTION_REFRESH_MEASUREMENT_BASIS: &str = "refresh_measurement_basis";

/// R1 缺口：命题尚未检验。
pub const GAP_PROPOSITION_UNTESTED: &str = "proposition_untested";
/// R1→R2 缺口（T12）：命题得到支持但尚未提出规律（「命题→规律」的构造边）。
pub const GAP_LAW_UNCRYSTALLIZED: &str = "law_uncrystallized";
/// R2 缺口：规律尚未成为可参照（未批准或缺迁移界）。
pub const GAP_LAW_UNREFERENCED: &str = "law_unreferenced";
/// R2→R1 缺口（T20）：可参照规律覆盖了某命题域，参照接纳待执行（可判面扩张）。
pub const GAP_REFERENCE_AVAILABLE: &str = "reference_available";
/// R1→R2 缺口（T20 修正环）：被证伪命题牵连了规律，修正提案待执行（撤回最小承诺集）。
pub const GAP_LAW_REFUTED: &str = "law_refuted";
/// R4 缺口（T4x）：仪器自上一轮发生变化，依赖变化面的工件须失效重验。
pub const GAP_INSTRUMENT_CHANGED: &str = "instrument_changed";
/// R2→R1 缺口（T20 生成环）：规律新变为可参照扩张了可判面，新可判域内待提出新命题。
pub const GAP_DECIDABLE_FACE_EXPANDED: &str = "decidable_face_expanded";
/// R3→R4 缺口（T34）：某缺口种类在相邻两轮反复出现，现有组件持续缺少所需的输入或计算，是内核改进信号。
pub const GAP_KERNEL_IMPROVEMENT_RECURRING: &str = "kernel_improvement_recurring";

/// Trusted CLI snapshot that binds a recursion round to the current catalog and approved compositions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CatalogAttestation {
    /// Digest of the full current catalog manifest, including operation versions.
    pub catalog_digest: String,
    /// Digest of the approved composition id set.
    pub composition_digest: String,
    /// Approved composition operation ids in sorted order.
    pub approved_compositions: Vec<String>,
    /// Canonical operation projection used by closure and measurement-basis calculations.
    pub operations: Vec<atlas_capability::OperationSpec>,
}

/// `atlas.recursion_request/2` 根对象：跨层完整状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionRequest2 {
    /// 格式版本。
    pub schema: String,
    /// 递归链 id。
    pub id: String,
    /// 轮次，从 1 开始。
    pub round: u64,
    /// 上一轮报告摘要；第 1 轮为空。
    #[serde(default)]
    pub prior_report: Option<String>,
    /// R0：声明轴及观测状态。
    pub axes: Vec<AxisState>,
    /// R0：目标量及证据状态。
    pub targets: Vec<TargetState>,
    /// R0：种群。
    #[serde(default)]
    pub population: Vec<SpecState>,
    /// R0：候选。
    #[serde(default)]
    pub candidates: Vec<SpecState>,
    /// R3：能力闭包原件。
    #[serde(default)]
    pub closure: Option<CapabilityClosure>,
    /// R3：可信 CLI 提供的当前 Catalog/批准组合快照。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog_attestation: Option<CatalogAttestation>,
    /// R3：该闭包与测量基要覆盖的目标 schema 集合。
    #[serde(default)]
    pub measurement_targets: Vec<String>,
    /// R3：测量基请求；生产入口以当前 Catalog operation surface 重算。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement_basis_request: Option<MeasurementBasisRequest>,
    /// R0 不动点范围（axis_coverage / exhaustive）。
    #[serde(default)]
    pub scope: RecursionScope,
    /// R1：命题池。
    #[serde(default)]
    pub propositions: Vec<Proposition>,
    /// R2：规律台账。
    #[serde(default)]
    pub laws: Vec<Law>,
    /// R4：仪器自身状态对象。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrument: Option<InstrumentState>,
    /// 层级 scope：本轮在哪几层求不动点（[`LAYERS`] 子集，非空）。
    pub layers: Vec<String>,
    /// 本轮预算。
    pub budget: RecursionBudget,
    /// 开放元数据。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 可判面增益：本轮从 undetermined 变为可判的行数（递归产出知识的读数）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DecidabilityGain {
    /// 新观测的轴值数（R0）。
    pub newly_observed_axis_values: usize,
    /// 新达标的目标量数（R0）。
    pub newly_met_targets: usize,
    /// 新判定的命题数（R1：proposed → 有判定）。
    pub newly_decided_propositions: usize,
    /// 新可参照的规律数（R2）。
    pub newly_referenceable_laws: usize,
    /// 总增益（四项之和）。
    pub total: usize,
}

/// `atlas.recursion_report/2` 根对象：跨层判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionReport2 {
    /// 格式版本。
    pub schema: String,
    /// 递归链 id。
    pub id: String,
    /// 轮次。
    pub round: u64,
    /// 内嵌当前状态（规则靠它复算）。
    pub request: RecursionRequest2,
    /// 内嵌上一轮状态（增益复算依据；第 1 轮为 None）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior: Option<RecursionRequest2>,
    /// R3：从 request.measurement_basis_request 按同一算法复算的测量基。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measurement_basis: Option<MeasurementBasis>,
    /// 请求摘要。
    pub request_digest: String,
    /// 报告摘要。
    pub report_digest: String,
    /// 下一状态摘要（绑定请求摘要与动作序列）。
    pub next_state_digest: String,
    /// 跨层具名缺口。
    pub gaps: Vec<RecursionGap>,
    /// 跨层下一轮动作。
    pub actions: Vec<RecursionAction>,
    /// 不动点判定（在声明的全部层级上）。
    pub convergence: Convergence,
    /// 预算占用。
    pub budget_used: BudgetUsed,
    /// 可判面增益（prior → current）。
    pub decidability_gain: DecidabilityGain,
    /// 开放元数据。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 把 request/2 的 R0 面投影成 request/1，复用既有核。
fn push_missing_basis(gaps: &mut Vec<RecursionGap>, actions: &mut Vec<RecursionAction>) {
    gaps.push(RecursionGap {
        kind: GAP_MEASUREMENT_BASIS_MISSING.into(),
        subject: "measurement_basis:r3_targets".into(),
        detail: "已声明 R3，但缺少针对本轮目标的测量基证据".into(),
        remedy: "从当前 Catalog 和 R0 targets 运行 capability.basis，并附上完整 request".into(),
    });
    actions.push(RecursionAction {
        kind: ACTION_REFRESH_MEASUREMENT_BASIS.into(),
        subject: "measurement_basis:r3_targets".into(),
        reason: "R3 缺少测量基覆盖证据".into(),
        remedy: "用当前 Catalog 和递归目标重算 capability.basis".into(),
        expected_gain: 0.0,
    });
}

pub(crate) fn r0_projection(request: &RecursionRequest2, max_actions: usize) -> RecursionRequest {
    RecursionRequest {
        schema: SCHEMA_RECURSION_REQUEST.into(),
        id: request.id.clone(),
        round: request.round,
        prior_report: request.prior_report.clone(),
        axes: request.axes.clone(),
        targets: request.targets.clone(),
        population: request.population.clone(),
        candidates: request.candidates.clone(),
        closure: None,
        scope: request.scope.clone(),
        budget: RecursionBudget {
            max_actions,
            max_new_specs: request.budget.max_new_specs,
            max_measurements: request.budget.max_measurements,
        },
        meta: Map::new(),
    }
}

fn target_met(target: &TargetState) -> bool {
    target.observed_status == target.required_status && target.models > 0
}

pub(crate) fn law_referenceable(law: &Law) -> bool {
    law.authority == AUTHORITY_USER_RATIFIED
        && law.transfer.as_ref().and_then(|t| t.uncertainty).is_some()
}

pub(crate) fn proposition_decided(proposition: &Proposition) -> bool {
    proposition.status != STATUS_PROPOSED
}

/// 可判面增益纯函数：prior → current 新变为可判的行数。prior 为 None ⇒ 零增益。
pub fn compute_decidability_gain(
    prior: Option<&RecursionRequest2>,
    current: &RecursionRequest2,
) -> DecidabilityGain {
    let Some(prior) = prior else {
        return DecidabilityGain::default();
    };
    let mut gain = DecidabilityGain::default();

    // R0 轴值：current.observed \ prior.observed（按轴名匹配）。
    let prior_observed: BTreeMap<&str, BTreeSet<&str>> = prior
        .axes
        .iter()
        .map(|axis| {
            (
                axis.name.as_str(),
                axis.observed.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    for axis in &current.axes {
        let before = prior_observed
            .get(axis.name.as_str())
            .cloned()
            .unwrap_or_default();
        gain.newly_observed_axis_values += axis
            .observed
            .iter()
            .filter(|value| !before.contains(value.as_str()))
            .count();
    }

    // R0 目标：current 达标且 prior 未达标（或 prior 无此目标）。
    let prior_met: BTreeSet<&str> = prior
        .targets
        .iter()
        .filter(|target| target_met(target))
        .map(|target| target.quantity.as_str())
        .collect();
    gain.newly_met_targets = current
        .targets
        .iter()
        .filter(|target| target_met(target) && !prior_met.contains(target.quantity.as_str()))
        .count();

    // R1 命题：current 有判定且 prior 未判定（或 prior 无此命题）。
    let prior_decided: BTreeSet<&str> = prior
        .propositions
        .iter()
        .filter(|p| proposition_decided(p))
        .map(|p| p.id.as_str())
        .collect();
    gain.newly_decided_propositions = current
        .propositions
        .iter()
        .filter(|p| proposition_decided(p) && !prior_decided.contains(p.id.as_str()))
        .count();

    // R2 规律：current 可参照且 prior 不可参照（或 prior 无此规律）。
    let prior_ref: BTreeSet<&str> = prior
        .laws
        .iter()
        .filter(|law| law_referenceable(law))
        .map(|law| law.id.as_str())
        .collect();
    gain.newly_referenceable_laws = current
        .laws
        .iter()
        .filter(|law| law_referenceable(law) && !prior_ref.contains(law.id.as_str()))
        .count();

    gain.total = gain.newly_observed_axis_values
        + gain.newly_met_targets
        + gain.newly_decided_propositions
        + gain.newly_referenceable_laws;
    gain
}

/// 跨层轮次核：R0 复用既有核，R1/R2 叠加，按声明层级判不动点。
pub fn next_round_2(
    prior: Option<&RecursionRequest2>,
    request: &RecursionRequest2,
) -> RecursionReport2 {
    let layers: BTreeSet<&str> = request.layers.iter().map(String::as_str).collect();
    let mut gaps: Vec<RecursionGap> = Vec::new();
    let mut actions: Vec<RecursionAction> = Vec::new();

    // —— R0：复用既有核（不在 R0 内截断，全局预算最后统一截断）——
    let r0 = next_round(&r0_projection(request, usize::MAX));
    let uncovered_axis_values = r0.convergence.uncovered_axis_values;
    let unmet_targets = r0.convergence.unmet_targets;
    if layers.contains(LAYER_R0) {
        gaps.extend(r0.gaps.clone());
        actions.extend(r0.actions.clone());
    }

    let measurement_basis = if layers.contains(LAYER_R3) {
        if let Some(closure) = &request.closure {
            crate::round::append_closure_work(closure, &mut gaps, &mut actions);
        } else {
            gaps.push(RecursionGap {
                kind: GAP_CLOSURE_MISSING.into(),
                subject: "closure:capability".into(),
                detail: "已声明 R3，但缺少能力闭包证据".into(),
                remedy: "以当前已持有的值与操作目录求 capability.closure 并附上结果".into(),
            });
            actions.push(RecursionAction {
                kind: "refresh_closure".into(),
                subject: "closure:capability".into(),
                reason: "R3 缺少能力闭包证据".into(),
                remedy: "运行 capability.closure，结果写入下一轮请求的 closure".into(),
                expected_gain: 0.0,
            });
        }

        match &request.measurement_basis_request {
            None => {
                push_missing_basis(&mut gaps, &mut actions);
                None
            }
            Some(basis_request) => {
                let basis = measurement_basis_from(basis_request);
                let basis_targets: BTreeSet<&str> =
                    basis_request.targets.iter().map(String::as_str).collect();
                let declared_targets: BTreeSet<&str> = request
                    .measurement_targets
                    .iter()
                    .map(String::as_str)
                    .collect();
                let surface_matches = request.closure.as_ref().map_or(false, |closure| {
                    canonical(&closure.request.operations) == canonical(&basis_request.operations)
                });
                let targets_match =
                    !declared_targets.is_empty() && basis_targets == declared_targets;
                if !surface_matches || !targets_match || !basis.complete {
                    gaps.push(RecursionGap {
                        kind: GAP_MEASUREMENT_BASIS_INCOMPLETE.into(),
                        subject: "measurement_basis:r3_targets".into(),
                        detail: format!(
                            "operation surface 一致={}；targets 一致={}（declared={:?}, basis={:?}）；basis.complete={}；未覆盖={:?}",
                            surface_matches,
                            targets_match,
                            declared_targets,
                            basis_targets,
                            basis.complete,
                            basis.uncovered_q.iter().map(|gap| gap.schema.as_str()).collect::<Vec<_>>()
                        ),
                        remedy: "用同一当前 Catalog surface 和显式 measurement_targets 重算 closure 与 capability.basis".into(),
                    });
                    actions.push(RecursionAction {
                        kind: ACTION_REFRESH_MEASUREMENT_BASIS.into(),
                        subject: "measurement_basis:r3_targets".into(),
                        reason: "R3 测量基缺失、目标不一致、surface 不一致或未完整覆盖".into(),
                        remedy: "用当前 Catalog 和递归 measurement_targets 重算 capability.basis"
                            .into(),
                        expected_gain: 0.0,
                    });
                }
                Some(basis)
            }
        }
    } else {
        None
    };

    // —— R1 / R2：命题层与参照层的缺口-动作对（分层实现见 layers.rs）——
    if layers.contains(LAYER_R1) {
        layers::append_r1_gaps(request, &mut gaps, &mut actions);
    }
    if layers.contains(LAYER_R2) {
        layers::append_r2_gaps(prior, request, &mut gaps, &mut actions);
    }

    // —— R4：内核自变化 ⇒ 失效重验（T4x）——
    // 仪器自上一轮发生变化（instrument_delta 非空）⇒ 排一条 revalidate_instrument 动作 +
    // instrument_changed 缺口。变化面由 prior→current 两快照复算（不硬编码面→工件表）；
    // 工件级失效/保留由 recursion.invalidate_instrument 消费调用方声明的依赖集复算。
    // 第 1 轮无 prior、或仪器未变、或未声明 R4 ⇒ 安静（稳定内核无重验需求是诚实收敛）。
    if layers.contains(LAYER_R4) {
        if let (Some(before), Some(after)) = (
            prior.and_then(|p| p.instrument.as_ref()),
            request.instrument.as_ref(),
        ) {
            let delta = instrument_delta(before, after);
            if !delta.is_empty() {
                let faces = delta.join(", ");
                gaps.push(RecursionGap {
                    kind: GAP_INSTRUMENT_CHANGED.into(),
                    subject: "instrument:self".into(),
                    detail: format!(
                        "仪器自上一轮发生变化（{faces}）：依赖这些面的工件须按 digest 失效重验"
                    ),
                    remedy: "跑 recursion.invalidate_instrument（前后快照 + 工件依赖声明）算失效/保留集，再逐工件重验".into(),
                });
                actions.push(RecursionAction {
                    kind: "revalidate_instrument".into(),
                    subject: "instrument:self".into(),
                    reason: format!("仪器 {} 个面变化，触发失效重验", delta.len()),
                    remedy: "跑 recursion.invalidate_instrument 复算失效工件集".into(),
                    expected_gain: 0.0,
                });
            }
        }
    }

    // —— R3→R4（T34）：反复出现的缺口种类 ⇒ improve_kernel 提案 ——
    // 缺口种类在相邻两轮都出现（prior 轮 ∩ 本轮）⇒ 该类缺口持续无法闭合，是内核改进信号。
    // prior 轮缺口用同一核 next_round_2(None, prior) 复算（单一实现，不另写缺口逻辑）：以 None 作
    // prior-of-prior 只复算 prior 的结构性缺口（R0/R1/R2）；生成/自变化类瞬态事件
    // （decidable_face_expanded / instrument_changed）与 T34 自身（kernel_improvement_recurring）
    // 按构造被排除，故 T34 不会自我触发。按种类去重（BTreeSet 排序），每种类一条 improve_kernel 提案，
    // 路由 external:kernel.improve；核不发明改进内容，authority 恒 proposal 由用户裁定。
    // 第 1 轮无 prior、或未声明 R4 ⇒ 安静（无复发信号是诚实收敛）。
    if layers.contains(LAYER_R4) {
        if let Some(prior) = prior {
            let prior_kinds: BTreeSet<String> = next_round_2(None, prior)
                .gaps
                .into_iter()
                .map(|gap| gap.kind)
                .collect();
            let current_kinds: BTreeSet<String> = gaps.iter().map(|gap| gap.kind.clone()).collect();
            let recurring: BTreeSet<String> = current_kinds
                .into_iter()
                .filter(|kind| prior_kinds.contains(kind))
                .collect();
            for kind in recurring {
                gaps.push(RecursionGap {
                    kind: GAP_KERNEL_IMPROVEMENT_RECURRING.into(),
                    subject: format!("gap_kind:{kind}"),
                    detail: format!(
                        "缺口种类 `{kind}` 在相邻两轮反复出现：现有器官持续无法闭合此类缺口，是内核改进信号"
                    ),
                    remedy: format!(
                        "对缺口种类 `{kind}` 提 improve_kernel（external:kernel.improve），由用户裁定是否改核"
                    ),
                });
                actions.push(RecursionAction {
                    kind: "improve_kernel".into(),
                    subject: format!("gap_kind:{kind}"),
                    reason: format!("缺口种类 `{kind}` 跨轮复发"),
                    remedy: format!(
                        "对 `{kind}` 提 improve_kernel（差分→校准→批准→新 code_version）"
                    ),
                    expected_gain: 0.0,
                });
            }
        }
    }

    // —— 全局预算截断（不隐藏）——
    if actions.len() > request.budget.max_actions {
        let dropped = actions.len() - request.budget.max_actions;
        actions.truncate(request.budget.max_actions);
        gaps.push(RecursionGap {
            kind: "action_budget".into(),
            subject: "budget:max_actions".into(),
            detail: format!(
                "本轮共排出 {} 条动作，预算只允许 {} 条，{} 条留待下一轮",
                actions.len() + dropped,
                request.budget.max_actions,
                dropped
            ),
            remedy: "提高 budget.max_actions，或让下一轮重新计算".into(),
        });
    }

    let open_gaps = gaps.len();
    let converged = open_gaps == 0;
    let layer_list = request.layers.join(",");
    let witness = if converged {
        format!(
            "不动点（layers={layer_list}）：声明层级缺口为空；R0 未观测轴值 {uncovered_axis_values}、未达标目标 {unmet_targets}"
        )
    } else {
        format!(
            "未收敛（layers={layer_list}）：{open_gaps} 条缺口、{} 条动作；R0 未观测轴值 {uncovered_axis_values}、未达标目标 {unmet_targets}",
            actions.len()
        )
    };

    let new_specs = actions.iter().filter(|a| a.kind == "cast_spec").count();
    let measurements = actions.iter().filter(|a| a.kind == "measure_spec").count();
    let decidability_gain = compute_decidability_gain(prior, request);

    let request_digest = sha256_text(&canonical(request));
    let next_state_digest = sha256_text(&format!("{request_digest}|{}", canonical(&actions)));
    let mut report = RecursionReport2 {
        schema: SCHEMA_RECURSION_REPORT_2.into(),
        id: request.id.clone(),
        round: request.round,
        request: request.clone(),
        prior: prior.cloned(),
        measurement_basis,
        request_digest,
        report_digest: String::new(),
        next_state_digest,
        gaps,
        actions,
        convergence: Convergence {
            converged,
            open_gaps,
            uncovered_axis_values,
            unmet_targets,
            witness,
        },
        budget_used: BudgetUsed {
            actions: 0,
            new_specs,
            measurements,
        },
        decidability_gain,
        meta: Map::new(),
    };
    report.budget_used.actions = report.actions.len();
    report.report_digest = sha256_text(&canonical(&report));
    report
}

fn is_digest(value: &str) -> bool {
    value.len() == 71
        && value.starts_with("sha256:")
        && value[7..].chars().all(|ch| ch.is_ascii_hexdigit())
}

/// Produce a report using the verified previous report as the source of prior state.
/// The optional input is absent on round one and required on all subsequent rounds.
pub fn next_verified_round_2(
    prior: Option<&RecursionReport2>,
    request: &RecursionRequest2,
) -> Result<RecursionReport2, Vec<String>> {
    if let Some(prior) = prior {
        let violations = recursion_violations_2(prior);
        if !violations.is_empty() {
            return Err(violations
                .into_iter()
                .map(|message| format!("prior: {message}"))
                .collect());
        }
        if request.prior_report.as_deref() != Some(prior.report_digest.as_str()) {
            return Err(vec![
                "prior_report 必须等于上一轮报告的 report_digest".into()
            ]);
        }
    }
    let report = next_round_2(prior.map(|report| &report.request), request);
    let violations = recursion_violations_2(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(violations)
    }
}

/// 跨层报告违例核（规则 `recursion.round_sound_2`）：结构自洽 + 整份报告复算一致。
pub fn recursion_violations_2(report: &RecursionReport2) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_RECURSION_REPORT_2 {
        out.push(format!(
            "schema 必须是 `{SCHEMA_RECURSION_REPORT_2}`，得到 `{}`",
            report.schema
        ));
    }
    let request = &report.request;
    if request.schema != SCHEMA_RECURSION_REQUEST_2 {
        out.push(format!(
            "内嵌请求 schema 必须是 `{SCHEMA_RECURSION_REQUEST_2}`"
        ));
    }
    if request.id.trim().is_empty() {
        out.push("递归链 id 不能为空".into());
    }
    if request.round == 0 {
        out.push("轮次从 1 开始".into());
    }
    if report.round != request.round {
        out.push(format!(
            "报告轮次 {} 与请求轮次 {} 不一致",
            report.round, request.round
        ));
    }
    if request.layers.is_empty() {
        out.push("layers 不能为空（至少声明一层求不动点）".into());
    }
    let mut seen_layers = BTreeSet::new();
    for layer in &request.layers {
        if !LAYERS.contains(&layer.as_str()) {
            out.push(format!("层级 `{layer}` 不在已实现白名单 {LAYERS:?}"));
        }
        if !seen_layers.insert(layer.as_str()) {
            out.push(format!("层级 `{layer}` 重复声明"));
        }
    }
    match (request.round, &request.prior_report) {
        (1, Some(_)) => out.push("第 1 轮不能有 prior_report".into()),
        (n, None) if n > 1 => out.push(format!("第 {n} 轮缺少 prior_report")),
        (n, Some(d)) if n > 1 && !is_digest(d) => {
            out.push(format!("第 {n} 轮 prior_report 不是 sha256"))
        }
        _ => {}
    }
    for (label, state) in std::iter::once(("request", request))
        .chain(report.prior.as_ref().map(|prior| ("prior", prior)))
    {
        let mut object_violations = Vec::new();
        check_object_state(
            &r0_projection(state, state.budget.max_actions),
            &mut object_violations,
        );
        out.extend(
            object_violations
                .into_iter()
                .map(|message| format!("{label}: {message}")),
        );
        if let Some(closure) = &state.closure {
            out.extend(
                atlas_capability::capability_closure_violations(closure)
                    .into_iter()
                    .map(|message| format!("{label}.closure: {message}")),
            );
        }
        out.extend(
            capability_claim_violations(state)
                .into_iter()
                .map(|message| format!("{label}: {message}")),
        );
    }
    match (request.round, &report.prior) {
        (1, Some(_)) => out.push("第 1 轮不应内嵌 prior".into()),
        (n, None) if n > 1 => out.push(format!("第 {n} 轮缺内嵌 prior（增益无法复算）")),
        (_, Some(prior)) if prior.round.checked_add(1) != Some(request.round) => {
            out.push(format!(
                "内嵌 prior 轮次 {} 必须等于当前轮次 {} - 1",
                prior.round, request.round
            ));
        }
        _ => {}
    }
    if let Some(prior) = &report.prior {
        if prior.id != request.id {
            out.push("内嵌 prior.id 必须与当前递归链 id 相同".into());
        }
        if prior.schema != SCHEMA_RECURSION_REQUEST_2 {
            out.push(format!(
                "内嵌 prior.schema 必须是 `{SCHEMA_RECURSION_REQUEST_2}`"
            ));
        }
    }
    match (
        &request.measurement_basis_request,
        &report.measurement_basis,
    ) {
        (Some(basis_request), Some(basis)) => {
            let recomputed_basis = measurement_basis_from(basis_request);
            if canonical(&recomputed_basis) != canonical(basis) {
                out.push("measurement_basis 与内嵌 request 重算结果不一致".into());
            }
            if !basis.complete && report.convergence.converged {
                out.push("测量基未完整覆盖目标时不得 converged".into());
            }
        }
        (Some(_), None) | (None, Some(_)) => {
            out.push("measurement_basis_request 与 measurement_basis 必须同时存在".into())
        }
        (None, None) => {}
    }
    if request.budget.max_actions == 0 {
        out.push("budget.max_actions 必须 > 0".into());
    }
    // 增益自洽：total 必须等于四项之和。
    let gain = &report.decidability_gain;
    let sum = gain.newly_observed_axis_values
        + gain.newly_met_targets
        + gain.newly_decided_propositions
        + gain.newly_referenceable_laws;
    if gain.total != sum {
        out.push(format!(
            "decidability_gain.total={} 与四项之和 {sum} 不一致",
            gain.total
        ));
    }
    // 复算一致（最强一条）：从内嵌 prior + request 重跑核，逐字节相等。
    let recomputed = next_round_2(report.prior.as_ref(), request);
    if canonical(&recomputed) != canonical(report) {
        out.push(
            "报告与从内嵌 prior+request 复算的结果不一致：缺口/动作/收敛/增益/摘要必须由核重算"
                .into(),
        );
    }
    out
}

mod claims;
mod layers;

pub(crate) use claims::capability_claim_violations;

#[cfg(test)]
mod tests;
