//! 见证候选搜索。
//!
//! 输入是「想改动什么」与调用方声明的 probe（每条自带对象、观测量、失败条件与代价），
//! 输出是过滤后的候选集合。组件只做三件事：校验可复核性、核对预算、向 provider 取读数。
//! 它不发明预期方向与量级、不排序、不执行前向；缺项一律记 `missing` / `undetermined`。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::provider::{
    EvidenceProvider, FixtureProvider, Measurement, MeasurementRequest, Provenance,
    RealForwardConfig, RealForwardProvider,
};
use crate::SCHEMA_WITNESS_SET;

/// 改动的确切对象：层 / 张量 / 域 / 样本集。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Target {
    /// 对象标识（层名、张量名、域或样本集 id）。
    pub object: String,
    /// 对象种类（开放词表：layer / tensor / domain / sample_set / …）。
    pub object_kind: String,
}

/// 想改动什么。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Intent {
    /// 改动类别（开放词表：precision / structure / capacity / data / …）。
    pub kind: String,
    /// 改动描述。
    pub description: String,
    /// 声明涉及的对象（可选，用于复核候选是否落在同一改动范围内）。
    #[serde(default)]
    pub objects: Vec<Target>,
}

/// 测量预算。缺省表示该项不设上限。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Budget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_forwards: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_memory_gib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seconds: Option<u64>,
}

/// 预期可观测量的量级区间。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Magnitude {
    /// 下界。
    pub low: f64,
    /// 上界。
    pub high: f64,
    /// 单位。
    pub unit: String,
}

/// 预期可观测的量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Observable {
    /// 观测量名（开放词表）。
    pub name: String,
    /// 预期方向（开放词表：increase / decrease / unchanged / any / …）。
    pub direction: String,
    /// 预期量级；未声明时保持 `None`（记 missing，不补 0）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnitude: Option<Magnitude>,
}

/// 失败条件：假设错时先崩在哪个数字上。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Falsifier {
    /// 先崩的观测量名。
    pub metric: String,
    /// 可判定条件（例如 `value - reference > 0`）。
    pub condition: String,
    /// 假设错时最先崩的数字与方向说明。
    pub first_break: String,
}

/// 测量成本。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Cost {
    /// 前向次数；未知为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forwards: Option<u64>,
    /// 峰值显存（GiB）；未知为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_gib: Option<f64>,
    /// 预计时长（秒）；未知为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<u64>,
}

/// 调用方提交的一条候选声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Probe {
    /// probe id；同一请求内唯一。
    pub id: String,
    /// 改动的确切对象。
    pub target: Target,
    /// 对目标做了什么改动。
    pub change: String,
    /// 预期的观测量。
    pub observable: Observable,
    /// 失败条件。
    pub falsifier: Falsifier,
    /// 测量成本。
    pub cost: Cost,
}

/// 证据来源声明。已实现 `fixture` 与 `real_forward`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProviderDecl {
    /// provider 种类（开放词表；`fixture` / `real_forward`）。
    pub kind: String,
    /// fixture 的合成读数，按 probe id 索引。
    #[serde(default)]
    pub readings: BTreeMap<String, Measurement>,
    /// 真实前向 provider 的运行参数；`kind = real_forward` 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub real_forward: Option<RealForwardConfig>,
}

/// `witness.search` 的输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessRequest {
    /// 想改动什么。
    pub intent: Intent,
    /// 测量预算。
    pub budget: Budget,
    /// 证据来源。
    pub provider: ProviderDecl,
    /// 候选声明。
    #[serde(default)]
    pub probes: Vec<Probe>,
}

/// 候选附带的证据：四元组或明确的缺失状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Evidence {
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl From<Measurement> for Evidence {
    fn from(measurement: Measurement) -> Self {
        Self {
            status: measurement.status,
            value: measurement.value,
            reference: measurement.reference,
            uncertainty: measurement.uncertainty,
            provenance: measurement.provenance,
            reason: measurement.reason,
        }
    }
}

/// 一条通过结构检查的见证候选。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessCandidate {
    /// probe id。
    pub id: String,
    /// 改动的确切对象。
    pub target: Target,
    /// 对目标做了什么。
    pub change: String,
    /// 预期观测量。
    pub observable: Observable,
    /// 失败条件。
    pub falsifier: Falsifier,
    /// 测量成本。
    pub cost: Cost,
    /// `known` / `missing`。
    pub cost_status: String,
    /// 证据四元组。
    pub evidence: Evidence,
    /// `ready` / `missing` / `undetermined`。
    pub status: String,
}

/// 一条被排除的声明（不进入候选集合）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Rejected {
    /// 原 probe id。
    pub id: String,
    /// 机器可读代码。
    pub code: String,
    /// 原因。
    pub reason: String,
}

/// `witness.search` 的输出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WitnessSet {
    /// 契约标识。
    pub schema: String,
    /// 原样回显的改动意图。
    pub intent: Intent,
    /// 原样回显的预算。
    pub budget: Budget,
    /// `ready` / `partial` / `empty` / `needs_provider`。
    pub status: String,
    /// 通过检查的候选，保持声明顺序。
    #[serde(default)]
    pub candidates: Vec<WitnessCandidate>,
    /// 被排除的声明。
    #[serde(default)]
    pub rejected: Vec<Rejected>,
    /// 集合级说明。
    #[serde(default)]
    pub reasons: Vec<String>,
}

fn reject(probe: &Probe, code: &str, reason: &str) -> Rejected {
    Rejected {
        id: probe.id.clone(),
        code: code.into(),
        reason: reason.into(),
    }
}

/// 返回超出预算的维度说明；空表示未超或成本未知。
fn exceeded(budget: &Budget, cost: &Cost) -> Vec<String> {
    let mut out = Vec::new();
    if let (Some(limit), Some(value)) = (budget.max_forwards, cost.forwards) {
        if value > limit {
            out.push(format!("forwards {value} > {limit}"));
        }
    }
    if let (Some(limit), Some(value)) = (budget.max_memory_gib, cost.memory_gib) {
        if value > limit {
            out.push(format!("memory_gib {value} > {limit}"));
        }
    }
    if let (Some(limit), Some(value)) = (budget.max_seconds, cost.seconds) {
        if value > limit {
            out.push(format!("seconds {value} > {limit}"));
        }
    }
    out
}

fn cost_status(cost: &Cost) -> &'static str {
    if cost.forwards.is_some() && cost.memory_gib.is_some() && cost.seconds.is_some() {
        "known"
    } else {
        "missing"
    }
}

fn candidate_status(cost: &str, observable: &Observable, evidence: &Evidence) -> String {
    match evidence.status.as_str() {
        "missing" => "missing".into(),
        "undetermined" => "undetermined".into(),
        "ready" => {
            if evidence.value.is_none() || cost != "known" || observable.magnitude.is_none() {
                "undetermined".into()
            } else {
                "ready".into()
            }
        }
        _ => "undetermined".into(),
    }
}

/// `witness.search`：校验声明、核对预算、向 provider 取读数，返回候选集合。
pub fn search(request: &WitnessRequest) -> WitnessSet {
    let mut set = WitnessSet {
        schema: SCHEMA_WITNESS_SET.into(),
        intent: request.intent.clone(),
        budget: request.budget.clone(),
        status: "empty".into(),
        candidates: Vec::new(),
        rejected: Vec::new(),
        reasons: Vec::new(),
    };

    let provider: Box<dyn EvidenceProvider> = match request.provider.kind.as_str() {
        "fixture" => Box::new(FixtureProvider::new(request.provider.readings.clone())),
        "real_forward" => match request.provider.real_forward.clone() {
            Some(config) => Box::new(RealForwardProvider::new(config)),
            None => {
                set.reasons.push(
                    "provider `real_forward` 缺运行参数（python / script / models / corpus）；不猜测读数"
                        .into(),
                );
                set.status = "needs_provider".into();
                return set;
            }
        },
        other => {
            set.reasons.push(format!(
                "provider `{other}` 未实现；本组件只接受 `fixture` 与 `real_forward`，接入前不猜测读数"
            ));
            set.status = "needs_provider".into();
            return set;
        }
    };

    if request.probes.is_empty() {
        set.reasons
            .push("请求没有声明任何候选 probe".into());
        return set;
    }

    let mut accepted: Vec<&Probe> = Vec::new();
    let mut seen: Vec<&Probe> = Vec::new();
    for probe in &request.probes {
        if probe.id.trim().is_empty() {
            set.rejected
                .push(reject(probe, "no_id", "probe 没有 id，无法复核与去重"));
            continue;
        }
        if let Some(previous) = seen.iter().find(|seen| seen.id == probe.id) {
            if *previous == probe {
                // 同一候选重复提交：幂等跳过，不产生第二条。
                continue;
            }
            set.rejected.push(reject(
                probe,
                "duplicate_conflict",
                &format!(
                    "id `{}` 已用于另一条候选；同一 id 不能代表两个不同的改动",
                    probe.id
                ),
            ));
            continue;
        }
        seen.push(probe);

        if probe.target.object.trim().is_empty() || probe.target.object_kind.trim().is_empty() {
            set.rejected.push(reject(
                probe,
                "no_target",
                "没有给出改动的确切对象（object / object_kind）",
            ));
            continue;
        }
        if probe.change.trim().is_empty() {
            set.rejected
                .push(reject(probe, "empty_change", "没有说明对目标做了什么改动"));
            continue;
        }
        if probe.observable.name.trim().is_empty() {
            set.rejected
                .push(reject(probe, "no_observable", "没有声明要观测的量"));
            continue;
        }
        if probe.falsifier.metric.trim().is_empty()
            || probe.falsifier.condition.trim().is_empty()
            || probe.falsifier.first_break.trim().is_empty()
        {
            set.rejected.push(reject(
                probe,
                "unresolvable_falsifier",
                "失败条件不可判定：metric / condition / first_break 必须都能落到具体数字",
            ));
            continue;
        }
        let over = exceeded(&request.budget, &probe.cost);
        if !over.is_empty() {
            set.rejected.push(reject(
                probe,
                "over_budget",
                &format!("超出预算：{}", over.join("、")),
            ));
            continue;
        }
        accepted.push(probe);
    }

    if accepted.is_empty() {
        set.reasons
            .push("没有任何候选通过对象/可观测/失败条件/预算检查".into());
        return set;
    }

    // 先一次性准备（真实 provider 在这里跑完所有前向），再逐条取读数。
    let requests: Vec<MeasurementRequest> = accepted
        .iter()
        .map(|probe| MeasurementRequest {
            probe: probe.id.clone(),
            target: probe.target.clone(),
            change: probe.change.clone(),
            observable: probe.observable.name.clone(),
        })
        .collect();
    provider.prepare(&requests);

    for (probe, request) in accepted.iter().zip(requests.iter()) {
        let cost = cost_status(&probe.cost);
        let measurement = provider.measure(request);
        let evidence = Evidence::from(measurement);
        let status = candidate_status(cost, &probe.observable, &evidence);
        set.candidates.push(WitnessCandidate {
            id: probe.id.clone(),
            target: probe.target.clone(),
            change: probe.change.clone(),
            observable: probe.observable.clone(),
            falsifier: probe.falsifier.clone(),
            cost: probe.cost.clone(),
            cost_status: cost.into(),
            evidence,
            status,
        });
    }

    let all_ready = set.candidates.iter().all(|c| c.status == "ready");
    set.status = if all_ready { "ready" } else { "partial" }.into();
    if !all_ready {
        set.reasons.push(
            "部分候选缺少读数或量级，状态记为 missing/undetermined，未补 0".into(),
        );
    }
    set
}

#[cfg(test)]
mod tests;
