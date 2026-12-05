//! 自告知账本 `atlas.self_report/1`。
//!
//! 一条自答不是一句话，而是一个五元组：层级、问题、值、成本、provenance，
//! 外加可靠性、null、允许用途与“答不了什么”。账本把三索引角色卡摊平成
//! 可被查询规划器消费的条目；`U/P` 条目仍然保留，只是不允许进入决策。
//!
//! 设计不变量在这里被**推导**而不是被信任：`allowed_use` 由可靠性代数重算，
//! 输入只能比推导结果更保守，不能更激进。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::cost::{default_cost, Cost};
use crate::error::LedgerError;
use crate::reliability::{
    admit, evidence_guard, AllowedUse, Band, Level, Reliability, ReliabilityType,
};
use crate::role::{RoleArtifact, RoleCard, RoleStatus};

/// 自告知账本的 schema 标识。
pub const SCHEMA_SELF_REPORT: &str = "atlas.self_report/1";

/// 来源证据：模型、语料、批次与 seed。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// 模型标识。
    pub model: String,
    /// 语料标识。
    pub corpus: String,
    /// 批次/datum id（可为空）。
    #[serde(default)]
    pub batch: String,
    /// 测量 seed。
    #[serde(default)]
    pub seed: Option<u64>,
    /// 指向 L1/L2 证据的 id 列表；L3 必须非空。
    #[serde(default)]
    pub evidence: Vec<String>,
}

/// 一条自答。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SelfReportEntry {
    /// 条目 id。
    pub id: String,
    /// 数据层级。
    pub level: Level,
    /// 问题。
    pub question: String,
    /// 值（自由结构；三索引卡要求 factors 与 role 同时出现）。
    pub value: Value,
    /// 计算成本。
    pub cost: Cost,
    /// 来源。
    pub provenance: Provenance,
    /// 可靠性。
    pub reliability: Reliability,
    /// 匹配 null（原样保留）。
    #[serde(default)]
    pub null: Option<Value>,
    /// 允许用途；由可靠性代数重算。
    pub allowed_use: AllowedUse,
    /// 明确答不了的部分。
    #[serde(default)]
    pub cannot_answer: Option<String>,
    /// 用于决策阈值的统计量。
    #[serde(default)]
    pub statistic: Option<f64>,
    /// 决策阈值（例如 0）。
    #[serde(default)]
    pub threshold: Option<f64>,
    /// 决策翻转的效用差（VoI 用）。
    #[serde(default)]
    pub swing: Option<f64>,
    /// 当前使用点离线性化中心的距离（B 类型用）。
    #[serde(default)]
    pub distance: Option<f64>,
}

/// 账本里答不了的问题。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Unanswered {
    /// 对应条目 id。
    pub id: String,
    /// 问题。
    pub question: String,
    /// 答不了的原因。
    pub reason: String,
}

/// 自告知账本。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SelfReportLedger {
    /// schema 标识。
    #[serde(default = "ledger_schema")]
    pub schema: String,
    /// 模型标识。
    pub model: String,
    /// 语料标识。
    pub corpus: String,
    /// 自答条目。
    #[serde(default)]
    pub reports: Vec<SelfReportEntry>,
    /// 答不了的问题（与 reports 中 `cannot_answer` 对应）。
    #[serde(default)]
    pub unanswered: Vec<Unanswered>,
}

fn ledger_schema() -> String {
    SCHEMA_SELF_REPORT.to_string()
}

/// 由三索引角色卡生成账本。
/// 自告知账本的来源校验：`role` 与 `extra` 至少给一个。
///
/// 拆成独立函数（不绑请求包）是为了让 operation 把 `role` / `extra` 留成独立端口——
/// 它们都是上游步骤的产物，塞进一个必须整体内联的请求包就接不上了。
pub fn validate_report_source(has_role: bool, has_extra: bool) -> Result<(), LedgerError> {
    if !has_role && !has_extra {
        return Err(LedgerError::Invalid(
            "自告知账本没有任何来源：给 `role` 或 `extra` 之一".to_string(),
        ));
    }
    Ok(())
}

/// 把 role 产物的数据点与裁决卡整理成自告知账本条目；`allowed_use` 由条目字段推导，无法回答的卡进入 `unanswered`。
pub fn from_role(role: &RoleArtifact) -> Result<SelfReportLedger, LedgerError> {
    let seeds: std::collections::BTreeMap<&str, Option<u64>> = role
        .data
        .iter()
        .map(|point| (point.id.as_str(), point.seed))
        .collect();
    let costs: std::collections::BTreeMap<&str, Cost> = role
        .data
        .iter()
        .map(|point| (point.id.as_str(), point.cost.clone()))
        .collect();

    let mut reports = Vec::new();
    let mut unanswered = Vec::new();
    for card in &role.cards {
        let (value, statistic, cannot_answer) = card_value(card);
        let mut entry = SelfReportEntry {
            id: card.id.clone(),
            level: Level::L2,
            question: format!(
                "数据 {} 对任务 {} 通过变量 {} 的作用强度",
                card.data, card.task, card.variable
            ),
            value,
            cost: card.cost.clone(),
            provenance: Provenance {
                model: role.model.clone(),
                corpus: role.corpus.clone(),
                batch: card.data.clone(),
                seed: seeds.get(card.data.as_str()).copied().flatten(),
                evidence: vec![card.id.clone()],
            },
            reliability: card.reliability.clone(),
            null: card.null.clone(),
            allowed_use: AllowedUse::ReportOnly,
            cannot_answer: cannot_answer.clone(),
            statistic,
            threshold: Some(0.0),
            swing: Some(1.0),
            distance: card.role.map(f64::abs),
        };
        entry.allowed_use = derive_allowed_use(&entry)?;
        if let Some(reason) = cannot_answer {
            unanswered.push(Unanswered {
                id: entry.id.clone(),
                question: entry.question.clone(),
                reason,
            });
        }
        reports.push(entry);
    }

    for missing in &role.missing {
        let id = format!(
            "role:{}:{}:{}:missing",
            missing.data, missing.task, missing.variable
        );
        let reason = format!("缺因子：{}", missing.missing.join(", "));
        let entry = SelfReportEntry {
            id: id.clone(),
            level: Level::L2,
            question: format!(
                "数据 {} 对任务 {} 通过变量 {} 的作用强度",
                missing.data, missing.task, missing.variable
            ),
            value: json!({
                "role": null,
                "factors": {"g_z": null, "g_f": null, "G_vv": null},
                "missing": missing.missing,
            }),
            cost: costs
                .get(missing.data.as_str())
                .cloned()
                .unwrap_or_else(default_cost),
            provenance: Provenance {
                model: role.model.clone(),
                corpus: role.corpus.clone(),
                batch: missing.data.clone(),
                seed: seeds.get(missing.data.as_str()).copied().flatten(),
                evidence: Vec::new(),
            },
            reliability: Reliability {
                kind: ReliabilityType::U,
                radius: role.linearization_radius,
                n: None,
                band: None,
                cond_g: None,
            },
            null: None,
            allowed_use: AllowedUse::Exploration,
            cannot_answer: Some(reason.clone()),
            statistic: None,
            threshold: Some(0.0),
            swing: Some(1.0),
            distance: None,
        };
        unanswered.push(Unanswered {
            id,
            question: entry.question.clone(),
            reason,
        });
        reports.push(entry);
    }

    // 显式投影下的数据级标量是 L3 组织结论：它只能以底层卡片为证据存在。
    // 没有卡片支撑的标量不会凭空生成条目。
    for scalar in &role.data_scalars {
        let contributing: Vec<&RoleCard> = role
            .cards
            .iter()
            .filter(|card| {
                card.data == scalar.data
                    && card.scalar.is_some()
                    && card.projection.as_deref() == Some(scalar.projection.as_str())
            })
            .collect();
        if contributing.is_empty() {
            continue;
        }
        let evidence: Vec<String> = contributing.iter().map(|card| card.id.clone()).collect();
        // 同一 datum 的卡片共享同一组 seed，逐 seed 求和后再取 band；
        // 不能把卡片当独立测量做方差相加（那会忽略协方差并把 n 膨胀成 n×cards）。
        let projection = role
            .projection
            .as_ref()
            .expect("data_scalars 只在显式投影下出现");
        let sample_count = contributing
            .iter()
            .map(|card| card.role_samples.len())
            .max()
            .unwrap_or(0);
        let samples: Option<Vec<f64>> = if sample_count > 0
            && contributing
                .iter()
                .all(|card| card.role_samples.len() == sample_count)
        {
            let mut sums = vec![0.0; sample_count];
            let mut complete = true;
            for card in &contributing {
                match (
                    projection.task_weights.get(&card.task).copied(),
                    projection.variable_weights.get(&card.variable).copied(),
                ) {
                    (Some(wt), Some(wv)) => {
                        for (sum, sample) in sums.iter_mut().zip(&card.role_samples) {
                            *sum += wt * wv * sample;
                        }
                    }
                    _ => {
                        complete = false;
                        break;
                    }
                }
            }
            complete.then_some(sums)
        } else {
            None
        };
        let reliability = match &samples {
            Some(samples) => {
                let n = samples.len();
                let mean = samples.iter().sum::<f64>() / n as f64;
                let sd = (samples
                    .iter()
                    .map(|sample| (sample - mean).powi(2))
                    .sum::<f64>()
                    / (n - 1) as f64)
                    .sqrt();
                let band = Band {
                    lo: mean - sd,
                    hi: mean + sd,
                };
                band.validate()?;
                let kind = if contributing.iter().any(|card| {
                    matches!(
                        card.reliability.kind,
                        ReliabilityType::U | ReliabilityType::P
                    )
                }) {
                    ReliabilityType::U
                } else {
                    ReliabilityType::S
                };
                Reliability {
                    kind,
                    radius: None,
                    n: Some(n),
                    band: Some(band),
                    cond_g: contributing
                        .iter()
                        .filter_map(|card| card.cond_g)
                        .reduce(f64::max),
                }
            }
            None => {
                let mut reliability = contributing[0].reliability.clone();
                for card in &contributing[1..] {
                    reliability = reliability.combine(&card.reliability)?;
                }
                reliability
            }
        };
        let mut entry = SelfReportEntry {
            id: format!("scalar:{}:{}", scalar.data, scalar.projection),
            level: Level::L3,
            question: format!(
                "投影 {} 下数据 {} 的聚合作用强度",
                scalar.projection, scalar.data
            ),
            value: {
                let mut value = json!({
                    "scalar": scalar.value,
                    "projection": scalar.projection,
                    "n_cards": scalar.n_cards,
                    "cards": evidence,
                });
                if let Some(samples) = &samples {
                    value["samples"] = json!(samples);
                }
                value
            },
            cost: costs
                .get(scalar.data.as_str())
                .cloned()
                .unwrap_or_else(default_cost),
            provenance: Provenance {
                model: role.model.clone(),
                corpus: role.corpus.clone(),
                batch: scalar.data.clone(),
                seed: seeds.get(scalar.data.as_str()).copied().flatten(),
                evidence,
            },
            reliability,
            null: None,
            allowed_use: AllowedUse::ReportOnly,
            cannot_answer: None,
            statistic: Some(scalar.value),
            threshold: Some(0.0),
            swing: Some(1.0),
            distance: Some(scalar.value.abs()),
        };
        entry.allowed_use = derive_allowed_use(&entry)?;
        reports.push(entry);
    }

    let ledger = SelfReportLedger {
        schema: SCHEMA_SELF_REPORT.to_string(),
        model: role.model.clone(),
        corpus: role.corpus.clone(),
        reports,
        unanswered,
    };
    ledger.validate()?;
    Ok(ledger)
}

fn card_value(card: &RoleCard) -> (Value, Option<f64>, Option<String>) {
    let note = card.note.clone();
    let value = json!({
        "role": card.role,
        "scalar": card.scalar,
        "projection": card.projection,
        "status": card.status,
        "loss": card.loss,
        "novelty": card.novelty,
        "redundancy": card.redundancy,
        "influence_profile": card.influence_profile,
        "factors": {
            "g_z": card.g_z,
            "g_f": card.g_f,
            "G_vv": card.g_vv,
            "cond_g": card.cond_g,
        },
    });
    let cannot = if card.role.is_none() {
        Some(match card.status {
            RoleStatus::MissingFactors => "缺 g_z 或 g_f".to_string(),
            RoleStatus::DimensionMismatch => "g_z/g_f/G_vv 维度不一致".to_string(),
            RoleStatus::Singular => "G_vv 奇异，无法求逆".to_string(),
            _ => note.unwrap_or_else(|| "role 未计算".to_string()),
        })
    } else {
        None
    };
    (value, card.role, cannot)
}

/// 由可靠性代数推导允许用途。
///
/// 顺序：先按距离降级 `B`，再对 `L3` 做证据护栏，最后看半径/band/阈值。
pub fn derive_allowed_use(entry: &SelfReportEntry) -> Result<AllowedUse, LedgerError> {
    entry.reliability.validate()?;
    let mut reliability = entry.reliability.clone();
    if let Some(distance) = entry.distance {
        reliability = reliability.enforce_radius(distance)?;
    }
    reliability = evidence_guard(entry.level, reliability, &entry.provenance.evidence);
    Ok(admit(&reliability, entry.statistic, entry.threshold))
}

/// 把条目校正到“推导用途”；输入只能更保守。
pub fn normalize_entry(mut entry: SelfReportEntry) -> Result<SelfReportEntry, LedgerError> {
    let declared = entry.allowed_use;
    let derived = derive_allowed_use(&entry)?;
    if declared.is_stronger_than(derived) {
        return Err(LedgerError::Invariant(format!(
            "条目 {} 声明 allowed_use={:?}，可靠性只允许 {:?}",
            entry.id, declared, derived
        )));
    }
    entry.allowed_use = derived;
    Ok(entry)
}

impl SelfReportLedger {
    /// 声明“未校准的跨模型迁移”：所有条目按 `E → P` 降级，并重算用途。
    ///
    /// 这是 §20.3 的传播规则；调用方必须显式声明跨模型，不能默认套用本模型结论。
    pub fn apply_cross_model(&mut self) -> Result<(), LedgerError> {
        for entry in &mut self.reports {
            entry.reliability = entry.reliability.clone().cross_model();
            let allowed = derive_allowed_use(entry)?;
            entry.allowed_use = allowed;
        }
        self.validate()
    }

    /// 校验：schema、id 唯一、问题非空、成本与可靠性合法、用途不越过推导。
    pub fn validate(&self) -> Result<(), LedgerError> {
        if self.schema != SCHEMA_SELF_REPORT {
            return Err(LedgerError::invalid(
                "schema",
                format!("应为 {SCHEMA_SELF_REPORT}，得到 {}", self.schema),
            ));
        }
        let mut ids = BTreeSet::new();
        for entry in &self.reports {
            if entry.id.trim().is_empty() {
                return Err(LedgerError::invalid("reports.id", "不能为空"));
            }
            if !ids.insert(entry.id.clone()) {
                return Err(LedgerError::invalid(
                    "reports.id",
                    format!("{} 重复", entry.id),
                ));
            }
            if entry.question.trim().is_empty() {
                return Err(LedgerError::invalid(
                    "reports.question",
                    format!("{} 为空", entry.id),
                ));
            }
            entry.cost.validate()?;
            let derived = derive_allowed_use(entry)?;
            if entry.allowed_use.is_stronger_than(derived) {
                return Err(LedgerError::Invariant(format!(
                    "条目 {} 的 allowed_use 强于可靠性允许的 {:?}",
                    entry.id, derived
                )));
            }
        }
        Ok(())
    }

    /// 合并另一份账本：模型/语料必须一致，id 不得重复；逐条重算用途。
    pub fn merge(&mut self, extra: SelfReportLedger) -> Result<(), LedgerError> {
        extra.validate()?;
        if self.model != extra.model || self.corpus != extra.corpus {
            return Err(LedgerError::Incompatible(format!(
                "合并账本的 model/corpus 不同：{}/{} vs {}/{}",
                self.model, self.corpus, extra.model, extra.corpus
            )));
        }
        let mut known: BTreeSet<String> = self.reports.iter().map(|e| e.id.clone()).collect();
        for entry in extra.reports {
            if !known.insert(entry.id.clone()) {
                return Err(LedgerError::Invalid(format!(
                    "合并时条目 id {} 重复",
                    entry.id
                )));
            }
            self.reports.push(normalize_entry(entry)?);
        }
        let mut known_unanswered: BTreeSet<String> =
            self.unanswered.iter().map(|u| u.id.clone()).collect();
        for item in extra.unanswered {
            if known_unanswered.insert(item.id.clone()) {
                self.unanswered.push(item);
            }
        }
        self.validate()
    }

    /// 逐条重算用途，并把声明过强的条目拒掉。
    pub fn normalize(&mut self) -> Result<(), LedgerError> {
        for entry in &mut self.reports {
            *entry = normalize_entry(entry.clone())?;
        }
        self.validate()
    }

    /// 决策条目（`allowed_use=decision`）。
    pub fn decision_entries(&self) -> impl Iterator<Item = &SelfReportEntry> {
        self.reports
            .iter()
            .filter(|entry| entry.allowed_use == AllowedUse::Decision)
    }
}

#[cfg(test)]
mod tests;
