//! 能力账本的版本化数据模型与 JSON Schema 生成。
//!
//! 六种 kind 全部落在新前缀 `atlas.capability_ledger_*` 下（选择理由见 crate 文档）：
//!
//! | kind | Rust 类型 | 回答什么 |
//! |---|---|---|
//! | `capability_ledger_entry` | [`LedgerEntry`] | 一条可查询的测量事实 |
//! | `capability_ledger_slot` | [`CapabilitySlot`] | 这条事实落在哪个位置（主体/轴/范围） |
//! | `capability_ledger_evidence` | [`EvidenceGrade`] | 证据硬到什么程度（R 与 T 的分档） |
//! | `capability_ledger_delta` | [`DeltaNll`] | 两条 NLL 事实之间的差 |
//! | `capability_ledger_recovery` | [`Recovery`] | 合并收益在重量化后还剩多少 |
//! | `capability_ledger_map` | [`ModuleMapSummary`] | 逐模块地图的覆盖率与可加性 |
//!
//! 版本化不是装饰：每个对象都带 `schema` 字段，存储层在追加时校验它。
//! 将来改字段就改版本号，旧文件不会被新代码静默解释。

use std::collections::BTreeMap;

use schemars::schema_for;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::compare::{DeltaNll, ModuleMapSummary, Recovery};

/// 账本条目的 schema 标识。
pub const SCHEMA_ENTRY: &str = "atlas.capability_ledger_entry/1";
/// 能力位置的 schema 标识。
pub const SCHEMA_SLOT: &str = "atlas.capability_ledger_slot/1";
/// 证据等级的 schema 标识。
pub const SCHEMA_EVIDENCE: &str = "atlas.capability_ledger_evidence/1";
/// 跨条目 NLL 差值的 schema 标识。
pub const SCHEMA_DELTA: &str = "atlas.capability_ledger_delta/1";
/// 恢复率的 schema 标识。
pub const SCHEMA_RECOVERY: &str = "atlas.capability_ledger_recovery/1";
/// 逐模块地图摘要的 schema 标识。
pub const SCHEMA_MAP: &str = "atlas.capability_ledger_map/1";

/// 可导出的能力账本 kind。
pub const SCHEMA_KINDS: [&str; 6] = [
    "capability_ledger_entry",
    "capability_ledger_slot",
    "capability_ledger_evidence",
    "capability_ledger_delta",
    "capability_ledger_recovery",
    "capability_ledger_map",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 6] = [
    ("capability_ledger_entry", SCHEMA_ENTRY),
    ("capability_ledger_slot", SCHEMA_SLOT),
    ("capability_ledger_evidence", SCHEMA_EVIDENCE),
    ("capability_ledger_delta", SCHEMA_DELTA),
    ("capability_ledger_recovery", SCHEMA_RECOVERY),
    ("capability_ledger_map", SCHEMA_MAP),
];

/// 由产物里的 `schema` 标识反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "capability_ledger_entry" => serde_json::to_value(schema_for!(LedgerEntry)).ok(),
        "capability_ledger_slot" => serde_json::to_value(schema_for!(CapabilitySlot)).ok(),
        "capability_ledger_evidence" => serde_json::to_value(schema_for!(EvidenceGrade)).ok(),
        "capability_ledger_delta" => serde_json::to_value(schema_for!(DeltaNll)).ok(),
        "capability_ledger_recovery" => serde_json::to_value(schema_for!(Recovery)).ok(),
        "capability_ledger_map" => serde_json::to_value(schema_for!(ModuleMapSummary)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

/// 这条事实落在哪个位置：主体 / 轴 / 范围，加上开放属性表。
///
/// `axis` 是开放的词表（`nll`、`delta_nll`、`kld`、`top1_agreement`、`ppl_ratio`、
/// `bits_per_weight`…），Rust 不枚举。`attributes` 承载格式细节
/// （`format`、`group_size`、`container_bytes`…），避免每加一种压缩格式就改结构。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilitySlot {
    /// 契约标识。
    pub schema: String,
    /// 主体：模型或实验对象（例如 `Bonsai2`、`Clover-35B-A3B-Preview`）。
    pub subject: String,
    /// 能力轴：测的是什么。
    pub axis: String,
    /// 范围：实验臂、模块名、压缩档名等。
    pub scope: String,
    /// 数值单位；无量纲时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 开放属性表：格式、分组大小、容器字节数等。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, String>,
}

impl CapabilitySlot {
    /// 构造一个位置。
    pub fn new(
        subject: impl Into<String>,
        axis: impl Into<String>,
        scope: impl Into<String>,
    ) -> Self {
        Self {
            schema: SCHEMA_SLOT.to_string(),
            subject: subject.into(),
            axis: axis.into(),
            scope: scope.into(),
            unit: None,
            attributes: BTreeMap::new(),
        }
    }

    /// 设置单位。
    pub fn with_unit(mut self, unit: impl Into<String>) -> Self {
        self.unit = Some(unit.into());
        self
    }

    /// 写入一个开放属性。
    pub fn with_attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// 稳定 key：`subject/axis/scope`。同一位置默认只有一条事实（后写覆盖先写）。
    pub fn key(&self) -> String {
        format!("{}/{}/{}", self.subject, self.axis, self.scope)
    }
}

/// 证据硬度的三档。
///
/// 判据来自全项目精度审计：分辨率 `R` 必须 ≤ 判据阈值 `T/100`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceClass {
    /// `R ≤ T/100`：分辨率比判据细两个数量级。
    Resolved,
    /// `T/100 < R ≤ T/10`：只有一个数量级的余量。
    Marginal,
    /// `R > T/10`，或 `T = 0`：结论必须降级为 `bounded`，直到重跑。
    Blocked,
}

impl EvidenceClass {
    /// 稳定字符串（与序列化一致）。
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resolved => "resolved",
            Self::Marginal => "marginal",
            Self::Blocked => "blocked",
        }
    }
}

/// 一条事实的证据等级：分辨率 `R`、判据阈值 `T`、由此算出的档位。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceGrade {
    /// 契约标识。
    pub schema: String,
    /// 产物的落盘/打印分辨率 `R`（同单位）。
    pub resolution: f64,
    /// 判据阈值 `T`（同单位）。`T = 0` 一律判 `blocked`。
    pub threshold: f64,
    /// 由 `R`/`T` 算出的档位。
    pub class: EvidenceClass,
    /// 是否为逐位相同（`None` 表示未声明；禁止用「打印下相同」替代它）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bit_exact: Option<bool>,
}

impl EvidenceGrade {
    /// 按 `R ≤ T/100` / `T/10` 分档。
    ///
    /// - `R ≤ T/100` → `resolved`
    /// - `T/100 < R ≤ T/10` → `marginal`
    /// - `R > T/10` 或 `T = 0` 或任何非有限值 → `blocked`
    pub fn new(resolution: f64, threshold: f64) -> Self {
        let class = classify(resolution, threshold);
        Self {
            schema: SCHEMA_EVIDENCE.to_string(),
            resolution,
            threshold,
            class,
            bit_exact: None,
        }
    }

    /// 声明逐位相同。
    pub fn with_bit_exact(mut self, bit_exact: bool) -> Self {
        self.bit_exact = Some(bit_exact);
        self
    }

    /// 合并两条证据：取更粗的分辨率与更严的阈值，`bit_exact` 只有两边都为真才为真。
    ///
    /// 任一侧没有等级时返回另一侧；两侧都没有时返回 `None`。
    pub fn combine(left: Option<&Self>, right: Option<&Self>) -> Option<Self> {
        match (left, right) {
            (None, None) => None,
            (Some(one), None) | (None, Some(one)) => Some(one.clone()),
            (Some(a), Some(b)) => {
                let mut merged = Self::new(a.resolution.max(b.resolution), a.threshold.min(b.threshold));
                merged.bit_exact = match (a.bit_exact, b.bit_exact) {
                    (Some(true), Some(true)) => Some(true),
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    _ => None,
                };
                Some(merged)
            }
        }
    }
}

fn classify(resolution: f64, threshold: f64) -> EvidenceClass {
    if !resolution.is_finite()
        || !threshold.is_finite()
        || threshold <= 0.0
        || resolution < 0.0
    {
        return EvidenceClass::Blocked;
    }
    if resolution <= threshold / 100.0 {
        EvidenceClass::Resolved
    } else if resolution <= threshold / 10.0 {
        EvidenceClass::Marginal
    } else {
        EvidenceClass::Blocked
    }
}

/// 数值的估计量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Estimate {
    /// 标准误。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub se: Option<f64>,
    /// 样本数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
}

impl Estimate {
    /// 构造估计量。
    pub fn new(se: Option<f64>, n: Option<u64>) -> Self {
        Self { se, n }
    }
}

/// 事实的出处：文件/产物 + 选择器，便于重放。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// 来源路径或产物名（由调用方传入，组件不内置绝对路径）。
    pub source: String,
    /// 在来源里怎么找到它：JSON 字段、实验臂标签、日志指标名、行号等。
    pub selector: String,
    /// 可选备注（例如「同一份字节」「derived from …」）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

impl Provenance {
    /// 构造出处。
    pub fn new(source: impl Into<String>, selector: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            selector: selector.into(),
            note: None,
        }
    }

    /// 附备注。
    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.note = Some(note.into());
        self
    }
}

/// 一条能力事实。
///
/// `value` 永远有值：取不到的读数不落成 `0`，而是根本不写这条 entry。
/// 这样查询层看到的每条记录都是真实测量，不需要再区分「0 分」与「没测」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LedgerEntry {
    /// 契约标识。
    pub schema: String,
    /// 查询 key；默认 `subject/axis/scope`，同一 key 后写覆盖先写。
    pub key: String,
    /// 事实位置。
    pub slot: CapabilitySlot,
    /// 测量值。
    pub value: f64,
    /// 估计量（标准误、样本数）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<Estimate>,
    /// 证据等级；没有可声明的判据阈值时为 `None`（不伪造）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<EvidenceGrade>,
    /// 出处。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Provenance>,
    /// 标签（`repeat`、`derived`、`compression`…），用于筛选。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

impl LedgerEntry {
    /// 由位置与数值构造入口。
    pub fn new(slot: CapabilitySlot, value: f64) -> Self {
        let key = slot.key();
        Self {
            schema: SCHEMA_ENTRY.to_string(),
            key,
            slot,
            value,
            estimate: None,
            evidence: None,
            provenance: None,
            tags: Vec::new(),
        }
    }

    /// 覆盖 key（同一位置需要保留多个读数时使用，例如不同 seed）。
    pub fn with_key(mut self, key: impl Into<String>) -> Self {
        self.key = key.into();
        self
    }

    /// 设置估计量。
    pub fn with_estimate(mut self, estimate: Estimate) -> Self {
        self.estimate = Some(estimate);
        self
    }

    /// 设置证据等级。
    pub fn with_evidence(mut self, evidence: EvidenceGrade) -> Self {
        self.evidence = Some(evidence);
        self
    }

    /// 设置出处。
    pub fn with_provenance(mut self, provenance: Provenance) -> Self {
        self.provenance = Some(provenance);
        self
    }

    /// 追加标签。
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.push(tag.into());
        self
    }

    /// 校验 schema 版本。
    pub fn check_schema(&self) -> Result<(), crate::LedgerError> {
        if self.schema == SCHEMA_ENTRY {
            Ok(())
        } else {
            Err(crate::LedgerError::UnknownSchema {
                expected: SCHEMA_ENTRY,
                got: self.schema.clone(),
            })
        }
    }
}

#[cfg(test)]
mod tests;
