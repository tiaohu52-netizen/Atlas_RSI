//! 观测见证的**核对型生产者**：读上游观测产物 → 重算摘要 → 逐键核对口径 → 才写见证。
//!
//! Z1 的断点不在判定侧（[`super::observation`] 的口径块与 `atlas_compute::verdict` 早已在盘，
//! 拦截顺序也没变），而在生产侧：`ContrastObservation::from_declared` 永远产不出 `witness`，
//! 于是 `atlas response contrast` 读数的比较路径 100% 停在 `undetermined` 且不带差值。
//! 本模块补的就是这条边 —— **不新增判定语义、不放宽任何闸**：
//!
//! - 出处仍只能由**产出路径**决定：[`super::observation::ContrastObservation::from_declared`]
//!   依旧只到 `declared` / `unknown`；只有 [`check_witness`] 返回
//!   [`WitnessCheck::Verified`] 才允许写 `witness`。
//! - 核对不通过 ⇒ 不写见证，把「哪里不符 / 缺什么」如实写进报告的 `missing`；
//!   比较层照旧判定：两侧已知字段不同 ⇒ `incomparable`，其余 ⇒ `undetermined`。
//! - 见证口径**只带上游产物实际记录的键**：批次声明了而产物没记录的字段，属于未经核对的
//!   声明，直接拒绝（不静默丢掉、也不升级）。产物没记录的其它键保持缺失，
//!   到比较层就是「缺少事实」，由 verdict 点名。
//! - 见证只点名「口径出自哪份产物、那份字节当时是什么」；它**不**证明那份产物真的执行过
//!   前向，也不证明批次的数值来自那份产物。这条边界由报告 `uncertainty_scope` 带上。
//!
//! 口径键名与 worker / bundle 同源（PROTOCOL「逐行样本成员」那条）：
//! `caliber.extra.samples_per_pathway[<通路>]`（或整体的 `samples`）、`eval_pos`、
//! `invocation_per_pathway`、`phase`、`cache_position`、`source_dtype`、`device`、
//! `batch_identity`。缺的就是缺，不从别处猜。

use std::collections::BTreeMap;

use atlas_compute::ContextOrigin;
use atlas_core::{BundleMeta, SCHEMA_BUNDLE};
use serde_json::{Map, Value};

use super::super::{ResponseBatch, ResponseObservation, ResponseSample};
use super::observation::{ContrastObservation, ObservationWitness};

/// 批次里声明上游观测产物的键：`meta.observation_source`。
///
/// 它是**声明** —— 写在这里的摘要只是「调用方认为上游产物长什么样」，
/// 必须被本模块重算并核对之后才能变成见证。
pub const POINTER_KEY: &str = "observation_source";

/// 指针的读取结果。`Incomplete` 逐项点名缺什么，不猜。
#[derive(Debug, Clone, PartialEq)]
pub enum PointerRead {
    /// 批次没有声明上游产物：不尝试核对，口径只能停在声明档。
    Absent,
    /// 声明了，但三项定位符不齐。
    Incomplete {
        /// 缺失的定位项说明；每项点名 `meta.observation_source` 里缺少的键（artifact / digest / schema），不猜值。
        gaps: Vec<String>,
    },
    /// 三项齐全，可以核对。
    Declared(ObservationWitness),
}

/// 从批次 `meta.observation_source` 读出上游指针。
pub fn pointer_from_batch(batch: &ResponseBatch) -> PointerRead {
    let Some(value) = batch.meta.get(POINTER_KEY) else {
        return PointerRead::Absent;
    };
    let Some(object) = value.as_object() else {
        return PointerRead::Incomplete {
            gaps: vec![format!(
                "`meta.{POINTER_KEY}` 必须是对象（artifact / digest / schema），实际是{}",
                json_shape(value)
            )],
        };
    };
    let field = |name: &str| {
        object
            .get(name)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    };
    let mut gaps = Vec::new();
    for (name, what) in [
        ("artifact", "路径（见证必须点名它出自哪份产物）"),
        ("digest", "SHA-256 摘要（核对时重算并逐字节比对）"),
        ("schema", "上游产物的 schema"),
    ] {
        if field(name).is_none() {
            gaps.push(format!("`meta.{POINTER_KEY}.{name}` 缺失或为空：{what}"));
        }
    }
    if !gaps.is_empty() {
        return PointerRead::Incomplete { gaps };
    }
    PointerRead::Declared(ObservationWitness {
        artifact: field("artifact").unwrap_or_default(),
        digest: field("digest").unwrap_or_default(),
        schema: field("schema").unwrap_or_default(),
    })
}

/// 已打开的上游观测产物：路径、**重算过的**摘要、解析后的内容。
///
/// 摘要是调用方（唯一 `atlas` 二进制）对文件字节重新计算后带进来的：本模块不碰文件系统，
/// 但核对仍然真实 —— 声明摘要与重算摘要不一致就在这里被拒。
#[derive(Debug, Clone, PartialEq)]
pub struct UpstreamArtifact<'a> {
    /// 实际打开的产物路径（写进 `witness.artifact`）。
    pub path: &'a str,
    /// 调用方对产物字节重算的 `sha256:<hex>`。
    pub digest: &'a str,
    /// 解析后的产物 JSON（`atlas.bundle/2` 裸对象；worker 的 `{"bundle": …}` 由调用方剥壳）。
    pub value: &'a Value,
}

/// 核对通过的产出。
#[derive(Debug, Clone, PartialEq)]
pub struct Attested {
    /// 出处为 `witness` 的口径（只带上游产物记录过的键）。
    pub observation: ContrastObservation,
    /// 上游产物实际记录、且与批次声明核对一致的口径键。
    pub attested: Vec<String>,
    /// 上游产物**没有**记录的口径键（保持缺失；比较时会点名为缺少事实）。
    pub absent: Vec<String>,
    /// 选中的通路标签（按 `samples_per_pathway` 取样本时）；整体 `samples` 时为空。
    pub pathway: Option<String>,
}

/// 核对结果。只有 `Verified` 才允许写 [`ObservationWitness`]。
#[derive(Debug, Clone, PartialEq)]
pub enum WitnessCheck {
    /// 核对通过。
    Verified(Attested),
    /// **核对不上**：声明的摘要 / schema / 口径字段与上游产物矛盾。
    Conflict {
        /// 核对不上的口径字段名，如 `digest` / `schema` / `artifact`。
        fields: Vec<String>,
        /// 逐条矛盾说明，含批次声明值与上游产物的实际值，与 `fields` 一起写进报告 `missing`。
        detail: Vec<String>,
    },
    /// **输入不足**：还缺什么才能核对。
    Insufficient {
        /// 补齐核对所需的缺失事实；每项点名缺哪个口径键才能继续。
        gaps: Vec<String>,
    },
}

impl WitnessCheck {
    /// 是否写出了见证。
    pub fn is_verified(&self) -> bool {
        matches!(self, Self::Verified(_))
    }

    /// 核对结论的如实说明；写进报告 `missing`（通过时给出见证覆盖了什么）。
    pub fn report_lines(&self) -> Vec<String> {
        match self {
            Self::Verified(attested) => {
                let mut lines = vec![format!(
                    "上游见证已核对：口径出自 `{}`（schema `{}`，通路 {}），重算摘要与声明一致；已核对 {} 个口径键",
                    attested
                        .observation
                        .witness
                        .as_ref()
                        .map(|witness| witness.artifact.clone())
                        .unwrap_or_default(),
                    attested
                        .observation
                        .witness
                        .as_ref()
                        .map(|witness| witness.schema.clone())
                        .unwrap_or_default(),
                    attested
                        .pathway
                        .as_deref()
                        .map(|name| format!{"`{name}`"})
                        .unwrap_or_else(|| "未分通路".to_string()),
                    attested.attested.len()
                )];
                if !attested.absent.is_empty() {
                    lines.push(format!(
                        "上游产物没有记录这些口径键（{}）；它们在比较里仍是缺失事实，只能让结论停在 undetermined",
                        attested.absent.join(" / ")
                    ));
                }
                lines
            }
            Self::Conflict { fields, detail } => vec![format!(
                "witness 核对不通过（{}）：{}；口径保持声明档，比较不得声称两侧观测条件相同",
                fields.join(" / "),
                detail.join("；")
            )],
            Self::Insufficient { gaps } => vec![format!(
                "witness 无法核对，缺这些事实：{}；口径保持声明档",
                gaps.join("；")
            )],
        }
    }
}

/// 核对型产出：把指针声明的上游产物、重算摘要与批次声明的口径一起验一遍。
///
/// 检查顺序（任何一步不过就不写见证）：
/// 1. 重算摘要 == 声明摘要（且两边都是完整 64 位十六进制 —— 短摘要不能当见证）；
/// 2. 产物自己的 `schema` == 声明 schema，且是本生产者会解析的 `atlas.bundle/2`；
/// 3. 产物能按 `atlas.bundle/2` 解析，并记录到**逐行样本成员**（没有行成员就没有口径可证）；
/// 4. 批次声明过的每个口径字段，产物必须也记录了同一个值：不同 ⇒ 冲突，没记 ⇒ 缺事实。
pub fn check_witness(
    pointer: &ObservationWitness,
    artifact: &UpstreamArtifact,
    declared: Option<&ResponseObservation>,
    pathway: Option<&str>,
) -> WitnessCheck {
    let declared_hex = normalize_digest(&pointer.digest);
    let actual_hex = normalize_digest(artifact.digest);
    if declared_hex.is_empty() || actual_hex.is_empty() {
        return WitnessCheck::Insufficient {
            gaps: vec![format!(
                "摘要不是可核对的完整 SHA-256（声明 `{}`，重算 `{}`）；短摘要或缺 `sha256:` 前缀不能当见证",
                pointer.digest, artifact.digest
            )],
        };
    }
    if declared_hex != actual_hex {
        return WitnessCheck::Conflict {
            fields: vec!["digest".to_string()],
            detail: vec![format!(
                "上游产物摘要不符（声明 `sha256:{}`, 重算 `sha256:{}`）；字节已变，旧口径不能当见证",
                short(&declared_hex),
                short(&actual_hex)
            )],
        };
    }
    let Some(artifact_schema) = artifact
        .value
        .get("schema")
        .and_then(Value::as_str)
        .map(str::to_string)
    else {
        return WitnessCheck::Insufficient {
            gaps: vec![format!(
                "上游产物 `{}` 没有 `schema`，无法确认口径出自哪种产物",
                artifact.path
            )],
        };
    };
    if artifact_schema != pointer.schema {
        return WitnessCheck::Conflict {
            fields: vec!["schema".to_string()],
            detail: vec![format!(
                "指针声明 schema `{}`，产物自己写的是 `{artifact_schema}`",
                pointer.schema
            )],
        };
    }
    if artifact_schema != SCHEMA_BUNDLE {
        return WitnessCheck::Insufficient {
            gaps: vec![format!(
                "本生产者只解析 `{SCHEMA_BUNDLE}` 的 `caliber.extra` 口径；`{artifact_schema}` 的口径解析未实现（缺的是生产者，不是闸）"
            )],
        };
    }
    let bundle: BundleMeta = match serde_json::from_value(artifact.value.clone()) {
        Ok(bundle) => bundle,
        Err(error) => {
            return WitnessCheck::Conflict {
                fields: vec!["artifact".to_string()],
                detail: vec![format!("`{artifact_schema}` 无法按契约解析：{error}")],
            };
        }
    };
    let (conditions, attested, absent, chosen) = match record_of(&bundle, pathway) {
        Err(gaps) => return WitnessCheck::Insufficient { gaps },
        Ok(record) => record,
    };
    if let Some(refusal) = cross_check(declared, &conditions) {
        return refusal;
    }
    WitnessCheck::Verified(Attested {
        observation: ContrastObservation {
            conditions,
            origin: ContextOrigin::Witness,
            witness: Some(ObservationWitness {
                artifact: artifact.path.to_string(),
                digest: artifact.digest.to_string(),
                schema: artifact_schema,
            }),
        },
        attested,
        absent,
        pathway: chosen,
    })
}

/// 上游产物记录的口径：`caliber.extra` 里实际写了哪些键。
///
/// 返回 `(口径, 已记录键, 未记录键, 通路)`；`Err` 是逐项点名的缺失事实。
fn record_of(
    bundle: &BundleMeta,
    pathway: Option<&str>,
) -> Result<(ResponseObservation, Vec<String>, Vec<String>, Option<String>), Vec<String>> {
    let extra = &bundle.caliber.extra;
    let mut gaps = Vec::new();
    let per_pathway: Map<String, Value> = extra
        .get("samples_per_pathway")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let chosen = match pathway {
        Some(name) if per_pathway.contains_key(name) => Some(name.to_string()),
        Some(name) => {
            gaps.push(format!(
                "`caliber.extra.samples_per_pathway` 里没有通路 `{name}`（已有：{}）",
                pathway_names(&per_pathway)
            ));
            None
        }
        None if per_pathway.len() == 1 => per_pathway.keys().next().cloned(),
        None if per_pathway.is_empty() => None,
        None => {
            gaps.push(format!(
                "`caliber.extra.samples_per_pathway` 有 {} 条通路（{}），必须由调用方点名用哪一条",
                per_pathway.len(),
                pathway_names(&per_pathway)
            ));
            None
        }
    };
    // 逐行样本成员：优先按通路取；产物没有分通路记录时回落到整体 `samples`。
    let raw = match &chosen {
        Some(name) => per_pathway.get(name),
        None => extra.get("samples"),
    };
    let samples = match raw {
        Some(Value::Array(rows)) if !rows.is_empty() => {
            let mut parsed = Vec::with_capacity(rows.len());
            for (position, row) in rows.iter().enumerate() {
                match sample_of(row) {
                    Some(sample) => parsed.push(sample),
                    None => gaps.push(format!(
                        "样本第 {position} 项不是带行索引（`index` 或 `row`）的对象：{row}"
                    )),
                }
            }
            (!parsed.is_empty() && gaps.is_empty()).then_some(parsed)
        }
        Some(Value::Array(rows)) => {
            gaps.push(format!(
                "{} 是空表：没有逐行样本成员就没有「哪些行进了这次读数」的事实",
                source_label(&chosen, rows.len())
            ));
            None
        }
        Some(other) => {
            gaps.push(format!("样本成员必须是数组，实际是{}", json_shape(other)));
            None
        }
        None => {
            gaps.push(match &chosen {
                Some(name) => format!(
                    "上游产物没记录逐行样本成员（`caliber.extra.samples_per_pathway[{name}]`，也没有整体 `caliber.extra.samples`）"
                ),
                None => "上游产物没记录逐行样本成员（`caliber.extra.samples` 与 `caliber.extra.samples_per_pathway` 都缺）".to_string(),
            });
            None
        }
    };
    if !gaps.is_empty() {
        return Err(gaps);
    }
    let eval_pos = numbers(extra.get("eval_pos"));
    // 调用序号：worker 把它记在 `invocation_per_pathway[<通路>]`，没有分通路记录时
    // 回落到整体 `invocation`。记成 `null`（未选择）不算记录。
    let fallback = extra.get("invocation").and_then(Value::as_u64);
    let invocation = match &chosen {
        Some(name) => extra
            .get("invocation_per_pathway")
            .and_then(Value::as_object)
            .and_then(|table| table.get(name.as_str()))
            .and_then(Value::as_u64)
            .or(fallback),
        None => fallback,
    };
    let phase = text(extra.get("phase"));
    let cache_position = extra.get("cache_position").and_then(Value::as_u64);
    let dtype = text(extra.get("source_dtype"));
    let device = text(extra.get("device"));
    let batch_identity = text(extra.get("batch_identity"));
    let recorded: BTreeMap<&str, bool> = [
        ("samples", samples.is_some()),
        ("eval_pos", eval_pos.is_some()),
        ("invocation", invocation.is_some()),
        ("phase", phase.is_some()),
        ("cache_position", cache_position.is_some()),
        ("source_dtype", dtype.is_some()),
        ("device", device.is_some()),
        ("batch_identity", batch_identity.is_some()),
    ]
    .into_iter()
    .collect();
    let attested = recorded
        .iter()
        .filter(|(_, present)| **present)
        .map(|(key, _)| (*key).to_string())
        .collect();
    let absent = recorded
        .iter()
        .filter(|(_, present)| !**present)
        .map(|(key, _)| (*key).to_string())
        .collect();
    Ok((
        ResponseObservation {
            batch_identity,
            samples,
            eval_pos,
            invocation,
            phase,
            cache_position,
            dtype,
            device,
        },
        attested,
        absent,
        chosen,
    ))
}

/// 批次声明 vs 上游记录：每个被声明的口径字段都必须被产物记录且相等。
///
/// 「没记录」和「记录成别的值」都不静默：前者是缺事实（输入不足），
/// 后者是已知字段矛盾（核对不上）。
fn cross_check(
    declared: Option<&ResponseObservation>,
    recorded: &ResponseObservation,
) -> Option<WitnessCheck> {
    let declared = declared?;
    if !declared.has_facets() {
        return None;
    }
    let recorded_values = facet_text(recorded);
    let mut fields = Vec::new();
    let mut detail = Vec::new();
    let mut gaps = Vec::new();
    for (key, wanted) in facet_text(declared) {
        match recorded_values.get(key) {
            Some(found) if *found == wanted => {}
            Some(found) => {
                fields.push(key.to_string());
                detail.push(format!("`{key}` 批次声明 {wanted}，上游产物记录 {found}"));
            }
            None => gaps.push(format!(
                "批次声明了 `{key}`，但上游产物没有记录它；未经核对的声明不能进见证口径"
            )),
        }
    }
    if !fields.is_empty() {
        return Some(WitnessCheck::Conflict { fields, detail });
    }
    if !gaps.is_empty() {
        return Some(WitnessCheck::Insufficient { gaps });
    }
    None
}

/// 口径 → 可逐键比较的文本表（缺失的键不出现，因此「没记录」和「记录了」不会混）。
fn facet_text(observation: &ResponseObservation) -> BTreeMap<&'static str, String> {
    let mut out = BTreeMap::new();
    if let Some(value) = &observation.batch_identity {
        out.insert("batch_identity", quote(value));
    }
    if let Some(rows) = &observation.samples {
        out.insert("samples", quote(&render_samples(rows)));
    }
    if let Some(positions) = &observation.eval_pos {
        out.insert("eval_pos", quote(&render_numbers(positions)));
    }
    if let Some(index) = observation.invocation {
        out.insert("invocation", quote(&index.to_string()));
    }
    if let Some(phase) = &observation.phase {
        out.insert("phase", quote(phase));
    }
    if let Some(position) = observation.cache_position {
        out.insert("cache_position", quote(&position.to_string()));
    }
    if let Some(dtype) = &observation.dtype {
        out.insert("source_dtype", quote(dtype));
    }
    if let Some(device) = &observation.device {
        out.insert("device", quote(device));
    }
    out
}

/// 样本表的可比文本：按行索引排序，逐行 `index:token_sha256:batch_sha256`。
///
/// 排序是因为行序不属于口径本身；`token_sha256` / `batch_sha256` 缺失保留空串，
/// 「没记」与「记了不同值」都还是能分开。
fn render_samples(rows: &[ResponseSample]) -> String {
    let mut lines: Vec<String> = rows
        .iter()
        .map(|row| {
            format!(
                "{}:{}:{}",
                row.index,
                row.token_sha256.clone().unwrap_or_default(),
                row.batch_sha256.clone().unwrap_or_default()
            )
        })
        .collect();
    lines.sort();
    lines.join(",")
}

fn render_numbers(values: &[u64]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn sample_of(row: &Value) -> Option<ResponseSample> {
    let object = row.as_object()?;
    let index = object
        .get("index")
        .or_else(|| object.get("row"))
        .and_then(Value::as_u64)?;
    Some(ResponseSample {
        index,
        token_sha256: text(object.get("token_sha256")),
        batch_sha256: text(object.get("batch_sha256")),
    })
}

fn text(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

fn numbers(value: Option<&Value>) -> Option<Vec<u64>> {
    let items = value?.as_array()?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(item.as_u64()?);
    }
    (!out.is_empty()).then_some(out)
}

fn source_label(pathway: &Option<String>, rows: usize) -> String {
    match pathway {
        Some(name) => format!("`caliber.extra.samples_per_pathway[{name}]`（{rows} 行）"),
        None => "`caliber.extra.samples`".to_string(),
    }
}

fn pathway_names(table: &Map<String, Value>) -> String {
    if table.is_empty() {
        return "无".to_string();
    }
    table.keys().cloned().collect::<Vec<_>>().join(" / ")
}

/// 摘要的可比形式：剥掉 `sha256:` 前缀并小写；不是完整 64 位十六进制就返回空串。
fn normalize_digest(value: &str) -> String {
    let hex = value.trim().trim_start_matches("sha256:").to_ascii_lowercase();
    if hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        hex
    } else {
        String::new()
    }
}

fn short(hex: &str) -> String {
    hex.chars().take(16).collect()
}

fn quote(text: &str) -> String {
    format!("`{text}`")
}

fn json_shape(value: &Value) -> &'static str {
    match value {
        Value::Null => " null",
        Value::Bool(_) => " 布尔",
        Value::Number(_) => " 数",
        Value::String(_) => " 字符串",
        Value::Array(_) => " 数组",
        Value::Object(_) => " 对象",
    }
}

#[cfg(test)]
mod tests;
