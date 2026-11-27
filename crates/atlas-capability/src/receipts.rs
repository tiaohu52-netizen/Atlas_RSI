//! 校验、筛选并按内容摘要合并执行记录。
//!
//! `capability.crystallize` 只消费调用方手喂的回执列表；本模块把**来源面**补上：
//! 调用方从内容寻址 store / session 工件 / 内联声明读出回执，逐条带来源地址交进来，
//! 核做四件事——**校验**（复用 [`receipt_violations`]，不另立第二套判据）、**筛选**
//! （计划 id / 结果 root / 条件子集，全部调用方声明）、**去重**（按回执内容摘要，
//! 重试与中断恢复读到的同一份回执只计一次）、**见证**（每条唯一回执内嵌完整
//! plan+result+conditions，可按摘要寻址、可离线复算与重执行）。
//!
//! 边界：核**不读盘、不执行模型、不发明回执**。store/session 的读取发生在入口层
//! （CLI / 装配），本模块只消费已读出的内容与来源地址。来源地址是开放词表，
//! 只有 `store:<digest>` 前缀带可核对语义（声明的内容地址必须等于复算摘要，
//! 不等即具名拒绝）；其余前缀是不透明标签，核不猜它的含义。
//!
//! 身份口径（诚实留口）：见证身份 = 回执内容摘要。`shared_plan_receipt/1` 当前没有
//! 执行身份字段，因此**字节相同的两次独立执行无法区分**——本模块如实记
//! `occurrences` 与 `source_refs`，不把它们冒充成两次已验证执行，也不把它们合并成
//! 一次而丢掉来源。执行身份属回执契约自身的升级，不在本模块伪造。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{receipt_violations, PlanReceipt};

/// 回执集合契约 id。
pub const SCHEMA_RECEIPT_COLLECTION: &str = "atlas.receipt_collection/1";
/// 回执收集请求契约 id。
pub const SCHEMA_RECEIPT_COLLECTION_REQUEST: &str = "atlas.receipt_collection_request/1";
/// 带可核对内容地址语义的来源前缀。
pub const STORE_SOURCE_PREFIX: &str = "store:";

/// 回执收集错误。
#[derive(Debug, Clone, PartialEq)]
pub enum ReceiptCollectionError {
    /// 输入非法或无法复算。
    Invalid(String),
}

impl ReceiptCollectionError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            Self::Invalid(message) => message,
        }
    }
}

/// 一条回执来源：入口层已读出的回执 + 它的来源地址（开放词表）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReceiptSource {
    /// 来源地址，如 `store:<digest>` / `session:<id>#<seq>` / `inline:<label>`；不得为空。
    pub source_ref: String,
    /// 该来源承载的回执。
    pub receipt: PlanReceipt,
}

/// 筛选条件（调用方声明；空集 = 不筛该轴）。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct ReceiptFilter {
    /// 只收这些计划 id 的回执；空 = 不限。
    #[serde(default)]
    pub plan_ids: Vec<String>,
    /// 结果 roots 含其中任一即匹配；空 = 不限。
    #[serde(default)]
    pub roots: Vec<String>,
    /// 条件子集精确匹配：每个声明键必须在回执条件里存在且值相等；空 = 不限。
    #[serde(default)]
    pub conditions: BTreeMap<String, String>,
}

/// 回执收集请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReceiptCollectionRequest {
    /// 格式版本。
    pub schema: String,
    /// 入口层读出的回执来源（顺序保留，供复算）。
    pub sources: Vec<ReceiptSource>,
    /// 筛选条件。
    #[serde(default)]
    pub filter: ReceiptFilter,
    /// 出处。
    pub provenance: String,
}

/// 一条共享可执行见证：唯一回执 + 内容摘要 + 全部来源。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReceiptWitness {
    /// 回执规范化 JSON 的 sha256（内容寻址身份）。
    pub digest: String,
    /// 承载该回执的来源地址（排序，保留重复以记出现次数）。
    pub source_refs: Vec<String>,
    /// 出现次数 = `source_refs.len()`；>1 表示同一内容被多个来源承载。
    pub occurrences: usize,
    /// 内嵌完整回执：下游可离线复算/重执行，不需要回到来源。
    pub receipt: PlanReceipt,
    /// 计划 id（投影，必须等于内嵌回执）。
    pub plan_id: String,
    /// 结果 id（投影，必须等于内嵌回执）。
    pub result_id: String,
    /// 结果 roots（投影，必须等于内嵌回执）。
    pub roots: Vec<String>,
    /// 观测条件（投影，必须等于内嵌回执）。
    pub conditions: BTreeMap<String, String>,
    /// 声明了 `store:<digest>` 来源时是否核对通过；无 store 声明 = None（不冒充已核对）。
    pub store_digest_verified: Option<bool>,
}

/// 一条被拒绝的来源（具名原因，不静默丢弃）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RejectedReceipt {
    /// 来源地址。
    pub source_ref: String,
    /// 拒绝原因（回执违例 / 内容地址不符）。
    pub reasons: Vec<String>,
}

/// 一组同内容回执（出现次数 > 1）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DuplicateGroup {
    /// 内容摘要。
    pub digest: String,
    /// 出现次数。
    pub occurrences: usize,
    /// 来源地址（排序，保留重复）。
    pub source_refs: Vec<String>,
}

/// 收集计数（守恒：supplied = rejected + filtered_out + unique + duplicate_extra）。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct CollectionCounts {
    /// 交进来的来源条数。
    pub supplied: usize,
    /// 校验/内容地址不符被拒的条数。
    pub rejected: usize,
    /// 合法但不匹配筛选条件的条数。
    pub filtered_out: usize,
    /// 去重后的唯一见证条数。
    pub unique: usize,
    /// 同内容重复出现的额外条数（Σ(occurrences − 1)）。
    pub duplicate_extra: usize,
}

/// `atlas.receipt_collection/1` 根对象：内嵌来源与筛选，使规则可独立复算全部结论。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReceiptCollection {
    /// 格式版本。
    pub schema: String,
    /// 内嵌来源（复算依据）。
    pub sources: Vec<ReceiptSource>,
    /// 内嵌筛选条件（复算依据）。
    pub filter: ReceiptFilter,
    /// 唯一见证（按摘要排序）。
    pub witnesses: Vec<ReceiptWitness>,
    /// 被拒来源（按输入顺序）。
    pub rejected: Vec<RejectedReceipt>,
    /// 同内容分组（按摘要排序，只含 occurrences > 1）。
    pub duplicates: Vec<DuplicateGroup>,
    /// 计数。
    pub counts: CollectionCounts,
    /// 出处。
    pub provenance: String,
}

/// 规范化 JSON：递归按键排序，使摘要与键序/序列化实现无关。
fn canonical(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted = BTreeMap::new();
            for (key, item) in map {
                sorted.insert(key.clone(), canonical(item));
            }
            Value::Object(sorted.into_iter().collect())
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// 回执内容摘要：规范化 JSON 的 sha256（与 store 的内容寻址同口径）。
pub fn receipt_digest(receipt: &PlanReceipt) -> Result<String, ReceiptCollectionError> {
    let value = serde_json::to_value(receipt)
        .map_err(|error| ReceiptCollectionError::Invalid(format!("回执无法序列化：{error}")))?;
    let text = serde_json::to_string(&canonical(&value))
        .map_err(|error| ReceiptCollectionError::Invalid(format!("回执无法规范化：{error}")))?;
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    Ok(hex(&hasher.finalize()))
}

/// 来源地址里声明的内容地址（只认 `store:` 前缀，其余是不透明标签）。
fn declared_store_digest(source_ref: &str) -> Option<&str> {
    source_ref.strip_prefix(STORE_SOURCE_PREFIX)
}

/// 筛选：三轴全部由调用方声明，空集不筛。
fn matches_filter(receipt: &PlanReceipt, filter: &ReceiptFilter) -> bool {
    if !filter.plan_ids.is_empty()
        && !filter.plan_ids.iter().any(|id| *id == receipt.plan.id)
    {
        return false;
    }
    if !filter.roots.is_empty()
        && !filter
            .roots
            .iter()
            .any(|root| receipt.result.roots.iter().any(|item| item == root))
    {
        return false;
    }
    for (key, expected) in &filter.conditions {
        match receipt.conditions.get(key) {
            Some(got) if got == expected => {}
            _ => return false,
        }
    }
    true
}

/// 输入违例（生产者与规则共用，单一实现）。
fn collection_input_violations(
    sources: &[ReceiptSource],
    filter: &ReceiptFilter,
    provenance: &str,
) -> Vec<String> {
    let mut out = Vec::new();
    if provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    for source in sources {
        if source.source_ref.trim().is_empty() {
            out.push("sources 的 source_ref 不能为空".into());
        }
    }
    for id in &filter.plan_ids {
        if id.trim().is_empty() {
            out.push("filter.plan_ids 的计划 id 不能为空".into());
        }
    }
    for root in &filter.roots {
        if root.trim().is_empty() {
            out.push("filter.roots 的 root 名不能为空".into());
        }
    }
    for (key, value) in &filter.conditions {
        if key.trim().is_empty() || value.trim().is_empty() {
            out.push(format!("filter.conditions 的键或值为空：`{key}`"));
        }
    }
    out
}

/// 复算结果（生产者与规则共用）。
struct Computed {
    witnesses: Vec<ReceiptWitness>,
    rejected: Vec<RejectedReceipt>,
    duplicates: Vec<DuplicateGroup>,
    counts: CollectionCounts,
}

/// 校验 → 筛选 → 按内容摘要去重 → 见证（单一实现，生产者与规则都走这里）。
fn compute(
    sources: &[ReceiptSource],
    filter: &ReceiptFilter,
) -> Result<Computed, ReceiptCollectionError> {
    let mut groups: BTreeMap<String, (PlanReceipt, Vec<String>, Option<bool>)> = BTreeMap::new();
    let mut rejected = Vec::new();
    let mut filtered_out = 0usize;
    for source in sources {
        let digest = receipt_digest(&source.receipt)?;
        let mut reasons = receipt_violations(&source.receipt);
        if let Some(declared) = declared_store_digest(&source.source_ref) {
            if declared != digest {
                reasons.push(format!(
                    "来源声明的内容地址 `{declared}` 与回执复算摘要 `{digest}` 不一致"
                ));
            }
        }
        if !reasons.is_empty() {
            rejected.push(RejectedReceipt {
                source_ref: source.source_ref.clone(),
                reasons,
            });
            continue;
        }
        if !matches_filter(&source.receipt, filter) {
            filtered_out += 1;
            continue;
        }
        let entry = groups
            .entry(digest)
            .or_insert_with(|| (source.receipt.clone(), Vec::new(), None));
        entry.1.push(source.source_ref.clone());
        if declared_store_digest(&source.source_ref).is_some() {
            entry.2 = Some(true);
        }
    }
    let mut witnesses = Vec::new();
    let mut duplicates = Vec::new();
    let mut duplicate_extra = 0usize;
    for (digest, (receipt, mut refs, verified)) in groups {
        refs.sort();
        let occurrences = refs.len();
        if occurrences > 1 {
            duplicate_extra += occurrences - 1;
            duplicates.push(DuplicateGroup {
                digest: digest.clone(),
                occurrences,
                source_refs: refs.clone(),
            });
        }
        witnesses.push(ReceiptWitness {
            digest,
            source_refs: refs,
            occurrences,
            plan_id: receipt.plan.id.clone(),
            result_id: receipt.result.id.clone(),
            roots: receipt.result.roots.clone(),
            conditions: receipt.conditions.clone(),
            store_digest_verified: verified,
            receipt,
        });
    }
    Ok(Computed {
        counts: CollectionCounts {
            supplied: sources.len(),
            rejected: rejected.len(),
            filtered_out,
            unique: witnesses.len(),
            duplicate_extra,
        },
        witnesses,
        rejected,
        duplicates,
    })
}

/// 回执收集纯生产者：来源 + 筛选 → 见证集合（可独立复算）。
pub fn collect_receipts(
    req: ReceiptCollectionRequest,
) -> Result<ReceiptCollection, ReceiptCollectionError> {
    if req.schema != SCHEMA_RECEIPT_COLLECTION_REQUEST {
        return Err(ReceiptCollectionError::Invalid(format!(
            "schema 必须是 `{SCHEMA_RECEIPT_COLLECTION_REQUEST}`，得到 `{}`",
            req.schema
        )));
    }
    let violations = collection_input_violations(&req.sources, &req.filter, &req.provenance);
    if !violations.is_empty() {
        return Err(ReceiptCollectionError::Invalid(violations.join("; ")));
    }
    let computed = compute(&req.sources, &req.filter)?;
    let report = ReceiptCollection {
        schema: SCHEMA_RECEIPT_COLLECTION.into(),
        sources: req.sources,
        filter: req.filter,
        witnesses: computed.witnesses,
        rejected: computed.rejected,
        duplicates: computed.duplicates,
        counts: computed.counts,
        provenance: req.provenance,
    };
    let violations = receipt_collection_violations(&report);
    if violations.is_empty() {
        Ok(report)
    } else {
        Err(ReceiptCollectionError::Invalid(violations.join("; ")))
    }
}

/// 回执集合违例核（规则 `capability.receipt_collection_sound`）：
/// 见证 / 拒绝 / 重复分组 / 计数必须全部由内嵌来源与筛选复算。
pub fn receipt_collection_violations(r: &ReceiptCollection) -> Vec<String> {
    let mut out = Vec::new();
    if r.schema != SCHEMA_RECEIPT_COLLECTION {
        out.push(format!(
            "schema 必须是 `{SCHEMA_RECEIPT_COLLECTION}`，得到 `{}`",
            r.schema
        ));
    }
    out.extend(collection_input_violations(&r.sources, &r.filter, &r.provenance));
    let computed = match compute(&r.sources, &r.filter) {
        Ok(computed) => computed,
        Err(error) => {
            out.push(error.reason().to_string());
            return out;
        }
    };
    if r.counts != computed.counts {
        out.push(format!(
            "counts {:?} 与内嵌来源复算 {:?} 不一致",
            r.counts, computed.counts
        ));
    }
    if r.rejected != computed.rejected {
        out.push("rejected 与回执校验/内容地址复算不一致（被拒来源必须具名保留）".into());
    }
    if r.duplicates != computed.duplicates {
        out.push("duplicates 与同内容分组复算不一致".into());
    }
    if r.witnesses.len() != computed.witnesses.len() {
        out.push(format!(
            "witnesses 条数 {} 与去重复算 {} 不一致",
            r.witnesses.len(),
            computed.witnesses.len()
        ));
    } else {
        for (got, want) in r.witnesses.iter().zip(computed.witnesses.iter()) {
            if got != want {
                out.push(format!(
                    "witness `{}` 与内嵌来源复算不一致（摘要/来源/出现次数/内嵌回执/投影任一被改）",
                    got.digest
                ));
            }
        }
    }
    let accounted = r.counts.rejected
        + r.counts.filtered_out
        + r.counts.unique
        + r.counts.duplicate_extra;
    if accounted != r.counts.supplied {
        out.push(format!(
            "计数不守恒：rejected {} + filtered_out {} + unique {} + duplicate_extra {} = {accounted} ≠ supplied {}",
            r.counts.rejected, r.counts.filtered_out, r.counts.unique, r.counts.duplicate_extra, r.counts.supplied
        ));
    }
    out
}

/// 消费边：把见证集合还原成唯一回执列表（按摘要排序），供 crystallize / closure 直接消费。
pub fn receipts_of(collection: &ReceiptCollection) -> Vec<PlanReceipt> {
    collection
        .witnesses
        .iter()
        .map(|witness| witness.receipt.clone())
        .collect()
}

#[cfg(test)]
mod tests;
