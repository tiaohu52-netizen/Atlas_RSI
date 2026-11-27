//! Check stored patch bytes and ordered write ancestry without loading a model.

use crate::report::{violation, Rule, Violation};
use crate::rules::bundle::b64_decode;
use atlas_core::cooperative_edit::RegionReceipt;
use atlas_core::cooperative_patch::{CooperativePatch, PatchBlock, SCHEMA_COOPERATIVE_PATCH};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

const ID: &str = "cooperative_patch.bytes_and_chain";
const TH: &str =
    "补丁标识、逐块字节与子修订链的 SHA-256 不一致数必须为 0；父权重由目标模型另行核对";
const FIX: &str = "从原始强指纹模型的采纳回执重新导出完整补丁";
pub(crate) fn rule() -> Rule {
    Rule {
        id: ID.into(),
        kind: "cooperative_patch".into(),
        threshold: TH.into(),
        remediation: FIX.into(),
        check,
    }
}
fn check(value: &Value) -> Vec<Violation> {
    CooperativePatch::deserialize(value)
        .map_err(|e| e.to_string())
        .and_then(|patch| verify(&patch, usize::MAX))
        .err()
        .into_iter()
        .map(|e| violation(ID, TH, FIX, &e))
        .collect()
}

fn sha(value: &[u8]) -> String {
    format!("sha256:{}", hex::encode(Sha256::digest(value)))
}
fn json_digest(value: &impl Serialize) -> Result<String, String> {
    let mut hash = Sha256::new();
    serde_json::to_writer(&mut hash, value).map_err(|e| e.to_string())?;
    Ok(format!("sha256:{}", hex::encode(hash.finalize())))
}

// Field order matches the sorted UTF-8 JSON signed by the Worker. Borrowing `data`
// lets serde stream the largest string directly into SHA-256 without copying it.
#[derive(Serialize)]
struct CanonicalBlock<'a> {
    after_digest: &'a str,
    before_digest: &'a str,
    cols: [usize; 2],
    data: &'a str,
    dtype: &'a str,
    id: &'a str,
    parameter: &'a str,
    rows: [usize; 2],
}

#[derive(Serialize)]
struct UnsignedPatch<'a> {
    base_model_digest: &'a str,
    blocks: Vec<CanonicalBlock<'a>>,
    child_chain: &'a str,
    parent_chain: &'a str,
    proposal: &'a str,
    schema: &'a str,
}
fn is_sha(s: &str) -> bool {
    s.strip_prefix("sha256:").is_some_and(|v| {
        v.len() == 64
            && v.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    })
}

fn width(dtype: &str) -> Option<usize> {
    match dtype {
        "torch.float16" | "torch.bfloat16" => Some(2),
        "torch.float32" => Some(4),
        "torch.float64" => Some(8),
        _ => None,
    }
}
fn finite(dtype: &str, bytes: &[u8]) -> bool {
    match dtype {
        "torch.float16" | "torch.bfloat16" => {
            let exponent = if dtype == "torch.float16" {
                0x7c00
            } else {
                0x7f80
            };
            bytes
                .chunks_exact(2)
                .all(|b| u16::from_le_bytes([b[0], b[1]]) & exponent != exponent)
        }
        "torch.float32" => bytes
            .chunks_exact(4)
            .all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
        "torch.float64" => bytes
            .chunks_exact(8)
            .all(|b| f64::from_le_bytes(b.try_into().unwrap()).is_finite()),
        _ => false,
    }
}

/// Check exact content and declared byte budget before any native restore. The
/// receiver must additionally verify its own resident fingerprint and preimage bytes.
pub fn verify(patch: &CooperativePatch, max_bytes: usize) -> Result<(), String> {
    if patch.schema != SCHEMA_COOPERATIVE_PATCH
        || patch.blocks.is_empty()
        || max_bytes == 0
        || ![
            &patch.id,
            &patch.proposal,
            &patch.base_model_digest,
            &patch.parent_chain,
            &patch.child_chain,
        ]
        .iter()
        .all(|s| is_sha(s))
    {
        return Err("缺少有效的补丁、提案或基座指纹".into());
    }
    let mut used = 0usize;
    let mut ids = BTreeSet::new();
    let mut parameters: BTreeMap<&str, Vec<&PatchBlock>> = BTreeMap::new();
    let mut writes = Vec::new();
    let mut blocks = Vec::with_capacity(patch.blocks.len());
    for block in &patch.blocks {
        if block.id.trim().is_empty()
            || block.parameter.trim().is_empty()
            || !ids.insert(&block.id)
            || !is_sha(&block.before_digest)
            || !is_sha(&block.after_digest)
        {
            return Err("无效或重复的补丁区域".into());
        }
        let width = width(&block.dtype)
            .ok_or_else(|| format!("needs_backend: {} 需要字节及有限值解码器", block.dtype))?;
        let n = block.rows[1]
            .checked_sub(block.rows[0])
            .and_then(|r| r.checked_mul(block.cols[1].checked_sub(block.cols[0])?))
            .and_then(|n| n.checked_mul(width))
            .filter(|&n| n > 0)
            .ok_or("补丁矩形为空或越界")?;
        used = used
            .checked_add(n)
            .filter(|&s| s <= max_bytes)
            .ok_or("补丁超过 max_bytes")?;
        if n.div_ceil(3).checked_mul(4) != Some(block.data.len())
            || block.data.bytes().any(|b| b.is_ascii_whitespace())
        {
            return Err(format!("{} 的 base64 长度与范围及精度不符", block.id));
        }
        let previous = parameters.entry(&block.parameter).or_default();
        if previous.iter().any(|a| {
            a.rows[0] < block.rows[1]
                && block.rows[0] < a.rows[1]
                && a.cols[0] < block.cols[1]
                && block.cols[0] < a.cols[1]
        }) {
            return Err("同一权重的补丁矩形重叠".into());
        }
        previous.push(block);
        let bytes = b64_decode(&block.data)?;
        if bytes.len() != n || !finite(&block.dtype, &bytes) || sha(&bytes) != block.after_digest {
            return Err(format!("{} 存储字节的长度、有限值或内容摘要错误", block.id));
        }
        writes.push(json!({"parameter":block.parameter,"rows":block.rows,"cols":block.cols,"dtype":block.dtype,
            "before_digest":block.before_digest,"after_digest":block.after_digest}));
        blocks.push(CanonicalBlock {
            after_digest: &block.after_digest,
            before_digest: &block.before_digest,
            cols: block.cols,
            data: &block.data,
            dtype: &block.dtype,
            id: &block.id,
            parameter: &block.parameter,
            rows: block.rows,
        });
    }
    if weight_chain(Some(&patch.parent_chain), &writes)? != patch.child_chain {
        return Err("补丁子链与顺序写入摘要不符".into());
    }
    let envelope = UnsignedPatch {
        base_model_digest: &patch.base_model_digest,
        blocks,
        child_chain: &patch.child_chain,
        parent_chain: &patch.parent_chain,
        proposal: &patch.proposal,
        schema: &patch.schema,
    };
    if json_digest(&envelope)? != patch.id {
        return Err("补丁内容与 id 不符".into());
    }
    Ok(())
}

/// Hash ordered stored-weight changes in the same sorted UTF-8 representation as the worker.
pub fn weight_chain(parent: Option<&str>, writes: &[Value]) -> Result<String, String> {
    json_digest(
        &json!({"parent":parent,"schema":atlas_core::worker_protocol_format("weight_chain"),"writes":writes}),
    )
}

/// Bind a successfully exported or restored patch to the resident write receipt.
pub fn matches_writes(state: &Value, patch: &CooperativePatch) -> bool {
    if state["base_model_digest"] != patch.base_model_digest
        || state["weight_chain"] != patch.child_chain
        || state["weight_digest_kind"] != "torch_state_sha256"
    {
        return false;
    }
    let Some(edits) = state["edits"].as_array() else {
        return false;
    };
    edits.len() == patch.blocks.len()
        && edits.iter().zip(&patch.blocks).all(|(v, b)| {
            let Ok(edit) = serde_json::from_value::<RegionReceipt>(v.clone()) else {
                return false;
            };
            let product = b.rows[1]
                .checked_sub(b.rows[0])
                .and_then(|n| n.checked_mul(b.cols[1].checked_sub(b.cols[0])?));
            edit.region.id == b.id
                && edit.region.parameter == b.parameter
                && edit.region.rows == b.rows
                && edit.region.cols == b.cols
                && edit.before_digest == b.before_digest
                && edit.after_digest == b.after_digest
                && edit.dtype == b.dtype
                && edit.op == "low_rank"
                && product.is_some_and(|n| n > 0 && n as u64 == edit.numel)
        })
}

#[cfg(test)]
mod tests;
