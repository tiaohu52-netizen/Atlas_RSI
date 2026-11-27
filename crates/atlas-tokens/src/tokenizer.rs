//! Tokenizer artifact 元数据的纯 Rust 统计。
//!
//! 不加载 tokenizer runtime 或模型权重，也不实现编码算法。样本统计只接受
//! 调用方已经产生的 token IDs 与 renderer token count。

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// 统计项状态；缺少输入不会被解释为零。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ArtifactStatus {
    /// 所需输入已提供并已统计。
    Available,
    /// 输入未提供，相关统计字段保持为空。
    MissingInput,
}

/// Tokenizer vocabulary 中的一项。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VocabEntry {
    /// token ID。
    pub id: u32,
    /// token 的可见/序列化表示。
    pub token: String,
}

/// 一条有序 BPE merge 规则。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MergeRule {
    /// 左侧组成 token。
    pub left: String,
    /// 右侧组成 token。
    pub right: String,
    /// 合并后的 token。
    pub result: String,
}

/// Added token 定义。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AddedToken {
    /// token ID。
    pub id: u32,
    /// token 内容。
    pub content: String,
}

/// byte-to-token 映射中的一个 byte。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ByteTokenMapping {
    /// 0 到 255 的 byte 值。
    pub byte: u8,
    /// 映射到的 token 表示。
    pub token: String,
}

/// Artifact census 请求；每项可独立缺省。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ArtifactCensusRequest {
    /// Vocabulary entries。
    pub vocab: Option<Vec<VocabEntry>>,
    /// Merge rules。
    pub merges: Option<Vec<MergeRule>>,
    /// Added token definitions。
    pub added_tokens: Option<Vec<AddedToken>>,
    /// 明确提供的 byte-to-token 映射；缺省时不报告 byte alphabet 结论。
    pub byte_alphabet: Option<Vec<ByteTokenMapping>>,
}

/// Vocabulary ID holes 和重复情况。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VocabCensus {
    /// 输入项数量。
    pub entry_count: usize,
    /// 不同 ID 数量。
    pub unique_id_count: usize,
    /// 未出现的 ID，范围为 0 到最大 ID（含）。
    pub id_holes: Vec<u32>,
    /// 出现多次的 ID。
    pub duplicate_ids: Vec<u32>,
    /// 不同 token 表示对应多个 ID 的内容。
    pub duplicate_tokens: Vec<String>,
}

/// Merge 闭包和 added-token 冲突统计。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MergeCensus {
    /// merge 总数。
    pub rule_count: usize,
    /// 左右组成项均在词表中，但结果项不在词表中的规则数。
    pub missing_result_count: usize,
    /// 左右组成项至少一项不在词表中的规则数。
    pub missing_component_count: usize,
    /// 有任一部分不在词表中的 merge 规则索引。
    pub non_closed_rule_indices: Vec<usize>,
}

/// Added-token 与普通 vocabulary 发生的 ID/content 冲突。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AddedTokenConflicts {
    /// Added token ID 与不同普通 token 内容共用 ID。
    pub id_conflicts: Vec<u32>,
    /// Added token 内容已作为普通 vocabulary token 出现。
    pub content_conflicts: Vec<String>,
    /// Added token 自身重复 ID。
    pub duplicate_added_ids: Vec<u32>,
    /// Added token 自身重复内容。
    pub duplicate_added_contents: Vec<String>,
}

/// 已提供 byte mapping 的覆盖情况。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ByteAlphabetCensus {
    /// 提供的映射项数。
    pub mapping_count: usize,
    /// 0..=255 中未提供的 byte。
    pub missing_bytes: Vec<u8>,
    /// 重复映射的 byte。
    pub duplicate_bytes: Vec<u8>,
    /// 是否恰好覆盖全部 256 个 byte 且没有重复。
    pub complete: bool,
}

/// Artifact census 报告。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ArtifactCensusReport {
    /// Vocabulary census 状态。
    pub vocab_status: ArtifactStatus,
    /// Vocabulary census；输入缺失时为空。
    pub vocab: Option<VocabCensus>,
    /// Merge 闭包状态。
    pub merge_status: ArtifactStatus,
    /// Merge census；词表或 merge 输入缺失时为空。
    pub merges: Option<MergeCensus>,
    /// Added token 冲突状态。
    pub added_tokens_status: ArtifactStatus,
    /// Added token 冲突；vocab 或 added token 输入缺失时为空。
    pub added_tokens: Option<AddedTokenConflicts>,
    /// Byte alphabet 状态。
    pub byte_alphabet_status: ArtifactStatus,
    /// 仅在 mapping 明确提供时生成。
    pub byte_alphabet: Option<ByteAlphabetCensus>,
}

/// 对两个 tokenizer token 集合做 overlap 比较的请求。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ArtifactOverlapRequest {
    /// 左侧 token 集合；重复内容会先去重。
    pub left: Option<Vec<String>>,
    /// 右侧 token 集合；重复内容会先去重。
    pub right: Option<Vec<String>>,
}

/// Token 集合 overlap 指标。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ArtifactOverlapReport {
    /// 是否具备两侧输入。
    pub status: ArtifactStatus,
    /// Jaccard = intersection / union；两边空集合时未定义。
    pub jaccard: Option<f64>,
    /// intersection / min(|left|, |right|)；任一集合为空时未定义。
    pub containment: Option<f64>,
    /// 左侧去重后的 token 数量。
    pub left_unique_count: Option<usize>,
    /// 右侧去重后的 token 数量。
    pub right_unique_count: Option<usize>,
    /// 交集数量。
    pub intersection_count: Option<usize>,
    /// 并集数量。
    pub union_count: Option<usize>,
}

/// Renderer 样本估算请求。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SampleEstimateRequest {
    /// 调用方已产生的 token IDs；不由本模块编码。
    pub token_ids: Option<Vec<u32>>,
    /// 对应样本文字。
    pub sample_text: Option<String>,
    /// Renderer 给出的 token count，若有。
    pub renderer_token_count: Option<u64>,
}

/// 样本 token 数统计结果，不代表本 crate 精确编码。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SampleEstimateReport {
    /// Token IDs 与样本文字均提供时为 `available`。
    pub status: ArtifactStatus,
    /// 已给定 token IDs 的长度。
    pub observed_token_count: Option<usize>,
    /// 样本文字的 UTF-8 byte 长度。
    pub sample_utf8_bytes: Option<usize>,
    /// Unicode scalar value 数量，不等同于 grapheme 数。
    pub sample_char_count: Option<usize>,
    /// Renderer 给出的 token 数；缺失时为空。
    pub renderer_token_count: Option<u64>,
    /// 已观察 token 数减 renderer token 数；任一缺失时为空。
    pub observed_minus_renderer: Option<i128>,
}

/// 统计 artifact 的稀疏 ID、merge closure、added-token 冲突和 byte alphabet。
pub fn artifact_census(request: &ArtifactCensusRequest) -> ArtifactCensusReport {
    let vocab_ids: Option<BTreeSet<u32>> = request.vocab.as_ref().map(|vocab| {
        vocab.iter().map(|entry| entry.id).collect()
    });
    let vocab_tokens: Option<BTreeSet<&str>> = request.vocab.as_ref().map(|vocab| {
        vocab.iter().map(|entry| entry.token.as_str()).collect()
    });

    let vocab = request.vocab.as_ref().map(|entries| {
        let mut id_counts = BTreeMap::<u32, usize>::new();
        let mut token_counts = BTreeMap::<&str, usize>::new();
        for entry in entries {
            *id_counts.entry(entry.id).or_default() += 1;
            *token_counts.entry(entry.token.as_str()).or_default() += 1;
        }
        let max_id = id_counts.keys().next_back().copied();
        let id_holes = max_id.map_or_else(Vec::new, |max| {
            (0..=max).filter(|id| !id_counts.contains_key(id)).collect()
        });
        VocabCensus {
            entry_count: entries.len(),
            unique_id_count: id_counts.len(),
            id_holes,
            duplicate_ids: id_counts.into_iter().filter_map(|(id, n)| (n > 1).then_some(id)).collect(),
            duplicate_tokens: token_counts.into_iter().filter_map(|(token, n)| (n > 1).then_some(token.to_owned())).collect(),
        }
    });

    let merges = request.merges.as_ref().zip(vocab_tokens.as_ref()).map(|(rules, tokens)| {
        let mut missing_result_count = 0;
        let mut missing_component_count = 0;
        let mut non_closed_rule_indices = Vec::new();
        for (index, rule) in rules.iter().enumerate() {
            let components_present = tokens.contains(rule.left.as_str()) && tokens.contains(rule.right.as_str());
            let result_present = tokens.contains(rule.result.as_str());
            if !components_present || !result_present {
                non_closed_rule_indices.push(index);
                if !components_present { missing_component_count += 1; }
                else { missing_result_count += 1; }
            }
        }
        MergeCensus { rule_count: rules.len(), missing_result_count, missing_component_count, non_closed_rule_indices }
    });

    let added_tokens = request.added_tokens.as_ref().zip(request.vocab.as_ref()).map(|(added, vocab)| {
        let ids = vocab_ids.as_ref().expect("vocab present");
        let tokens = vocab_tokens.as_ref().expect("vocab present");
        let mut id_counts = BTreeMap::<u32, usize>::new();
        let mut content_counts = BTreeMap::<&str, usize>::new();
        let mut id_conflicts = BTreeSet::new();
        let mut content_conflicts = BTreeSet::new();
        for token in added {
            *id_counts.entry(token.id).or_default() += 1;
            *content_counts.entry(token.content.as_str()).or_default() += 1;
            if ids.contains(&token.id) && !vocab.iter().any(|entry| entry.id == token.id && entry.token == token.content) {
                id_conflicts.insert(token.id);
            }
            if tokens.contains(token.content.as_str()) { content_conflicts.insert(token.content.clone()); }
        }
        AddedTokenConflicts {
            id_conflicts: id_conflicts.into_iter().collect(),
            content_conflicts: content_conflicts.into_iter().collect(),
            duplicate_added_ids: id_counts.into_iter().filter_map(|(id, n)| (n > 1).then_some(id)).collect(),
            duplicate_added_contents: content_counts.into_iter().filter_map(|(content, n)| (n > 1).then_some(content.to_owned())).collect(),
        }
    });

    let byte_alphabet = request.byte_alphabet.as_ref().map(|mapping| {
        let mut counts = [0usize; 256];
        for item in mapping { counts[item.byte as usize] += 1; }
        let missing_bytes = (0..=u8::MAX).filter(|byte| counts[*byte as usize] == 0).collect::<Vec<_>>();
        let duplicate_bytes = (0..=u8::MAX).filter(|byte| counts[*byte as usize] > 1).collect::<Vec<_>>();
        ByteAlphabetCensus { mapping_count: mapping.len(), complete: missing_bytes.is_empty() && duplicate_bytes.is_empty(), missing_bytes, duplicate_bytes }
    });

    ArtifactCensusReport {
        vocab_status: status(request.vocab.is_some()), vocab,
        merge_status: status(merges.is_some()), merges,
        added_tokens_status: status(added_tokens.is_some()), added_tokens,
        byte_alphabet_status: status(byte_alphabet.is_some()), byte_alphabet,
    }
}

/// 计算去重 token 集合的 Jaccard 与 containment。
pub fn artifact_overlap(request: &ArtifactOverlapRequest) -> ArtifactOverlapReport {
    let (Some(left), Some(right)) = (&request.left, &request.right) else {
        return ArtifactOverlapReport { status: ArtifactStatus::MissingInput, jaccard: None, containment: None, left_unique_count: None, right_unique_count: None, intersection_count: None, union_count: None };
    };
    let left: BTreeSet<&str> = left.iter().map(String::as_str).collect();
    let right: BTreeSet<&str> = right.iter().map(String::as_str).collect();
    let intersection = left.intersection(&right).count();
    let union = left.union(&right).count();
    let min_len = left.len().min(right.len());
    ArtifactOverlapReport {
        status: ArtifactStatus::Available,
        jaccard: (union > 0).then_some(intersection as f64 / union as f64),
        containment: (min_len > 0).then_some(intersection as f64 / min_len as f64),
        left_unique_count: Some(left.len()), right_unique_count: Some(right.len()),
        intersection_count: Some(intersection), union_count: Some(union),
    }
}

/// 汇总调用方提供的 token IDs、文本与可选 renderer token count。
pub fn estimate_sample(request: &SampleEstimateRequest) -> SampleEstimateReport {
    let observed_token_count = request.token_ids.as_ref().map(Vec::len);
    let sample_utf8_bytes = request.sample_text.as_ref().map(String::len);
    let sample_char_count = request.sample_text.as_ref().map(|text| text.chars().count());
    let observed_minus_renderer = observed_token_count.zip(request.renderer_token_count).map(|(observed, renderer)| observed as i128 - renderer as i128);
    SampleEstimateReport {
        status: status(request.token_ids.is_some() && request.sample_text.is_some()),
        observed_token_count, sample_utf8_bytes, sample_char_count,
        renderer_token_count: request.renderer_token_count, observed_minus_renderer,
    }
}

fn status(available: bool) -> ArtifactStatus {
    if available { ArtifactStatus::Available } else { ArtifactStatus::MissingInput }
}

#[cfg(test)]
mod tests;
