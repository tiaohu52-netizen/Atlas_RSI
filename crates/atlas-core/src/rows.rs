//! 行集元数据的公开输入契约。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// 行集元数据的 schema 标识。
pub const SCHEMA_ROWS: &str = "atlas.rows/1";

/// Token 长度分布的汇总。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RowStats {
    /// 最小值。
    pub min: f64,
    /// 中位数。
    pub median: f64,
    /// 最大值。
    pub max: f64,
}

/// 行集元数据。
///
/// 这个契约只描述“行从哪里来、怎样切分、规模多大”，不内联行内容。
/// 行内容仍由独立文件承载；缺失事实保持 `None`，不补 0。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RowsMeta {
    /// Schema id.
    #[serde(default = "default_schema")]
    pub schema: String,
    /// 行集名称。
    pub name: String,
    /// 原始语料或行集来源。
    pub source: String,
    /// chat template 路径。
    #[serde(default)]
    pub template: String,
    /// template 风格。
    #[serde(default)]
    pub template_style: String,
    /// tokenizer 路径或 id。
    pub tokenizer: String,
    /// 短 tokenizer 摘要，用于排除 tok/meta 错配。
    #[serde(default)]
    pub tokenizer_sha256_16: String,
    /// 行数。
    pub n_rows: u64,
    /// 原书数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_books: Option<u64>,
    /// 每本书最多保留的章数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_book_cap: Option<u64>,
    /// 单行最大 token 数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// 正文最少 token 数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_body_tokens: Option<u64>,
    /// chosen 文本最少字符数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_chosen_chars: Option<u64>,
    /// 被跳过条目的开放计数/原因。
    #[serde(default)]
    pub skipped: Map<String, Value>,
    /// 全行 token 长度统计。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokens: Option<RowStats>,
    /// 正文 token 长度统计。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body_tokens: Option<RowStats>,
    /// 开放扩展字段。
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn default_schema() -> String {
    SCHEMA_ROWS.to_string()
}

#[cfg(test)]
mod tests;
