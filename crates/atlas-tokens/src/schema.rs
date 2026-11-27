//! token 流与覆盖报告的 JSON Schema（仅在 `schema` feature 打开时编译）。
//!
//! 所有 kind 的 schema 都由本 crate 的真实输入/输出类型生成，避免契约与
//! serde 反序列化类型分离。

use schemars::schema_for;
use serde_json::Value;

use crate::tokenizer::{
    ArtifactCensusReport, ArtifactCensusRequest, ArtifactOverlapReport,
    ArtifactOverlapRequest, SampleEstimateReport, SampleEstimateRequest,
};
use crate::{
    CoverageReport, CoverageRequest, TokenStreams, SCHEMA_COVERAGE, SCHEMA_COVERAGE_INPUT,
    SCHEMA_TOKENIZER_ARTIFACT_CENSUS, SCHEMA_TOKENIZER_ARTIFACT_CENSUS_INPUT,
    SCHEMA_TOKENIZER_ARTIFACT_OVERLAP, SCHEMA_TOKENIZER_ARTIFACT_OVERLAP_INPUT,
    SCHEMA_TOKENIZER_SAMPLE_ESTIMATE, SCHEMA_TOKENIZER_SAMPLE_ESTIMATE_INPUT,
};

/// 可导出的 token 契约 kind。
pub const SCHEMA_KINDS: [&str; 9] = [
    "token_streams",
    "tokens_coverage",
    "tokens_coverage_input",
    "tokenizer_artifact_census",
    "tokenizer_artifact_census_input",
    "tokenizer_artifact_overlap",
    "tokenizer_artifact_overlap_input",
    "tokenizer_sample_estimate",
    "tokenizer_sample_estimate_input",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 9] = [
    ("token_streams", crate::SCHEMA_TOKEN_STREAMS),
    ("tokens_coverage", SCHEMA_COVERAGE),
    ("tokens_coverage_input", SCHEMA_COVERAGE_INPUT),
    ("tokenizer_artifact_census", SCHEMA_TOKENIZER_ARTIFACT_CENSUS),
    ("tokenizer_artifact_census_input", SCHEMA_TOKENIZER_ARTIFACT_CENSUS_INPUT),
    ("tokenizer_artifact_overlap", SCHEMA_TOKENIZER_ARTIFACT_OVERLAP),
    ("tokenizer_artifact_overlap_input", SCHEMA_TOKENIZER_ARTIFACT_OVERLAP_INPUT),
    ("tokenizer_sample_estimate", SCHEMA_TOKENIZER_SAMPLE_ESTIMATE),
    ("tokenizer_sample_estimate_input", SCHEMA_TOKENIZER_SAMPLE_ESTIMATE_INPUT),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "token_streams" => schema_for!(TokenStreams),
        "tokens_coverage" => schema_for!(CoverageReport),
        "tokens_coverage_input" => schema_for!(CoverageRequest),
        "tokenizer_artifact_census" => schema_for!(ArtifactCensusReport),
        "tokenizer_artifact_census_input" => schema_for!(ArtifactCensusRequest),
        "tokenizer_artifact_overlap" => schema_for!(ArtifactOverlapReport),
        "tokenizer_artifact_overlap_input" => schema_for!(ArtifactOverlapRequest),
        "tokenizer_sample_estimate" => schema_for!(SampleEstimateReport),
        "tokenizer_sample_estimate_input" => schema_for!(SampleEstimateRequest),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("token schema is JSON serializable"))
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}
