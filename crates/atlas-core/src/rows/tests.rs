use super::*;
use serde_json::json;

#[test]
fn archived_rows_meta_deserializes() {
    let meta: RowsMeta = serde_json::from_value(json!({
        "schema": SCHEMA_ROWS,
        "name": "pool",
        "source": "rows.jsonl",
        "tokenizer": "tokenizer",
        "tokenizer_sha256_16": "abc",
        "n_rows": 2,
        "skipped": {},
        "tokens": {"min": 1.0, "median": 2.0, "max": 3.0},
        "body_tokens": {"min": 1.0, "median": 2.0, "max": 3.0}
    }))
    .expect("rows meta");
    assert_eq!(meta.schema, SCHEMA_ROWS);
    assert_eq!(meta.n_rows, 2);
}
