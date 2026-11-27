use super::*;
use serde_json::json;

#[test]
fn run_accepts_archived_manifest_without_script_fields() {
    let value = json!({
        "schema": SCHEMA_RESPONSE_RUN,
        "status": "completed",
        "model": "hf:test",
        "model_revision": "abc",
        "model_config": {},
        "parameter": "w",
        "parameter_shape": [2, 2],
        "parameter_sha256": "p",
        "layer_module": "layer",
        "dtype": "torch.float32",
        "device": "cpu",
        "seed": 1,
        "alphas": [0.1],
        "data": {},
        "tokenizer_vocab_sha256": "t",
        "forward_budget": 2,
        "forward_count": 1,
        "parameter_restored": true,
        "directions_sha256": "d",
        "events_sha256": "e"
    });
    let run: ResponseRun = serde_json::from_value(value).expect("manifest");
    assert_eq!(run.schema, SCHEMA_RESPONSE_RUN);
    assert!(run.script.is_empty());
    // 没记就是没记：不补一个「看起来声明过」的空提示集。
    assert!(run.prompt_declaration.is_none());
}

fn prompts(texts: &[(&str, &[&str])]) -> ResponsePrompts {
    serde_json::from_value(json!({
        "schema": SCHEMA_RESPONSE_PROMPTS,
        "id": "response-pilot-v1",
        "task": "final_content_token_next_token_nll",
        "anchor": "score the final non-padding token",
        "reduction": "equal_weight_per_text",
        "texts": texts.iter().map(|(split, list)| ((*split).to_string(), Value::from(list.to_vec()))).collect::<serde_json::Map<String, Value>>()
    }))
    .expect("prompts")
}

#[test]
fn prompts_declaration_must_be_scoreable_as_declared() {
    let sound = prompts(&[("calibration", &["a b c", "d e"])]);
    assert!(sound.violations().is_empty(), "{:?}", sound.violations());
    assert_eq!(sound.rows_per_split()["calibration"], 2);

    // 重复文本在 equal_weight_per_text 下会被算两次——那是测量变了，不是写法问题。
    let repeated = prompts(&[("calibration", &["a b c", "a b c"])]);
    assert!(repeated
        .violations()
        .iter()
        .any(|item| item.contains("would score it twice")));

    let blank = prompts(&[("calibration", &["a b c", "   "])]);
    assert!(blank
        .violations()
        .iter()
        .any(|item| item.contains("blank text")));

    let empty_split = prompts(&[("evaluation", &[])]);
    assert!(empty_split
        .violations()
        .iter()
        .any(|item| item.contains("declares no text")));

    let no_splits = ResponsePrompts {
        texts: BTreeMap::new(),
        ..empty_split
    };
    assert!(no_splits
        .violations()
        .iter()
        .any(|item| item.contains("at least one split")));
}

#[test]
fn expectations_and_reconciliation_round_trip() {
    let expected: ResponseExpectations = serde_json::from_value(json!({
        "schema": SCHEMA_RESPONSE_EXPECTATIONS,
        "computation": "c",
        "tolerance": 1e-12,
        "outputs": [{"output": "o", "expected": 1.0, "python_recorded": 1.0, "quantity": "q"}]
    }))
    .expect("expectations");
    assert_eq!(expected.outputs.len(), 1);

    let reconciliation: ResponseReconciliation = serde_json::from_value(json!({
        "schema": SCHEMA_RESPONSE_RECONCILIATION,
        "computation": "c",
        "ok": true,
        "result_status": "ok",
        "outputs_checked": 1,
        "tolerance": 1e-12,
        "max_abs_error_against_independent_expectation": 0.0,
        "max_abs_error_against_python_record": 0.0,
        "failures": [],
        "result_sha256": "r",
        "expectations_sha256": "e"
    }))
    .expect("reconciliation");
    assert!(reconciliation.ok);
}
