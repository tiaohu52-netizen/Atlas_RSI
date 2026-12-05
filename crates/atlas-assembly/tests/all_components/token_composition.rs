//! 词表组合面：token 流到 ngram 到 delta 到 sign 的真实三段组合与多 delta 语义。

use super::*;

#[test]
fn token_stream_to_ngram_to_delta_to_sign_is_a_real_three_stage_composition() {
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "train".into(),
        value("atlas.token_streams/1", json!([[1, 2, 1, 2]])),
    );
    inputs.insert(
        "holdout".into(),
        value("atlas.token_streams/1", json!([[1, 2, 3, 4]])),
    );
    inputs.insert("order".into(), value("atlas.value.count/1", json!(2)));
    inputs.insert("vocab".into(), value("atlas.value.count/1", json!(8)));
    inputs.insert(
        "a".into(),
        value("atlas.explore_readout/1", readout("a", 2.0)),
    );
    inputs.insert(
        "b".into(),
        value("atlas.explore_readout/1", readout("a", 5.0)),
    );
    let steps = vec![
        step(
            "ngram",
            "prescribe.ngram_eval",
            BTreeMap::from([
                ("train".into(), named("train", "atlas.token_streams/1")),
                ("holdout".into(), named("holdout", "atlas.token_streams/1")),
                ("order".into(), named("order", "atlas.value.count/1")),
                ("vocab_size".into(), named("vocab", "atlas.value.count/1")),
            ]),
        ),
        step(
            "coverage",
            "tokens.coverage",
            BTreeMap::from([(
                "request".into(),
                value(
                    "atlas.tokens.coverage_input/1",
                    json!({
                        "train": [[1, 2, 1, 2]], "holdout": [[1, 2, 3, 4]], "vocab_size": 8, "top_k": 8
                    }),
                ),
            )]),
        ),
        step(
            "difference",
            "explore.delta",
            BTreeMap::from([
                ("a".into(), named("a", "atlas.explore_readout/1")),
                ("b".into(), named("b", "atlas.explore_readout/1")),
            ]),
        ),
        step(
            "sign",
            "explore.sign",
            BTreeMap::from([(
                "delta".into(),
                InputValue::Step {
                    step: "difference".into(),
                    pointer: "".into(),
                    schema: "atlas.explore_delta/1".into(),
                },
            )]),
        ),
    ];
    let result = run(
        &Catalog::discover(),
        inputs,
        steps,
        vec!["ngram", "coverage", "sign"],
    );
    assert!(result.complete, "{:#?}", result);
    let nll = result.outputs["ngram"].value["nll_per_token"]
        .as_f64()
        .unwrap();
    // 首 token 只有 unigram，乘 discount^(order-1)：2/4*0.4=0.2；
    // bigram (1,2) 在训练里出现过 ⇒ 概率 1、NLL 0；3 与 4 未见 ⇒ 0.1/(4+0.1*8)。
    let expected_nll = (-(0.2f64.ln()) - 2.0 * (0.1f64 / 4.8f64).ln()) / 4.0;
    assert!(
        (nll - expected_nll).abs() < 1e-12,
        "nll={nll}, expected={expected_nll}"
    );
    let coverage = &result.outputs["coverage"].value;
    assert_eq!(coverage["train"]["n_tokens"], 4);
    assert_eq!(coverage["holdout"]["n_tokens"], 4);
    assert_eq!(coverage["comparison"]["holdout_unseen_in_train"], 2);
    assert_eq!(coverage["comparison"]["holdout_unseen_rate"], 0.5);
    assert_eq!(result.outputs["sign"].value["n_positions"], 1);
    assert_eq!(result.outputs["sign"].value["n_positive"], 1);
}

#[test]
fn sign_set_keeps_multi_delta_semantics_without_relabelling() {
    let left: atlas_explore::Readout = serde_json::from_value(readout("a", 2.0)).unwrap();
    let right: atlas_explore::Readout = serde_json::from_value(readout("a", 5.0)).unwrap();
    let delta = atlas_explore::delta(&left, &right).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "deltas".into(),
        value("atlas.explore_delta_set/1", json!([delta.clone(), delta])),
    );
    let result = run(
        &Catalog::discover(),
        inputs,
        vec![step(
            "sign",
            "explore.sign_set",
            BTreeMap::from([(
                "deltas".into(),
                named("deltas", "atlas.explore_delta_set/1"),
            )]),
        )],
        vec!["sign"],
    );
    assert!(result.complete, "{:#?}", result);
    assert_eq!(result.outputs["sign"].value["n_positive"], 2);
    assert_eq!(result.outputs["sign"].value["n_unanimous"], 1);
}

