//! K90 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::game::*;

fn request(m: u32, n_cols: u32, n: u32) -> GameRequest {
    serde_json::from_value(json!({
        "n": n, "m": m, "n_cols": n_cols
    }))
    .unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_game(&request(3, 4, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["matrix_size"].as_str(), Some("game_matrix_size"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(lib.get("game_matrix_size").is_some(), "绑定的公式必须可解析");
    let formula_size = match lib.eval("game_matrix_size", &[Value::Scalar(3.0), Value::Scalar(4.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("game_matrix_size 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.matrix_size, formula_size, "生产值必须来自公式求值器");
}

#[test]
fn matrix_size_matches_independent_oracle_across_shapes() {
    for (m, n_cols) in [(1u32, 1u32), (3, 4), (2, 5), (7, 6), (100, 100)] {
        let reading = evaluate_game(&request(m, n_cols, 1)).unwrap();
        let oracle = m as f64 * n_cols as f64; // 独立手算闭式真值，不取自被测实现
        assert_eq!(reading.matrix_size, oracle, "m={m} n_cols={n_cols}");
        assert_eq!(reading.status, "ready");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    for (m, n_cols) in [(0u32, 4u32), (3, 0), (0, 0)] {
        let err = evaluate_game(&request(m, n_cols, 1)).unwrap_err();
        assert!(matches!(err, GameError::Undetermined(_)), "m={m} n_cols={n_cols} 应 undetermined，得 {err:?}");
    }
    let err = evaluate_game(&request(3, 4, 0)).unwrap_err();
    assert!(matches!(err, GameError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
}
