//! K13 接入测试：闭式参照全部手算（2 维网格嵌套剖分律），独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::sparsefill::*;

fn request(body: serde_json::Value) -> SparseFillRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn grid_laws_match_hand_values() {
    // n=8：树宽 8；高度 log2(8) = 3；fill 量级 64·3 = 192；运算 512；朴素 4096。
    assert_eq!(grid_treewidth(8), 8);
    assert!((elimination_height(8).unwrap() - 3.0).abs() < 1e-15);
    assert!((fill_order(8).unwrap() - 192.0).abs() < 1e-15);
    assert!((flops_order(8).unwrap() - 512.0).abs() < 1e-15);
    assert!((naive_flops_order(8).unwrap() - 4096.0).abs() < 1e-15);
    assert_eq!(max_fill_degree_lower_bound(8), 8);
}

#[test]
fn evaluate_paths_are_honest() {
    let reading = evaluate_sparsefill(&request(json!({"n": 16, "grid_dim": 2}))).unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.treewidth, 16);
    assert!((reading.elimination_height - 4.0).abs() < 1e-15);
    assert!((reading.fill_order - 1024.0).abs() < 1e-15);
    assert_eq!(reading.ordering, "nested_dissection");

    // n < 2 ⇒ undetermined。
    match evaluate_sparsefill(&request(json!({"n": 1, "grid_dim": 2}))) {
        Err(SparseFillError::Undetermined(reason)) => {
            assert!(reason.contains("n_too_small"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 维数未登记 ⇒ undetermined。
    match evaluate_sparsefill(&request(json!({"n": 8, "grid_dim": 3}))) {
        Err(SparseFillError::Undetermined(reason)) => {
            assert!(reason.contains("dim_not_supported"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 未知排序 ⇒ undetermined。
    match evaluate_sparsefill(&request(json!({"n": 8, "grid_dim": 2, "ordering": "random"}))) {
        Err(SparseFillError::Undetermined(reason)) => {
            assert!(reason.contains("unknown_ordering"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_sparsefill(&request(json!({"n": 16, "grid_dim": 2}))).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["elimination_height"].as_str(), Some("sparsefill_elimination_height"));
    assert_eq!(bindings["fill_order"].as_str(), Some("sparsefill_grid_fill_order"));
    assert_eq!(bindings["flops_order"].as_str(), Some("sparsefill_grid_flops_order"));
    assert_eq!(bindings["naive_flops_order"].as_str(), Some("sparsefill_grid_naive_flops_order"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    let scalar = |name: &str| -> f64 {
        assert!(lib.get(name).is_some(), "绑定的公式 {name} 必须可解析");
        match lib.eval(name, &[Value::Scalar(16.0)]).unwrap().unwrap() {
            Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    assert_eq!(reading.elimination_height, scalar("sparsefill_elimination_height"));
    assert_eq!(reading.fill_order, scalar("sparsefill_grid_fill_order"));
    assert_eq!(reading.flops_order, scalar("sparsefill_grid_flops_order"));
    assert_eq!(reading.naive_flops_order, scalar("sparsefill_grid_naive_flops_order"));
}

#[test]
fn grid_orders_match_independent_oracle() {
    // 独立手算闭式真值（量级项），不取自被测实现。
    for n in [2u32, 4, 8, 16] {
        let nf = n as f64;
        let log2 = nf.ln() / 2.0f64.ln();
        assert!((elimination_height(n).unwrap() - log2).abs() < 1e-12, "n={n}");
        assert!((fill_order(n).unwrap() - nf * nf * log2).abs() < 1e-9, "n={n}");
        assert!((flops_order(n).unwrap() - nf * nf * nf).abs() < 1e-9, "n={n}");
        assert!((naive_flops_order(n).unwrap() - nf * nf * nf * nf).abs() < 1e-9, "n={n}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // log 定义域：n=0 ⇒ 求值器如实报 undetermined，不补 0、不取绝对值。
    assert!(matches!(elimination_height(0), Err(SparseFillError::Undetermined(_))));
    assert!(matches!(fill_order(0), Err(SparseFillError::Undetermined(_))));
    // 网格退化 / 维数未登记 ⇒ undetermined（evaluate 层诚实校验）。
    assert!(matches!(
        evaluate_sparsefill(&request(json!({"n": 1, "grid_dim": 2}))),
        Err(SparseFillError::Undetermined(_))
    ));
    assert!(matches!(
        evaluate_sparsefill(&request(json!({"n": 8, "grid_dim": 3}))),
        Err(SparseFillError::Undetermined(_))
    ));
}
