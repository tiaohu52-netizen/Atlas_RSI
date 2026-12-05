//! K60 接入测试：闭式参照全部手算，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::ssa::*;

fn request(edges: u32, blocks: u32, n: u32) -> SsaRequest {
    serde_json::from_value(json!({"n": n, "edges": edges, "blocks": blocks})).unwrap()
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_ssa(&request(6, 4, 1)).unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(
        bindings["dominance_complexity"].as_str(),
        Some("ssa_dominance_complexity")
    );
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    assert!(
        lib.get("ssa_dominance_complexity").is_some(),
        "绑定的公式必须可解析"
    );
    let formula_value = match lib
        .eval(
            "ssa_dominance_complexity",
            &[Value::Scalar(4.0), Value::Scalar(6.0)],
        )
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("ssa_dominance_complexity 应返回标量，得到 {other:?}"),
    };
    assert_eq!(
        reading.dominance_complexity, formula_value,
        "生产值必须来自公式求值器"
    );
}

#[test]
fn dominance_complexity_matches_independent_oracle() {
    for (blocks, edges) in [(4u32, 6u32), (1, 1), (3, 9), (10, 2)] {
        let reading = evaluate_ssa(&request(edges, blocks, 1)).unwrap();
        // 独立手算闭式真值 块数·边数，不取自被测实现。
        let oracle = (blocks as f64) * (edges as f64);
        assert_eq!(reading.dominance_complexity, oracle, "blocks={blocks} edges={edges}");
        assert_eq!(reading.status, "ready");
    }
}

/// φ 上界是声明的恒等回显（`O(边数)` 的 leading 阶）。
#[test]
fn phi_bound_stays_a_declared_identity_echo() {
    for edges in [0u32, 1, 6, 100] {
        let reading = evaluate_ssa(&request(edges, 4, 1)).unwrap();
        assert_eq!(reading.phi_bound, edges as f64, "edges={edges}");
    }
    assert!(
        evaluate_ssa(&request(6, 4, 1))
            .unwrap()
            .provenance["formula_bindings"]
            .get("phi_bound")
            .is_none(),
        "恒等回显不得冒充公式绑定"
    );
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    let err = evaluate_ssa(&request(6, 4, 0)).unwrap_err();
    assert!(matches!(err, SsaError::Undetermined(_)), "n=0 应 undetermined，得 {err:?}");
    assert!(err.reason().contains("n_zero"), "{err:?}");
}

/// 恒等回显是**显式不迁**：标签必须与路径一致（路径是恒等，就不得声称公式求值）。
#[test]
fn phi_bound_label_matches_the_identity_path() {
    let reading = evaluate_ssa(&request(6, 4, 1)).unwrap();
    assert_eq!(reading.provenance["source"].as_str(), Some("declared_inputs"));
    let label = &reading.provenance["declared_not_formula"]["phi_bound"];
    assert_eq!(label["kind"].as_str(), Some("independent_reference"), "{label:?}");
    assert_eq!(label["subkind"].as_str(), Some("identity_echo"), "{label:?}");
    assert!(
        reading.provenance["formula_bindings"].get("phi_bound").is_none(),
        "恒等回显不得冒充公式绑定"
    );
    for edges in [0u32, 1, 6, 100, u32::MAX] {
        let reading = evaluate_ssa(&request(edges, 4, 1)).unwrap();
        assert_eq!(reading.phi_bound, edges as f64, "edges={edges}");
    }

    // 对照：库内登记行本身也是恒等（eval(edges) == edges），没有独立算术可迁。
    let lib = library();
    for edges in [0.0f64, 1.0, 6.0, 100.0] {
        let formula = match lib
            .eval("ssa_phi_bound", &[Value::Scalar(edges)])
            .unwrap()
            .unwrap()
        {
            Value::Scalar(v) => v,
            other => panic!("ssa_phi_bound 应返回标量，得到 {other:?}"),
        };
        assert_eq!(formula, edges, "库内登记行是恒等：{edges}");
    }
}
