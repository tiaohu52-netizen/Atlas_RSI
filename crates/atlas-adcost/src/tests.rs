//! K29 接入测试：闭式参照全部手算（Griewank 因子、Griewank–Walther 内存律），
//! 独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::adcost::*;

fn request(body: serde_json::Value) -> AdCostRequest {
    serde_json::from_value(body).expect("deserialize request")
}

#[test]
fn reverse_mode_is_four_times_forward() {
    let costs = [1.0, 2.0, 3.0];
    assert_eq!(forward_flops(&costs), 6.0);
    assert_eq!(reverse_flops_bound(&costs).unwrap(), 24.0);
    assert_eq!(GRIEWANK_REVERSE_FACTOR, 4.0);
}

#[test]
fn full_jacobian_costs_and_mode_selection() {
    let costs = [1.0, 2.0, 3.0];
    // 前向：n_inputs × f = 2 × 6 = 12；反向：4 × n_outputs × f = 4 × 1 × 6 = 24。
    assert_eq!(full_jacobian_forward(2, &costs).unwrap(), 12.0);
    assert_eq!(full_jacobian_reverse(1, &costs).unwrap(), 24.0);
    // 4·n_outputs = 4 ≥ n_inputs = 2 ⇒ 反向更廉。
    assert_eq!(optimal_mode(2, 1), "reverse");
    // 4·n_outputs = 4 < n_inputs = 10 ⇒ 前向更廉。
    assert_eq!(optimal_mode(10, 1), "forward");
    // 边界相等 4 = 4 ⇒ 反向（不严格小于则取反向）。
    assert_eq!(optimal_mode(4, 1), "reverse");
}

#[test]
fn checkpoint_memory_law_matches_hand_value() {
    // 2·√16 = 8。
    assert_eq!(checkpoint_memory_words(16).unwrap(), 8.0);
    // 2·√100 = 20。
    assert_eq!(checkpoint_memory_words(100).unwrap(), 20.0);
    // n_levels = 0 ⇒ 无定义。
    match checkpoint_memory_words(0) {
        Err(AdCostError::Undetermined(reason)) => {
            assert!(reason.contains("checkpoint_levels_zero"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn evaluate_paths_are_honest() {
    // 全字段 ⇒ ready。
    let reading = evaluate_adcost(&request(json!({
        "n_ops": 3, "op_costs": [1.0, 2.0, 3.0],
        "n_inputs": 2, "n_outputs": 1,
        "n_levels": 16, "checkpointing": "optimal", "word_size_bytes": 8.0
    })))
    .unwrap();
    assert_eq!(reading.status, "ready", "{reading:#?}");
    assert_eq!(reading.forward_flops, 6.0);
    assert_eq!(reading.reverse_flops_bound, 24.0);
    assert_eq!(reading.full_jacobian_forward_flops, 12.0);
    assert_eq!(reading.full_jacobian_reverse_flops, 24.0);
    assert_eq!(reading.optimal_mode, "reverse");
    assert_eq!(reading.checkpointing, "optimal");
    assert_eq!(reading.memory_words_no_checkpoint, 3.0);
    assert_eq!(reading.memory_words_optimal_checkpoint, Some(8.0));
    assert_eq!(reading.checkpoint_time_factor, Some(2.0));
    assert_eq!(reading.reverse_tape_io_words, 6.0);
    assert_eq!(reading.reverse_tape_io_bytes, 48.0);

    // 无 checkpointing ⇒ 相关读数缺失但不影响主读数。
    let reading = evaluate_adcost(&request(json!({
        "n_ops": 3, "op_costs": [1.0, 2.0, 3.0], "n_inputs": 2, "n_outputs": 1
    })))
    .unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.checkpointing, "none");
    assert!(reading.memory_words_optimal_checkpoint.is_none());
    assert!(reading.checkpoint_time_factor.is_none());
    // 默认字长 8 ⇒ 6 字 × 8 = 48 字节。
    assert_eq!(reading.reverse_tape_io_bytes, 48.0);

    // op_costs 长度与 n_ops 不一致 ⇒ undetermined。
    match evaluate_adcost(&request(json!({
        "n_ops": 3, "op_costs": [1.0, 2.0], "n_inputs": 2, "n_outputs": 1
    }))) {
        Err(AdCostError::Undetermined(reason)) => {
            assert!(reason.contains("op_count_mismatch"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // n_ops = 0 ⇒ undetermined。
    match evaluate_adcost(&request(json!({
        "n_ops": 0, "op_costs": [], "n_inputs": 2, "n_outputs": 1
    }))) {
        Err(AdCostError::Undetermined(reason)) => assert!(reason.contains("n_ops_zero"), "{reason}"),
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // n_inputs = 0 ⇒ undetermined。
    match evaluate_adcost(&request(json!({
        "n_ops": 2, "op_costs": [1.0, 2.0], "n_inputs": 0, "n_outputs": 1
    }))) {
        Err(AdCostError::Undetermined(reason)) => {
            assert!(reason.contains("n_inputs_zero"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 负代价 ⇒ undetermined。
    match evaluate_adcost(&request(json!({
        "n_ops": 2, "op_costs": [1.0, -2.0], "n_inputs": 2, "n_outputs": 1
    }))) {
        Err(AdCostError::Undetermined(reason)) => {
            assert!(reason.contains("negative_op_cost"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
    // 未知 checkpointing 策略 ⇒ undetermined。
    match evaluate_adcost(&request(json!({
        "n_ops": 2, "op_costs": [1.0, 2.0], "n_inputs": 2, "n_outputs": 1,
        "checkpointing": "revolve_binary"
    }))) {
        Err(AdCostError::Undetermined(reason)) => {
            assert!(reason.contains("unknown_checkpointing"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn formula_rows_agree_with_the_rust_evaluator() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    // 反向界 4×。
    let bound = scalar("ad_reverse_flops_bound", &[Value::Scalar(6.0)]);
    assert!((bound - 24.0).abs() < 1e-15, "{bound}");
    // 完整 Jacobian 前向代价。
    let forward = scalar(
        "ad_full_jacobian_forward",
        &[Value::Scalar(2.0), Value::Scalar(6.0)],
    );
    assert!((forward - 12.0).abs() < 1e-15, "{forward}");
    // 完整 Jacobian 反向代价。
    let reverse = scalar(
        "ad_full_jacobian_reverse",
        &[Value::Scalar(1.0), Value::Scalar(6.0)],
    );
    assert!((reverse - 24.0).abs() < 1e-15, "{reverse}");
    // 最优 checkpointing 内存律 2√n。
    let memory = scalar("ad_checkpoint_memory", &[Value::Scalar(16.0)]);
    assert!((memory - 8.0).abs() < 1e-15, "{memory}");
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let reading = evaluate_adcost(&request(json!({
        "n_ops": 3, "op_costs": [1.0, 2.0, 3.0],
        "n_inputs": 2, "n_outputs": 1,
        "n_levels": 16, "checkpointing": "optimal", "word_size_bytes": 8.0
    })))
    .unwrap();
    let bindings = &reading.provenance["formula_bindings"];
    assert_eq!(bindings["reverse_flops_bound"].as_str(), Some("ad_reverse_flops_bound"));
    assert_eq!(bindings["full_jacobian_forward_flops"].as_str(), Some("ad_full_jacobian_forward"));
    assert_eq!(bindings["full_jacobian_reverse_flops"].as_str(), Some("ad_full_jacobian_reverse"));
    assert_eq!(bindings["memory_words_optimal_checkpoint"].as_str(), Some("ad_checkpoint_memory"));
    assert_eq!(bindings["reverse_tape_io_words"].as_str(), Some("ad_tape_io_words"));
    assert_eq!(bindings["reverse_tape_io_bytes"].as_str(), Some("ad_tape_io_bytes"));
    assert_eq!(reading.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let lib = library();
    for name in [
        "ad_reverse_flops_bound",
        "ad_full_jacobian_forward",
        "ad_full_jacobian_reverse",
        "ad_checkpoint_memory",
        "ad_tape_io_words",
        "ad_tape_io_bytes",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let formula_reverse = match lib.eval("ad_reverse_flops_bound", &[Value::Scalar(6.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("ad_reverse_flops_bound 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.reverse_flops_bound, formula_reverse, "生产值必须来自公式求值器");
    let formula_tape = match lib.eval("ad_tape_io_words", &[Value::Scalar(3.0)]).unwrap().unwrap() {
        Value::Scalar(v) => v,
        other => panic!("ad_tape_io_words 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.reverse_tape_io_words, formula_tape);
    let formula_bytes = match lib
        .eval("ad_tape_io_bytes", &[Value::Scalar(6.0), Value::Scalar(8.0)])
        .unwrap()
        .unwrap()
    {
        Value::Scalar(v) => v,
        other => panic!("ad_tape_io_bytes 应返回标量，得到 {other:?}"),
    };
    assert_eq!(reading.reverse_tape_io_bytes, formula_bytes);
}

#[test]
fn adcost_laws_match_independent_oracle_across_graphs() {
    // 手算闭式真值（Griewank 4×、Griewank–Walther 2√n、tape 2·n_ops），不取自被测实现。
    for (costs, forward, reverse) in [
        (vec![1.0, 2.0, 3.0], 6.0f64, 24.0f64),
        (vec![2.0, 2.0], 4.0, 16.0),
        (vec![0.5], 0.5, 2.0),
    ] {
        assert_eq!(forward_flops(&costs), forward);
        assert_eq!(reverse_flops_bound(&costs).unwrap(), reverse);
        assert_eq!(full_jacobian_forward(3, &costs).unwrap(), 3.0 * forward);
        assert_eq!(full_jacobian_reverse(2, &costs).unwrap(), 4.0 * 2.0 * forward);
    }
    assert_eq!(checkpoint_memory_words(4).unwrap(), 4.0);
    assert_eq!(checkpoint_memory_words(64).unwrap(), 16.0);
    // tape I/O：n_ops=5 ⇒ 10 字；字长 4 ⇒ 40 字节。
    let reading = evaluate_adcost(&request(json!({
        "n_ops": 5, "op_costs": [1.0, 1.0, 1.0, 1.0, 1.0],
        "n_inputs": 2, "n_outputs": 1, "word_size_bytes": 4.0
    })))
    .unwrap();
    assert_eq!(reading.reverse_tape_io_words, 10.0);
    assert_eq!(reading.reverse_tape_io_bytes, 40.0);
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // n_levels = 0 ⇒ 内存律无定义。
    assert!(matches!(checkpoint_memory_words(0), Err(AdCostError::Undetermined(_))));
    // 非有限代价 ⇒ undetermined（请求层守卫）。
    let err = evaluate_adcost(&request(json!({
        "n_ops": 2, "op_costs": [1.0, 2.0], "n_inputs": 2, "n_outputs": 1,
        "word_size_bytes": 0.0
    })))
    .unwrap_err();
    assert!(matches!(err, AdCostError::Undetermined(_)), "字长 0 应 undetermined，得 {err:?}");
    // NaN 无法经 JSON 抵达（serde_json 映成 null）；直接构造请求验有限性守卫。
    let mut req = request(json!({
        "n_ops": 2, "op_costs": [1.0, 2.0], "n_inputs": 2, "n_outputs": 1
    }));
    req.op_costs[1] = f64::NAN;
    assert!(matches!(evaluate_adcost(&req), Err(AdCostError::Undetermined(_))));
    let mut req = request(json!({
        "n_ops": 2, "op_costs": [1.0, 2.0], "n_inputs": 2, "n_outputs": 1
    }));
    req.word_size_bytes = Some(f64::INFINITY);
    assert!(matches!(evaluate_adcost(&req), Err(AdCostError::Undetermined(_))));
}
