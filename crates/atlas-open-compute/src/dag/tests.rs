use super::*;
use serde_json::json;

fn request(nodes: Value, outputs: Value) -> ComputeRequest {
    let mut inputs = Map::new();
    inputs.insert("nodes".to_string(), nodes);
    inputs.insert("outputs".to_string(), outputs);
    ComputeRequest {
        id: "dag-test".to_string(),
        capability: "dag.execute".to_string(),
        inputs,
        params: Map::new(),
        provenance: Map::new(),
    }
}

fn node_const(id: &str, value: Value) -> Value {
    json!({"id": id, "op": "const", "value": value})
}

#[test]
fn add_is_an_exact_rational_independent_reference_not_a_formula_binding() {
    // 1/10 + 2/10 在精确有理数域给 3/10；f64 的公式域给 0.30000000000000004。
    let result = execute(&request(
        json!([
            node_const("a", json!("1/10")),
            node_const("b", json!("2/10")),
            {"id": "sum", "op": "add", "args": ["a", "b"]},
        ]),
        json!(["sum"]),
    ));
    assert_eq!(result.status, ComputeStatus::Ready);
    let value = result.value.as_ref().expect("ready 必须带值");
    assert_eq!(value["values"]["sum"], json!("3/10"), "精确域读数必须是 3/10");

    // provenance 显式声明：数值域 + 独立参照关系，且没有 formula_bindings 冒充绑定。
    assert_eq!(result.provenance["numeric_domain"], json!(NUMERIC_DOMAIN));
    assert_eq!(
        result.provenance["formula_relations"]["add"],
        json!("independent_reference")
    );
    assert_eq!(
        result.provenance["formula_relations"]["sub"],
        json!("independent_reference")
    );
    assert!(
        result.provenance.get("formula_bindings").is_none(),
        "精确域实现不是公式 add 的生产方，不得声称公式绑定"
    );
}

#[test]
fn float_literals_are_rejected_so_this_path_cannot_be_the_f64_formula_add() {
    // 数值域判据：f64 浮点字面量被精确域拒绝——生产路径不可能是 f64 的公式 add。
    let result = execute(&request(json!([node_const("a", json!(0.1))]), json!(["a"])));
    assert_eq!(result.status, ComputeStatus::Error);
    assert_eq!(result.issues[0].kind, "execution_failure");
    assert!(
        result.issues[0].message.contains("exact rationals must be integers"),
        "拒绝理由必须点明精确有理数字面量：{}",
        result.issues[0].message
    );
}