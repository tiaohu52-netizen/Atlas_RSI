//! 切片载荷的去向：内联值算得出数；地址完整就自己取；地址不完整或指向容器内部是延迟状态；
//! 什么都没有是 `missing`。四者都不许编数字。
//!
//! 与 `slice_operators.rs` 同属 DESIGN_INTERNAL_SPACE_20261025 §2.2 / §3.2 / §3.3 的阶段一
//! 子集，按「载荷从哪来」单独拆一份，避免单文件膨胀。

use atlas_backend::BackendStatus;
use atlas_compute::{evaluate, Computation, ComputeStatus};
use serde_json::{json, Map, Value};

// ---------------------------------------------------------------------------
// 计算包骨架（与 scripts/build_*_computation.py 产出的 atlas.computation/2 同形）
// ---------------------------------------------------------------------------

/// 一条把切片声明嵌在 `meta.slice` 里的输入（载荷住在声明里）。
fn input_with_slice(id: &str, unit: &str, slice: Value) -> Value {
    json!({ "id": id, "role": "artifact", "unit": unit, "meta": { "slice": slice } })
}

/// 一个切片寻址节点：按顺序引用输入，输出端口带声明单位。
fn slice_node(id: &str, op: &str, args: &[(&str, &str)], unit: &str) -> Value {
    let bindings: Vec<Value> = args
        .iter()
        .map(|(port, input)| json!({ "port": port, "input": input }))
        .collect();
    json!({
        "id": id,
        "op": op,
        "level": "l1",
        "args": bindings,
        "outputs": [{ "name": "v", "identity": { "unit": unit, "estimator": "atlas.formula" } }],
    })
}

/// 把节点端口登记成一条测量输出。
fn register(id: &str, node: &str, quantity: &str, unit: &str) -> Value {
    json!({
        "id": id, "node": node, "port": "v", "quantity": quantity,
        "unit": unit, "estimator": "atlas.formula",
    })
}

fn computation(id: &str, inputs: Vec<Value>, nodes: Vec<Value>, outputs: Vec<Value>) -> Computation {
    let value = json!({
        "schema": "atlas.computation/2",
        "id": id,
        "inputs": inputs,
        "nodes": nodes,
        "outputs": outputs,
    });
    serde_json::from_value(value).expect("计算包应能按 atlas.computation/2 解析")
}

/// 一条内联参数 / 向量切片声明；`frame` / `transforms` 传 `None` 表示**不写这个键**。
fn declared_slice(
    id: &str,
    values: Value,
    frame: Option<&str>,
    transforms: Option<Vec<&str>>,
) -> Value {
    let mut fields = Map::new();
    fields.insert("id".to_string(), json!(id));
    let flat = flatten_len(&values);
    fields.insert("shape".to_string(), json!([flat]));
    fields.insert("dtype".to_string(), json!("f64"));
    fields.insert("n".to_string(), json!(flat));
    if let Some(frame) = frame {
        fields.insert("frame".to_string(), json!(frame));
    }
    if let Some(transforms) = transforms {
        fields.insert("transforms".to_string(), json!(transforms));
    }
    fields.insert("value".to_string(), values);
    Value::Object(fields)
}

/// 一维 / 二维载荷的元素数（声明 shape 用）。
fn flatten_len(values: &Value) -> usize {
    match values.as_array() {
        Some(items) if items.first().is_some_and(Value::is_array) => {
            items.iter().map(|row| flatten_len(row)).sum()
        }
        Some(items) => items.len(),
        None => 1,
    }
}

// ---------------------------------------------------------------------------
// 延迟状态：点名缺哪条边，绝不产出数字
// ---------------------------------------------------------------------------

/// `atlas.length` 节点：非切片算子，消费数值本身。
fn length_node(id: &str, input: &str) -> Value {
    json!({
        "id": id, "op": "atlas.length", "level": "l2",
        "args": [{"port": "x", "input": input}],
        "outputs": [{"name": "n", "identity": {"unit": "count", "estimator": "atlas.length"}}],
    })
}

fn length_register(id: &str, node: &str) -> Value {
    json!({
        "id": id, "node": node, "port": "n", "quantity": "probe.element_count",
        "unit": "count", "estimator": "atlas.length",
    })
}

#[test]
fn a_generic_operator_reads_a_slice_declared_store_payload() {
    // 校验层承认 `meta.slice` 能 ground 一条输入，求值层就必须真的能读——
  // 否则就是「声明说能取、求值说只有 uri」两套话。
    let root = std::env::temp_dir().join(format!(
        "atlas_compute_generic_payload_{}_{}",
        std::process::id(),
        line!()
    ));
    let store = atlas_store::Store::open(&root).expect("测试 store 应能打开");
    let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let digest = store.put_bytes(&bytes).expect("写入 blob");
    let input = json!({
        "id": "p.a", "role": "artifact", "unit": "param_norm",
        "meta": {"slice": {
            "id": "w.q", "shape": [2, 2], "dtype": "f32", "n": 4,
            "frame": "ckpt_probe/raw", "transforms": [],
            "digest": digest.0, "store": root.to_string_lossy(),
        }},
    });
    let computation = computation(
        "probe.generic_payload",
        vec![input],
        vec![length_node("p.len", "p.a")],
        vec![length_register("o.len", "p.len")],
    );
    let result = evaluate(&computation).expect("求值不应失败");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    // 2 而不是 4：`atlas.length` 数的是外层维。若载荷被压成一维 [1,2,3,4]，这里会是 4；
    // 是 2 说明声明的 shape=[2,2] 被真的还原了。
    assert_eq!(result.outputs[0].value, Some(json!(2)));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_generic_operator_with_an_unreachable_slice_store_says_so_honestly() {
    // 旧行为是「只有 uri，内建求值器不会加载它」——那是假话：声明里写得清清楚楚。
    let input = json!({
        "id": "p.a", "role": "artifact", "unit": "param_norm",
        "meta": {"slice": {
            "id": "w.q", "shape": [2, 2], "dtype": "f32", "n": 4,
            "frame": "ckpt_probe/raw", "transforms": [],
            "digest": "11aa22bb33cc", "store": "/nonexistent/atlas/store/run_001",
        }},
    });
    let computation = computation(
        "probe.generic_unreachable",
        vec![input],
        vec![length_node("p.len", "p.a")],
        vec![length_register("o.len", "p.len")],
    );
    let result = evaluate(&computation).expect("求值不应失败");
    assert_eq!(result.status, ComputeStatus::NeedsBackend, "{:#?}", result.outputs);
    let reason = result.outputs[0]
        .reason
        .as_ref()
        .expect("延迟状态必须给理由");
    assert!(reason.contains("不是可达目录"), "{reason}");
    assert!(!reason.contains("只有 uri"), "理由不该再说「只有 uri」：{reason}");
}

#[test]
fn an_address_whose_store_root_is_unreachable_is_deferred_naming_the_root() {
    let mut slice = declared_slice(
        "model.layers.7.mlp.down_proj.weight",
        json!([0.0]),
        Some("ckpt_probe/raw"),
        Some(vec![]),
    );
    // 地址写全了（store 根 + digest + dtype），但根目录不存在：Atlas 不猜路径、不建目录。
    slice.as_object_mut().unwrap().remove("value");
    slice.as_object_mut().unwrap().remove("n");
    slice["shape"] = json!([4, 4]);
    slice["dtype"] = json!("bf16");
    slice["digest"] = json!("11aa22bb33cc");
    slice["store"] = json!("/nonexistent/atlas/store/run_001");

    let computation = computation(
        "probe.store_unreachable",
        vec![input_with_slice("p.a", "param_norm", slice)],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    assert!(
        computation.violations().is_empty(),
        "只有地址的切片仍然是一条合法的边：{:?}",
        computation.violations()
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::NeedsBackend, "{:#?}", result.outputs);
    let output = &result.outputs[0];
    assert_eq!(output.status, BackendStatus::NeedsBackend);
    assert_eq!(output.value, None, "延迟状态不许带一个数");
    let reason = output.reason.clone().expect("延迟状态必须给理由");
    for expected in [
        "/nonexistent/atlas/store/run_001",
        "11aa22bb33cc",
        "bf16",
        "不是可达目录",
    ] {
        assert!(reason.contains(expected), "理由应点名 {expected}：{reason}");
    }
}

#[test]
fn a_tensor_address_into_a_container_is_deferred_naming_the_container_boundary() {
    // `TensorRef` 带容器内名字（`key`）：Atlas 读容器 header / index，但不解码容器内的
    // 张量 payload——这是真边界，不是没接线。
    // 这里把 source 指向一个**真实存在**的空目录，锁住「不因为目录可达就当成 store blob 读」。
    let root = std::env::temp_dir().join(format!(
        "atlas_compute_container_boundary_{}_{}",
        std::process::id(),
        line!()
    ));
    std::fs::create_dir_all(&root).expect("测试目录应能创建");
    let input = json!({
        "id": "p.a",
        "role": "artifact",
        "unit": "param_norm",
        "tensor": {
            "source": root.to_string_lossy(),
            "key": "model.layers.7.mlp.down_proj.weight",
            "digest": "11aa22bb33cc",
            "dtype": "bf16",
            "shape": [4, 4],
            "frame": "ckpt_probe/raw",
        },
    });
    let computation = computation(
        "probe.container_boundary",
        vec![input],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::NeedsBackend, "{:#?}", result.outputs);
    let output = &result.outputs[0];
    assert_eq!(output.value, None, "延迟状态不许带一个数");
    let reason = output.reason.clone().expect("延迟状态必须给理由");
    assert!(reason.contains("不解码容器内的张量 payload"), "{reason}");
    assert!(reason.contains("model.layers.7.mlp.down_proj.weight"), "{reason}");
    assert!(
        !reason.contains("没有 digest"),
        "有容器内名字时不该走 store 取数那条路：{reason}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_address_missing_a_component_is_deferred_naming_which_one() {
    // store 根 + digest 写了，dtype 没写：地址不完整，理由点名缺的是哪一段。
    let mut slice = declared_slice("w.q", json!([0.0]), Some("ckpt_probe/raw"), Some(vec![]));
    let object = slice.as_object_mut().unwrap();
    object.remove("value");
    object.remove("n");
    object.remove("dtype");
    object.insert("shape".to_string(), json!([4]));
    object.insert("digest".to_string(), json!("11aa22bb33cc"));
    object.insert("store".to_string(), json!("/nonexistent/atlas/store/run_001"));

    let computation = computation(
        "probe.address_incomplete",
        vec![input_with_slice("p.a", "param_norm", slice)],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::NeedsBackend, "{:#?}", result.outputs);
    let output = &result.outputs[0];
    assert_eq!(output.value, None, "延迟状态不许带一个数");
    let reason = output.reason.clone().expect("延迟状态必须给理由");
    assert!(reason.contains("dtype"), "理由应点名缺 dtype：{reason}");
    assert!(reason.contains("Atlas 会自己按"), "理由应说明补齐后 Atlas 自己取：{reason}");
}

#[test]
fn an_address_in_a_reachable_store_is_fetched_and_computed() {
    // store 根 + digest + dtype 都声明齐了，blob 也真在库里 ⇒ 这是**接线**，不是新能力：
    // 直接取回来算，不落延迟状态。以前这里一律落 `needs_backend`，等于把「没接线」说成「没能力」。
    let root = std::env::temp_dir().join(format!(
        "atlas_compute_store_fetch_{}_{}",
        std::process::id(),
        line!()
    ));
    let store = atlas_store::Store::open(&root).expect("测试 store 应能打开");
    let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let digest = store.put_bytes(&bytes).expect("写入 blob");
    let mut slice = declared_slice("w.q", json!([0.0]), Some("ckpt_probe/raw"), Some(vec![]));
    let object = slice.as_object_mut().unwrap();
    object.remove("value");
    object.remove("n");
    object.insert("shape".to_string(), json!([2, 2]));
    object.insert("dtype".to_string(), json!("f32"));
    object.insert("digest".to_string(), json!(digest.0));
    object.insert("store".to_string(), json!(root.to_string_lossy().into_owned()));
    let computation = computation(
        "probe.store_fetch",
        vec![input_with_slice("p.a", "param_norm", slice)],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    // [1,2,3,4] 的 Frobenius 范数 = sqrt(30) = 5.477225575051661
    assert_eq!(result.outputs[0].value, Some(json!(5.477225575051661)));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_store_blob_whose_length_disagrees_with_the_declared_shape_is_refused() {
    // 字节数与 shape×dtype 对不上：不静默截断也不补齐，直接拒收。
    let root = std::env::temp_dir().join(format!(
        "atlas_compute_store_mismatch_{}_{}",
        std::process::id(),
        line!()
    ));
    let store = atlas_store::Store::open(&root).expect("测试 store 应能打开");
    let bytes: Vec<u8> = [1.0f32, 2.0, 3.0]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let digest = store.put_bytes(&bytes).expect("写入 blob");
    let mut slice = declared_slice("w.q", json!([0.0]), Some("ckpt_probe/raw"), Some(vec![]));
    let object = slice.as_object_mut().unwrap();
    object.remove("value");
    object.remove("n");
    object.insert("shape".to_string(), json!([2, 2]));
    object.insert("dtype".to_string(), json!("f32"));
    object.insert("digest".to_string(), json!(digest.0));
    object.insert("store".to_string(), json!(root.to_string_lossy().into_owned()));
    let computation = computation(
        "probe.store_mismatch",
        vec![input_with_slice("p.a", "param_norm", slice)],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::Error, "{:#?}", result.outputs);
    let reason = result.outputs[0]
        .reason
        .as_ref()
        .expect("字节数不符必须给出理由");
    assert!(reason.contains("取到 12 字节"), "{reason}");
    assert!(reason.contains("推出 16"), "{reason}");
    assert_eq!(result.outputs[0].value, None, "拒收时不许带一个截断出来的数");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn an_unknown_dtype_is_deferred_without_a_guessed_element_width() {
    // 声明的 dtype 不在宽度表里：宽度未知就只能交回后端，绝不按猜的切法读字节。
    let mut slice = declared_slice("w.q", json!([0.0]), Some("ckpt_probe/raw"), Some(vec![]));
    let object = slice.as_object_mut().unwrap();
    object.insert("dtype".to_string(), json!("ggml_tq9_0"));
    object.insert("n".to_string(), json!(6));
    object.insert("shape".to_string(), json!([6]));
    // 24 字节：够切成 6 个 f32，但 dtype 名字不认识，因此不允许按任何宽度解释。
    object.insert(
        "value".to_string(),
        json!({
            "dtype": "ggml_tq9_0",
            "shape": [6],
            "data_base64": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        }),
    );

    let computation = computation(
        "probe.unknown_dtype",
        vec![input_with_slice("p.a", "param_norm", slice)],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::NeedsBackend, "{:#?}", result.outputs);
    let output = &result.outputs[0];
    assert_eq!(output.value, None, "不认识 dtype 时不允许猜出数字");
    let reason = output.reason.clone().expect("延迟状态必须给理由");
    assert!(reason.contains("ggml_tq9_0"), "{reason}");
    assert!(reason.contains("不猜元素宽度"), "{reason}");
    assert!(reason.contains("反量化"), "量化载荷要先按声明口径反量化：{reason}");
    assert!(
        !reason.contains("字节/元素"),
        "宽度未知时不能报出一个字节宽度：{reason}"
    );
}

#[test]
fn a_slice_with_neither_payload_nor_address_is_missing() {
    // 既没内联值，也没 digest / store / 张量地址：这条边不存在，是 `missing` 而非「延后可补」。
    let mut slice = declared_slice("w.q", json!([0.0]), Some("ckpt_probe/raw"), Some(vec![]));
    slice.as_object_mut().unwrap().remove("value");
    let input = json!({
        "id": "p.a",
        "role": "artifact",
        "unit": "param_norm",
        "uri": "work/whatever.safetensors",
        "meta": { "slice": slice },
    });
    let computation = computation(
        "probe.no_payload",
        vec![input],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::Missing, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, None);
    let reason = result.outputs[0].reason.clone().expect("缺就写缺");
    assert!(reason.contains("既没有内联 `value`"), "{reason}");
    assert!(reason.contains("Atlas 不猜"), "{reason}");
}

#[test]
fn an_inline_payload_without_a_declared_unit_is_missing_not_defaulted() {
    // 单位是类型，不是可以补的默认值：缺单位时这条算术无法实例化，只能记 `missing`。
    let computation = computation(
        "probe.no_unit",
        vec![json!({
            "id": "p.a",
            "role": "artifact",
            "meta": { "slice": declared_slice("w.q", json!([1.0, 2.0]), Some("ckpt/raw"), Some(vec![])) },
        })],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::Missing, "{:#?}", result.outputs);
    let reason = result.outputs[0].reason.clone().expect("缺单位必须给理由");
    assert!(reason.contains("没有声明单位"), "{reason}");
    assert_eq!(result.outputs[0].value, None);
}

