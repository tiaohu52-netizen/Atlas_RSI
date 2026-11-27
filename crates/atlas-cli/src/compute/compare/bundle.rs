//! A declared bundle observation as an auditable comparison operand.
//!
//! 两条选择路线，取决于产物声明了什么：
//!
//! * **module 轴读数**（PROTOCOL §1.4 记载的历史形式）：一维、按 `module` 轴标签选一个数；
//! * **按轴钉位**（`select`）：worker 交出的 L1 读数带 `axis_of_dim`（每一维是哪条轴），
//!   调用方把**每一条轴**钉到一个标签，剩下恰好一个元素。
//!
//! 两条路线都只**搬运**产物里已有的数，不做任何归约 —— 归约是 L2，住在公式里。
use std::collections::BTreeMap;

use atlas_compute::{identity_of, ComparisonOperand, ContextOrigin};
use atlas_core::BundleMeta;
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Map, Value};

use crate::Fault;

/// 一次选择的结果：选出的数，以及逐轴标签（module 轴路线不产生后者）。
struct Picked {
    number: f64,
    selection: Map<String, Value>,
}

pub(crate) fn operand(
    path: &str,
    label: &str,
    select: Option<&Value>,
    witnesses: BTreeMap<String, String>,
    source: &Value,
) -> Result<ComparisonOperand, Fault> {
    let report = atlas_check::check_artifact(atlas_check::KIND_BUNDLE, source);
    if !report.ok {
        return Err(Fault::Runtime(format!("{path} 的 bundle 未通过校验：{:?}", report.checks)));
    }
    let bundle: BundleMeta = serde_json::from_value(source.clone())
        .map_err(|e| Fault::Runtime(format!("{path} 的 bundle 无法读取：{e}")))?;
    let picked = match select {
        None => module_axis_pick(path, label, &bundle)?,
        Some(spec) => pick(path, label, &bundle, spec)?,
    };
    let context = observation_context(&bundle, label, picked.selection);
    let model = bundle.provenance.model_hash.clone().filter(|hash| !hash.is_empty());
    Ok(ComparisonOperand {
        artifact: path.into(), output: label.into(), witnesses,
        identity: identity_of(bundle.key, label.into(), bundle.caliber.scope, bundle.unit,
                              bundle.caliber.estimator, model, None, None, None, None, None),
        // The bundle artifact is the worker's own wire record of this observation:
        // its caliber.extra was written when the reading was taken, not by the
        // caller of this comparison. Cross-artifact model identity still needs a
        // witness, and the sample digest remains a one-sided record.
        context_origin: ContextOrigin::Witness, measurement_context: Some(context), value: Some(picked.number),
    })
}

/// 这条观测的口径：只搬 bundle 里**已经写下**的事实，不推断。
///
/// 缺字段与 `null` 都保持 `null` —— 比较层据此停在 `undetermined`，而不是猜一个可比条件。
fn observation_context(bundle: &BundleMeta, label: &str, selection: Map<String, Value>) -> Map<String, Value> {
    let extra = &bundle.caliber.extra;
    let mut context = Map::new();
    // 「观测的是哪个量」由产物自己声明（`caliber.extra.quantity`）：一条量的 L1 读数
    // 可能分成好几个 bundle（logits 与 target 各一份），用 bundle key 当量名会让
    // 多输入折叠的 `quantity` 面自己跟自己冲突。没声明的历史产物才回落到 key。
    context.insert("quantity".into(), extra.get("quantity").cloned()
        .unwrap_or_else(|| json!(bundle.key)));
    context.insert("pathway".into(), json!(label));
    for key in ["computes", "device", "sample_identity", "source_dtype"] {
        context.insert(key.into(), extra.get(key).cloned().unwrap_or(Value::Null));
    }
    context.insert("rowset".into(), known_string(&bundle.caliber.rowset));
    context.insert("aggregation".into(), known_string(&bundle.caliber.aggregation));
    context.insert("eval_pos".into(), match extra.get("eval_pos") {
        Some(Value::Null) => json!({"selection": "all"}),
        Some(v) => json!({"selection": "explicit", "positions": v}),
        None => Value::Null,
    });
    context.insert("invocation".into(), match extra.get("invocation_per_pathway").and_then(|v| v.get(label)) {
        Some(Value::Null) => json!({"selection": "unique"}),
        Some(v) => json!({"selection": "index", "index": v}),
        None => Value::Null,
    });
    context.insert("samples".into(), extra.get("samples_per_pathway").and_then(|v| v.get(label)).cloned().unwrap_or(Value::Null));
    if !selection.is_empty() {
        // 逐轴钉位属于这条观测本身：同一个量的两个不同元素不是同一个观测。
        context.insert("axis_selection".into(), Value::Object(selection));
    }
    let model = bundle.provenance.model_hash.clone().filter(|hash| !hash.is_empty());
    // Two different models can be compared, but absent provenance is not evidence.
    // This hash is only a declared locator (some adapters sample weights);
    // cross-artifact identity still requires an independent witness.
    context.insert("model_provenance_declared".into(), if model.is_some() { json!(true) } else { Value::Null });
    context
}

/// 一条 L1 读数的**整体**：按 `value.shape` 解出的嵌套数组 + 单位 + 口径。
pub(crate) struct WholeReading {
    pub(crate) nested: Value,
    pub(crate) unit: atlas_core::Unit,
    pub(crate) context: Map<String, Value>,
    pub(crate) model: Option<String>,
}

/// 把整份 bundle 的载荷交出去，**不在这里做任何归约**。
///
/// 为什么需要这条路线：`op=measure` 只交 L1 张量（设计 §3.2 PY-1），而 NLL / 熵 / 均值
/// 这些折叠已经在 `crates/atlas-formula/formulas/*.atlas` 里作为分发生成公式存在
/// （`nll_mean` / `softmax_entropy` / `entropy` …）。计算包用 `atlas.<公式名>` 的节点把
/// L1 张量折成标量，比较的两侧就是**由 Rust 在类型化计算图上算出来的量** —— Python 侧
/// 不需要再折一次，Rust 侧也不用只当消费者。
pub(crate) fn whole_reading(path: &str, label: &str, source: &Value) -> Result<WholeReading, Fault> {
    let report = atlas_check::check_artifact(atlas_check::KIND_BUNDLE, source);
    if !report.ok {
        return Err(Fault::Runtime(format!("{path} 的 bundle 未通过校验：{:?}", report.checks)));
    }
    let bundle: BundleMeta = serde_json::from_value(source.clone())
        .map_err(|e| Fault::Runtime(format!("{path} 的 bundle 无法读取：{e}")))?;
    declare_pathway(path, label, &bundle)?;
    let numbers = decode_all(path, &bundle)?;
    let total: usize = bundle.value.shape.iter().map(|dim| *dim as usize).product();
    if numbers.len() != total || total == 0 {
        return Err(Fault::Runtime(format!("{path} 的元素数 {} 与 shape {:?} 不一致", numbers.len(), bundle.value.shape)));
    }
    let nested = nest(&numbers, &bundle.value.shape);
    let model = bundle.provenance.model_hash.clone().filter(|hash| !hash.is_empty());
    Ok(WholeReading {
        nested, unit: bundle.unit.clone(),
        context: observation_context(&bundle, label, Map::new()), model,
    })
}

/// 通路名要在产物里对上号：`module` 轴标签或 `meta.pathway`，二者必居其一。
///
/// 放过去路名对不上号的选择，等于让调用方的字符串决定「这是哪个通路的读数」。
fn declare_pathway(path: &str, label: &str, bundle: &BundleMeta) -> Result<(), Fault> {
    if let Some(axis) = bundle.axes.get("module") {
        if axis.labels.iter().any(|v| v.as_str() == Some(label)) {
            return Ok(());
        }
        return Err(Fault::Usage(format!("{path} 的 module 轴没有标签 {label:?}")));
    }
    match bundle.meta.get("pathway").and_then(Value::as_str).filter(|text| !text.is_empty()) {
        Some(pid) if pid == label => Ok(()),
        Some(pid) => Err(Fault::Usage(format!("{path} 是通路 {pid:?} 的读数，不能按 {label:?} 选择"))),
        None => Err(Fault::Usage(format!(
            "{path} 既没有 module 轴也没有 meta.pathway，不能确认这条读数属于通路 {label:?}"
        ))),
    }
}

/// 解出全部元素：`f32` / `f64` 是读数本身，`i64` 是给 gather 用的下标（token id）。
fn decode_all(path: &str, bundle: &BundleMeta) -> Result<Vec<f64>, Fault> {
    let bytes = STANDARD.decode(&bundle.value.data_base64)
        .map_err(|e| Fault::Runtime(format!("{path} 的值不是合法 base64：{e}")))?;
    let (width, dtype) = match bundle.value.dtype.as_str() {
        "f32" => (4usize, "f32"), "f64" => (8, "f64"), "i64" => (8, "i64"),
        other => return Err(Fault::Usage(format!(
            "{path} 的 dtype {other:?} 不能解码；已知 f32 / f64 / i64"
        ))),
    };
    if bytes.len() != bytes.len() / width * width {
        return Err(Fault::Runtime(format!("{path} 的字节数不是 {} 的整数倍", width)));
    }
    let numbers: Vec<f64> = match dtype {
        "f32" => bytes.chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("checked width")) as f64).collect(),
        "f64" => bytes.chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("checked width"))).collect(),
        _ => bytes.chunks_exact(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("checked width")) as f64).collect(),
    };
    if dtype != "i64" && numbers.iter().any(|value| !value.is_finite()) {
        return Err(Fault::Runtime(format!("{path} 的读数含非有限数")));
    }
    Ok(numbers)
}

/// 按 `shape` 把行主序的一维数组合成嵌套数组（秩 1 就是扁平数组）。
fn nest(numbers: &[f64], shape: &[u64]) -> Value {
    let Some((&first, rest)) = shape.split_first() else {
        return json!(numbers.to_vec());
    };
    if rest.is_empty() {
        return Value::Array(numbers.iter().map(|value| json!(value)).collect());
    }
    let group = numbers.len() / usize::try_from(first).unwrap_or(numbers.len().max(1));
    Value::Array(numbers.chunks(group.max(1)).map(|part| nest(part, rest)).collect())
}

/// PROTOCOL §1.4 的历史形式：一维 `module` 轴读数，按标签选一个数。
fn module_axis_pick(path: &str, label: &str, bundle: &BundleMeta) -> Result<Picked, Fault> {
    let axis = bundle.axes.get("module")
        .ok_or_else(|| Fault::Usage(format!(
            "{path} 缺 module 轴，不能按模块选择；按轴钉位读数请给出 select（那条轴是 axis_of_dim 声明的）"
        )))?;
    if bundle.value.shape.as_slice() != [axis.labels.len() as u64] {
        return Err(Fault::Usage(format!("{path} 必须是一维 module 轴读数")));
    }
    let matches: Vec<usize> = axis.labels.iter().enumerate()
        .filter_map(|(i, v)| (v.as_str() == Some(label)).then_some(i)).collect();
    if matches.len() != 1 {
        return Err(Fault::Usage(format!("{path} 的 module 标签 {label:?} 应出现一次，实际 {} 次", matches.len())));
    }
    Ok(Picked { number: decode_number(path, bundle, matches[0])?, selection: Map::new() })
}

/// 按轴钉位：`select` 必须把这条读数的**每一条**轴都钉到一个标签，剩下恰好一个元素。
///
/// 逐轴核对而不是「按顺序给下标」：下标顺序会把调用方的猜测当成事实，而轴名与标签是
/// 产物自己声明过的（`axis_of_dim` + `axes[].labels`）—— 对不上就是选错了观测。
fn pick(path: &str, label: &str, bundle: &BundleMeta, spec: &Value) -> Result<Picked, Fault> {
    let wanted = spec.as_object()
        .ok_or_else(|| Fault::Usage(format!("{path} 的 select 必须是 {{轴名: 标签}} 对象")))?;
    if bundle.axis_of_dim.is_empty() {
        return Err(Fault::Usage(format!(
            "{path} 没有声明 axis_of_dim（每一维是哪条轴），不能按轴选择元素"
        )));
    }
    let unknown: Vec<&str> = wanted.keys()
        .filter(|key| !bundle.axis_of_dim.iter().any(|name| name == *key))
        .map(String::as_str).collect();
    if !unknown.is_empty() {
        return Err(Fault::Usage(format!(
            "{path} 的 select 有多余的轴 {unknown:?}；这条读数声明的轴是 {:?}", bundle.axis_of_dim
        )));
    }
    declare_pathway(path, label, bundle)?;
    let mut flat: usize = 0;
    let mut selection = Map::new();
    for (dim, name) in bundle.axis_of_dim.iter().enumerate() {
        let axis = bundle.axes.get(name).ok_or_else(|| Fault::Runtime(format!(
            "{path} 的 axis_of_dim[{dim}] 指向不存在的轴 {name:?}"
        )))?;
        let want = wanted.get(name).ok_or_else(|| Fault::Usage(format!(
            "{path} 的 select 缺轴 {name:?}；需要把这条读数的每条轴都钉住（{:?}）", bundle.axis_of_dim
        )))?;
        let hits: Vec<usize> = axis.labels.iter().enumerate()
            .filter_map(|(i, v)| (v == want).then_some(i)).collect();
        match hits.len() {
            0 => {
                let preview: Vec<&Value> = axis.labels.iter().take(8).collect();
                return Err(Fault::Usage(format!(
                    "{path} 的轴 {name:?} 没有标签 {want:?}（前几个标签：{preview:?}）"
                )));
            }
            1 => {}
            n => return Err(Fault::Usage(format!("{path} 的轴 {name:?} 标签 {want:?} 出现 {n} 次，不唯一"))),
        }
        selection.insert(name.clone(), want.clone());
        let len = *bundle.value.shape.get(dim).ok_or_else(|| Fault::Runtime(format!(
            "{path} 的 axis_of_dim 比 value.shape 长"
        )))? as usize;
        flat = flat.checked_mul(len).ok_or_else(|| Fault::Runtime(format!("{path} 的形状过大")))? + hits[0];
    }
    let total: usize = bundle.value.shape.iter().map(|dim| *dim as usize).product();
    if flat >= total {
        return Err(Fault::Runtime(format!("{path} 选中的元素下标 {flat} 超出元素数 {total}")));
    }
    Ok(Picked { number: decode_number(path, bundle, flat)?, selection })
}

/// 按 dtype 解出第 `index` 个元素；只有能逐字节解码的浮点 dtype 才参与比较。
fn decode_number(path: &str, bundle: &BundleMeta, index: usize) -> Result<f64, Fault> {
    let bytes = STANDARD.decode(&bundle.value.data_base64)
        .map_err(|e| Fault::Runtime(format!("{path} 的值不是合法 base64：{e}")))?;
    let (width, dtype) = match bundle.value.dtype.as_str() {
        "f32" => (4, "f32"), "f64" => (8, "f64"),
        _ => return Err(Fault::Usage(format!("{path} 的 dtype 不支持比较，需要可解码的 f32 或 f64"))),
    };
    let count: usize = bundle.value.shape.iter().map(|dim| *dim as usize).product();
    if bytes.len() != count.checked_mul(width).unwrap_or(usize::MAX) {
        return Err(Fault::Runtime(format!("{path} 的值字节数与 shape 不一致")));
    }
    let start = index * width;
    let number = if dtype == "f32" {
        f32::from_le_bytes(bytes[start..start + 4].try_into().expect("checked length")) as f64
    } else {
        f64::from_le_bytes(bytes[start..start + 8].try_into().expect("checked length"))
    };
    if !number.is_finite() {
        return Err(Fault::Runtime(format!("{path} 的读数不是有限数")));
    }
    Ok(number)
}

fn known_string(value: &str) -> Value {
    if value.is_empty() || value == "?" { Value::Null } else { json!(value) }
}
