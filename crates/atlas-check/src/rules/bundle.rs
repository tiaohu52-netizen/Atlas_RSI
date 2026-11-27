//! bundle 与 fitness 的语义检查。

use super::*;

/// 每条轴的标签数必须等于值在**它那一维**的长度（PROTOCOL §1.3 不变量 3）。
///
/// **为什么按长度配对而不是按位置**：`axes` 是 `BTreeMap`（按轴名排序），契约里没有
/// 「第 i 条轴对应第 i 维」这一信息，所以按位置比会把字母序当成形状序。这里检查的是
/// 该不变量在这一契约下唯一可判的形式：**轴数等于秩，且两侧长度多重集合相等**。
/// 秩 1 时它退化成旧的「labels 长度 == shape[0]」，逐字同义；秩 ≥ 2 时它比旧实现严
/// （旧实现只比第一维，把「64 个 feature 标签配 shape[0]=1」这种错放过去了）。
///
/// 产物**声明**了 `axis_of_dim`（每一维是哪条轴）时走另一条更严的判定：逐维精确配对，
/// 见 [`check_declared_axis_order`]。没声明的旧产物仍按多重集合判，不接受猜测。
pub(crate) fn check_bundle_axis_labels(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let axes = match artifact.get("axes").and_then(|value| value.as_object()) {
        Some(map) => map,
        None => return out,
    };
    let dims: Vec<u64> = match artifact
        .get("value")
        .and_then(|value| value.get("shape"))
        .and_then(|value| value.as_array())
    {
        Some(list) => list.iter().filter_map(|dim| dim.as_u64()).collect(),
        None => return out,
    };
    if axes.is_empty() || dims.is_empty() {
        return out;
    }
    // 产物自己声明了「第 i 维是哪条轴」⇒ 逐维精确核对，不再靠标签数配对。
    if let Some(declared) = artifact
        .get("axis_of_dim")
        .and_then(|value| value.as_array())
        .filter(|list| !list.is_empty())
    {
        return check_declared_axis_order(axes, &dims, declared);
    }
    if axes.len() != dims.len() {
        out.push(violation(
            ID_AXIS_LABELS,
            TH_AXIS_LABELS,
            FIX_AXIS_LABELS,
            &format!(
                "轴 {} 条与值秩 {}（shape {:?}）不一致",
                axes.len(),
                dims.len(),
                dims
            ),
        ));
        return out;
    }
    let mut counts: Vec<(u64, String)> = axes
        .iter()
        .map(|(name, axis)| {
            (
                axis.get("labels")
                    .and_then(|value| value.as_array())
                    .map(|list| list.len() as u64)
                    .unwrap_or(0),
                name.clone(),
            )
        })
        .collect();
    // 先按**标签数**排序（元组第一项就是它），再与同样升序的维一一配对；
    // 按轴名排序会把字母序当成形状序，那是另一回事。
    counts.sort();
    let mut sorted = dims.clone();
    sorted.sort_unstable();
    for ((count, name), dim) in counts.iter().zip(sorted) {
        if *count != dim {
            out.push(violation(
                ID_AXIS_LABELS,
                TH_AXIS_LABELS,
                FIX_AXIS_LABELS,
                &format!(
                    "axes.{name}.labels，标签 {count} 个，shape = {dims:?} 里没有这么长的维"
                ),
            ));
        }
    }
    out
}

/// 产物声明了「第 i 维是哪条轴」时逐维核对：轴必须存在、不重复、标签数等于该维长度。
///
/// **为什么值得单开一条分支**：按轴选元素（`atlas compute compare --left-select` /
/// `meta.bundle_observation.select`）读的就是这个映射。声明写错而闸门放过，选出来的是
/// **另一个元素** —— 一个「看着像数」的假读数，比报违规坏得多。
fn check_declared_axis_order(
    axes: &serde_json::Map<String, Value>,
    dims: &[u64],
    declared: &[Value],
) -> Vec<Violation> {
    let names: Vec<&str> = declared.iter().filter_map(|item| item.as_str()).collect();
    let mut out = Vec::new();
    if names.len() != declared.len() {
        out.push(violation(
            ID_AXIS_LABELS,
            TH_AXIS_LABELS,
            FIX_AXIS_LABELS,
            "axis_of_dim，每一维必须是轴名字符串",
        ));
        return out;
    }
    if names.len() != dims.len() {
        out.push(violation(
            ID_AXIS_LABELS,
            TH_AXIS_LABELS,
            FIX_AXIS_LABELS,
            &format!(
                "axis_of_dim 声明 {} 维，value.shape 秩 {}（shape = {:?}）",
                names.len(),
                dims.len(),
                dims
            ),
        ));
    }
    if axes.len() != names.len() {
        out.push(violation(
            ID_AXIS_LABELS,
            TH_AXIS_LABELS,
            FIX_AXIS_LABELS,
            &format!("轴 {} 条，axis_of_dim 指了 {} 条", axes.len(), names.len()),
        ));
    }
    for (index, name) in names.iter().enumerate() {
        if names[..index].contains(name) {
            out.push(violation(
                ID_AXIS_LABELS,
                TH_AXIS_LABELS,
                FIX_AXIS_LABELS,
                &format!("axis_of_dim[{index}] 重复声明轴 {name:?}"),
            ));
            continue;
        }
        let Some(axis) = axes.get(*name) else {
            out.push(violation(
                ID_AXIS_LABELS,
                TH_AXIS_LABELS,
                FIX_AXIS_LABELS,
                &format!("axis_of_dim[{index}] = {name:?}，axes 里没有这条轴"),
            ));
            continue;
        };
        if let Some(inner) = axis.get("name").and_then(|value| value.as_str()) {
            if inner != *name {
                out.push(violation(
                    ID_AXIS_LABELS,
                    TH_AXIS_LABELS,
                    FIX_AXIS_LABELS,
                    &format!("axes.{name:?}.name = {inner:?}，与 axis_of_dim 指的轴名不一致"),
                ));
            }
        }
        let count = axis
            .get("labels")
            .and_then(|value| value.as_array())
            .map(|list| list.len() as u64)
            .unwrap_or(0);
        match dims.get(index) {
            Some(dim) if count != *dim => out.push(violation(
                ID_AXIS_LABELS,
                TH_AXIS_LABELS,
                FIX_AXIS_LABELS,
                &format!(
                    "axes.{name:?}.labels，标签 {count} 个，第 {index} 维长度 {dim}"
                ),
            )),
            Some(_) | None => {}
        }
    }
    out
}

/// data_base64 必须能解码（PROTOCOL §1.2：值是原始 little-endian 字节的 base64）。
pub(crate) fn check_bundle_value_base64(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let data = match artifact
        .get("value")
        .and_then(|value| value.get("data_base64"))
        .and_then(|value| value.as_str())
    {
        Some(text) => text,
        None => return out,
    };
    if let Err(err) = b64_decode(data) {
        out.push(violation(
            ID_VALUE_BASE64,
            TH_VALUE_BASE64,
            FIX_VALUE_BASE64,
            &format!("value.data_base64，{err}"),
        ));
    }
    out
}

/// 解码后的字节数必须等于 shape 乘积 × dtype 宽度。
pub(crate) fn check_bundle_value_bytes(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let dtype = match artifact
        .get("value")
        .and_then(|value| value.get("dtype"))
        .and_then(|value| value.as_str())
    {
        Some(text) => text,
        None => return out,
    };
    let width = match dtype_width(dtype) {
        Some(width) => width,
        None => return out,
    };
    let shape = match artifact
        .get("value")
        .and_then(|value| value.get("shape"))
        .and_then(|value| value.as_array())
    {
        Some(dims) => dims,
        None => return out,
    };
    let mut count: u64 = 1;
    for dim in shape {
        match dim.as_u64() {
            Some(n) => count = count.saturating_mul(n),
            None => return out,
        }
    }
    let expected = count.saturating_mul(width);
    // 解码失败由 base64 那条规则报，这里不重复喊。
    let bytes = match decode_bundle_bytes(artifact) {
        Some(bytes) => bytes,
        None => return out,
    };
    let actual = bytes.len() as u64;
    if actual != expected {
        out.push(violation(
            ID_VALUE_BYTES,
            TH_VALUE_BYTES,
            FIX_VALUE_BYTES,
            &format!("value.data_base64，实际 {actual} 字节，期望 {expected} 字节"),
        ));
    }
    out
}

/// Inf 一律是 bug；NaN 允许（PROTOCOL §1.3 不变量 7）。
pub(crate) fn check_bundle_no_infinite(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let dtype = match artifact
        .get("value")
        .and_then(|value| value.get("dtype"))
        .and_then(|value| value.as_str())
    {
        Some(text) => text,
        None => return out,
    };
    let bytes = match decode_bundle_bytes(artifact) {
        Some(bytes) => bytes,
        None => return out,
    };

    // 找第一个 Inf 的下标。
    let mut inf_at: Option<usize> = None;
    match dtype {
        "f64" => {
            for (index, chunk) in bytes.chunks_exact(8).enumerate() {
                let mut buffer = [0u8; 8];
                buffer.copy_from_slice(chunk);
                if f64::from_le_bytes(buffer).is_infinite() {
                    inf_at = Some(index);
                    break;
                }
            }
        }
        "f32" => {
            for (index, chunk) in bytes.chunks_exact(4).enumerate() {
                let mut buffer = [0u8; 4];
                buffer.copy_from_slice(chunk);
                if f32::from_le_bytes(buffer).is_infinite() {
                    inf_at = Some(index);
                    break;
                }
            }
        }
        _ => {}
    }

    if let Some(index) = inf_at {
        out.push(violation(
            ID_NO_INF,
            TH_NO_INF,
            FIX_NO_INF,
            &format!("value.data_base64，第 {index} 个元素是 Inf"),
        ));
    }
    out
}

/// caliber.n 必须 ≥ 1：没有数据就不产出这个 bundle（PROTOCOL §1.3 不变量 4 / 6）。
pub(crate) fn check_bundle_caliber_n(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let n = match artifact
        .get("caliber")
        .and_then(|caliber| caliber.get("n"))
        .and_then(|value| value.as_u64())
    {
        Some(n) => n,
        None => return out,
    };
    if n < 1 {
        out.push(violation(
            ID_CALIBER_N,
            TH_CALIBER_N,
            FIX_CALIBER_N,
            &format!("caliber.n = {n}"),
        ));
    }
    out
}

/// An explicitly supplied replay command must contain text.
pub(crate) fn check_bundle_script(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let script = match artifact
        .get("provenance")
        .and_then(|provenance| provenance.get("script"))
        .and_then(|value| value.as_str())
    {
        Some(text) => text,
        None => return out,
    };
    if script.trim().is_empty() {
        out.push(violation(
            ID_SCRIPT,
            TH_SCRIPT,
            FIX_SCRIPT,
            "provenance.script",
        ));
    }
    out
}

/// `train` 必须同时有 `H` 空间漂移；`Fit=(reach_Θ, drift_H, gain_F)` 缺一不可。
///
/// schema 只能表达“字段是对象或 null”，不能表达“train ⇒ 非 null”，
/// 所以这条跨字段不变量放在 lint 层。
pub(crate) fn check_fitness_train_requires_hidden_drift(artifact: &Value) -> Vec<Violation> {
    if artifact.get("verdict").and_then(Value::as_str) != Some("train") {
        return Vec::new();
    }
    match artifact.get("drift_h") {
        Some(value) if !value.is_null() => Vec::new(),
        _ => vec![violation(
            ID_FITNESS_DRIFT,
            TH_FITNESS_DRIFT,
            FIX_FITNESS_DRIFT,
            "verdict",
        )],
    }
}

/// dtype 对应的字节宽度。
fn dtype_width(dtype: &str) -> Option<u64> {
    match dtype {
        "f32" => Some(4),
        "f64" => Some(8),
        "i64" => Some(8),
        _ => None,
    }
}

/// 解码 bundle 的值字节。
fn decode_bundle_bytes(artifact: &Value) -> Option<Vec<u8>> {
    let data = artifact
        .get("value")
        .and_then(|value| value.get("data_base64"))
        .and_then(|value| value.as_str())?;
    b64_decode(data).ok()
}

/// 标准 base64 解码（允许空白，允许 `=` 填充）。
///
/// **为什么不引 base64 crate**：本 crate 的依赖被限制在
/// serde / serde_json / schemars / thiserror / jsonschema / atlas-core。
/// 解码就几十行，自己写反而少一个依赖。
///
/// **为什么必须自己解**：Inf 规则要看**字节**里的位模式 ——
/// JSON 里没有 Inf 字面量，不解码就看不见「某个单元是 Inf」。
pub(crate) fn b64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    let mut padding: usize = 0;
    for ch in input.chars() {
        if ch.is_ascii_whitespace() {
            continue;
        }
        if ch == '=' {
            padding += 1;
            continue;
        }
        if padding > 0 {
            return Err("填充符之后还有数据".to_string());
        }
        let value = match ch {
            'A'..='Z' => ch as u32 - 'A' as u32,
            'a'..='z' => ch as u32 - 'a' as u32 + 26,
            '0'..='9' => ch as u32 - '0' as u32 + 52,
            '+' => 62,
            '/' => 63,
            _ => return Err(format!("非法 base64 字符 `{ch}`")),
        };
        acc = (acc << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
            // 把已取走的位清掉：否则 acc 会一直涨，最后溢出。
            acc &= (1u32 << bits) - 1;
        }
    }
    if bits >= 6 {
        return Err("长度不是合法的 base64".to_string());
    }
    if bits > 0 && (acc & ((1u32 << bits) - 1)) != 0 {
        return Err("尾部填充位不是 0".to_string());
    }
    Ok(out)
}
