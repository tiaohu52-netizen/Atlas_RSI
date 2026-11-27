//! `atlas measurement export`：capture 载荷（`.bin`）→ 可复算的 JSON 张量（E14 数据边）。
//!
//! 「一次采集多路消费」的第一条数据边：capture 保留的张量载荷此前只有 summary 标量
//! 能被消费（全仓没有任何 Rust 代码读 payload 字节）。本模块按 artifact 自带的
//! dtype/shape/payload_path 解码，并**先校验内容摘要**——错摘要 fail-closed，
//! 绝不解码错误字节。bfloat16 等无原生解码的 dtype 具名拒绝。

use std::fs;
use std::path::Path;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use atlas_session::measurement::MeasurementSession;

use crate::jsonio::{emit, read_json};
use crate::{Args, Fault};



/// gradient evidence NDJSON 的 payloads sidecar 行（`op=gradient` 产出）。
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
struct GradientPayloadRow {
    /// 逐条载荷元数据（module / label / dtype / shape / digest / payload_path）。
    payloads: Vec<GradientPayload>,
}

/// 一条梯度载荷元数据（与 capture artifact 的 sidecar 同纪律）。
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
struct GradientPayload {
    /// 目标模块（exact named_modules 路径）。
    module: String,
    /// microbatch 标签（`row<i>.mb<j>`）。
    label: String,
    /// 载荷 dtype。
    dtype: String,
    /// 张量形状。
    shape: Vec<u64>,
    /// 内容摘要。
    digest: String,
    /// 载荷路径。
    payload_path: String,
}

/// 支持的载荷 dtype（小端 `numpy.ndarray.tofile` 字节序）。
///
/// bfloat16 是 LLM 梯度/激活的原生 dtype，直接支持（u16 位型 → f32 位型左移 16 位），
/// 不强迫调用方先转 float32。
const EXPORT_DTYPES: [(&str, u64); 5] = [
    ("float32", 4),
    ("float64", 8),
    ("int32", 4),
    ("int64", 8),
    ("bfloat16", 2),
];

fn export_usage() -> Fault {
    Fault::Usage(String::from(
        "用法：atlas measurement export --session <session.json> --artifact <id> [--out <tensor.json>]\n\
         按 artifact 的 dtype/shape/payload_path 读取 .bin 载荷、校验内容摘要、解码成嵌套 JSON 数组。\n\
       或：atlas measurement export --gradient-evidence <gradient.ndjson> [--module <模块>] [--label <row0.mb0>] [--out <tensor.json>]\n\
         解码 `op=gradient` 证据里的 .grad.bin 载荷（同 digest fail-closed 纪律）；\n\
         多条载荷必须用 --module/--label 消歧，不猜。",
    ))
}

fn export_number(value: f64) -> Value {
    if value == value.trunc() && value.abs() < 9.007_199_254_740_992e15 {
        Value::from(value as i64)
    } else {
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or_else(|| Value::String(format!("{value}")))
    }
}

/// 按 dtype 解码字节为 f64 列表（长度 = bytes/width；不足即具名失败）。
fn decode_payload(dtype: &str, bytes: &[u8]) -> Result<Vec<f64>, String> {
    let Some((_, width)) = EXPORT_DTYPES.iter().find(|(name, _)| *name == dtype) else {
        return Err(format!(
            "dtype `{dtype}` 无原生解码（支持 {}）",
            EXPORT_DTYPES.iter().map(|(name, _)| *name).collect::<Vec<_>>().join("/")
        ));
    };
    if bytes.len() as u64 % width != 0 {
        return Err(format!(
            "载荷字节数 {} 不是 {dtype} 宽度 {width} 的整数倍（载荷被截断或 dtype 声明不符）",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / *width as usize);
    match dtype {
        "float32" => {
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64);
            }
        }
        "float64" => {
            for chunk in bytes.chunks_exact(8) {
                let raw = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(f64::from_bits(raw));
            }
        }
        "int32" => {
            for chunk in bytes.chunks_exact(4) {
                out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64);
            }
        }
        "int64" => {
            for chunk in bytes.chunks_exact(8) {
                let raw = i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                out.push(raw as f64);
            }
        }
        // bfloat16 → f32：位型左移 16 位（bfloat16 就是截断的 f32）。
        "bfloat16" => {
            for chunk in bytes.chunks_exact(2) {
                let raw = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                out.push(f32::from_bits(raw << 16) as f64);
            }
        }
        _ => unreachable!("dtype 白名单已在上游检查"),
    }
    Ok(out)
}

/// 把线性列表按 shape 逐层嵌套（shape 为空 ⇒ 标量）。
fn nest(values: &[f64], shape: &[u64]) -> Value {
    if shape.is_empty() {
        return values
            .first()
            .map(|value| export_number(*value))
            .unwrap_or(Value::Null);
    }
    let (first, rest) = (shape[0] as usize, &shape[1..]);
    let stride: usize = rest.iter().map(|dim| *dim as usize).product();
    (0..first)
        .map(|index| nest(&values[index * stride..(index + 1) * stride], rest))
        .collect()
}

/// `atlas measurement export`：把一份 capture artifact 的 `.bin` 载荷解码成 JSON 张量。
///
/// 这是「一次采集多路消费」的第一条数据边：capture 保留的张量载荷此前只有 summary
/// 标量能被消费（全仓没有任何 Rust 代码读 payload 字节），本命令按 artifact 自带的
/// dtype/shape/payload_path 解码并**先校验内容摘要**，错摘要 fail-closed。
pub(super) fn export_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    if args.switch("help") {
        return Err(export_usage());
    }
    // 梯度证据模式：--gradient-evidence 优先（op=gradient 的 NDJSON 产物）。
    if let Some(evidence_path) = args.flag("gradient-evidence") {
        return export_gradient(
            &args,
            Path::new(&evidence_path),
            args.flag("module").as_deref(),
            args.flag("label").as_deref(),
        );
    }
    let session_path = args.required("session", "measurement session（capture 产出）")?;
    let artifact_id = args.required("artifact", "要导出的 artifact id（capture 的 tap id）")?;
    let session: MeasurementSession = read_json(session_path)?;
    let artifact = session
        .artifacts
        .iter()
        .find(|artifact| artifact.id == artifact_id)
        .ok_or_else(|| {
            Fault::Runtime(format!(
                "session `{}` 里没有 artifact `{artifact_id}`（可用：{}）",
                session.id,
                session
                    .artifacts
                    .iter()
                    .map(|artifact| artifact.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
    if artifact.status != "observed" {
        return Err(Fault::Runtime(format!(
            "artifact `{artifact_id}` 的状态是 `{}`（只有 observed 才有可导出的载荷）",
            artifact.status
        )));
    }
    let Some(payload_path) = &artifact.payload_path else {
        return Err(Fault::Runtime(format!(
            "artifact `{artifact_id}` 没有保留载荷（summary 模式）：只有标量摘要可消费，没有张量可导出"
        )));
    };
    let dtype = artifact.dtype.trim().to_string();
    if dtype.is_empty() {
        return Err(Fault::Runtime(format!(
            "artifact `{artifact_id}` 未声明 dtype（载荷解码无法安全进行；采集侧必须声明）"
        )));
    }
    let bytes = fs::read(payload_path)
        .map_err(|error| Fault::Runtime(format!("读载荷 {payload_path} 失败：{error}")))?;
    // 内容摘要先于解码：载荷与 session.json 里的 digest 不符即拒绝，绝不解码错误字节。
    if let Some(digest) = &artifact.digest {
        let digest = digest.trim();
        if digest.is_empty() {
            return Err(Fault::Runtime(format!(
                "artifact `{artifact_id}` 声明了空 digest；载荷身份不可复核，拒绝导出"
            )));
        }
        use sha2::{Digest, Sha256};
        let actual = format!(
            "sha256:{}",
            hex::encode(Sha256::digest(bytes.as_slice()))
        );
        if digest != actual {
            return Err(Fault::Runtime(format!(
                "载荷内容摘要不符：session 记录 {digest}，实际 {actual}；载荷被篡改或换名，fail-closed"
            )));
        }
    }
    let values = decode_payload(&dtype, &bytes).map_err(Fault::Runtime)?;
    let expected: usize = artifact.shape.iter().map(|dim| *dim as usize).product();
    if values.len() != expected {
        return Err(Fault::Runtime(format!(
            "载荷元素数 {} 与 shape {:?} 的乘积 {expected} 不一致（载荷与声明不符）",
            values.len(),
            artifact.shape
        )));
    }
    let tensor = nest(&values, &artifact.shape);
    let mut document = serde_json::Map::new();
    document.insert("schema".into(), Value::from("atlas.value.tensor/1"));
    document.insert("artifact".into(), Value::from(artifact_id));
    document.insert("session".into(), Value::from(session.id.clone()));
    document.insert("dtype".into(), Value::from(dtype.clone()));
    document.insert(
        "shape".into(),
        Value::Array(artifact.shape.iter().map(|dim| Value::from(*dim as i64)).collect()),
    );
    document.insert("tensor".into(), tensor);
    document.insert(
        "provenance".into(),
        json!({
            "payload": payload_path,
            "digest": artifact.digest,
            "session": session_path.to_string(),
        }),
    );
    let value = Value::Object(document);
    emit(&args, &value)?;
    eprintln!(
        "measurement export: {artifact_id} dtype={dtype} shape={:?} elements={}",
        artifact.shape,
        values.len()
    );
    Ok(())
}

/// 解码 `op=gradient` 证据里的 `.grad.bin` 载荷（Step 2 消费闭环的入口边）。
///
/// NDJSON 里的 `payloads` sidecar 行带 dtype/shape/digest/payload_path；解码前
/// **先验摘要**（与 capture export 同纪律）。多条载荷用 --module/--label 显式
/// 消歧，不猜第一条。产物 schema 为 `atlas.value.tensor/1` + 梯度出处（模块、
/// microbatch 标签、载荷摘要），供 attribution 的 `gradients` 端口消费。
fn export_gradient(
    args: &Args,
    evidence_path: &Path,
    module: Option<&str>,
    label: Option<&str>,
) -> Result<(), Fault> {
    let text = fs::read_to_string(evidence_path).map_err(|error| {
        Fault::Runtime(format!("读梯度证据 {evidence_path:?} 失败：{error}"))
    })?;
    let mut payloads: Vec<GradientPayload> = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).map_err(|error| {
            Fault::Runtime(format!("梯度证据第 {} 行不是合法 JSON：{error}", index + 1))
        })?;
        if let Ok(row) = serde_json::from_value::<GradientPayloadRow>(value.clone()) {
            payloads.extend(row.payloads);
        }
    }
    if payloads.is_empty() {
        return Err(Fault::Runtime(format!(
            "梯度证据 {evidence_path:?} 里没有 payloads sidecar（op=gradient 未产出任何向量）"
        )));
    }
    let selected: Vec<&GradientPayload> = payloads
        .iter()
        .filter(|payload| module.map(|m| payload.module == m).unwrap_or(true))
        .filter(|payload| label.map(|l| payload.label == l).unwrap_or(true))
        .collect();
    let payload = match selected.len() {
        0 => {
            return Err(Fault::Runtime(format!(
                "没有匹配 module={module:?} label={label:?} 的载荷（可用：{}）",
                payloads
                    .iter()
                    .map(|payload| format!("{}@{}", payload.module, payload.label))
                    .collect::<Vec<_>>()
                    .join(", ")
            )))
        }
        1 => selected[0],
        _ => {
            return Err(Fault::Runtime(format!(
                "{} 条载荷匹配：用 --module/--label 显式消歧（可用：{}）",
                selected.len(),
                selected
                    .iter()
                    .map(|payload| format!("{}@{}", payload.module, payload.label))
                    .collect::<Vec<_>>()
                    .join(", ")
            )))
        }
    };
    let bytes = fs::read(&payload.payload_path).map_err(|error| {
        Fault::Runtime(format!("读载荷 {:?} 失败：{error}", payload.payload_path))
    })?;
    let actual = format!(
        "sha256:{}",
        hex::encode(Sha256::digest(bytes.as_slice()))
    );
    if payload.digest != actual {
        return Err(Fault::Runtime(format!(
            "载荷内容摘要不符：证据记录 {}，实际 {actual}；载荷被篡改或换名，fail-closed",
            payload.digest
        )));
    }
    let values = decode_payload(&payload.dtype, &bytes).map_err(Fault::Runtime)?;
    let expected: usize = payload.shape.iter().map(|dim| *dim as usize).product();
    if values.len() != expected {
        return Err(Fault::Runtime(format!(
            "载荷元素数 {} 与 shape {:?} 的乘积 {expected} 不一致",
            values.len(),
            payload.shape
        )));
    }
    let tensor = nest(&values, &payload.shape);
    let document = json!({
        "schema": "atlas.value.tensor/1",
        "gradient_module": payload.module,
        "gradient_label": payload.label,
        "dtype": payload.dtype,
        "shape": payload.shape,
        "tensor": tensor,
        "provenance": {
            "payload": payload.payload_path,
            "digest": payload.digest,
            "evidence": evidence_path.to_string_lossy(),
        },
    });
    emit(args, &document)?;
    eprintln!(
        "measurement export: gradient {}@{} dtype={} shape={:?} elements={}",
        payload.module,
        payload.label,
        payload.dtype,
        payload.shape,
        values.len()
    );
    Ok(())
}
