//! 容器索引读取器：safetensors（含分片）与 GGUF 的头部索引读取。
//!
//! 只读**索引级**事实（张量名 + 形状 + 扁平元数据），不读张量载荷、不解码数据段。

use std::collections::BTreeMap;

use serde_json::Value;

use super::structure_model::WeightIndex;
/// 读一个 safetensors 文件的**头部**（8 字节 LE 头长 + JSON），产出 `WeightIndex`：
/// 只取张量名→形状与 `__metadata__`，**不读任何张量载荷**。
/// 这是 Atlas 自己探测真实模型结构的能力——此前该读取在 Python 侧，Rust 只消费现成索引。
/// 缺形状的张量按空形状处理（仍计入 n_params=0）；头部非 JSON 对象 → InvalidData。
pub fn read_safetensors_index(path: impl AsRef<std::path::Path>) -> std::io::Result<WeightIndex> {
    let mut file = std::fs::File::open(path.as_ref())?;
    let value = read_safetensors_header(&mut file)?;
    let object = value
        .as_object()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "safetensors 头部不是 JSON 对象"))?;
    let mut tensors: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            if let Some(map) = entry.as_object() {
                for (k, v) in map {
                    metadata.insert(k.clone(), v.clone());
                }
            }
            continue;
        }
        let shape = entry
            .get("shape")
            .and_then(|s| s.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_i64()).collect::<Vec<i64>>())
            .unwrap_or_default();
        tensors.insert(name.clone(), shape);
    }
    Ok(WeightIndex {
        schema: crate::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: path.as_ref().to_string_lossy().into_owned(),
        kind: "safetensors".to_string(),
        metadata,
        tensors,
    })
}

pub(crate) fn read_safetensors_header(file: &mut std::fs::File) -> std::io::Result<Value> {
    use std::io::{Error, ErrorKind, Read};

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > file.metadata()?.len().saturating_sub(8) {
        return Err(Error::new(ErrorKind::InvalidData, "safetensors header exceeds the file"));
    }
    let header_len = usize::try_from(header_len).map_err(|error| Error::new(ErrorKind::InvalidData, error))?;
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    serde_json::from_slice(&header).map_err(|error| Error::new(ErrorKind::InvalidData, error))
}

/// 读**分片**模型：传入 `model.safetensors.index.json` 或其所在目录。
/// 解析 `weight_map`（张量名→分片文件），逐个只读分片**头部**（不读载荷），合并成完整 `WeightIndex`。
/// 让 Atlas 对 Step-5/GLM-5 这类多分片真模型也能直接探测结构。
pub fn read_sharded_safetensors(path: impl AsRef<std::path::Path>) -> std::io::Result<WeightIndex> {
    let given = path.as_ref();
    let index_path = if given.is_dir() {
        given.join("model.safetensors.index.json")
    } else {
        given.to_path_buf()
    };
    let text = std::fs::read_to_string(&index_path)?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let weight_map = value
        .get("weight_map")
        .and_then(|m| m.as_object())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "缺 weight_map（不是 HF 分片索引）"))?;
    // 张量名 → 分片文件，按分片归组后每个分片只读一次头。
    let mut by_shard: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (name, shard) in weight_map {
        let shard = shard.as_str().unwrap_or_default().to_string();
        by_shard.entry(shard).or_default().push(name.clone());
    }
    let dir = index_path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let mut tensors: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    for (shard, names) in by_shard {
        let shard_index = read_safetensors_index(dir.join(&shard))?;
        for (k, v) in shard_index.metadata {
            metadata.insert(k, v);
        }
        for name in names {
            if let Some(shape) = shard_index.tensors.get(&name) {
                tensors.insert(name, shape.clone());
            }
        }
    }
    Ok(WeightIndex {
        schema: crate::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: index_path.to_string_lossy().into_owned(),
        kind: "safetensors".to_string(),
        metadata,
        tensors,
    })
}

/// GGUF 头部读出的三组事实：元数据 KV、张量名→形状、张量名→ggml 类型号。
struct GgufHeader {
    metadata: BTreeMap<String, Value>,
    tensors: BTreeMap<String, Vec<i64>>,
    types: BTreeMap<String, u32>,
}

/// 读 GGUF 文件**头部**（magic `GGUF` + 版本 + 元数据 KV + 张量信息）：
/// 产出元数据、张量名→形状（GGML dims 原样）与张量名→ggml 类型号；**不读任何张量载荷**
/// （张量数据在张量信息之后，顺序流读到张量信息即止）。
fn read_gguf_header(path: &std::path::Path) -> std::io::Result<GgufHeader> {
    use std::io::{BufReader, Read};
    let file = std::fs::File::open(path)?;
    let mut r = BufReader::new(file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "不是 GGUF 文件（magic 不符）"));
    }
    let _version = gguf_u32(&mut r)?;
    let tensor_count = gguf_u64(&mut r)?;
    let kv_count = gguf_u64(&mut r)?;
    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    for _ in 0..kv_count {
        let key = gguf_string(&mut r)?;
        let vtype = gguf_u32(&mut r)?;
        match vtype {
            0..=7 | 10..=12 => {
                metadata.insert(key, gguf_scalar(&mut r, vtype)?);
            }
            8 => {
                let s = gguf_string(&mut r)?;
                metadata.insert(key, Value::String(s));
            }
            9 => {
                let elem_type = gguf_u32(&mut r)?;
                let len = gguf_u64(&mut r)?;
                gguf_skip_array(&mut r, elem_type, len)?;
            }
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("GGUF 元数据类型 {other} 未知"),
                ))
            }
        }
    }
    let mut tensors: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut types: BTreeMap<String, u32> = BTreeMap::new();
    for _ in 0..tensor_count {
        let name = gguf_string(&mut r)?;
        let n_dims = gguf_u32(&mut r)?;
        let mut dims: Vec<i64> = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(gguf_u64(&mut r)? as i64);
        }
        let ggml_type = gguf_u32(&mut r)?;
        let _offset = gguf_u64(&mut r)?;
        tensors.insert(name.clone(), dims);
        types.insert(name, ggml_type);
    }
    Ok(GgufHeader { metadata, tensors, types })
}

/// 读 GGUF 文件**头部**（magic `GGUF` + 版本 + 元数据 KV + 张量信息），产出 `WeightIndex`：
/// 只取张量名→形状（GGML dims 原样）与标量元数据，**不读任何张量载荷**。让 Atlas 对 GGUF 容器
/// （量化模型）也能直接探测结构，与 safetensors 同口径。
pub fn read_gguf_index(path: impl AsRef<std::path::Path>) -> std::io::Result<WeightIndex> {
    let header = read_gguf_header(path.as_ref())?;
    Ok(WeightIndex {
        schema: crate::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: path.as_ref().to_string_lossy().into_owned(),
        kind: "gguf".to_string(),
        metadata: header.metadata,
        tensors: header.tensors,
    })
}

/// GGUF 每个张量的 ggml 类型号（量化类型号原样）：容器自己声明的量化格式事实。
pub fn read_gguf_tensor_types(path: impl AsRef<std::path::Path>) -> std::io::Result<BTreeMap<String, u32>> {
    Ok(read_gguf_header(path.as_ref())?.types)
}

fn gguf_u32<R: std::io::Read>(r: &mut R) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn gguf_u64<R: std::io::Read>(r: &mut R) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn gguf_string<R: std::io::Read>(r: &mut R) -> std::io::Result<String> {
    let len = gguf_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn gguf_scalar<R: std::io::Read>(r: &mut R, vtype: u32) -> std::io::Result<Value> {
    let v = match vtype {
        0 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; Value::from(b[0] as u64) }
        1 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; Value::from(b[0] as i8 as i64) }
        2 => { let mut b = [0u8; 2]; r.read_exact(&mut b)?; Value::from(u16::from_le_bytes(b) as u64) }
        3 => { let mut b = [0u8; 2]; r.read_exact(&mut b)?; Value::from(i16::from_le_bytes(b) as i64) }
        4 => { let mut b = [0u8; 4]; r.read_exact(&mut b)?; Value::from(u32::from_le_bytes(b) as u64) }
        5 => { let mut b = [0u8; 4]; r.read_exact(&mut b)?; Value::from(i32::from_le_bytes(b) as i64) }
        6 => { let mut b = [0u8; 4]; r.read_exact(&mut b)?; num(f32::from_le_bytes(b) as f64) }
        7 => { let mut b = [0u8; 1]; r.read_exact(&mut b)?; Value::Bool(b[0] != 0) }
        10 => Value::from(gguf_u64(r)?),
        11 => { let mut b = [0u8; 8]; r.read_exact(&mut b)?; Value::from(i64::from_le_bytes(b)) }
        12 => { let mut b = [0u8; 8]; r.read_exact(&mut b)?; num(f64::from_le_bytes(b)) }
        _ => Value::Null,
    };
    Ok(v)
}

fn num(f: f64) -> Value {
    serde_json::Number::from_f64(f).map(Value::Number).unwrap_or(Value::Null)
}

fn gguf_skip_array<R: std::io::Read + std::io::Seek>(r: &mut R, elem_type: u32, len: u64) -> std::io::Result<()> {
    if elem_type == 8 {
        for _ in 0..len {
            let _ = gguf_string(r)?;
        }
        return Ok(());
    }
    let size = match elem_type {
        0 | 1 | 7 => 1i64,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("GGUF 数组元素类型 {other} 未知"),
            ))
        }
    };
    r.seek(std::io::SeekFrom::Current(len as i64 * size))?;
    Ok(())
}
