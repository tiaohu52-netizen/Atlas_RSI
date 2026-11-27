//! 切片载荷的字节来源与解码。
//!
//! 两条来源，一个去处：
//!
//! - 内联 `ValueRef`（`dtype` + `shape` + little-endian 字节的 base64）；
//! - 内容寻址 store blob（`ParameterSlice.store` 根 + `digest`）。
//!
//! 都归到一维 `f64`。这是**表示转换**，不是量上的算术。宽度未知的名字一律不猜
//! （`DType::byte_len() == None` ⇒ `Payload::Opaque`）：猜错会读出「像数又不是数」的字节。

use atlas_core::DType;
use atlas_store::{Store, digest_of};
use serde_json::{Map, Value};

use crate::slice_address::{join_shape, Payload};

/// store 根 + digest + 已知 dtype ⇒ **真的把字节取回来**解成数。
///
/// 这是**接线**，不是新能力：`ParameterSlice.store` 写的就是 store 根，`digest` 是值
/// blob 的摘要，`atlas-store` 早就提供 `Store::open(root).get_bytes(digest)`。
/// 以前这里直接落 `needs_backend`，等于把「没接线」说成「没能力」。
///
/// 返回 `Ok(None)` = 调用条件不成立（地址不完整），调用方照实落 `Payload::Addressed`；
/// `Ok(Some(Payload::Opaque(reason)))` = 地址齐了但取不回来 / 解不开，`reason` 点名是哪一条；
/// `Err(_)` = 取回来了但字节数与声明 shape 不符——那是误写，直接拒收。
pub(crate) fn read_from_store(
    at: &str,
    root: &str,
    digest_hex: &str,
    dtype_name: &str,
    declared_shape: Option<&Vec<u64>>,
) -> Result<Option<Payload>, String> {
    let dtype = DType::from_name(dtype_name);
    let width = match dtype.byte_len() {
        Some(width) => width,
        // dtype 不认识：载荷就在 store 里，缺的是**解码能力**（延迟状态，不是缺数据）。
        None => {
            return Ok(Some(Payload::Opaque(format!(
                "store `{root}` 里 dtype=`{dtype_name}` 不在 Atlas 认识的宽度表里；\
                 不猜元素宽度。补齐方式：外部执行器按 `{dtype_name}` 的真实布局解码，\
                 或先按声明的量化口径反量化成 f32/f64 再内联"
            ))))
        }
    };
    // 先确认根目录在不在：`Store::open` 会 create_dir_all，读路径不该建目录。
    if !std::path::Path::new(root).is_dir() {
        return Ok(Some(Payload::Opaque(format!(
            "store 根 `{root}` 不是可达目录（声明要从这里按 digest `{digest_hex}` 取 \
             {dtype_name} 载荷）；不猜路径、不建目录"
        ))));
    }
    let store = match Store::open(root) {
        Ok(store) => store,
        Err(err) => {
            return Ok(Some(Payload::Opaque(format!(
                "store 根 `{root}` 打不开：{err}"
            ))))
        }
    };
    let digest = digest_of(digest_hex);
    if !store.contains(&digest) {
        return Ok(Some(Payload::Opaque(format!(
            "store `{root}` 里没有 digest `{digest_hex}` 的 blob；不猜内容、不建占位"
        ))));
    }
    let bytes = store
        .get_bytes(&digest)
        .map_err(|err| format!("输入 `{at}` 从 store `{root}` 取 digest `{digest_hex}`：{err}"))?;
    if let Some(shape) = declared_shape {
        if !shape.is_empty() {
            let expected = shape.iter().product::<u64>() * width;
            if bytes.len() as u64 != expected {
                return Err(format!(
                    "输入 `{at}` 从 store `{root}` 取到 {} 字节，而 shape={} × \
                     dtype=`{dtype_name}`（{width} 字节/元素）推出 {expected}",
                    bytes.len(),
                    join_shape(shape)
                ));
            }
        }
    }
    Ok(Some(Payload::Inline(decode_elements(dtype, &bytes))))
}

/// 解 ValueRef（`atlas-core::bundle::ValueRef`：`dtype` + `shape` + little-endian 字节的 base64）。
///
/// 返回 `Payload::Opaque` 只用在一个地方：dtype 名字 Atlas 不认识——宽度无法知道，
/// 猜出来的字节切法会得到「看着像数」的垃圾数字，所以交回后端（延迟状态）。
pub(crate) fn decode_value_ref(
    at: &str,
    object: &Map<String, Value>,
    declared_shape: Option<&Vec<u64>>,
    declared_dtype: &Option<String>,
) -> Result<Payload, String> {
    let dtype_name = object
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("输入 `{at}` 的 ValueRef 缺 `dtype` 字符串"))?
        .to_string();
    if let Some(declared) = declared_dtype {
        if *declared != dtype_name {
            return Err(format!(
                "输入 `{at}` 的切片声明 dtype=`{declared}`，内联 ValueRef 的 dtype=`{dtype_name}`；\
                 载荷按哪种方式解码没有唯一答案，Atlas 不挑一个"
            ));
        }
    }
    let dtype = DType::from_name(&dtype_name);
    let shape: Vec<u64> = object
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("输入 `{at}` 的 ValueRef 缺 `shape` 数组"))?
        .iter()
        .map(|dim| {
            dim
                .as_u64()
                .ok_or_else(|| format!("输入 `{at}` 的 ValueRef.shape 含非整数维度 `{dim}`"))
        })
        .collect::<Result<Vec<_>, String>>()?;
    if let Some(declared) = declared_shape {
        if !declared.is_empty() && *declared != shape {
            return Err(format!(
                "输入 `{at}` 的切片声明 shape={} 而内联 ValueRef 的 shape={}；\
                 形状不一致，Atlas 不猜哪个是真的",
                join_shape(declared),
                join_shape(&shape)
            ));
        }
    }
    let width = match dtype.byte_len() {
        Some(width) => width,
        None => {
            return Ok(Payload::Opaque(format!(
                "ValueRef 的 dtype=`{dtype_name}` 不在 Atlas 认识的宽度表里；\
                 不猜元素宽度（猜错会读出像数又不是数的字节）。补齐方式：外部执行器按 \
                 `{dtype_name}` 的真实布局解码，或先按声明的量化口径反量化（dequant）成 \
                 f32/f64 后内联进 `value`。shape={}，共 {count} 个元素",
                join_shape(&shape),
                count = shape.iter().product::<u64>()
            )))
        }
    };
    let encoded = object
        .get("data_base64")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("输入 `{at}` 的 ValueRef 缺 `data_base64` 字符串"))?;
    let bytes = base64_decode(encoded).map_err(|err| format!("输入 `{at}` 的 ValueRef：{err}"))?;
    let count: u64 = shape.iter().product();
    let expected = count as usize * width as usize;
    if bytes.len() != expected {
        return Err(format!(
            "输入 `{at}` 的 ValueRef 字节数是 {}，而 shape×dtype 推出 {expected}\
             （shape={}，dtype=`{dtype_name}`，{width} 字节/元素）",
            bytes.len(),
            join_shape(&shape)
        ));
    }
    Ok(Payload::Inline(decode_elements(dtype, &bytes)))
}

/// 逐元素把 little-endian 字节读成 `f64`：这是表示转换，不是量上的算术。
fn decode_elements(dtype: DType, bytes: &[u8]) -> Vec<f64> {
    match dtype {
        DType::F64 => chunks::<8>(bytes).map(f64::from_le_bytes).collect(),
        DType::F32 => chunks::<4>(bytes)
            .map(|raw| f32::from_le_bytes(raw) as f64)
            .collect(),
        DType::I64 => chunks::<8>(bytes)
            .map(|raw| i64::from_le_bytes(raw) as f64)
            .collect(),
        DType::I32 => chunks::<4>(bytes)
            .map(|raw| i32::from_le_bytes(raw) as f64)
            .collect(),
        DType::U8 => bytes.iter().map(|byte| f64::from(*byte)).collect(),
        DType::Bool => bytes
            .iter()
            .map(|byte| f64::from(u8::from(*byte != 0)))
            .collect(),
        DType::F16 => chunks::<2>(bytes)
            .map(|raw| f16_to_f32(u16::from_le_bytes(raw)) as f64)
            .collect(),
        // bf16 是 f32 的高 16 位，左移还原。
        DType::Bf16 => chunks::<2>(bytes)
            .map(|raw| f32::from_bits((u16::from_le_bytes(raw) as u32) << 16) as f64)
            .collect(),
        // 宽度未知时上面已经先返回 Opaque；这条分支不可达，返回空数组而不是猜一个切法。
        DType::Other(_) => Vec::new(),
    }
}

fn chunks<const N: usize>(bytes: &[u8]) -> impl Iterator<Item = [u8; N]> + '_ {
    bytes
        .chunks_exact(N)
        .map(|slice| slice.try_into().expect("chunks_exact 给出恰好 N 字节"))
}

/// IEEE-754 binary16 → f32。
fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) as u32;
    let exponent = ((bits >> 10) & 0x1f) as i32;
    let fraction = (bits & 0x03ff) as f32;
    let value = if exponent == 0 {
        fraction * 2f32.powi(-24)
    } else if exponent == 0x1f {
        if fraction == 0.0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15)
    };
    if sign == 1 {
        -value
    } else {
        value
    }
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// 严格 base64 解码（标准字母表 + 末尾填充）。
///
/// 仓库里 atlas-cli 与 atlas-explore 各有一份手写实现，但都不在 atlas-compute 的
/// 依赖方向上（`atlas-space → atlas-compute`，反向加依赖会成环），
/// 所以这里自带一份，而不是为一个小函数引入新依赖。
fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(format!(
            "data_base64 长度 {} 不是 4 的倍数",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let mut buffer: u32 = 0;
    let mut carried = 0u32;
    let mut padding = 0usize;
    for (index, byte) in bytes.iter().enumerate() {
        let value = if *byte == b'=' {
            if index < bytes.len() - 2 {
                return Err("data_base64 的填充位出现在末尾之外".to_string());
            }
            padding += 1;
            0
        } else if padding > 0 {
            return Err("data_base64 的填充位之后还有数据".to_string());
        } else {
            let Some(position) = ALPHABET.iter().position(|symbol| symbol == byte) else {
                return Err(format!(
                    "data_base64 含非字母表字节 `{}`",
                    char::from(*byte)
                ));
            };
            position as u32
        };
        buffer = (buffer << 6) | value;
        carried += 6;
        if carried >= 8 {
            carried -= 8;
            out.push((buffer >> carried) as u8);
        }
    }
    for _ in 0..padding {
        out.pop();
    }
    Ok(out)
}

