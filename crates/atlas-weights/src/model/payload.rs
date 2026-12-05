use atlas_core::{tensor::TensorRef, Digest};
use atlas_store::Store;

use super::ModelError;

pub(super) const STORE_SOURCE: &str = "atlas.store";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Storage dtype of a tensor frame; each variant fixes the element width the store codec uses.
pub enum WeightDtype {
    /// 64-bit IEEE-754 elements, little-endian.
    F64,
    /// 32-bit IEEE-754 elements, little-endian.
    F32,
    /// 16-bit brain-float elements, little-endian, widened by zeroing the low mantissa bits.
    Bf16,
}

impl TryFrom<&str> for WeightDtype {
    type Error = ModelError;

    fn try_from(name: &str) -> Result<Self, Self::Error> {
        match name {
            "f64" => Ok(Self::F64),
            "f32" => Ok(Self::F32),
            "bf16" => Ok(Self::Bf16),
            _ => Err(ModelError::NeedsBackend(format!(
                "no native weight codec for {name}"
            ))),
        }
    }
}

impl WeightDtype {
    fn format(self) -> (&'static str, usize) {
        match self {
            Self::F64 => ("f64", 8),
            Self::F32 => ("f32", 4),
            Self::Bf16 => ("bf16", 2),
        }
    }
}

/// IEEE round-to-nearest, ties-to-even, with a nonzero payload for NaN.
pub fn bf16_quantize(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

/// Widen a bf16 bit pattern to f32 by placing it in the high half of the f32 word.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Read a tensor's values from the store as f64; a dtype or source without a native codec is reported as needing a backend.
pub fn read_tensor(store: &Store, tensor: &TensorRef) -> Result<Vec<f64>, ModelError> {
    if tensor.source != STORE_SOURCE {
        return Err(ModelError::NeedsBackend(format!(
            "{} has no native reader",
            tensor.source
        )));
    }
    let bytes = store.get_bytes(&Digest(tensor.digest.clone()))?;
    decode_tensor(tensor, &bytes)
}

pub(super) fn decode_tensor(tensor: &TensorRef, bytes: &[u8]) -> Result<Vec<f64>, ModelError> {
    let dtype = WeightDtype::try_from(tensor.dtype.as_str())?;
    let (_, width) = dtype.format();
    let count = elements(&tensor.shape)?;
    if bytes.len() % width != 0 || bytes.len() / width != count {
        return Err(ModelError::Invalid(format!(
            "tensor {} byte length disagrees with its shape and dtype",
            tensor.key
        )));
    }
    let values: Vec<f64> = bytes
        .chunks_exact(width)
        .map(|element| match dtype {
            WeightDtype::F64 => f64::from_le_bytes(element.try_into().unwrap()),
            WeightDtype::F32 => f32::from_le_bytes(element.try_into().unwrap()) as f64,
            WeightDtype::Bf16 => {
                bf16_to_f32(u16::from_le_bytes(element.try_into().unwrap())) as f64
            }
        })
        .collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ModelError::Invalid(format!(
            "tensor {} contains non-finite values in {}",
            tensor.key, tensor.dtype
        )));
    }
    Ok(values)
}

/// Encode values into the declared dtype, store the bytes, and return the reference that addresses them.
pub fn write_tensor(
    store: &Store,
    key: &str,
    frame: &str,
    shape: Vec<u64>,
    dtype: WeightDtype,
    values: &[f64],
) -> Result<TensorRef, ModelError> {
    let (tensor, bytes) = encode_tensor(key, frame, shape, dtype, values)?;
    store.put_bytes(&bytes)?;
    Ok(tensor)
}

pub(super) fn encode_tensor(
    key: &str,
    frame: &str,
    shape: Vec<u64>,
    dtype: WeightDtype,
    values: &[f64],
) -> Result<(TensorRef, Vec<u8>), ModelError> {
    if elements(&shape)? != values.len() {
        return Err(ModelError::Invalid(format!(
            "tensor {key} value count disagrees with its shape"
        )));
    }
    let (name, width) = dtype.format();
    let mut bytes = Vec::with_capacity(values.len() * width);
    for &value in values {
        match dtype {
            WeightDtype::F64 => bytes.extend(value.to_le_bytes()),
            WeightDtype::F32 => bytes.extend((value as f32).to_le_bytes()),
            WeightDtype::Bf16 => bytes.extend(bf16_quantize(value as f32).to_le_bytes()),
        }
    }
    let tensor = TensorRef {
        source: STORE_SOURCE.into(),
        key: key.into(),
        digest: atlas_digest::sha256_hex(&bytes),
        dtype: name.into(),
        shape,
        frame: frame.into(),
        unit: None,
        meta: Default::default(),
    };
    Ok((tensor, bytes))
}

fn elements(shape: &[u64]) -> Result<usize, ModelError> {
    shape
        .iter()
        .try_fold(1usize, |count, &dimension| {
            usize::try_from(dimension)
                .ok()
                .and_then(|dimension| count.checked_mul(dimension))
        })
        .filter(|&count| count > 0)
        .ok_or_else(|| ModelError::Invalid(format!("invalid tensor shape {shape:?}")))
}
