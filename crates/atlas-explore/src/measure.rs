//! 读数解码与差分算子。

use serde::{Deserialize, Serialize};

use atlas_core::{BundleKind, BundleMeta, Caliber, DType, Digest, Scope, Unit};
use atlas_store::Store;

use super::*;

// ---------------------------------------------------------------------------
// §3 差分算子
// ---------------------------------------------------------------------------

/// 读数的维度类别。
///
/// 为什么不直接用 `BundleKind`：协议里的 `BundleKind` 只有 标量/向量/矩阵/表，
/// 没有 3D（EXPLORE §1.3 要求支持 3D）。
/// 维度**由形状决定**（shape 的长度），不由 kind 决定 —— 那样才盖得住 3D。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Rank {
    /// 标量。
    Scalar,
    /// 向量。
    Vector,
    /// 矩阵。
    Matrix,
    /// 三维张量。
    Tensor3,
}

impl Rank {
    /// 按形状长度定维度。
    pub fn of_shape(shape: &[u64]) -> Result<Self> {
        match shape.len() {
            0 => Ok(Rank::Scalar),
            1 => Ok(Rank::Vector),
            2 => Ok(Rank::Matrix),
            3 => Ok(Rank::Tensor3),
            other => Err(ExploreError::UnsupportedRank { rank: other }),
        }
    }

    /// 维度名（中文）。
    pub fn label(&self) -> &'static str {
        match self {
            Rank::Scalar => "标量",
            Rank::Vector => "向量",
            Rank::Matrix => "矩阵",
            Rank::Tensor3 => "3D",
        }
    }
}

/// 一次读数：值 + 口径 + 出处。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Readout {
    /// bundle key（全局唯一且稳定）。
    pub key: String,
    /// 形状类别。
    pub kind: BundleKind,
    /// 单位。
    pub unit: Unit,
    /// 逐维长度。
    pub shape: Vec<u64>,
    /// 展平后的值（已按 dtype 解码成 f64）。
    pub values: Vec<f64>,
    /// 口径。
    pub caliber: Caliber,
    /// 出处（sidecar 摘要或 bundle 摘要）—— 证据链的一环。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Digest>,
}

/// `explore.*` 读数端口的载荷标识（契约即上面的 [`Readout`]）。
pub const SCHEMA_READOUT: &str = "atlas.explore_readout/1";

/// 均值：**消费** `atlas.estimator_mean`，不在这里再写一份 `sum / n`。
///
/// 公式缺失或返回非标量是配置错误（公式库是算术的唯一来源），所以显式 panic，
/// 不回 `NaN` 把「没算成」伪装成一个读数。
pub(crate) fn mean_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let args = [atlas_formula::Value::Vector(values.to_vec())];
    match atlas_compute::eval_scalar("estimator_mean", &args) {
        Ok(value) => value,
        Err(error) => panic!("`atlas.estimator_mean` 必须分发并返回标量，实际：{error}"),
    }
}

/// 逐元素相减：**消费** `atlas.sub`，不在这里再写一份 `x - y`。
///
/// 两个数组长度必须一致（调用方已按 shape 校验过）；公式缺失或返回非数组是
/// 配置错误（公式库是算术的唯一来源），显式 panic。
fn sub_vectors(left: &[f64], right: &[f64]) -> Vec<f64> {
    let args = [
        atlas_formula::Value::Vector(left.to_vec()),
        atlas_formula::Value::Vector(right.to_vec()),
    ];
    match atlas_compute::eval_vector("sub", &args) {
        Ok(values) => values,
        Err(error) => panic!("`atlas.sub` 必须分发并返回数组，实际：{error}"),
    }
}

/// 标量相减：**消费** `atlas.sub`（`sub(x, y) = x - y`）。
fn sub_scalar(left: f64, right: f64) -> f64 {
    let args = [
        atlas_formula::Value::Scalar(left),
        atlas_formula::Value::Scalar(right),
    ];
    match atlas_compute::eval_scalar("sub", &args) {
        Ok(value) => value,
        Err(error) => panic!("`atlas.sub` 必须分发并返回标量，实际：{error}"),
    }
}

/// 标量比值：**消费** `atlas.ratio`（`ratio(x, y) = x / y`）。
fn ratio_of(numerator: f64, denominator: f64) -> f64 {
    let args = [
        atlas_formula::Value::Scalar(numerator),
        atlas_formula::Value::Scalar(denominator),
    ];
    match atlas_compute::eval_scalar("ratio", &args) {
        Ok(value) => value,
        Err(error) => panic!("`atlas.ratio` 必须分发并返回标量，实际：{error}"),
    }
}

impl Readout {
    /// 从「声明 + 原始字节」造一个读数。
    pub fn from_parts(
        key: &str,
        kind: BundleKind,
        unit: Unit,
        caliber: Caliber,
        dtype: DType,
        shape: &[u64],
        bytes: &[u8],
    ) -> Result<Self> {
        let values = decode_values(dtype, shape, bytes)?;
        Ok(Self {
            key: key.to_string(),
            kind,
            unit,
            shape: shape.to_vec(),
            values,
            caliber,
            source: None,
        })
    }

    /// 从 worker 吐出来的 bundle 造一个读数（值是内联 base64）。
    pub fn from_bundle_meta(meta: &BundleMeta) -> Result<Self> {
        let bytes = base64_decode(&meta.value.data_base64)?;
        Self::from_parts(
            &meta.key,
            meta.kind.clone(),
            meta.unit.clone(),
            meta.caliber.clone(),
            meta.value.dtype.clone(),
            &meta.value.shape,
            &bytes,
        )
    }

    /// 从 store 里按 sidecar 摘要取回读数（EXPLORE §3 验收 4：证据可复算）。
    pub fn from_store(store: &Store, sidecar: &Digest) -> Result<Self> {
        let stored = store.get_sidecar(sidecar)?;
        let bytes = store.get_bundle_value(sidecar)?;
        let mut readout = Self::from_parts(
            &stored.meta.key,
            stored.meta.kind,
            stored.meta.unit,
            stored.meta.caliber.clone(),
            stored.value.dtype,
            &stored.value.shape,
            &bytes,
        )?;
        readout.source = Some(sidecar.clone());
        Ok(readout)
    }

    /// 维度。
    pub fn rank(&self) -> Result<Rank> {
        Rank::of_shape(&self.shape)
    }

    /// 均值（调度器打分的默认口径）：消费 `atlas.estimator_mean`。
    pub fn mean(&self) -> f64 {
        mean_of(&self.values)
    }

    /// 元素个数。
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// 是否没有元素。
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// 差分：B − A（同一 key、同一口径、同一形状）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Delta {
    /// bundle key。
    pub key: String,
    /// 逐维长度。
    pub shape: Vec<u64>,
    /// 展平后的差值。
    pub values: Vec<f64>,
    /// 维度。
    pub rank: Rank,
    /// 单位。
    pub unit: Unit,
    /// A 侧口径。
    pub from_caliber: Caliber,
    /// B 侧口径（相减前已校验与 A 侧一致）。
    pub to_caliber: Caliber,
}

/// `explore.delta` / `explore.delta_delta` 输出端口的载荷标识（[`Delta`]）。
pub const SCHEMA_DELTA: &str = "atlas.explore_delta/1";

/// `explore.sign_set` 输入端口的载荷标识（[`Delta`] 的数组）。
pub const SCHEMA_DELTA_SET: &str = "atlas.explore_delta_set/1";

impl Delta {
    /// 均值：消费 `atlas.estimator_mean`，不另写一份 `sum / n`。
    pub fn mean(&self) -> f64 {
        mean_of(&self.values)
    }

    /// 元素个数。
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// 是否没有元素。
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// 相对变化：(B − A) / A。
///
/// 基数为 0 的位置给 `None` 而不是 Inf/NaN：
/// PROTOCOL §1.3 说「Inf 一律是 bug」，NaN 也只允许出现在「确实没有值」的位置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RelativeChange {
    /// bundle key。
    pub key: String,
    /// 逐维长度。
    pub shape: Vec<u64>,
    /// 逐元素的相对变化（基数为 0 处是 `None`）。
    pub values: Vec<Option<f64>>,
    /// 整体相对变化（均值之比；均值为 0 时是 `None`）。
    pub summary: Option<f64>,
}

/// `explore.relative` 输出端口的载荷标识（[`RelativeChange`]）。
pub const SCHEMA_RELATIVE: &str = "atlas.explore_relative/1";

/// 符号一致性：同向 / 反向的比例。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SignConsistency {
    /// 参与统计的位置数。
    pub n_positions: usize,
    /// 全部非零差分同号的位置数。
    pub n_unanimous: usize,
    /// 正号出现次数。
    pub n_positive: usize,
    /// 负号出现次数。
    pub n_negative: usize,
    /// 零出现次数。
    pub n_zero: usize,
}

/// `explore.sign` / `explore.sign_set` 输出端口的载荷标识（[`SignConsistency`]）。
pub const SCHEMA_SIGN_CONSISTENCY: &str = "atlas.explore_sign_consistency/1";

impl SignConsistency {
    /// 一致率（0..1）：同号位置数 ÷ 位置数。除法**消费** `atlas.ratio`。
    pub fn agreement_ratio(&self) -> f64 {
        if self.n_positions == 0 {
            return 0.0;
        }
        ratio_of(self.n_unanimous as f64, self.n_positions as f64)
    }
}

/// 口径闸：两个口径能不能比。
///
/// 判据：estimator / rowset / scope / n / aggregation / extra 都要一样。
/// 任何一项不同 ⇒ **拒绝并报错**，不静默相减（EXPLORE §1.3）。
///
/// 为什么 `extra` 也算：它装的是估计器特有的参数（如 `cut`、聚合细节）。
/// 估计器名一样但参数不同 ⇒ 算出来的不是同一个量。
pub fn ensure_same_caliber(a: &Caliber, b: &Caliber) -> Result<()> {
    let checks: [(String, String, String); 6] = [
        (
            "估计器".to_string(),
            a.estimator.clone(),
            b.estimator.clone(),
        ),
        ("行集".to_string(), a.rowset.clone(), b.rowset.clone()),
        (
            "作用域".to_string(),
            scope_label(&a.scope).to_string(),
            scope_label(&b.scope).to_string(),
        ),
        ("参与行数".to_string(), a.n.to_string(), b.n.to_string()),
        (
            "聚合口径".to_string(),
            a.aggregation.clone(),
            b.aggregation.clone(),
        ),
        (
            "口径补充".to_string(),
            serde_json::to_string(&a.extra).unwrap_or_default(),
            serde_json::to_string(&b.extra).unwrap_or_default(),
        ),
    ];
    for (field, left, right) in checks {
        if left != right {
            return Err(ExploreError::CaliberMismatch {
                field,
                a: left,
                b: right,
            });
        }
    }
    Ok(())
}

/// 作用域的中文标签。
pub fn scope_label(scope: &Scope) -> &str {
    match scope {
        Scope::Train => "训练口径",
        Scope::Generalization => "泛化口径",
        Scope::NotApplicable => "n/a",
        Scope::Other(name) => name.as_str(),
    }
}

/// 端口 → 公式行 id：三个读数原语都由 `atlas_compute::eval_*` 从登记行取出。
///
/// 这张表只记录委派事实，算术不在表里。
#[must_use]
pub fn formula_bindings() -> serde_json::Value {
    serde_json::json!({
        "formula_bindings": {
            "mean": "estimator_mean",
            "difference": "sub",
            "ratio": "ratio"
        }
    })
}

/// 一阶差分 Δ(A→B) = B − A。
///
/// 口径不同 ⇒ 报错；key 不同、形状不同 ⇒ 报错。**任何一种不兼容都不出数**。
pub fn delta(a: &Readout, b: &Readout) -> Result<Delta> {
    evaluate_delta(a, b)
}

/// 一阶差分 Δ(A→B) = B − A 的公共执行入口（`explore.readout_delta` 臂调用本名）。
pub fn evaluate_delta(a: &Readout, b: &Readout) -> Result<Delta> {
    if a.key != b.key {
        return Err(ExploreError::KeyMismatch {
            a: a.key.clone(),
            b: b.key.clone(),
        });
    }
    ensure_same_caliber(&a.caliber, &b.caliber)?;
    if a.shape != b.shape {
        return Err(ExploreError::ShapeMismatch {
            a: format!("{:?}", a.shape),
            b: format!("{:?}", b.shape),
        });
    }
    // 逐元素相减**消费** `atlas.sub`（`sub(x, y) = x - y`，所以传 `(b, a)` 才是 `b - a`）。
    // 不在这里再写一份 `y - x`：探索层的算术与 `atlas compute run` 用的是同一份实现。
    let values = sub_vectors(&b.values, &a.values);
    Ok(Delta {
        key: a.key.clone(),
        shape: a.shape.clone(),
        rank: a.rank()?,
        unit: a.unit.clone(),
        values,
        from_caliber: a.caliber.clone(),
        to_caliber: b.caliber.clone(),
    })
}

/// 二阶差分 ΔΔ = (C − B) − (B − A)（交互项）。
pub fn delta_delta(first: &Delta, second: &Delta) -> Result<Delta> {
    if first.key != second.key {
        return Err(ExploreError::KeyMismatch {
            a: first.key.clone(),
            b: second.key.clone(),
        });
    }
    ensure_same_caliber(&first.from_caliber, &second.from_caliber)?;
    if first.shape != second.shape {
        return Err(ExploreError::ShapeMismatch {
            a: format!("{:?}", first.shape),
            b: format!("{:?}", second.shape),
        });
    }
    // 二阶差分同样是逐元素相减：`ΔΔ = (C − B) − (B − A)`，消费 `atlas.sub`。
    let values = sub_vectors(&second.values, &first.values);
    Ok(Delta {
        key: first.key.clone(),
        shape: first.shape.clone(),
        rank: first.rank,
        unit: first.unit.clone(),
        values,
        from_caliber: first.from_caliber.clone(),
        to_caliber: second.to_caliber.clone(),
    })
}

/// 相对变化：(B − A) / A。
pub fn relative_change(base: &Readout, other: &Readout) -> Result<RelativeChange> {
    if base.key != other.key {
        return Err(ExploreError::KeyMismatch {
            a: base.key.clone(),
            b: other.key.clone(),
        });
    }
    ensure_same_caliber(&base.caliber, &other.caliber)?;
    if base.shape != other.shape {
        return Err(ExploreError::ShapeMismatch {
            a: format!("{:?}", base.shape),
            b: format!("{:?}", other.shape),
        });
    }
    // 逐元素 `(y − x) / x`：减与除都**消费**公式库。分母为 0 是「不可识别」，
    // 保留 `None` —— 那是判定，不是算术，不能塞进公式里。
    let diff = sub_vectors(&other.values, &base.values);
    let values = base
        .values
        .iter()
        .zip(diff.iter())
        .map(|(x, d)| if *x == 0.0 { None } else { Some(ratio_of(*d, *x)) })
        .collect::<Vec<Option<f64>>>();
    let base_mean = base.mean();
    let other_mean = other.mean();
    let summary = if base_mean == 0.0 {
        None
    } else {
        Some(ratio_of(sub_scalar(other_mean, base_mean), base_mean))
    };
    Ok(RelativeChange {
        key: base.key.clone(),
        shape: base.shape.clone(),
        values,
        summary,
    })
}

/// 符号一致性：逐位置看这批差分是不是同号。
pub fn sign_consistency(deltas: &[&Delta]) -> Result<SignConsistency> {
    let mut stat = SignConsistency {
        n_positions: 0,
        n_unanimous: 0,
        n_positive: 0,
        n_negative: 0,
        n_zero: 0,
    };
    let mut reference: Option<&Delta> = None;
    for delta in deltas {
        if let Some(first) = reference {
            if first.key != delta.key {
                return Err(ExploreError::KeyMismatch {
                    a: first.key.clone(),
                    b: delta.key.clone(),
                });
            }
            if first.shape != delta.shape {
                return Err(ExploreError::ShapeMismatch {
                    a: format!("{:?}", first.shape),
                    b: format!("{:?}", delta.shape),
                });
            }
        } else {
            reference = Some(*delta);
        }
    }
    let Some(reference) = reference else {
        return Ok(stat);
    };
    let n = reference.values.len();
    for index in 0..n {
        stat.n_positions += 1;
        let mut positive = 0usize;
        let mut negative = 0usize;
        let mut zero = 0usize;
        for delta in deltas {
            let value = delta.values[index];
            if value > 0.0 {
                positive += 1;
            } else if value < 0.0 {
                negative += 1;
            } else {
                zero += 1;
            }
        }
        stat.n_positive += positive;
        stat.n_negative += negative;
        stat.n_zero += zero;
        if positive == 0 || negative == 0 {
            // 全零或全同号 ⇒ 算「一致」。
            stat.n_unanimous += 1;
        }
    }
    Ok(stat)
}

/// 从 store 取回两个 sidecar，重算差分（EXPLORE §3 验收 4）。
pub fn recompute_delta(store: &Store, a: &Digest, b: &Digest) -> Result<Delta> {
    let left = Readout::from_store(store, a)?;
    let right = Readout::from_store(store, b)?;
    delta(&left, &right)
}

/// 按 dtype 与形状解码原始字节（little-endian，不依赖 numpy）。
///
/// 已知 dtype 给出确定转换；未知 dtype **明确报错**，绝不按 8 字节硬读。
fn decode_values(dtype: DType, shape: &[u64], bytes: &[u8]) -> Result<Vec<f64>> {
    let count: u64 = shape.iter().product();
    let width = dtype
        .byte_len()
        .ok_or_else(|| ExploreError::UnsupportedDType {
            dtype: dtype.as_str().to_string(),
        })?;
    let expected = count as usize * width as usize;
    if bytes.len() != expected {
        return Err(ExploreError::ValueLengthMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let mut out = Vec::with_capacity(count as usize);
    match dtype {
        DType::F64 => {
            for chunk in bytes.chunks_exact(8) {
                let mut buf = [0u8; 8];
                buf.copy_from_slice(chunk);
                out.push(f64::from_le_bytes(buf));
            }
        }
        DType::F32 => {
            for chunk in bytes.chunks_exact(4) {
                let mut buf = [0u8; 4];
                buf.copy_from_slice(chunk);
                out.push(f32::from_le_bytes(buf) as f64);
            }
        }
        DType::I64 => {
            for chunk in bytes.chunks_exact(8) {
                let mut buf = [0u8; 8];
                buf.copy_from_slice(chunk);
                out.push(i64::from_le_bytes(buf) as f64);
            }
        }
        DType::I32 => {
            for chunk in bytes.chunks_exact(4) {
                let mut buf = [0u8; 4];
                buf.copy_from_slice(chunk);
                out.push(i32::from_le_bytes(buf) as f64);
            }
        }
        DType::U8 => {
            for byte in bytes {
                out.push(*byte as f64);
            }
        }
        DType::Bool => {
            for byte in bytes {
                out.push((*byte != 0) as u8 as f64);
            }
        }
        DType::F16 => {
            for chunk in bytes.chunks_exact(2) {
                let mut buf = [0u8; 2];
                buf.copy_from_slice(chunk);
                out.push(f16_to_f32(u16::from_le_bytes(buf)) as f64);
            }
        }
        DType::Bf16 => {
            for chunk in bytes.chunks_exact(2) {
                let mut buf = [0u8; 2];
                buf.copy_from_slice(chunk);
                out.push(f32::from_bits((u16::from_le_bytes(buf) as u32) << 16) as f64);
            }
        }
        DType::Other(_) => {
            return Err(ExploreError::UnsupportedDType {
                dtype: dtype.as_str().to_string(),
            })
        }
    }
    Ok(out)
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

/// base64 解码（标准字母表 + 填充；严格：不容空白、不容错位填充）。
pub(crate) fn base64_decode(input: &str) -> Result<Vec<u8>> {
    let bytes = input.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(ExploreError::Base64 {
            reason: "长度不是 4 的倍数".to_string(),
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let mut index = 0;
    while index < bytes.len() {
        let chunk = &bytes[index..index + 4];
        index += 4;
        let mut values = [0u8; 4];
        let mut pad = 0usize;
        let mut seen_pad = false;
        for (position, byte) in chunk.iter().enumerate() {
            if *byte == b'=' {
                // 填充位只能出现在最后两位；出现之后再有数据 ⇒ 编码坏了。
                if position < 2 {
                    return Err(ExploreError::Base64 {
                        reason: "填充位位置不对".to_string(),
                    });
                }
                seen_pad = true;
                pad += 1;
                values[position] = 0;
                continue;
            }
            if seen_pad {
                return Err(ExploreError::Base64 {
                    reason: "填充位之后还有数据".to_string(),
                });
            }
            values[position] = b64_value(*byte).ok_or_else(|| ExploreError::Base64 {
                reason: format!("非法字符 {:?}", *byte as char),
            })?;
        }
        let packed = ((values[0] as u32) << 18)
            | ((values[1] as u32) << 12)
            | ((values[2] as u32) << 6)
            | (values[3] as u32);
        out.push((packed >> 16) as u8);
        if pad < 2 {
            out.push((packed >> 8) as u8);
        }
        if pad < 1 {
            out.push(packed as u8);
        }
    }
    Ok(out)
}

/// 单个 base64 字符的值。
fn b64_value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
