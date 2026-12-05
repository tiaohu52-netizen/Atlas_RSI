//! 复合参数压缩：真实编码、真实字节载荷、真实解码与重构误差。
//!
//! 报告的不是 `权重数 × 标称位宽` 估算，而是实际生成的自描述载荷：
//! 计划 JSON、形状、打包 codes、BF16 scales/zero-points/centroids、稀疏索引与残差值
//! 全部计入。适用于显式张量；不声称已经接入外部 safetensors/GGUF payload。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;
use crate::rsi::sim::{bf16_quantize, bf16_to_f32};
use atlas_nla_core::svd::svd_vectors;

/// 存储实验请求契约。
pub const SCHEMA_STORAGE_REQUEST: &str = "atlas.machine_storage_request/1";
/// 存储实验报告契约。
pub const SCHEMA_STORAGE_REPORT: &str = "atlas.machine_storage_report/1";

/// 一个显式矩阵张量。split/family 供整机做 dev 选择与 sealed 验证。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StorageTensor {
    /// 张量定位 id。
    pub id: String,
    /// 可迁移的结构族，不按具体 tensor id 选择方案。
    pub family: String,
    /// `dev` / `sealed` / 调用方扩展的其它 split。
    pub split: String,
    /// 行数。
    pub rows: usize,
    /// 列数。
    pub cols: usize,
    /// 行主序有限数值。
    pub values: Vec<f64>,
}

impl StorageTensor {
    /// 参数个数。
    pub fn parameters(&self) -> usize {
        self.values.len()
    }
}

/// 基础编码器。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BaseCodec {
    /// 每参数一个真实 BF16 code。
    Bf16,
    /// 分组仿射整数码，BF16 scale 与 zero-point，codes 按位打包。
    GroupAffine {
        /// 每 code 位数，支持 2..=8。
        bits: u32,
        /// 每组参数数。
        group_size: usize,
    },
    /// 一维 Lloyd codebook，BF16 centroids，indices 按位打包。
    Codebook {
        /// 质心数。
        clusters: usize,
        /// 实际 Lloyd 迭代数。
        iterations: u32,
    },
    /// 截断 SVD 低秩近似：存 U_r/S_r/V_r 的 BF16 因子，重建 U_r·diag(S_r)·V_rᵀ。
    /// 与残差级复合可补回截断误差；秩 r 的最优性由 Eckart–Young 定理保证。
    LowRankSvd {
        /// 保留秩（≥1，实际取 min(rank, min(rows,cols))）。
        rank: usize,
    },
}

/// 叠加在基础重构上的第二级残差编码。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ResidualCodec {
    /// 无残差级。
    None,
    /// 每组保留绝对误差最大的若干个 BF16 残差与 u16 组内索引。
    SparseBf16 {
        /// 每组参数数。
        group_size: usize,
        /// 每组保留数。
        per_group: usize,
    },
    /// 每组一个 BF16 尺度，所有残差以 2-bit 三值码保存。
    GroupTernary {
        /// 每组参数数。
        group_size: usize,
    },
}

/// 一个可组合的压缩计划。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CompressionPlan {
    /// 稳定计划 id。
    pub id: String,
    /// 基础编码。
    pub base: BaseCodec,
    /// 残差编码。
    pub residual: ResidualCodec,
}

/// 存储请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StorageRequest {
    /// 契约 id。
    pub schema: String,
    /// 显式张量。
    pub tensors: Vec<StorageTensor>,
    /// 候选计划；同一批张量上逐一真实执行。
    pub plans: Vec<CompressionPlan>,
}

/// 自描述载荷的分项字节账。
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ByteLedger {
    /// 压缩计划 canonical JSON 字节。
    pub metadata: u64,
    /// 两个 u64 形状字段。
    pub shape: u64,
    /// 主 codes / codebook indices / ternary codes。
    pub codes: u64,
    /// 分组 scales。
    pub scales: u64,
    /// 仿射 zero-points。
    pub zero_points: u64,
    /// codebook centroids。
    pub centroids: u64,
    /// 稀疏残差索引。
    pub indices: u64,
    /// 稀疏 BF16 残差值。
    pub residual_values: u64,
    /// 低秩 SVD 的 U_r/V_r 因子 BF16 字节；非 SVD 编码为 0，序列化省略以保持旧报告字节兼容。
    #[serde(default, skip_serializing_if = "u64_is_zero")]
    pub low_rank_factors: u64,
    /// 低秩 SVD 的奇异值 S_r BF16 字节；同上省略。
    #[serde(default, skip_serializing_if = "u64_is_zero")]
    pub low_rank_singular_values: u64,
}

fn u64_is_zero(value: &u64) -> bool {
    *value == 0
}

impl ByteLedger {
    /// 所有分项之和。
    pub fn total(&self) -> u64 {
        self.metadata
            + self.shape
            + self.codes
            + self.scales
            + self.zero_points
            + self.centroids
            + self.indices
            + self.residual_values
            + self.low_rank_factors
            + self.low_rank_singular_values
    }
}

/// 一个计划在一张张量上的实际重构读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CompressionMeasurement {
    /// 计划 id。
    pub plan_id: String,
    /// 实际载荷字节数。
    pub total_bytes: u64,
    /// 分项字节账。
    pub ledger: ByteLedger,
    /// 实际总 bits / 原参数数（包含全部元数据）。
    pub bits_per_parameter: f64,
    /// 相对同尺寸 BF16 载荷的字节比；不是理论压缩率。
    pub byte_ratio_vs_bf16: Option<f64>,
    /// 重构 RMSE。
    pub rmse: f64,
    /// 最大绝对重构误差。
    pub max_abs_error: f64,
    /// `||重构-原值||_F / ||原值||_F`；零能量原值时为 None。
    pub relative_frobenius_error: Option<f64>,
    /// 平方误差和，供跨张量聚合。
    pub squared_error: f64,
    /// 原值平方和，供跨张量聚合。
    pub original_energy: f64,
    /// f64 位级完全相同的元素数。
    pub exact_elements: usize,
    /// 编码器实际访问 value 的次数（不是 FLOPs）。
    pub encode_value_visits: u64,
    /// 实际载荷 SHA-256。
    pub payload_sha256: String,
    /// 实际重构向量的内容摘要。
    pub reconstructed_digest: String,
}

/// 一张张量上的全部候选计划。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TensorStorageReport {
    /// 张量 id。
    pub tensor_id: String,
    /// 族与 split 回显。
    pub family: String,
    /// 数据划分。
    pub split: String,
    /// 参数个数。
    pub parameters: usize,
    /// 实际候选读数。
    pub measurements: Vec<CompressionMeasurement>,
}

/// 存储实验报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StorageReport {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: StorageRequest,
    /// 逐张量报告。
    pub tensors: Vec<TensorStorageReport>,
    /// 报告摘要。
    pub storage_digest: String,
}

struct Encoding {
    payload: Vec<u8>,
    reconstructed: Vec<f64>,
    ledger: ByteLedger,
    value_visits: u64,
}

fn bf16_bytes(value: f64) -> [u8; 2] {
    bf16_quantize(value as f32).to_le_bytes()
}

fn bf16_value(value: f64) -> f64 {
    f64::from(bf16_to_f32(bf16_quantize(value as f32)))
}

fn push_u16(payload: &mut Vec<u8>, value: u16) {
    payload.extend_from_slice(&value.to_le_bytes());
}

fn pack_codes(codes: &[u32], bits: u32) -> Result<Vec<u8>, RsiError> {
    if bits == 0 {
        return Ok(Vec::new());
    }
    if !(1..=8).contains(&bits) {
        return Err(RsiError::Invalid(format!("不支持 {bits}-bit 打包")));
    }
    let limit = 1u32 << bits;
    let mut output = vec![0u8; (codes.len() * bits as usize).div_ceil(8)];
    for (index, &code) in codes.iter().enumerate() {
        if code >= limit {
            return Err(RsiError::Invalid(format!("code {code} 超出 {bits}-bit 范围")));
        }
        for bit in 0..bits as usize {
            let position = index * bits as usize + bit;
            output[position / 8] |= (((code >> bit) & 1) as u8) << (position % 8);
        }
    }
    Ok(output)
}

fn encode_bf16(values: &[f64], encoding: &mut Encoding) {
    encoding.ledger.codes = (values.len() * 2) as u64;
    for &value in values {
        let bits = bf16_quantize(value as f32);
        encoding.payload.extend_from_slice(&bits.to_le_bytes());
        encoding.reconstructed.push(f64::from(bf16_to_f32(bits)));
    }
    encoding.value_visits += values.len() as u64;
}

fn encode_low_rank_svd(
    values: &[f64],
    rows: usize,
    cols: usize,
    rank: usize,
    encoding: &mut Encoding,
) -> Result<(), RsiError> {
    if rank == 0 {
        return Err(RsiError::Invalid("low_rank_svd 要求 rank≥1".into()));
    }
    let svd = svd_vectors(values, rows, cols)
        .map_err(|error| RsiError::Invalid(format!("low_rank_svd 分解失败：{error}")))?;
    let kfull = svd.values.len();
    let r = rank.min(kfull);
    // 量化并写入 U_r（rows×r）、S_r（r）、V_r（cols×r）；重建只用量化后的因子，
    // 使报告的误差真实反映 BF16 存储而非 f64 理想因子。
    let mut uq = vec![0.0; rows * r];
    let mut sq = vec![0.0; r];
    let mut vq = vec![0.0; cols * r];
    for i in 0..rows {
        for j in 0..r {
            let bits = bf16_quantize(svd.left[i * kfull + j] as f32);
            uq[i * r + j] = f64::from(bf16_to_f32(bits));
            encoding.payload.extend_from_slice(&bits.to_le_bytes());
        }
    }
    for j in 0..r {
        let bits = bf16_quantize(svd.values[j] as f32);
        sq[j] = f64::from(bf16_to_f32(bits));
        encoding.payload.extend_from_slice(&bits.to_le_bytes());
    }
    for i in 0..cols {
        for j in 0..r {
            let bits = bf16_quantize(svd.right[i * kfull + j] as f32);
            vq[i * r + j] = f64::from(bf16_to_f32(bits));
            encoding.payload.extend_from_slice(&bits.to_le_bytes());
        }
    }
    encoding.ledger.low_rank_factors = ((rows * r + cols * r) * 2) as u64;
    encoding.ledger.low_rank_singular_values = (r * 2) as u64;
    for i in 0..rows {
        for j in 0..cols {
            let mut acc = 0.0;
            for t in 0..r {
                acc += uq[i * r + t] * sq[t] * vq[j * r + t];
            }
            encoding.reconstructed.push(acc);
        }
    }
    encoding.value_visits += (values.len() + rows * r + r + cols * r) as u64;
    Ok(())
}

fn encode_group_affine(
    values: &[f64],
    bits: u32,
    group_size: usize,
    encoding: &mut Encoding,
) -> Result<(), RsiError> {
    if !(2..=8).contains(&bits) || group_size == 0 {
        return Err(RsiError::Invalid(
            "group_affine 要求 bits 在 2..=8 且 group_size 非零".into(),
        ));
    }
    let qmax = (1u32 << bits) - 1;
    let groups = values.len().div_ceil(group_size);
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(groups);
    let mut zeros = Vec::with_capacity(groups);
    for group in values.chunks(group_size) {
        let min = group.iter().copied().fold(f64::INFINITY, f64::min);
        let max = group.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let scale = if max > min {
            (max - min) / qmax as f64
        } else {
            0.0
        };
        scales.push(bf16_value(scale));
        zeros.push(bf16_value(min));
        for &value in group {
            let code = if scale > 0.0 {
                ((value - min) / scale).round().clamp(0.0, qmax as f64) as u32
            } else {
                0
            };
            codes.push(code);
        }
    }
    let packed = pack_codes(&codes, bits)?;
    encoding.ledger.codes = packed.len() as u64;
    encoding.ledger.scales = (groups * 2) as u64;
    encoding.ledger.zero_points = (groups * 2) as u64;
    for (&scale, &zero) in scales.iter().zip(&zeros) {
        encoding.payload.extend_from_slice(&bf16_bytes(scale));
        encoding.payload.extend_from_slice(&bf16_bytes(zero));
    }
    encoding.payload.extend_from_slice(&packed);
    encoding.reconstructed = codes
        .iter()
        .enumerate()
        .map(|(index, &code)| {
            zeros[index / group_size] + code as f64 * scales[index / group_size]
        })
        .collect();
    encoding.value_visits += (values.len() * 2) as u64;
    Ok(())
}

fn encode_codebook(
    values: &[f64],
    clusters: usize,
    iterations: u32,
    encoding: &mut Encoding,
) -> Result<(), RsiError> {
    if clusters == 0 || clusters > 256 || iterations == 0 {
        return Err(RsiError::Invalid(
            "codebook 要求 clusters 在 1..=256 且 iterations 非零".into(),
        ));
    }
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut centroids: Vec<f64> = (0..clusters)
        .map(|index| {
            if max > min {
                min + (index as f64 + 0.5) * (max - min) / clusters as f64
            } else {
                min
            }
        })
        .collect();
    for _ in 0..iterations {
        let mut sums = vec![0.0; clusters];
        let mut counts = vec![0usize; clusters];
        for &value in values {
            let nearest = (0..clusters)
                .min_by(|&left, &right| {
                    (value - centroids[left])
                        .abs()
                        .total_cmp(&(value - centroids[right]).abs())
                        .then(left.cmp(&right))
                })
                .ok_or_else(|| RsiError::Invalid("codebook 没有质心".into()))?;
            sums[nearest] += value;
            counts[nearest] += 1;
        }
        for index in 0..clusters {
            if counts[index] > 0 {
                centroids[index] = sums[index] / counts[index] as f64;
            }
        }
        encoding.value_visits += (values.len() * clusters) as u64;
    }
    centroids = centroids.into_iter().map(bf16_value).collect();
    let bits = if clusters <= 1 {
        0
    } else {
        (usize::BITS - (clusters - 1).leading_zeros()) as u32
    };
    let mut codes = Vec::with_capacity(values.len());
    for &value in values {
        let nearest = (0..clusters)
            .min_by(|&left, &right| {
                (value - centroids[left])
                    .abs()
                    .total_cmp(&(value - centroids[right]).abs())
                    .then(left.cmp(&right))
            })
            .ok_or_else(|| RsiError::Invalid("codebook 没有质心".into()))?;
        codes.push(nearest as u32);
    }
    let packed = pack_codes(&codes, bits)?;
    encoding.ledger.codes = packed.len() as u64;
    encoding.ledger.centroids = (clusters * 2) as u64;
    for &centroid in &centroids {
        encoding.payload.extend_from_slice(&bf16_bytes(centroid));
    }
    encoding.payload.extend_from_slice(&packed);
    encoding.reconstructed = codes
        .iter()
        .map(|&code| centroids[code as usize])
        .collect();
    encoding.value_visits += (values.len() * clusters) as u64;
    Ok(())
}

fn apply_sparse_bf16(
    original: &[f64],
    group_size: usize,
    per_group: usize,
    encoding: &mut Encoding,
) -> Result<(), RsiError> {
    if group_size == 0 || group_size > u16::MAX as usize + 1 || per_group == 0 {
        return Err(RsiError::Invalid(
            "sparse_bf16 要求 group_size 在 1..=65536 且 per_group 非零".into(),
        ));
    }
    for start in (0..original.len()).step_by(group_size) {
        let end = (start + group_size).min(original.len());
        let mut selected: Vec<usize> = (start..end).collect();
        selected.sort_by(|&left, &right| {
            (original[right] - encoding.reconstructed[right])
                .abs()
                .total_cmp(&(original[left] - encoding.reconstructed[left]).abs())
                .then(left.cmp(&right))
        });
        for &index in selected.iter().take(per_group) {
            let residual = original[index] - encoding.reconstructed[index];
            let stored = bf16_value(residual);
            push_u16(&mut encoding.payload, (index - start) as u16);
            encoding.payload.extend_from_slice(&bf16_bytes(residual));
            encoding.reconstructed[index] += stored;
            encoding.ledger.indices += 2;
            encoding.ledger.residual_values += 2;
        }
        encoding.value_visits += (end - start) as u64;
    }
    Ok(())
}

fn apply_group_ternary(
    original: &[f64],
    group_size: usize,
    encoding: &mut Encoding,
) -> Result<(), RsiError> {
    if group_size == 0 {
        return Err(RsiError::Invalid("group_ternary 的 group_size 不能为零".into()));
    }
    let residuals: Vec<f64> = original
        .iter()
        .zip(&encoding.reconstructed)
        .map(|(value, base)| value - base)
        .collect();
    let groups = residuals.len().div_ceil(group_size);
    let mut scales = Vec::with_capacity(groups);
    let mut codes = Vec::with_capacity(residuals.len());
    for group in residuals.chunks(group_size) {
        let scale = group.iter().map(|value| value.abs()).sum::<f64>() / group.len() as f64;
        scales.push(bf16_value(scale));
        for &value in group {
            codes.push(if value > 0.5 * scale {
                2
            } else if value < -0.5 * scale {
                0
            } else {
                1
            });
        }
    }
    let packed = pack_codes(&codes, 2)?;
    encoding.ledger.codes += packed.len() as u64;
    encoding.ledger.scales += (groups * 2) as u64;
    for &scale in &scales {
        encoding.payload.extend_from_slice(&bf16_bytes(scale));
    }
    encoding.payload.extend_from_slice(&packed);
    for (index, &code) in codes.iter().enumerate() {
        let signed = match code {
            0 => -1.0,
            1 => 0.0,
            2 => 1.0,
            _ => unreachable!(),
        };
        encoding.reconstructed[index] += signed * scales[index / group_size];
    }
    encoding.value_visits += (residuals.len() * 2) as u64;
    Ok(())
}

fn encode(tensor: &StorageTensor, plan: &CompressionPlan) -> Result<Encoding, RsiError> {
    if tensor.id.is_empty()
        || tensor.family.is_empty()
        || tensor.split.is_empty()
        || tensor.rows == 0
        || tensor.cols == 0
        || tensor.values.len() != tensor.rows.saturating_mul(tensor.cols)
        || !tensor.values.iter().all(|value| value.is_finite())
    {
        return Err(RsiError::Invalid(format!(
            "张量 `{}` 的形状、身份或有限值声明无效",
            tensor.id
        )));
    }
    let metadata = canonical(plan).into_bytes();
    let mut encoding = Encoding {
        payload: Vec::new(),
        reconstructed: Vec::with_capacity(tensor.values.len()),
        ledger: ByteLedger {
            metadata: metadata.len() as u64,
            shape: 16,
            ..ByteLedger::default()
        },
        value_visits: 0,
    };
    encoding.payload.extend_from_slice(&metadata);
    encoding
        .payload
        .extend_from_slice(&(tensor.rows as u64).to_le_bytes());
    encoding
        .payload
        .extend_from_slice(&(tensor.cols as u64).to_le_bytes());
    match &plan.base {
        BaseCodec::Bf16 => encode_bf16(&tensor.values, &mut encoding),
        BaseCodec::GroupAffine { bits, group_size } => {
            encode_group_affine(&tensor.values, *bits, *group_size, &mut encoding)?
        }
        BaseCodec::Codebook {
            clusters,
            iterations,
        } => encode_codebook(&tensor.values, *clusters, *iterations, &mut encoding)?,
        BaseCodec::LowRankSvd { rank } => {
            encode_low_rank_svd(&tensor.values, tensor.rows, tensor.cols, *rank, &mut encoding)?
        }
    }
    match &plan.residual {
        ResidualCodec::None => {}
        ResidualCodec::SparseBf16 {
            group_size,
            per_group,
        } => apply_sparse_bf16(&tensor.values, *group_size, *per_group, &mut encoding)?,
        ResidualCodec::GroupTernary { group_size } => {
            apply_group_ternary(&tensor.values, *group_size, &mut encoding)?
        }
    }
    if encoding.payload.len() as u64 != encoding.ledger.total() {
        return Err(RsiError::Invalid(format!(
            "计划 `{}` 的载荷 {} 字节与账本 {} 字节不一致",
            plan.id,
            encoding.payload.len(),
            encoding.ledger.total()
        )));
    }
    Ok(encoding)
}

fn measure(
    tensor: &StorageTensor,
    plan: &CompressionPlan,
    bf16_bytes: u64,
) -> Result<CompressionMeasurement, RsiError> {
    if plan.id.is_empty() {
        return Err(RsiError::Invalid("压缩计划 id 不能为空".into()));
    }
    let encoding = encode(tensor, plan)?;
    let mut squared_error = 0.0;
    let mut original_energy = 0.0;
    let mut max_abs_error = 0.0f64;
    let mut exact_elements = 0usize;
    for (&original, &reconstructed) in tensor.values.iter().zip(&encoding.reconstructed) {
        let error = reconstructed - original;
        squared_error += error * error;
        original_energy += original * original;
        max_abs_error = max_abs_error.max(error.abs());
        exact_elements += usize::from(original.to_bits() == reconstructed.to_bits());
    }
    let n = tensor.values.len();
    let total_bytes = encoding.ledger.total();
    Ok(CompressionMeasurement {
        plan_id: plan.id.clone(),
        total_bytes,
        ledger: encoding.ledger,
        bits_per_parameter: total_bytes as f64 * 8.0 / n as f64,
        byte_ratio_vs_bf16: (bf16_bytes > 0)
            .then_some(total_bytes as f64 / bf16_bytes as f64),
        rmse: (squared_error / n as f64).sqrt(),
        max_abs_error,
        relative_frobenius_error: (original_energy > 0.0)
            .then_some((squared_error / original_energy).sqrt()),
        squared_error,
        original_energy,
        exact_elements,
        encode_value_visits: encoding.value_visits,
        payload_sha256: format!("sha256:{}", hex::encode(Sha256::digest(&encoding.payload))),
        reconstructed_digest: sha256_text(&canonical(&encoding.reconstructed)),
    })
}

/// 对全部张量与计划执行真实编码和解码。
pub fn run_storage(request: &StorageRequest) -> Result<StorageReport, RsiError> {
    if request.schema != SCHEMA_STORAGE_REQUEST
        || request.tensors.is_empty()
        || request.plans.is_empty()
    {
        return Err(RsiError::Invalid(
            "storage 请求需要正确 schema、非空 tensors 与 plans".into(),
        ));
    }
    let bf16_plan = CompressionPlan {
        id: "__reference_bf16".into(),
        base: BaseCodec::Bf16,
        residual: ResidualCodec::None,
    };
    let mut tensors = Vec::new();
    for tensor in &request.tensors {
        let reference = encode(tensor, &bf16_plan)?.ledger.total();
        let mut measurements = Vec::new();
        for plan in &request.plans {
            measurements.push(measure(tensor, plan, reference)?);
        }
        tensors.push(TensorStorageReport {
            tensor_id: tensor.id.clone(),
            family: tensor.family.clone(),
            split: tensor.split.clone(),
            parameters: tensor.parameters(),
            measurements,
        });
    }
    let mut report = StorageReport {
        schema: SCHEMA_STORAGE_REPORT.into(),
        request: request.clone(),
        tensors,
        storage_digest: String::new(),
    };
    report.storage_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 复算全部实际载荷与重构，并核对分项账。
pub fn storage_violations(report: &StorageReport) -> Vec<String> {
    let mut out = Vec::new();
    for tensor in &report.tensors {
        for measurement in &tensor.measurements {
            if measurement.ledger.total() != measurement.total_bytes {
                out.push(format!(
                    "{}/{} 的分项字节账不等于总字节",
                    tensor.tensor_id, measurement.plan_id
                ));
            }
        }
    }
    match run_storage(&report.request) {
        Ok(recomputed) => {
            if canonical(&recomputed) != canonical(report) {
                out.push("storage 报告与真实编码/解码复算不一致".into());
            }
        }
        Err(error) => out.push(format!("storage 复算失败：{}", error.reason())),
    }
    out
}
