//! bundle 的组成部分与值引用。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::identity::{Reference, Uncertainty};
use crate::open::{BundleKind, DType, Scope, Unit};
use crate::schema::SCHEMA_BUNDLE_SIDECAR;
use crate::snapshot::Digest;

// ---------------------------------------------------------------------------
// §1.2 bundle 的组成部分
// ---------------------------------------------------------------------------

// 数值类型 / 形状类别 / 单位 / 作用域 / 请求种类 / 探针名都是**开放词表**，
// 定义在 `open.rs`。老产物在 wire 上仍是同样的裸字符串。

/// 一条轴（层 / 位置 / 模块 / 行）。
///
/// 标签用 `Value` 而不是 String：层标签是 `model.layers.0`，
/// 但行标签可能是数字 —— 轴标签的统一表示只能是任意 JSON。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Axis {
    /// 轴名（如 `layer` / `position` / `row`）。
    pub name: String,
    /// 逐个位置的标签；长度必须等于值在该维的长度（PROTOCOL §1.3 不变量 3）。
    pub labels: Vec<Value>,
}

/// 口径：读数**怎么算出来的**。判据靠它拒绝不可比的求值（PROTOCOL §1.3 不变量 4）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Caliber {
    /// 估计器名（如 `atlas_forward.run_row`）。判据靠它判断两个读数能不能比。
    pub estimator: String,
    /// 行集口径（如 `pool_compliant`）。
    pub rowset: String,
    /// 参与聚合的位置 / 行数。
    pub n: u64,
    /// 聚合口径（如 `mean_over_rows(mean_over_positions)`）。
    pub aggregation: String,
    /// 作用域。
    pub scope: Scope,
    /// 口径补充：放估计器特有的参数，但**不能**放模型专属记号。
    #[serde(default)]
    pub extra: Map<String, Value>,
}

/// 溯源：这个量是谁、什么时候、从哪个产物算出来的（PROTOCOL §1.3 不变量 5）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Provenance {
    /// 产物文件（快照 / sidecar 的名字或路径）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<String>,
    /// 生产方提供的复跑命令。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<String>,
    /// 模型 / 权重哈希。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_hash: Option<String>,
    /// 所属快照 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<String>,
    /// 创建时间（ISO 8601 字符串；这里不做时间解析，免得为一个时间戳引依赖）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created: Option<String>,
    /// 执行后端身份；缺省 = 产物未声明是谁执行的。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// 产出该值的代码版本（如提交号 / 发行版）；缺省 = 未声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_version: Option<String>,
}

impl Provenance {
    fn is_empty(&self) -> bool {
        self == &Self::default()
    }
}

/// 值的传输编码：只说「字节是什么类型、什么形状、放在哪」，不说语义。
///
/// 语义在 axes / caliber / provenance 里；这里只负责让 Rust 侧能按 dtype
/// 解读字节，而**不依赖 numpy**（PROTOCOL §1.2 末段）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValueRef {
    /// 数值类型。
    pub dtype: DType,
    /// 逐维长度。
    pub shape: Vec<u64>,
    /// 原始小端字节的 base64（等价于 `numpy.tobytes()` 再 base64）。
    pub data_base64: String,
}

impl ValueRef {
    /// 按 dtype 与 shape 推出的字节数；dtype 未知时返回 `None`。
    ///
    /// **不猜未知 dtype 的宽度**：猜错会读出「看着像数」的垃圾数字，
    /// 比明确报 `needs_backend` 坏得多。
    pub fn expected_byte_len(&self) -> Option<u64> {
        let n: u64 = self.shape.iter().product();
        self.dtype.byte_len().map(|width| n * width)
    }
}

/// Worker 可用于传送带轴、单位和口径的测量值（PROTOCOL §1.2）。
///
/// 名字带 Meta，是因为它承载的是「量的描述 + 值的引用」；
/// 协议里的字段名仍然是 `bundle`（线上就是 `{"bundle": {...}}`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BundleMeta {
    /// 格式版本（`atlas.bundle/2`）。
    pub schema: String,
    /// 值的算术来源级别（`l1` / `l2` / `l3`），由生产方声明。
    ///
    /// R12 补齐：Python 的 bundle 骨架一直写 `"level": "l1"`，旧契约没有这个槽位，
    /// serde 静默丢弃——值的级别（L1 原始测量 / L2 派生 / L3 裁定）在 Rust 侧
    /// 看不出来。缺省 = 未声明（旧产物照样解析）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// 全局唯一且稳定的 key（如 `inner.eff_rank`，带点的路径）。
    pub key: String,
    /// 形状类别。
    pub kind: BundleKind,
    /// 单位（闭集）。
    pub unit: Unit,
    /// 轴集合：轴名 → 轴。
    ///
    /// 这是**映射**（wire 上按轴名排序），所以它本身不说明「第 i 条轴对应第 i 维」；
    /// 那一层由下面的 `axis_of_dim` 声明。
    pub axes: BTreeMap<String, Axis>,
    /// 每一维是哪条轴：`axis_of_dim[i]` 是 `value.shape[i]` 这一维的轴名。
    ///
    /// **为什么要显式写进产物**：`axes` 是按轴名排序的映射，秩 ≥ 2 时「哪一维是
    /// position、哪一维是 feature」在契约里没有别的来源。只靠标签数配对，遇到两条
    /// 等长的轴（4 个位置 × 4 个特征）就分不出来 —— 分不出来就不能选，选错一个
    /// 元素是一个「看着像数」的假读数。空 = 这份产物没声明（秩 1 不需要声明；
    /// 秩 ≥ 2 想按轴选择就必须补上这一项）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub axis_of_dim: Vec<String>,
    /// 口径。
    pub caliber: Caliber,
    /// 溯源。
    #[serde(default, skip_serializing_if = "Provenance::is_empty")]
    pub provenance: Provenance,
    /// 自由元信息（含义、口径补充、错误记录）。
    #[serde(default)]
    pub meta: Map<String, Value>,
    /// 生产方提供的比较参照。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference>,
    /// 值的不确定性；做精度 / 超出噪声声明时必须补，缺省不补 0。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
    /// 值（传输编码）。
    pub value: ValueRef,
}

/// 协议里的 `bundle` 就是这个类型，给其它 crate 一个短名字。
pub type Bundle = BundleMeta;

impl BundleMeta {
    /// 取一条轴。
    pub fn axis(&self, name: &str) -> Option<&Axis> {
        self.axes.get(name)
    }
}

// ---------------------------------------------------------------------------
// §2 存储：落盘 sidecar 的契约
// ---------------------------------------------------------------------------

/// 落盘 sidecar 的值引用（PROTOCOL §2）：**只有摘要**，没有字节。
///
/// 为什么不直接用 `ValueRef`：它的 `data_base64` 是「值就在 bundle 里」的传输形态，
/// 而 sidecar 里不能带字节，只能带摘要（PROTOCOL §2「值与 sidecar 分开存」）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StoredValueRef {
    /// 数值类型：解读字节时按它决定宽度。
    pub dtype: DType,
    /// 逐维长度。
    pub shape: Vec<u64>,
    /// 值 blob 的摘要（`objects/<hash[0:2]>/<hash>`）。
    pub digest: Digest,
}

/// 落盘 sidecar 的元信息部分：与 `BundleMeta` 同形，但**不含内联的值**。
///
/// 字段名与 `BundleMeta` 保持一致，是为了让 sidecar 的 JSON 形状仍然是
/// PROTOCOL §1.2 的 bundle 形状 —— 校验器可以按同一套字段读它。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SidecarMeta {
    /// 格式版本（`atlas.bundle_sidecar/1`）。
    pub schema: String,
    /// 值的算术来源级别（`l1` / `l2` / `l3`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// 全局唯一且稳定的 key。
    pub key: String,
    /// 形状类别。
    pub kind: BundleKind,
    /// 单位（开放词表）。
    pub unit: Unit,
    /// 轴集合。
    pub axes: BTreeMap<String, Axis>,
    /// 每一维是哪条轴。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub axis_of_dim: Vec<String>,
    /// 口径。
    pub caliber: Caliber,
    /// 溯源。
    #[serde(default, skip_serializing_if = "Provenance::is_empty")]
    pub provenance: Provenance,
    /// 自由元信息。
    #[serde(default)]
    pub meta: Map<String, Value>,
    /// 生产方提供的比较参照。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<Reference>,
    /// 值的不确定性。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<Uncertainty>,
}

impl SidecarMeta {
    /// 从 atlas-core 的 bundle 元信息里取出「不含值」的那部分。
    ///
    /// 字段对应关系只在这一处写死：atlas-core 改字段时，改这里一处就行。
    pub fn from_bundle_meta(meta: &BundleMeta) -> Self {
        Self {
            schema: SCHEMA_BUNDLE_SIDECAR.to_string(),
            level: meta.level.clone(),
            key: meta.key.clone(),
            kind: meta.kind.clone(),
            unit: meta.unit.clone(),
            axes: meta.axes.clone(),
            axis_of_dim: meta.axis_of_dim.clone(),
            caliber: meta.caliber.clone(),
            provenance: meta.provenance.clone(),
            meta: meta.meta.clone(),
            reference: meta.reference.clone(),
            uncertainty: meta.uncertainty.clone(),
        }
    }
}

/// 落盘 sidecar：bundle 的元信息（摊平）+ 值引用（只有摘要，没有值字节）。
///
/// **它有自己的契约 id**（`atlas.bundle_sidecar/1`），不用 wire bundle 的
/// `atlas.bundle/2`：wire 形态把值内联成 base64，落盘形态只带摘要，
/// 形状不同就必须各有一个契约 —— 否则就会出现「盖着 bundle/2 的名却写 sidecar 的形状」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BundleSidecar {
    /// 摊平的 bundle 元信息。
    #[serde(flatten)]
    pub meta: SidecarMeta,
    /// 值引用。
    pub value: StoredValueRef,
}
