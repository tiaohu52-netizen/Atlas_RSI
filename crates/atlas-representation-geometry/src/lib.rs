//! atlas-representation-geometry —— 表征普适性 / 几何（X 系列 X6 裁决接入）。
//!
//! X6 的裁决是「改现有实现」：给既有 `representation` 组件（J8 `representation.compare`）
//! 新增三个 `@effect=read` operation，而不是新建组件（新建会按 component id 整体替换掉
//! 现有的 `representation.compare`）：
//!
//! - `representation.intrinsic_dimension`：TwoNN 内禀维数（Facco et al. 2017）；
//! - `representation.convergence`：Platonic 种群收敛（Huh et al. 2024）；
//! - `representation.stitch`：相对表征零样本缝合（Moschella et al. 2023）。
//!
//! 两份 kind：[`SCHEMA_REPRESENTATION_GEOMETRY_REQUEST`]（请求端口）与
//! [`SCHEMA_REPRESENTATION_GEOMETRY`]（产物）。产物是四元组
//! `value / reference / uncertainty / provenance` 加 `status` 与操作明细。
//!
//! # 零模型、零 payload
//!
//! 输入是**调用方显式提供**的激活矩阵 / 激活种群 / anchors。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不执行前向。真实模型激活 ⇒
//! `NeedsBackend`（缺 L2 激活生成边），而不是伪造读数。
//!
//! # 诚实边界
//!
//! - CKA 是 **building-block 边复用**（J8 `representation.compare` / Kornblith 2019）；
//!   本 crate 不重拥有 CKA / Procrustes / 置换零带语义，只把 CKA 作为种群收敛的边。
//! - Platonic 收敛的参照必须是 **s=0 独立基线**，不能是置换零带：独立模型同输入的 CKA
//!   因 Johnson–Lindenstrauss 保输入几何而高于零带（JL confound）。缺基线 ⇒ 不计算增益。
//! - 相对表征缝合的成功前提是 **等距**（正交变换）；非等距模型的缝合 R² 可为负，如实报，
//!   不折叠成 0。
//! - 缺参照 ⇒ `Reference::Missing`；缺精度界 ⇒ `Uncertainty::Undetermined`（绝不补 0）；
//!   零方差 / 秩亏 / 样本不足 / `SS_tot = 0` ⇒ 对应读数为 `None`。
//!
//! # 依赖纪律
//!
//! 只依赖 serde / serde_json / schemars（`schema` feature 打开时）。真实模型激活几何
//! 需要 L2 前向后端，不在本 crate 内。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod representation_geometry;
pub mod schema;

pub use representation_geometry::{
    activation_status, evaluate_convergence, evaluate_intrinsic_dimension, evaluate_stitch,
    linear_cka, mean_pairwise_cka, relative_rep, ridge_fit_predict, r2_score, twonn_id,
    twonn_mle, twonn_slope, ConvergenceReading, GeometryOperation, GeometryReference,
    GeometryStatus, GeometryUncertainty, IntrinsicDimensionReading, Reading, RepresentationGeometryRequest,
    RowAlignment, Split, StitchReading,
};

/// 请求端口的载荷标识。
pub const SCHEMA_REPRESENTATION_GEOMETRY_REQUEST: &str = "atlas.representation_geometry_request/1";
/// 表征几何读数的 schema 标识。
pub const SCHEMA_REPRESENTATION_GEOMETRY: &str = "atlas.representation_geometry/1";

/// X6 新增操作：全部落在既有 `representation` 组件上，输入 / 输出 kind 一致。
///
/// 与 probe 的 `OPERATIONS` 表对齐；生产接线由 `RepresentationComponents` 声明。
pub const OPERATIONS: [(&str, &str, &str); 3] = [
    (
        "representation.intrinsic_dimension",
        SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
        SCHEMA_REPRESENTATION_GEOMETRY,
    ),
    (
        "representation.convergence",
        SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
        SCHEMA_REPRESENTATION_GEOMETRY,
    ),
    (
        "representation.stitch",
        SCHEMA_REPRESENTATION_GEOMETRY_REQUEST,
        SCHEMA_REPRESENTATION_GEOMETRY,
    ),
];

/// X6 的 non_authorities（与 J8 既有声明合并后作为 `representation` 组件级声明）。
///
/// 明确声明不重拥有 CKA/Procrustes（复用为边），也不把 synthetic-only 升级为 real_evidence。
pub const NON_AUTHORITIES: [&str; 6] = [
    "does not decide for the user",
    "does not train or fine-tune",
    "does not mutate model weights",
    "does not re-own CKA/Procrustes (reused-as-edge from representation.compare)",
    "does not claim neuron-level correspondence",
    "does not upgrade synthetic-only to real_evidence",
];

#[cfg(test)]
mod tests;
