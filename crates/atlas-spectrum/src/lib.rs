//! atlas-spectrum —— 图拉普拉斯谱、Fiedler 向量、Cheeger 界与空模型参照
//! （M 系列 M16 裁决的接入）。
//!
//! M16 的裁决是 `组件`：对象是「给定调用方声明的一张图，拉普拉斯谱、代数连通度、
//! Fiedler 向量、Cheeger 双向界与『这个谱结构相对空模型是否显著』能否被结构化地求出」。
//! 本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_SPECTRUM_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_SPECTRUM_LAPLACIAN`] / [`schema::SCHEMA_SPECTRUM_FIEDLER`] /
//!   [`schema::SCHEMA_SPECTRUM_CHEEGER`]（产物）；
//! - 三个 operation：`spectrum.laplacian` / `spectrum.fiedler` / `spectrum.cheeger`；
//! - 一组纯函数（[`spectrum::evaluate_laplacian`] / [`spectrum::evaluate_fiedler`] /
//!   [`spectrum::evaluate_cheeger`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的图（节点 id + 边 + 权重 + 方向）与数值口径。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不读层名、模块类型或架构词汇。
//! 真实模型计算图 ⇒ `needs_backend`（缺稀疏特征分解后端）。
//!
//! # 诚实边界
//!
//! **不实现通用特征值求解器**：`spectrum.fiedler` 只在调用方声明了闭式图族
//! （path / cycle / complete / star）时给精确解；否则用**专门的 λ₂ 幂迭代+deflation**
//! 估计（不是全谱求解器），并在声明预算内不收敛时 `needs_backend`。非对称且未声明
//! symmetrization、非有限邻接、负权、零度归一化 ⇒ `undetermined`。没有空模型参照
//! 就不出「显著」结论（判据四）。谱相同绝不出「同构」结论。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
pub mod spectrum;

pub use spectrum::{
    evaluate_cheeger, evaluate_fiedler, evaluate_laplacian, CheegerReading, EdgeDecl, FamilyDecl,
    FiedlerReading, GraphDecl, LaplacianReading, NullModelDecl, NumericsDecl, SpectrumError,
    SpectrumRequest,
};

/// 请求端口的载荷标识。
pub const SCHEMA_SPECTRUM_REQUEST: &str = "atlas.spectrum_request/1";
/// 拉普拉斯读数的 schema 标识。
pub const SCHEMA_SPECTRUM_LAPLACIAN: &str = "atlas.spectrum_laplacian/1";
/// Fiedler 读数的 schema 标识。
pub const SCHEMA_SPECTRUM_FIEDLER: &str = "atlas.spectrum_fiedler/1";
/// Cheeger 读数的 schema 标识。
pub const SCHEMA_SPECTRUM_CHEEGER: &str = "atlas.spectrum_cheeger/1";

#[cfg(test)]
mod tests;
