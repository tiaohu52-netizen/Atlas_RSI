//! 单侧 Jacobi 奇异值内核：唯一实现在零依赖叶子 `atlas-nla-core`。
//!
//! T1-04 曾把 `atlas-weights` 与 `atlas-eig` 的两份实现收到这里；R7 进一步下沉到
//! `atlas-nla-core`，让处在依赖图上层的 `atlas-compute`、`atlas-prescribe` 与公式
//! 引擎也能复用同一份 Jacobi。本模块只是路径兼容的转发层。

pub use atlas_nla_core::svd::{singular_values, svd_vectors, Svd, SvdError, SvdVectors};
