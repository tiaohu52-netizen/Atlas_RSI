//! 表征普适性 / 几何的算术原语与求值器（X 系列 X6 裁决接入）。
//!
//! X6 的裁决是「改现有实现」：给既有 `representation` 组件（J8 `representation.compare`）
//! 新增三个 `@effect=read` operation。本模块把 probe 的算术原语移植为纯函数，并保持
//! 三态语义与诚实边界。
//!
//! # 零模型、零 payload
//!
//! 输入是**调用方显式提供**的激活矩阵 / 种群 / anchors。本模块不读 safetensors/GGUF
//! payload，不加载任何模型，不执行前向。真实模型激活 ⇒ `NeedsBackend`（缺 L2 激活生成边）。
//!
//! # 诚实边界
//!
//! - CKA 是 **building-block 边复用**（J8 `representation.compare` / Kornblith 2019）；
//!   本模块不重拥有 CKA / Procrustes / 置换零带语义，只把 CKA 作为种群收敛的边。
//! - Platonic 收敛的参照必须是 **s=0 独立基线**，不能是置换零带：独立模型同输入的 CKA
//!   因 Johnson–Lindenstrauss 保输入几何而高于零带（JL confound）。缺基线 ⇒ 不计算增益。
//! - 相对表征缝合的成功前提是 **等距**（正交变换）；非等距模型的缝合 R² 可为负，如实报，
//!   不折叠成 0。
//! - 缺参照 ⇒ `GeometryReference::Missing`；缺精度界 ⇒ `GeometryUncertainty::Undetermined`
//!   （绝不补 0）；零方差 / 秩亏 / 样本不足 / `SS_tot = 0` ⇒ 对应读数为 `None`。
mod arith;
mod eval;
mod stitch;
mod types;

pub use arith::{
    linear_cka, mean_pairwise_cka, relative_rep, ridge_fit_predict, r2_score, twonn_id,
    twonn_mle, twonn_slope,
};
pub use eval::{activation_status, evaluate_convergence, evaluate_intrinsic_dimension};
pub use stitch::evaluate_stitch;
pub use types::*;
