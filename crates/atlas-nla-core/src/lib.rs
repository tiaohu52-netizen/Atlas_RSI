//! Atlas 的零依赖数值线性代数内核。
//!
//! 工作区里曾经并存三份单侧 Jacobi SVD（`atlas-eig` T1-04 共享版、`atlas-compute` 的
//! κ₂ 手写版、`atlas-prescribe` 的耦合求解版）——分叉的根因是依赖方向：`atlas-eig`
//! 依赖 `atlas-compute`，处在图上层的 compute 无法反向复用它。把纯数值内核下沉到
//! 这个**零依赖叶子 crate**，`eig` / `compute` / `prescribe` / 公式引擎就能全部向下
//! 收敛到一份实现；`sim.rs` 的独立 Jacobi 仍是刻意的独立参照（测量仪器与被测对象
//! 不同源），不在此列。

pub mod svd;
