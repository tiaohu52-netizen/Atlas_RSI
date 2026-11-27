//! 信息充分性与数据处理不等式（M 系列 M4 裁决接入）。
//!
//! M4 的裁决是 `组件`：对象是「这份读数够不够回答那个问题」——数据处理不等式、
//! Blackwell 信息序、Le Cam 不足度与 Fano 界。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式声明**的联合分布 / 信道 / 先验与损失。本模块不从样本估计任何分布
//! （没有计数器、没有插件估计器、没有核密度）；没声明的分布在这里不存在。
//! 真实模型信道 ⇒ `needs_backend`（缺上游声明分布）。
//!
//! # 诚实边界
//!
//! 负概率、NaN/Inf、长度不符、行不和为 1 超容差 ⇒ `undetermined`，不钳位、不补 0、
//! 不重归一。`0 log 0 = 0` 是显式约定。KL 在 `p>0, q=0` 处给 `+inf`。Blackwell
//! 可行性由**极小的 Phase-I 单纯形**判定：判「是」交出核本身，判「否」交出可独立
//! 验证的 Farkas 分离向量；预算耗尽 ⇒ `needs_backend`，不猜可行也不猜不可行。

mod blackwell;
mod dpi;
mod fano;
mod lp;
mod types;

pub use blackwell::evaluate_blackwell;
pub use dpi::evaluate_dpi;
pub use fano::evaluate_fano;
pub use types::*;
