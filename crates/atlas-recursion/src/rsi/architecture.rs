//! 真实架构 + 虚构参数：取拓扑、填种植权重、构造真值、研究架构结构。
//!
//! 宗旨（2026-11-16 用户裁定）：在 Atlas 工程意义上虚构模型优于真实模型——真值由构造
//! 独立给出，跟被测仪器无关。所以从真实模型只取**架构拓扑**（KB 级 config，不取权重、
//! 不取 embedding），在真实拓扑里填**虚构种植参数**：
//!
//! - 架构结构读数（参数计数、GQA 压缩比、MoE 激活比、SwiGLU FFN 维、RoPE 基）由拓扑
//!   整数闭式精确算出——这是「研究真实架构」的能力，零加载、有独立真值；
//! - 权重按行幅度结构种植，`mean_abs` 真值由构造给出（独立参照，非循环）；
//! - **loss 大小无关**：Atlas 测结构非性能，loss 10000 与 loss 1 的测量价值相同。
//!
//! 拓扑真实证书界定有效声明：拓扑来自真实 config（`real_axes`），权重值是虚构的
//! （`fictional_axes`）；有效声明 = 架构结构 + 权重级构造真值；排除行为 / 性能 /
//! 全模型前向激活声明。证书模式是「拓扑真实」，区别于「权重真实」「行为真实」。
//!
//! 报告内嵌请求，[`topology_real_violations`] 重跑并逐字段比对。本模块不加载模型、
//! 不执行前向；激活级独立 oracle 仍属外部 Python 生产者（`model_foundry.py`）。

mod contract;
mod params;
mod planting;
mod readouts;
mod report;
mod topology_import;
mod topology_meta;
mod weight_structure;

pub use contract::*;
pub use params::*;
// plant_row_magnitude was a pub(crate) item of the architecture module; the split
// keeps that crate-visible path. Its only consumer is this module's tests
// submodule (reached through a glob import), which the lint cannot see.
#[allow(unused_imports)]
pub(crate) use planting::plant_row_magnitude;
pub use readouts::*;
pub use report::*;
pub use topology_import::*;
pub use topology_meta::*;
pub use weight_structure::*;

#[cfg(test)]
mod tests;
