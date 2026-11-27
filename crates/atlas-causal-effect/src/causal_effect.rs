//! 因果干预 / 机制测量（X1 裁决接入）。
//!
//! X1 的裁决是 `组件`：对象是「在结构干预（interchange / path patch）下，模型自身的
//! 读出反应能否被测量成带因果参照 + 不确定度 + provenance 的四元组效应读数，并进一步
//! 给出中介分解、抽象忠实度与电路忠实度」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明：L1 身份八元组、patch 声明、线性电路系数、控制参照与
//! 不确定度、效应三元组、抽象对齐读数、忠实度输入。本模块不读 safetensors/GGUF
//! payload，不加载任何模型，不执行前向/反向，不训练、不改权重。真实模型上的
//! interchange/path 干预前向 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! `TE = NDE + NIE` 只在**线性/无 exposure–mediator 交互**下严格成立；一般非线性
//! 存在交互余项。四元组 verdict 是**无阈值**的：零假设半宽来自控制测量
//! （[`Reference::Control`]），不是 Rust 常量。CI 含 0、参照缺失、交互容差缺失
//! ⇒ `undetermined`，不补 0、不发明参照。系数 `a/b/c`、`dx`、容差、seeds 全是**输入**，
//! 本模块不含模型/任务/head 名、层路径或显著性阈值常量。
mod algebra;
mod eval;
mod registry;
mod types;

pub use algebra::*;
pub use eval::*;
pub use registry::*;
pub use types::*;
