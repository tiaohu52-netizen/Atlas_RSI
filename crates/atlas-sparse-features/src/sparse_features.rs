//! 稀疏特征字典的纯算术（X9 `atlas.sparse_features/1`）。
//!
//! 对象是**声明的**激活矩阵 `H ∈ R^{n×d}` 与一个声明的稀疏字典
//! （encoder/decoder）：`f = max(0, W_e h + b_e)`（code，非负稀疏），
//! `ĥ = W_d f + b_d`（reconstruction）。本模块**不训练 SAE、不加载模型、不执行前向**，
//! 只消费调用方注入的激活、字典、码与读出做纯算术。
//!
//! # 零模型、零 payload
//!
//! 输入是**调用方注入**的矩阵与向量。本模块不读 safetensors/GGUF payload，不加载任何
//! 模型，不执行前向/反向，不训练或更新 SAE。缺激活 / 字典 / 读出 / planted 真值 ⇒
//! `needs_backend`（结构缺失）或读数内的 `undetermined` / `incomparable`（证据不可比）。
//!
//! # 诚实边界
//!
//! - 高 R² / 低 L0 **不等于**特征识别；重建成功不证明功能语义；
//! - 尺度 / 置换 / 字典内部旋转不可识别；余弦匹配只比较方向，不恢复尺度；
//! - 相干字典的精确重建**不唯一**：更稀疏的解不保证恢复 planted 原子；
//! - [`feature_effect`] 只是**声明线性读出**下的 code 编辑算术，不是模型因果；
//!   真实因果核验归 X1 的 do-witness 边；
//! - `synthetic-only` 不升级为 `real_evidence`。
mod arith;
mod eval;
mod types;

pub use arith::{
    atom_matches, coherence, dead_feature_count, decode, dictionary_status, encode, feature_effect,
    identify_status, mean_l0, reconstruction_r2,
};
pub use eval::*;
pub use types::*;
