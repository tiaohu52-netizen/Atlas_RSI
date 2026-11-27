//! 中间层预测解码：logit lens、affine tuned lens、逐层收敛（X8 裁决接入）。
//!
//! X8 的对象是「冻结模型在声明内部站点上的自身预测分布」：对站点 `l` 读取隐藏状态
//! `h_l(x)` 与模型自身的 unembedding `W_U,b_U`，把 `h_l` 解到词表分布，并与最终层
//! 分布 `p_L` 比较。tuned lens 的仿射参数是**测量估计器**在校准集上拟合的，不是模型
//! 参数更新；校准/评估按样本隔离。
//!
//! # 零模型、零 payload
//!
//! 输入是**调用方注入**的隐藏状态、声明 unembedding、最终 logits、校准/评估划分与
//! 阈值。本模块不读 safetensors/GGUF payload，不加载任何模型，不执行前向，不训练或
//! 修改模型权重。缺这些 backend ⇒ [`LayerwisePredictionError::NeedsBackend`]。
//!
//! # 诚实边界
//!
//! lens 高一致**不等于**模型因果地使用了中间表示；低秩投影丢掉的方向**不能**由任何
//! 只读 `h_l` 的仿射 lens 恢复；`l = L` 的零 KL 只是定义恒等，不证明中间层可被同一
//! basis 正确读取。每个读数是 `(value, reference, uncertainty, provenance)` 四元组 +
//! 状态；无 final ⇒ [`Reference::Missing`]；无 CI ⇒ [`Uncertainty::Undetermined`]；
//! 无层满足阈值 ⇒ [`Status::Undetermined`]（不补 0、不补最后一层）。
//! synthetic-only 不升级为 `real_evidence`。
//!
//! 与 X3 `predictive.*`（最终输出分布的不确定度）、J8 `representation.compare`
//! （CKA/Procrustes 几何）、X1 `causal.*`（干预 effect）不混：本模块只拥有中间站点的
//! 预测解码与 lens 估计器。
mod arith;
mod eval;
mod types;

pub use arith::*;
pub use eval::*;
pub use types::*;
