//! E11 接线：merge.analyze 产物里取哪条 delta 张量做谱的显式选择声明。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// `atlas.merge_spectrum_select/1`：task id + 张量 key + 谱口径参数（全部显式声明）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MergeSpectrumSelect {
    /// 契约标识。
    pub schema: String,
    /// merge.analyze 里的 task id（`TaskVector.id`）。
    pub task_id: String,
    /// 该 task 的张量 key（`TensorMap` 键，即参数名）。
    pub tensor_key: String,
    /// 数值秩的相对容差（谱口径参数，调用方声明）。
    pub relative_tolerance: f64,
    /// 平滑熵估计的概率下限（谱口径参数）。
    pub entropy_floor: f64,
    /// top-k 能量计数（谱读数参数）。
    pub top_k: usize,
}

