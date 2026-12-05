use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// C1：递归的第一步——是否真的有一轮让能力上升。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiC1 {
    /// 是否成立。
    pub established: bool,
    /// sealed 真正上升的轮数。
    pub rounds_with_gain: u32,
    /// 第一次上升发生在第几轮（0 = 没有）。
    pub first_round: u64,
}

/// C4：improver 换代是否产出更好的后继。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiC4 {
    /// 是否成立。
    pub established: bool,
    /// 上一代（随机）的 sealed 最好成绩。
    pub baseline_sealed: f64,
    /// 新一代（主链）的 sealed 最好成绩。
    pub main_sealed: f64,
    /// 差值。
    pub delta: f64,
}

/// C5：增益是否跨轮复合。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiC5 {
    /// 每一轮增益都严格为正。
    pub compounded: bool,
    /// 逐轮增益的线性斜率非负（不衰减）。
    pub non_decaying: bool,
    /// 逐轮增益（回滚轮为 0）。
    pub gains: Vec<f64>,
    /// 增益对轮次的线性斜率。
    pub slope: f64,
}
