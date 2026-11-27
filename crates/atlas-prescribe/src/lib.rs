//! atlas-prescribe —— Atlas 训练处的下游 proposal 层（非训练侧，纯 Rust）。
//!
//! 输出 `atlas.training_plan/1` 带 `authority = {proposer, requires}`：推荐只是
//! 提案，Atlas 不执行、不替用户决定；落地由用户 / 外部执行器裁定。
//!
//! 训练处方需要先回答几个问题：token 分布有多集中、留出集里有多少 token
//! 是训练集从未见过的、n-gram 重复率多高、零训练的 n-gram 模型能压到多少
//! cross-entropy。这些量只依赖 token id，放在 Rust 里算既保证可复现，
//! 也避免把整段语料搬进 Python 对象；Python 侧只负责分词并写出二进制流。
//!
//! 模块划分：`stream` 读写 token 流，`stats` 提供无第三方依赖的统计工具，
//! `ngram` 实现 stupid backoff 与覆盖/重复率，`profile` 组装最终 JSON 画像；
//! `probe` 定义模型侧测量契约，`gates` 执行五闸门，`plan` 定义处方输出，
//! `calibrate` 用已有实验矩阵校准先验，`verdict` 把投影场转成判定，
//! `projection` 在预算约束下求解算子集合覆盖，`fusion` 从两份投影场与 CKA 推导联合模型的接桥位置，
//! `coupling` 从一次联合骨架测量解出「大塔 tap → 小塔层」的最优线性连接算子，`variance` 做跨 A 的 between/within 方差分解，`schema` 从类型导出 JSON Schema。
//!
//! 依赖纪律：serde / serde_json / schemars / thiserror / sha2 / hex，不碰 torch。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod audit;
pub mod activation;
pub mod calibrate;
pub mod coupling;
pub mod cooperative_edit;
pub mod fitness;
pub mod fusion;
pub mod gates;
pub mod ideal;
pub mod ideal_traj;
pub mod merge;
pub mod ngram;
pub mod plan;
pub mod probe;
pub mod profile;
pub mod projection;
pub mod schema;
pub mod stats;
pub mod stream;
pub mod variance;
pub mod verdict;

/// 默认 n-gram 阶数，用于零训练 cross-entropy 上限。
pub const DEFAULT_NGRAM_ORDER: usize = 4;

/// stupid backoff 的折扣系数：每回退一阶，概率乘一次该值。
pub const BACKOFF_DISCOUNT: f64 = 0.4;

/// unigram 回退时的加性平滑系数。
pub const ADD_SMOOTHING: f64 = 0.1;

pub use ngram::{
    build_model, coverage, evaluate, self_repeat, NgramEval, NgramModel, SCHEMA_NGRAM_EVALUATION,
};
pub use profile::{
    build_profile, CorpusProfile, ProfileError, ProfileInput, SCHEMA_CORPUS_PROFILE,
};
pub use stream::{read_token_stream, StreamError, TokenStream, STREAM_MAGIC};
