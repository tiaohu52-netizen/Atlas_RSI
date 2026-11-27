//! 计划生成 / 校验的错误类型。

/// 计划生成 / 校验的错误。
///
/// 每一条都**明确报错、不静默跳过**（SELFMEASURE §6 的负例纪律）。
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    /// 声明版本不对。
    #[error("声明 schema 不是 `{expected}`，而是 `{actual}`")]
    UnsupportedSchema {
        /// 期望的版本。
        expected: &'static str,
        /// 实际的版本。
        actual: String,
    },
    /// 通路 id 重复。
    #[error("通路 id 重复：`{id}`")]
    DuplicatePathwayId {
        /// 重复的 id。
        id: String,
    },
    /// 同一个量、同一条通路，出现两条不同口径。
    #[error("同一量同一通路有两条口径：quantity=`{quantity}` path=`{path}`")]
    ConflictingObservable {
        /// 量的名字。
        quantity: String,
        /// 通路模式。
        path: String,
    },
    /// 通路模式写坏了。
    #[error("通路模式无法解析：`{pattern}`（{reason}）")]
    InvalidPathPattern {
        /// 原始写法。
        pattern: String,
        /// 为什么认不出来。
        reason: String,
    },
    /// 依赖的前置量不在声明里。
    #[error("量 `{quantity}` 依赖的前置量 `{dependency}` 不在声明里")]
    UnknownDependency {
        /// 依赖方的量。
        quantity: String,
        /// 找不到的前置量。
        dependency: String,
    },
    /// 依赖成环。
    #[error("依赖成环：{cycle}")]
    DependencyCycle {
        /// 环上的量（首尾同一个量）。
        cycle: String,
    },
    /// 计划项指不回声明里的通路。
    #[error("计划项 {index} 指不回声明：通路 `{pathway}` 不在声明里")]
    UngroundedPathway {
        /// 计划项下标。
        index: usize,
        /// 指不到的通路 id。
        pathway: String,
    },
    /// 计划项指不回声明里的可观测量。
    #[error("计划项 {index} 指不回声明：量 `{quantity}`（path=`{path}`）不在声明里")]
    UngroundedQuantity {
        /// 计划项下标。
        index: usize,
        /// 指不到的量。
        quantity: String,
        /// 指不到的通路模式。
        path: String,
    },
    /// JSON 编解码错误。
    #[error("JSON 错误：{0}")]
    Json(#[from] serde_json::Error),
}

/// 本 crate 的统一返回类型。
///
/// 错误类型给默认值，这样 `Result<T>` 与 `Result<T, E>` 两种写法都能用
/// （否则这个别名会遮蔽 `std::result::Result`，两参写法直接编译不过）。
pub type Result<T, E = PlanError> = std::result::Result<T, E>;
