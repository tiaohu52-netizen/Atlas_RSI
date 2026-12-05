//! 因子协议的具名词表：实测状态、干预种类、探针角色、变体种类、盲点状态、信号域、
//! 读数划分与比较符，以及配套白名单。
//!
//! 比较符与白名单的唯一实现都在这里；其它子模块只从本文件取词表，不复制第二份。

use super::*;

/// 实测状态：该变体有真实有限读数。
pub const STATUS_MEASURED: &str = "measured";
/// 实测状态：需要先接入后端 / 声明表示才能测量。
pub const STATUS_BACKEND_REQUIRED: &str = "backend_required";
/// 实测状态：组件无法识别或报告缺字段，不能伪造数值。
pub const STATUS_UNDETERMINED: &str = "undetermined";
/// 实测状态：输入违反有限性或结构约束。
pub const STATUS_INVALID: &str = "invalid";

/// 干预种类：对虚构模型声明的具名编辑。
pub const INTERVENTION_DECLARATION_EDIT: &str = "declaration_edit";
/// 干预种类：对具体组件运行请求的实测干预。
pub const INTERVENTION_COMPONENT_MEASUREMENT: &str = "component_measurement";
/// 干预种类：当前声明下没有可测量通道，必须补后端 / 表示。
pub const INTERVENTION_BACKEND_REQUIRED: &str = "backend_required";

/// 探针角色：负责出题的挑战载体（虚构模型声明编辑）。
pub const ROLE_CHALLENGE_CARRIER: &str = "challenge_carrier";
/// 探针角色：只提供研究动作与上下文信号的组件测量。
pub const ROLE_CONTEXT: &str = "context";

/// 变体种类：同对象、同一 held-out 量上的竞争假设。
pub const VARIANT_HYPOTHESIS: &str = "hypothesis";
/// 变体种类：不构成竞争假设的测量读数（跨对象或定义性统计）。
pub const VARIANT_MEASUREMENT: &str = "measurement";

/// 载体基线变体的零假设标识：编辑对该指标没有影响。
pub const HYPOTHESIS_NULL_NO_EFFECT: &str = "null_no_effect";

/// 已注册的载体指标白名单（[`virtual_metric`] 能重算的名称）。
pub(super) const CARRIER_METRICS: [&str; 6] = [
    METRIC_FORMULA_EXACT,
    METRIC_CARRIER_SEPARATION,
    METRIC_FORMULA_ADVANTAGE,
    METRIC_FORMULA_COST,
    METRIC_TRAINING_LOSS_REDUCTION,
    METRIC_ACTIVATION_RANK,
];

/// 允许出现在 `produced_schemas` 的模块导出契约 id。
pub(super) const PRODUCED_SCHEMA_WHITELIST: [&str; 4] = [
    SCHEMA_EMERGENCE_REPORT,
    SCHEMA_STORAGE_REPORT,
    SCHEMA_SPECIMEN_LAB_REPORT,
    SCHEMA_TOPOLOGY_TRAIN,
];

/// 已注册角色白名单。
pub(super) const ROLES: [&str; 2] = [ROLE_CHALLENGE_CARRIER, ROLE_CONTEXT];

/// 标本实验室中同一 target 上竞争的两个已注册理论。
pub(super) const SPECIMEN_COMPETING_THEORIES: [&str; 2] = ["median_upper", "spectral_mean"];

/// 盲点状态：没有错配证据。
pub const BLIND_NONE: &str = "none";
/// 盲点状态：检测到代理与封存 / 目标读数错配。
pub const BLIND_DETECTED: &str = "detected";
/// 盲点状态：缺少成对的代理 / 封存读数，不能判定。
pub const BLIND_INSUFFICIENT: &str = "insufficient_evidence";

/// 允许的五个真实 Atlas 信号域。
pub const FACTOR_DOMAINS: [&str; 5] = [
    "virtual_model",
    "emergence",
    "storage",
    "topology_train",
    "specimen_lab",
];

/// 允许的读数划分标签。
pub(super) const SPLITS: [&str; 4] = ["sealed", "dev", "train", "unavailable"];
pub(super) fn normalize_comparator(comparator: &str) -> Result<String, RsiError> {
    match comparator {
        "gt" | "ge" | "lt" | "le" => Ok(comparator.to_string()),
        other => Err(RsiError::Invalid(format!("未知比较符 `{other}`"))),
    }
}
pub(super) fn is_direction_up(comparator: &str) -> bool {
    matches!(comparator, "gt" | "ge")
}
