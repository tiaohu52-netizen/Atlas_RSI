//! 自主多因子 RSI 引擎：把五条真实 Atlas 信号（虚构模型轴、涌现残差/标度、
//! 存储压缩、拓扑 BF16 梯度结构、标本理论裁决）汇成候选探针池，并按
//! 信息增益 / 债务杠杆 / 代理伤害惩罚做确定性选择，最后合成自适应挑战。
//!
//! 本模块只读既有组件、不发明读数：
//!
//! - 探针分成两种显式角色：`challenge_carrier`（虚构模型声明的四个轴，负责出题）
//!   与 `context`（组件测量，负责研究动作与信号）。两者不混排，载体必须带
//!   `layout_key` 与非空 `edits`，上下文必须为空 `edits`。
//! - 每个虚拟模型载体都通过 [`VirtualModelSpec::apply`] 构造一个**真正改变声明**的
//!   编辑，再分别物化基线与编辑后的模型，用 [`observe_virtual_model`] 与
//!   [`virtual_metric`] 得到两个实测读数；当前声明值不会被当成“编辑”回填。
//! - 信息增益只承认同一对象、同一 held-out 量上的竞争假设：至少两个有限封存读数
//!   且 `hypothesis` 互不相同才计算归一化分歧；跨对象比较与定义性统计之差记 0。
//! - 债务杠杆按真实 [`CapabilityProposal`] 的生产者—消费者方向计算：探针产出的
//!   `produced_schemas` 命中提案的 `missing_inputs`，或提案产出探针的
//!   `prerequisite_schemas`，都算“满足前置”，并除以正有限观测成本。
//! - 代理盲点同时检查“代理涨而封存不涨”的方向性增量与
//!   `argmax_proxy != argmax_sealed`，证据留在审计轨迹里。
//! - 缺失数据（无后端、无 representation、报告缺字段）以 `None` 加具名状态保留，
//!   不塌缩成 0；挑战阈值只从被选中载体自己的实测基线/响应派生，证据不足时
//!   直接拒绝伪造基线。

use std::collections::{BTreeMap, BTreeSet};

use atlas_foundry::{Architecture, BlockSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::rsi::debt::{DebtLedger, STATUS_OPEN};
use crate::rsi::emergence::{
    run_emergence, EmergenceFamily, EmergenceRequest, SCHEMA_EMERGENCE_REPORT,
    SCHEMA_EMERGENCE_REQUEST,
};
use crate::rsi::env::RsiError;
use crate::rsi::proposals::{CapabilityProposal, RsiProposals};
use crate::rsi::specimen_lab::median::{MedianCase, MedianRule};
use crate::rsi::specimen_lab::surface::{Answer, Split};
use crate::rsi::specimen_lab::{
    run as run_specimen_lab, ArenaConfig, LabRequest, Sample, Specimen, SCHEMA_SPECIMEN_LAB_REPORT,
    SCHEMA_SPECIMEN_LAB_REQUEST,
};
use crate::rsi::specimen_round::Policy;
use crate::rsi::storage::{
    run_storage, BaseCodec, CompressionPlan, ResidualCodec, StorageRequest, StorageTensor,
    SCHEMA_STORAGE_REPORT, SCHEMA_STORAGE_REQUEST,
};
use crate::rsi::substrate::{FAMILY_BLOCK, FAMILY_DENSE, MEDIAN_LOWER, MEDIAN_UPPER};
use crate::rsi::topology_train::{run_topology_train, TopologyTrainRequest, SCHEMA_TOPOLOGY_TRAIN};
use crate::rsi::virtual_model::{
    observe_virtual_model, virtual_metric, ChallengeProposal, VirtualModelObservation,
    VirtualModelSpec, METRIC_ACTIVATION_RANK, METRIC_CARRIER_SEPARATION, METRIC_FORMULA_ADVANTAGE,
    METRIC_FORMULA_COST, METRIC_FORMULA_EXACT, METRIC_TRAINING_LOSS_REDUCTION, ROLE_F3_CALIBRATION,
};

mod blind_spot;
mod calibration;
mod carrier_probe;
mod challenge;
mod debt_leverage;
mod information_gain;
mod probe_pool;
mod protocol;
mod selection;
mod signals;
mod specimen_arbitration;
mod types;

pub use probe_pool::gather_factor_probes;
pub use protocol::{
    BLIND_DETECTED, BLIND_INSUFFICIENT, BLIND_NONE, FACTOR_DOMAINS, HYPOTHESIS_NULL_NO_EFFECT,
    INTERVENTION_BACKEND_REQUIRED, INTERVENTION_COMPONENT_MEASUREMENT,
    INTERVENTION_DECLARATION_EDIT, ROLE_CHALLENGE_CARRIER, ROLE_CONTEXT,
    STATUS_BACKEND_REQUIRED, STATUS_INVALID, STATUS_MEASURED, STATUS_UNDETERMINED,
    VARIANT_HYPOTHESIS, VARIANT_MEASUREMENT,
};
pub use selection::select_research_round;
pub use types::{
    FactorAuditRecord, FactorPoolSummary, FactorProbe, OutcomeReading, ResearchSelection,
    SignalReading,
};

use blind_spot::blind_spot_analysis;
use calibration::extract_calibration_hints;
use carrier_probe::{backend_required_probe, build_virtual_probe};
use challenge::{carrier_challengeable, derive_challenge};
use debt_leverage::debt_leverage;
use information_gain::{information_gain, policy_mass};
use protocol::{
    is_direction_up, normalize_comparator, CARRIER_METRICS, PRODUCED_SCHEMA_WHITELIST, ROLES,
    SPECIMEN_COMPETING_THEORIES, SPLITS,
};
use signals::{absent_signal, insert_outcome_signals, measured_signal, option_signal};
use specimen_arbitration::arbitration_error;

#[cfg(test)]
mod tests;
