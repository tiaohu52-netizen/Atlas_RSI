//! 字段默认值函数：serde `default` 与手工 `Default` 实现共用。

use atlas_compute::Level;

use super::enums::{CapturePolicy, ObservationMode, ObservationPhase, PortKind, RecordProgress};

/// 默认端口种类：primary。
pub(crate) fn default_port_kind() -> PortKind {
    PortKind::Primary
}

/// 默认观测模式：observe（只读）。
///
/// 只在 [`super::node`] 的 serde `default` 里引用，故仅对该子模块可见。
pub(super) fn default_mode() -> ObservationMode {
    ObservationMode::Observe
}

/// 默认阶段：forward。
pub(crate) fn default_phase() -> ObservationPhase {
    ObservationPhase::Forward
}

/// 默认采集策略：stats_only。
pub(crate) fn default_capture() -> CapturePolicy {
    CapturePolicy::StatsOnly
}

/// 默认观测间隔：1（每拍都看）。
///
/// 只在 [`super::node`] 的 serde `default` 里引用，故仅对该子模块可见。
pub(super) fn default_every() -> u64 {
    1
}

/// 默认窗口长度：1。
///
/// 只在 [`super::node`] 的 serde `default` 里引用，故仅对该子模块可见。
pub(super) fn default_window() -> u64 {
    1
}

/// 默认记录推进状态：done（老产物没有 progress 字段，视为已到终态）。
pub(crate) fn default_progress() -> RecordProgress {
    RecordProgress::Done
}

/// 默认级别：unknown（来源未声明，不冒充 L1 / L2）。
pub(crate) fn default_level() -> Level {
    Level::Unknown
}
