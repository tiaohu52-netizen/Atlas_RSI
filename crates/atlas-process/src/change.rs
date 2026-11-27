//! Classification of coordinate, realization, and persistent function change.
//!

use crate::{ForkOutcome, PersistentOutcome};

/// Evidence supplied to a conservative change classifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChangeInput {
    /// A transport was actually validated for the declared domain.
    pub transport_validated: bool,
    /// Coordinates or raw parameter/state payloads differ.
    pub coordinate_difference: bool,
    /// Realization revision differs, independent of coordinate naming.
    pub realization_revision_changed: bool,
    /// Matched fresh-context response result, if measured.
    pub persistent: Option<PersistentOutcome>,
    /// Process response result, if measured. This is transient unless fresh probes persist.
    pub process: Option<ForkOutcome>,
}

/// Change classification. No single scalar is called "cognition" by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum ChangeClass {
    /// Coordinate difference under validated transport with no persistent function response.
    CoordinateOnly,
    /// Persistent function response under common fresh observations.
    PersistentFunctionChange,
    /// Response measured in the current run only.
    TransientProcessResponse,
    /// Realization changed but a function difference was not measured.
    RealizationChangeUndetermined,
    /// Evidence cannot distinguish coordinate and function change.
    Undetermined,
    /// No measured coordinate, realization, process or persistent change.
    NoMeasuredChange,
}

/// Result with explicit domain limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChangeClassification {
    /// Conservative classification.
    pub class: ChangeClass,
    /// Whether a learning cause is supported by this input (never by these observations alone).
    pub learning_cause_supported: bool,
}

/// Classify measured facts without turning change into learning causation.
pub fn classify_change(input: ChangeInput) -> ChangeClassification {
    let class = match input.persistent {
        Some(PersistentOutcome::MeasuredPersistentChange) => ChangeClass::PersistentFunctionChange,
        Some(PersistentOutcome::Error) | Some(PersistentOutcome::Undetermined) => ChangeClass::Undetermined,
        Some(PersistentOutcome::NoMeasuredPersistentChange) if input.transport_validated && input.coordinate_difference => ChangeClass::CoordinateOnly,
        Some(PersistentOutcome::NoMeasuredPersistentChange) if input.process == Some(ForkOutcome::MeasuredResponse) => ChangeClass::TransientProcessResponse,
        Some(PersistentOutcome::NoMeasuredPersistentChange) if input.realization_revision_changed => ChangeClass::RealizationChangeUndetermined,
        // 坐标变了、transport 又没验证：没有共同坐标系时，「没测到函数变化」不能
        // 归成「没有变化」——`NoMeasuredChange` 的自身定义就要求坐标也没有实测差异。
        Some(PersistentOutcome::NoMeasuredPersistentChange) if input.coordinate_difference => ChangeClass::Undetermined,
        Some(PersistentOutcome::NoMeasuredPersistentChange) => ChangeClass::NoMeasuredChange,
        None if input.process == Some(ForkOutcome::MeasuredResponse) => ChangeClass::TransientProcessResponse,
        None if input.realization_revision_changed => ChangeClass::RealizationChangeUndetermined,
        None => ChangeClass::Undetermined,
    };
    ChangeClassification { class, learning_cause_supported: false }
}
