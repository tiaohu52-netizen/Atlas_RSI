//! 可参与的虚构模型：可读声明、可编辑构造、独立真值与真实 BF16 表征证书。
//!
//! `substrate` 提供可控矩阵对象与三载体对照；`sim` 提供非线性前向、梯度、参数更新、
//! 激活协方差和 Gram 矩阵。构造器只能通过具名编辑轴改变对象，未知轴与未知口径具名拒绝。

mod capture;
mod challenge;
mod gate;
mod observation;
mod spec;

pub use capture::{
    capture_placebo_declaration, capture_placebo_effects, capture_placebo_violations,
    capture_virtual_model, CapturePlaceboEffect,
};
pub use challenge::{evaluate_challenge, virtual_metric, ChallengeProposal, ChallengeReceipt};
pub use gate::{
    locked_expected_effect, placebo_gate_violations, placebo_signal_state, CapturePlaceboDeclaration,
    PlaceboSignalState, PLACEBO_STATUS_MEASURED, PLACEBO_STATUS_NEEDS_BACKEND,
};
pub use observation::{
    observe_virtual_model, PlaceboReading, RepresentationCertificate, VirtualModelCertificate,
    VirtualModelObservation,
};
pub use spec::{
    PlaceboAxis, VirtualAxisKind, VirtualAxisSpec, VirtualEditProposal, VirtualModelSpec,
    METRIC_ACTIVATION_RANK, METRIC_CARRIER_SEPARATION, METRIC_FORMULA_ADVANTAGE,
    METRIC_FORMULA_COST, METRIC_FORMULA_EXACT, METRIC_TRAINING_LOSS_REDUCTION,
    ROLE_F1_SURROGATE, ROLE_F2_TRANSPARENT, ROLE_F3_CALIBRATION,
};

#[cfg(test)]
mod capture_tests;
#[cfg(test)]
mod placebo_tests;
#[cfg(test)]
mod tests;
