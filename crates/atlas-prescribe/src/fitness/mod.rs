//! 训练后适配度：`atlas.fitness_test/1` → `atlas.fitness/1`。
//!
//! 与 `verdict` 不同：verdict 在训练前看投影场，回答「这个算子能不能碰到」；
//! 这里在训练后看 holdout，回答「碰到了以后到底有没有变好、碰坏了什么」。
//! 入口是 `atlas prescribe fitness`，判定只读，不训练模型。

pub mod hidden;
pub mod judge;
pub mod measure;
pub mod null;
pub mod null_band;
pub mod types;

pub use judge::{evaluate, pareto, rank};
pub use measure::{
    resolvable_arms, resolve_arm, ArmMeasurement, FieldMetrics, FitnessMeasurement, SliceEval,
};
pub use null_band::{
    aggregate, NullArmMeta, NullBandRequest, NullBandRun, SCHEMA_NULL_BAND_REQUEST,
};
pub use types::{
    Budget, Damage, Fitness, FitnessAssumptions, FitnessCoverage, FitnessSlice, FitnessStatus,
    FitnessThresholds, GateCheck, GateStatus, Generalization, HiddenDrift, HiddenReference,
    Interaction, NullBand, NullBandArtifact, NullProtocol, NullSample, OverallEffect, SliceDamage,
    SparseSupport, SCHEMA_FITNESS, SCHEMA_FITNESS_TEST, SCHEMA_FITNESS_THRESHOLDS,
    SCHEMA_NULL_BAND,
};
