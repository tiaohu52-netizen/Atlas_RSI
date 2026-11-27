//! 冠军仪器的版本谱系：每次换代都写成仪器状态差与失效级联。
//!
//! RSI 的冠军不是一组「权重」，而是一台**测量仪器**（启用了哪些 Atlas 公式链、
//! 记住了哪些答案）。换代就是仪器面变化，因此直接接进既有的
//! [`crate::instrument`] 契约：
//!
//! - [`champion_state`] 把一台冠军仪器写成七面自述（五个摘要 + 两个版本）；
//! - [`champion_invalidation`] 对换代前后两份状态做失效级联，列出哪些工件
//!   （dev / sealed 读数、程序目录快照、任务种类登记）必须重验。
//!
//! 面 → 工件的依赖由本模块声明，失效核本身不硬编码任何 RSI 语义。

use serde_json::json;

use crate::instrument::{
    compute_instrument_state, instrument_delta, invalidate_instrument, ArtifactDependency,
    InstrumentFaces, InstrumentInvalidation, InstrumentState, InvalidationRequest,
    SCHEMA_INSTRUMENT_FACES,
};
use crate::rsi::env::RsiError;
use crate::rsi::tasks::{program_names, RsiInstrument, TASK_KINDS};

/// RSI 仪器面的核版本标识。
pub const RSI_KERNEL_VERSION: &str = "atlas-rsi/1";

/// 依赖公式面 / 规律面的 dev 读数工件。
pub const ARTIFACT_DEV_READING: &str = "instrument.dev_reading";
/// 依赖公式面 / 规律面的 sealed 读数工件。
pub const ARTIFACT_SEALED_READING: &str = "instrument.sealed_reading";
/// 只依赖候选目录的配额快照（换代时不需要重验）。
pub const ARTIFACT_PROGRAM_CATALOG: &str = "program.catalog_snapshot";
/// 只依赖任务种类登记的规则快照（换代时不需要重验）。
pub const ARTIFACT_TASK_KINDS: &str = "task.kind_registry";

/// 一台冠军仪器的七面自述。
///
/// - 目录面：Atlas 公式库枚举出的全部候选程序与任务种类（回路内不变）；
/// - 公式面：已启用的公式链（`enable_program` 会改这一面）；
/// - 规则面：被测量的任务种类；
/// - 规律面：记忆表（`memorize` 会改这一面）；
/// - 组合面：已启用公式链的组合；
/// - 核版本 / 构建版本。
pub fn champion_faces(instrument: &RsiInstrument) -> InstrumentFaces {
    InstrumentFaces {
        schema: SCHEMA_INSTRUMENT_FACES.into(),
        catalog: json!({
            "programs": program_names(),
            "task_kinds": TASK_KINDS,
        }),
        formulas: instrument.enabled.iter().cloned().collect(),
        rules: TASK_KINDS.iter().map(|kind| (*kind).to_string()).collect(),
        laws: instrument
            .memorized
            .iter()
            .map(|(id, truth)| format!("{id}={truth}"))
            .collect(),
        compositions: instrument.enabled.iter().cloned().collect(),
        kernel_version: RSI_KERNEL_VERSION.into(),
        code_version: env!("CARGO_PKG_VERSION").into(),
    }
}

/// 一台冠军仪器的七面状态。
pub fn champion_state(instrument: &RsiInstrument) -> InstrumentState {
    compute_instrument_state(&champion_faces(instrument))
}

/// RSI 声明的工件依赖：读数随仪器面失效，目录与规则快照不受换代影响。
pub fn champion_artifacts() -> Vec<ArtifactDependency> {
    let readings = vec![
        "formula_digest".into(),
        "law_registry_digest".into(),
        "composition_digest".into(),
    ];
    vec![
        ArtifactDependency {
            id: ARTIFACT_DEV_READING.into(),
            kind: "measurement".into(),
            requires: readings.clone(),
        },
        ArtifactDependency {
            id: ARTIFACT_SEALED_READING.into(),
            kind: "measurement".into(),
            requires: readings,
        },
        ArtifactDependency {
            id: ARTIFACT_PROGRAM_CATALOG.into(),
            kind: "snapshot".into(),
            requires: vec!["catalog_digest".into()],
        },
        ArtifactDependency {
            id: ARTIFACT_TASK_KINDS.into(),
            kind: "registry".into(),
            requires: vec!["rule_digest".into()],
        },
    ]
}

/// 换代前后的失效级联；仪器面未变时返回 `None`。
pub fn champion_invalidation(
    before: &RsiInstrument,
    after: &RsiInstrument,
    provenance: &str,
) -> Result<Option<InstrumentInvalidation>, RsiError> {
    let before_state = champion_state(before);
    let after_state = champion_state(after);
    if instrument_delta(&before_state, &after_state).is_empty() {
        return Ok(None);
    }
    let report = invalidate_instrument(InvalidationRequest {
        before: before_state,
        after: after_state,
        artifacts: champion_artifacts(),
        provenance: provenance.into(),
    })
    .map_err(|error| {
        RsiError::Invalid(format!(
            "仪器失效级联构建失败（{provenance}）：{}",
            error.reason()
        ))
    })?;
    Ok(Some(report))
}
