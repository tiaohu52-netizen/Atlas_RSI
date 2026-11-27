//! Declarative capture taps and interventions, without execution authority.
//!
//! A [`CaptureDeclaration`] is written before an external execution and
//! resolved by the executor afterwards. Nothing in this module starts a
//! forward pass, loads a model, retains tensor bytes, or applies an
//! intervention. The types carry addresses, expectations and observed results;
//! execution stays with the backend that already owns it.
//!
//! Two design ideas are borrowed without their code: declarations are lazy and
//! can be checked before anything runs (nnsight-style `trace`), and
//! interventions are serializable, composable objects (pyvene-style dicts).
//! Composition here is explicit: [`InterventionSpec::order`] plus an optional
//! [`InterventionSpec::parallel_group`]; the operation [`InterventionSpec::kind`]
//! stays an open string because the executor, not Atlas, decides what it means.
//!
//! Two violation checks sit at different ends of a capture:
//! [`declaration_violations`] only reads the declaration (it is checkable before
//! anything runs), while [`alignment_violations`] compares declaration against
//! observed results. Keeping them separate is what lets a plan be validated
//! first and reconciled later without either check implying the other.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Capture-tap declaration artifact id.
pub const SCHEMA_CAPTURE_TAPS: &str = "atlas.capture.taps/1";
/// Capture result artifact id used by the schema adapter.
pub const SCHEMA_CAPTURE_RESULT: &str = "atlas.capture.result/1";

const OBSERVED: &str = "observed";
const RESULT_STATUSES: [&str; 4] = [OBSERVED, "needs_backend", "error", "missing"];

/// Identity of the execution a declaration is bound to.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CaptureRunRef {
    /// Immutable realization identity.
    pub realization: String,
    /// Digest of the observation context. Both fields are required when present.
    pub context_digest: String,
}

/// A capture plan, declared before execution and checked without running it.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CaptureDeclaration {
    /// Schema id; must equal [`SCHEMA_CAPTURE_TAPS`].
    pub schema: String,
    /// Execution identity, when the declaration is bound to one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_ref: Option<CaptureRunRef>,
    /// Addressed tensor taps. The executor must not add or drop entries silently.
    pub taps: Vec<TapSpec>,
    /// Interventions composed by explicit order and optional parallel group.
    #[serde(default)]
    pub interventions: Vec<InterventionSpec>,
    /// Hardware counters bound to the same execution; never activation values.
    #[serde(default)]
    pub hardware: Vec<HardwareTap>,
}

/// One addressed tensor tap.
///
/// 地址用 `tensor` + 可选 `frame` + 显式 `selectors`：`selectors` 为空即 「整张量」，本模块一律拒绝。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TapSpec {
    /// Stable tap id, unique within the declaration.
    pub id: String,
    /// Tensor address (never a value).
    pub tensor: String,
    /// Coordinate frame of the tensor address, when the executor can state one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// Explicit axis selectors; at least one is required.
    pub selectors: Vec<TapSelector>,
    /// Execution point the tap is bound to.
    pub when: TapWhen,
    /// How much payload may be retained.
    pub payload: TapPayload,
    /// Summary statistics the executor must compute on device.
    #[serde(default)]
    pub summary: Vec<String>,
    /// Open per-tap metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// One axis selector: an axis name plus an explicit index or range.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TapSelector {
    /// Axis name in the tensor's declared frame.
    pub axis: String,
    /// Index or inclusive range on that axis.
    pub index: TapIndex,
}

/// Index or inclusive range. `All` is deliberately not expressible.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TapIndex {
    /// One position (negative indices count from the end).
    At(i64),
    /// Inclusive `start..=end` range.
    Range {
        /// First index.
        start: i64,
        /// Last index, inclusive.
        end: i64,
    },
}

/// Execution point a tap is bound to.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TapWhen {
    /// Event id this tap is attached to.
    pub event: String,
    /// Phase within that event.
    pub phase: TapPhase,
}

/// Phase of an event a tap observes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TapPhase {
    /// Before any intervention is applied.
    Before,
    /// After the declared intervention was applied.
    AfterIntervention,
}

/// Declared payload budget.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TapPayload {
    /// What the executor is allowed to retain.
    pub mode: PayloadMode,
    /// Byte budget for retained payloads; zero only for `summary`.
    pub max_bytes: u64,
}

/// Payload retention mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PayloadMode {
    /// Only summary statistics are returned.
    Summary,
    /// An addressed slice is retained.
    Slice,
    /// The addressed tensor is retained in full.
    Full,
}

/// One serializable intervention, composed by explicit order.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct InterventionSpec {
    /// Stable intervention id.
    pub id: String,
    /// Open operation name (`zero`, `replace`, `scale`, ...).
    pub kind: String,
    /// Tap id this intervention applies to.
    pub target: String,
    /// Explicit application order; lower runs first.
    pub order: u32,
    /// Interventions sharing a group are applied together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_group: Option<String>,
    /// Open parameters for the executor; Atlas never interprets them.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// One hardware counter bound to the same execution.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct HardwareTap {
    /// Open counter name (`device.kernel_time_us`, ...).
    pub counter: String,
    /// What the counter is scoped to (`run`, `op:<node>`, ...).
    pub scope: String,
    /// Device identity; cross-device comparison needs it.
    pub device: String,
    /// Aggregation across repetitions (`sum`, `max`, ...).
    pub aggregation: String,
}

/// One resolved tap result.
///
/// `status` 保持字符串并在此处按封闭集合校验， 因为结果由外部执行器写出，未知状态不能被静默接受。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TapResult {
    /// Schema id; must equal [`SCHEMA_CAPTURE_RESULT`].
    pub schema: String,
    /// Declared tap id this result belongs to.
    pub tap: String,
    /// One of [`RESULT_STATUSES`].
    pub status: String,
    /// Tensor dtype as reported by the executor.
    #[serde(default)]
    pub dtype: String,
    /// Tensor shape as reported by the executor.
    #[serde(default)]
    pub shape: Vec<u64>,
    /// Digest of the retained payload bytes, when one was retained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// What was actually retained, and why.
    pub payload: ResultPayload,
    /// Device-side summary statistics.
    #[serde(default)]
    pub summary: BTreeMap<String, f64>,
    /// Frame of the observed tensor, when the executor can state one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// Execution sequence within the run.
    pub sequence: u64,
    /// Executor metadata (applied intervention ids, phase, ...).
    #[serde(default)]
    pub meta: BTreeMap<String, Value>,
}

/// What a result actually retained.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ResultPayload {
    /// Retention mode actually used.
    pub mode: PayloadMode,
    /// Why the payload was downgraded or not retained; required for `summary`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Check a declaration before anything runs.
///
/// 返回字符串而不是 `ValidationIssue`，因为采集声明不是过程批次的一部分。
pub fn declaration_violations(declaration: &CaptureDeclaration) -> Vec<String> {
    let mut out = Vec::new();
    if declaration.schema != SCHEMA_CAPTURE_TAPS {
        violation(&mut out, "/schema", format!("expected {SCHEMA_CAPTURE_TAPS}"));
    }
    if let Some(run_ref) = &declaration.run_ref {
        if run_ref.realization.trim().is_empty() || run_ref.context_digest.trim().is_empty() {
            violation(&mut out, "/run_ref", "realization and context_digest must both be stated");
        }
    }
    if declaration.taps.is_empty() && declaration.hardware.is_empty() {
        violation(&mut out, "/taps", "a declaration must address at least one tap or hardware counter");
    }
    let mut ids = BTreeSet::new();
    for (index, tap) in declaration.taps.iter().enumerate() {
        let at = format!("/taps/{index}");
        if tap.id.trim().is_empty() || tap.tensor.trim().is_empty() {
            violation(&mut out, &at, "tap id and tensor address must be stated");
        } else if !ids.insert(tap.id.trim()) {
            violation(&mut out, &format!("{at}/id"), format!("tap id `{}` is declared twice", tap.id));
        }
        if tap.selectors.is_empty() {
            violation(&mut out, &format!("{at}/selectors"), "selectors are required; a whole-tensor tap is not expressible");
        }
        for (selector_index, selector) in tap.selectors.iter().enumerate() {
            if selector.axis.trim().is_empty() {
                violation(&mut out, &format!("{at}/selectors/{selector_index}/axis"), "selector axis is empty");
            }
            if let TapIndex::Range { start, end } = &selector.index {
                if end < start {
                    violation(&mut out, &format!("{at}/selectors/{selector_index}/index"), "range end is before its start");
                }
            }
        }
        if tap.when.event.trim().is_empty() {
            violation(&mut out, &format!("{at}/when/event"), "tap must be bound to an event id");
        }
        match tap.payload.mode {
            PayloadMode::Summary if tap.payload.max_bytes != 0 => {
                violation(&mut out, &format!("{at}/payload/max_bytes"), "summary mode must declare max_bytes=0");
            }
            PayloadMode::Summary => {}
            _ if tap.payload.max_bytes == 0 => {
                violation(&mut out, &format!("{at}/payload/max_bytes"), "retaining a slice or full tensor needs a positive byte budget");
            }
            _ => {}
        }
        let mut names = BTreeSet::new();
        for (name_index, name) in tap.summary.iter().enumerate() {
            if name.trim().is_empty() {
                violation(&mut out, &format!("{at}/summary/{name_index}"), "summary statistic name is empty");
            } else if !names.insert(name.trim()) {
                violation(&mut out, &format!("{at}/summary/{name_index}"), format!("summary statistic `{name}` is declared twice"));
            }
        }
    }
    let mut orders = BTreeSet::new();
    for (index, intervention) in declaration.interventions.iter().enumerate() {
        let at = format!("/interventions/{index}");
        if intervention.id.trim().is_empty() || intervention.kind.trim().is_empty() || intervention.target.trim().is_empty() {
            violation(&mut out, &at, "intervention id, kind and target must be stated");
        }
        if !ids.contains(intervention.target.trim()) {
            violation(&mut out, &format!("{at}/target"), format!("intervention targets `{}`, which is not a declared tap", intervention.target));
        }
        if !orders.insert(intervention.order) {
            violation(&mut out, &format!("{at}/order"), format!("order {} is declared twice; composition would be ambiguous", intervention.order));
        }
        if intervention.parallel_group.as_deref().is_some_and(|group| group.trim().is_empty()) {
            violation(&mut out, &format!("{at}/parallel_group"), "parallel_group is blank; drop it or name the group");
        }
    }
    let mut counters = BTreeSet::new();
    for (index, tap) in declaration.hardware.iter().enumerate() {
        let at = format!("/hardware/{index}");
        if tap.counter.trim().is_empty() || tap.scope.trim().is_empty() || tap.device.trim().is_empty() || tap.aggregation.trim().is_empty() {
            violation(&mut out, &at, "counter, scope, device and aggregation must all be stated");
        } else if !counters.insert((tap.counter.trim(), tap.scope.trim(), tap.device.trim())) {
            violation(&mut out, &format!("{at}/counter"), format!("counter `{}` is declared twice for the same scope/device", tap.counter));
        }
    }
    out
}

/// Check one result against the declared payload contract.
///
pub fn result_violations(result: &TapResult) -> Vec<String> {
    let mut out = Vec::new();
    if result.schema != SCHEMA_CAPTURE_RESULT {
        violation(&mut out, "/schema", format!("expected {SCHEMA_CAPTURE_RESULT}"));
    }
    if result.tap.trim().is_empty() {
        violation(&mut out, "/tap", "result must name its declared tap");
    }
    if !RESULT_STATUSES.contains(&result.status.as_str()) {
        violation(&mut out, "/status", format!("`{}` is not one of {:?}", result.status, RESULT_STATUSES));
    }
    if result.status != OBSERVED {
        if !result.summary.is_empty() || result.digest.is_some() {
            violation(&mut out, "/summary", "a non-observed tap must not carry a summary or payload digest");
        }
        return out;
    }
    if result.dtype.trim().is_empty() || result.shape.is_empty() {
        violation(&mut out, "/dtype", "an observed tap must state dtype and shape");
    }
    if result.summary.is_empty() && result.digest.is_none() {
        violation(&mut out, "/summary", "an observed tap must return a summary or a retained payload");
    }
    match result.payload.mode {
        PayloadMode::Summary => {
            if result.digest.is_some() {
                violation(&mut out, "/digest", "summary mode retains no payload; a digest would be unverifiable");
            }
            if result.payload.reason.as_deref().map_or(true, |reason| reason.trim().is_empty()) {
                violation(&mut out, "/payload/reason", format!("{} mode must state why the payload was not retained", mode_name(result.payload.mode)));
            }
        }
        _ => {
            if result.digest.as_deref().map_or(true, |digest| digest.trim().is_empty()) {
                violation(&mut out, "/digest", format!("a retained {} payload needs its content digest", mode_name(result.payload.mode)));
            }
        }
    }
    // nonfinite_count > 0 时 min/max 不能声称有限范围：两者互相矛盾。
    if let Some(count) = result.summary.get("nonfinite_count") {
        if *count > 0.0 && (result.summary.contains_key("min") || result.summary.contains_key("max")) {
            violation(&mut out, "/summary", "nonfinite_count>0 contradicts a finite min/max range");
        }
    }
    out
}

/// Cross-check a declaration against the results the executor returned.
///
pub fn alignment_violations(declaration: &CaptureDeclaration, results: &[TapResult]) -> Vec<String> {
    let mut out = declaration_violations(declaration);
    let declared: BTreeMap<&str, &TapSpec> = declaration.taps.iter().map(|tap| (tap.id.as_str(), tap)).collect();
    let mut seen = BTreeSet::new();
    for (index, result) in results.iter().enumerate() {
        let at = format!("/results/{index}");
        if !seen.insert(result.tap.as_str()) {
            violation(&mut out, &at, format!("tap `{}` has more than one result", result.tap));
        }
        match declared.get(result.tap.as_str()) {
            Some(tap) => {
                if tap.payload.mode != result.payload.mode {
                    violation(&mut out, &format!("{at}/payload/mode"), format!("tap `{}` was declared {:?} but returned {:?}", tap.id, tap.payload.mode, result.payload.mode));
                }
                if tap.frame.as_deref().is_some_and(|frame| result.frame.as_deref() != Some(frame)) {
                    violation(&mut out, &format!("{at}/frame"), format!("tap `{}` returned a different frame", tap.id));
                }
            }
            None => violation(&mut out, &at, format!("tap `{}` was never declared", result.tap)),
        }
    }
    for tap in &declaration.taps {
        let count = results.iter().filter(|result| result.tap == tap.id).count();
        if count == 0 {
            out.push(format!("/results: declared tap `{}` has {count} results", tap.id));
        }
    }
    for (index, result) in results.iter().enumerate() {
        out.extend(result_violations(result).into_iter().map(|message| format!("/results/{index}: {message}")));
    }
    out
}

fn mode_name(mode: PayloadMode) -> &'static str {
    match mode {
        PayloadMode::Summary => "summary",
        PayloadMode::Slice => "slice",
        PayloadMode::Full => "full",
    }
}

fn violation(out: &mut Vec<String>, path: &str, message: impl Into<String>) {
    out.push(format!("{path}: {}", message.into()));
}

#[cfg(test)]
mod tests;
