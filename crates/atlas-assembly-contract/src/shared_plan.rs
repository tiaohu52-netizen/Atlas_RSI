//! Shared typed-cell plans and their run results.
//!
//! These are data contracts only. Composition, merging and execution live in
//! `atlas-assembly`; keeping the types here lets the registry export and check
//! both artifacts without pulling the runner into the contract layer.

use crate::TypedValue;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// IR schema for a shared plan.
pub const SCHEMA_SHARED_PLAN: &str = "atlas.shared_plan/1";
/// IR schema for a shared plan run result.
pub const SCHEMA_SHARED_PLAN_RESULT: &str = "atlas.shared_plan_result/1";

/// Semantic identity of a measured or derived value.
///
/// Every field is a declaration, not an inference. An empty string or empty map
/// means "not declared", and an undeclared identity never takes part in a
/// subsumption hit: Atlas reuses a cached value only across explicitly stated
/// identities.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SemanticIdentity {
    /// Full model identity digest (provenance SAME/DIFFERENT/UNKNOWN口径); empty = undeclared.
    #[serde(default)]
    pub model_identity: String,
    /// Physical unit; empty = undeclared. Units are never converted implicitly.
    #[serde(default)]
    pub unit: String,
    /// Estimator name (mean/median/quantile/...); empty = undeclared.
    #[serde(default)]
    pub estimator: String,
    /// Declared validity scope. A request scope must be explicitly contained here.
    #[serde(default)]
    pub scope: BTreeMap<String, String>,
    /// Measurement conditions: split / skeleton / alpha / seed / corpus version.
    #[serde(default)]
    pub condition: BTreeMap<String, String>,
}

/// Four-gate verdict for one subsumption edge.
///
/// Keys are `model`, `unit`, `scope`, `condition`, `estimator`. A `false` gate
/// rejects the hit; the runner never falls back to pretending an exact hit.
pub fn subsumption_gates(
    source: &SemanticIdentity,
    request: &SemanticIdentity,
    conditioned: &[String],
    normalization: &[String],
) -> BTreeMap<String, bool> {
    let condition_key = |key: &str| conditioned.iter().any(|item| item == key);
    let mut condition_ok = true;
    for (key, value) in &request.condition {
        if source.condition.get(key) != Some(value) && !condition_key(key) {
            condition_ok = false;
        }
    }
    for key in source.condition.keys() {
        if !request.condition.contains_key(key) && !condition_key(key) {
            condition_ok = false;
        }
    }
    let estimator_equal = !source.estimator.is_empty() && source.estimator == request.estimator;
    let estimator_normalized =
        !source.estimator.is_empty() && !request.estimator.is_empty() && !normalization.is_empty();
    BTreeMap::from([
        (
            "model".to_string(),
            !source.model_identity.is_empty() && source.model_identity == request.model_identity,
        ),
        (
            "unit".to_string(),
            !source.unit.is_empty() && source.unit == request.unit,
        ),
        (
            "scope".to_string(),
            request
                .scope
                .iter()
                .all(|(key, value)| source.scope.get(key) == Some(value)),
        ),
        ("condition".to_string(), condition_ok),
        (
            "estimator".to_string(),
            estimator_equal || estimator_normalized,
        ),
    ])
}

/// Human-readable reasons why a subsumption edge is unsound.
///
/// Empty means every gate passed. A non-empty list must reject the derived hit;
/// the caller may still evaluate the request normally.
pub fn subsumption_violations(
    source: &SemanticIdentity,
    request: &SemanticIdentity,
    conditioned: &[String],
    normalization: &[String],
) -> Vec<String> {
    let gates = subsumption_gates(source, request, conditioned, normalization);
    let mut violations = Vec::new();
    if !gates["model"] {
        violations.push("model identity 未声明或不相等".to_string());
    }
    if !gates["unit"] {
        violations.push("unit 未声明或不严格相等（禁止隐式换算）".to_string());
    }
    if !gates["scope"] {
        violations.push("请求 scope 未被来源 scope 显式包含".to_string());
    }
    if !gates["condition"] {
        violations.push("condition 不匹配且未显式条件化".to_string());
    }
    if !gates["estimator"] {
        violations.push("estimator 不同且未声明归一化节点".to_string());
    }
    violations
}

/// One explicit derivation from a cached artifact (A) to one request cell (R).
///
/// The outer shared plan lists derivations; each one names the exact cache key
/// it consumes and carries a legal `atlas.shared_plan/1` derivation plan whose
/// nodes must all be L2 (pure arithmetic over catalog operations). A hit is
/// executed through that plan, never assumed for free.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SharedDerivation {
    /// Outer plan node this derivation can satisfy.
    pub target: String,
    /// Exact cache key of the source artifact A.
    pub source_key: String,
    /// Schema of A, checked against the cache entry before any derivation.
    pub source_schema: String,
    /// Declared semantic identity of A.
    pub source_semantic: SemanticIdentity,
    /// Global name in `plan` that receives A's value.
    pub source_global: String,
    /// Explicit derivation plan A -> R; every node must be L2.
    pub plan: SharedPlan,
    /// Condition keys this derivation explicitly conditions on.
    #[serde(default)]
    pub conditioned: Vec<String>,
    /// Derivation node ids that normalize the estimator.
    #[serde(default)]
    pub normalization: Vec<String>,
}

/// Auditable record of one executed subsumption hit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DerivationRecord {
    /// Exact cache key of the source artifact.
    pub source_key: String,
    /// Schema of the source artifact.
    pub source_schema: String,
    /// Declared semantic identity of the source artifact.
    pub source_semantic: SemanticIdentity,
    /// Declared semantic identity of the request cell.
    pub request_semantic: SemanticIdentity,
    /// The derivation plan that was executed.
    pub plan: SharedPlan,
    /// Global name that received the source value.
    pub source_global: String,
    /// Condition keys explicitly conditioned by the plan.
    #[serde(default)]
    pub conditioned: Vec<String>,
    /// Derivation node ids that normalize the estimator.
    #[serde(default)]
    pub normalization: Vec<String>,
    /// Recomputable gate verdict (`model`/`unit`/`scope`/`condition`/`estimator`).
    #[serde(default)]
    pub gates: BTreeMap<String, bool>,
    /// Derivation nodes admitted as L2 by the runner (catalog-checked).
    #[serde(default)]
    pub l2_nodes: Vec<String>,
}

/// 节点种类：由目录 operation 执行。
pub const NODE_KIND_CATALOG: &str = "catalog";
/// 节点种类：由调用方注入的只读纯 worker 桥执行。
pub const NODE_KIND_WORKER: &str = "worker";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// One node in a shared plan. Inputs map operation roles to `global:<name>` or `cell:<id>`.
pub struct SharedNode {
    /// Stable local node id.
    pub id: String,
    /// Catalog operation invoked by this node.
    pub operation: String,
    /// 执行种类，白名单仅 `catalog` 与 `worker`；缺省为 `catalog`，旧计划因此保持原行为。
    #[serde(default = "default_kind")]
    pub kind: String,
    /// `read` is the only auto-executable effect.
    #[serde(default = "default_effect")]
    pub effect: String,
    /// Operation role -> global/cell source.
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    /// Caller-supplied identity; empty disables caching for this node.
    #[serde(default)]
    pub semantic_key: String,
    /// Declared semantic identity; absent means no semantic reuse for this cell.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub semantic: Option<SemanticIdentity>,
    /// Expected output schema, checked against the operation result.
    pub output_schema: String,
}

impl SharedNode {
    /// 校验节点字段，返回带字段名的违规列表。
    ///
    /// 校验项：`id` 与 `operation` 非空、`kind` 属于 [`NODE_KIND_CATALOG`] /
    /// [`NODE_KIND_WORKER`] 白名单、worker 节点必须是 `read` 效果（只读纯性边界）。
    /// 空列表表示通过；运行器必须把非空列表具名为非就绪步骤，不得静默放行。
    pub fn node_violations(&self) -> Vec<String> {
        let mut violations = Vec::new();
        if self.id.trim().is_empty() {
            violations.push("字段 id 不能为空".to_string());
        }
        if self.operation.trim().is_empty() {
            violations.push("字段 operation 不能为空".to_string());
        }
        let kind_known = matches!(self.kind.as_str(), NODE_KIND_CATALOG | NODE_KIND_WORKER);
        if !kind_known {
            violations.push(format!(
                "字段 kind 的值 `{}` 不在白名单 [{NODE_KIND_CATALOG}, {NODE_KIND_WORKER}] 内",
                self.kind
            ));
        }
        if self.kind == NODE_KIND_WORKER && self.effect != "read" {
            violations.push(format!(
                "字段 effect：worker 节点缺少只读纯性边界，只允许 read，实际为 `{}`",
                self.effect
            ));
        }
        violations
    }
}

fn default_kind() -> String {
    NODE_KIND_CATALOG.into()
}

fn default_effect() -> String {
    "read".into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// A demand graph with typed globals and roots.
pub struct SharedPlan {
    /// Must be `atlas.shared_plan/1`.
    pub schema: String,
    /// Stable plan id.
    pub id: String,
    /// Typed values injected by the caller.
    #[serde(default)]
    pub globals: BTreeMap<String, TypedValue>,
    /// Operation nodes in the graph.
    pub nodes: Vec<SharedNode>,
    /// Explicit derivations from cached artifacts to request cells.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derivations: Vec<SharedDerivation>,
    /// Requested terminal nodes.
    pub roots: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// One node result. Values are present only for ready/cached cells.
pub struct SharedStepResult {
    /// `ready`, `cached`, `blocked`, `nondeterministic_rejected`, or an explicit non-ready reason.
    pub status: String,
    /// Catalog operation id for this step.
    #[serde(default)]
    pub operation: String,
    /// Operation-declared provenance for a fresh result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Value>,
    /// Typed output, absent for non-ready results.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<TypedValue>,
    /// Semantic cache key, when the node was cacheable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// Human-readable blocking/failure reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// `exact`, `local`, `computed` or `derived`; absent for non-ready steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit_kind: Option<String>,
    /// Present only when `hit_kind = derived`; carries the executed derivation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation: Option<DerivationRecord>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// Result of one demand invocation.
pub struct SharedPlanResult {
    /// Result schema id.
    pub schema: String,
    /// Plan id.
    pub id: String,
    /// True only when all requested roots are ready/cached.
    pub complete: bool,
    /// Nodes actually evaluated in this invocation.
    pub evaluations: usize,
    /// Ready cell hits reused from the cache.
    pub cache_hits: usize,
    /// Requested roots.
    pub roots: Vec<String>,
    /// Root id -> expected output schema, so a failed root still names its target.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub root_schemas: BTreeMap<String, String>,
    /// Measurement session id that supplied observed inputs, when one was used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_session: Option<String>,
    /// Per-input provenance (`explicit`, `session:<schema>`, `binding:<source>`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub input_sources: BTreeMap<String, String>,
    /// Build code version that produced this result, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_version: Option<String>,
    /// Per-node status and values.
    pub steps: BTreeMap<String, SharedStepResult>,
}
