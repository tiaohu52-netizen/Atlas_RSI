//! Structural model geometry and resolved intervention plans.
//!
//! Geometry is a declaration extracted from the model's own module tree. It
//! never guesses a head width: missing fields stay `None` and the resolver
//! refuses to produce a slice from them.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Structural geometry of one model.
pub const SCHEMA_INTERVENTION_GEOMETRY: &str = "atlas.intervention_geometry/1";
/// Resolved execution-level intervention plan.
pub const SCHEMA_INTERVENTION_PLAN: &str = "atlas.intervention_plan/1";

/// Model geometry extracted from the live module tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InterventionGeometry {
    /// Schema id.
    pub schema: String,
    /// Model identity (spec or name).
    pub model: String,
    /// Layers in ascending index order.
    #[serde(default)]
    pub layers: Vec<GeometryLayer>,
    /// Additional addressable modules.
    #[serde(default)]
    pub modules: Vec<GeometryModule>,
    /// Open metadata (adapter, device, extraction notes).
    #[serde(default)]
    pub meta: BTreeMap<String, Value>,
}

/// One transformer-like layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GeometryLayer {
    /// Zero-based layer index.
    pub index: usize,
    /// Module path of the layer block.
    pub path: String,
    /// Output width of the layer block, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<usize>,
    /// Attention sub-module geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention: Option<AttentionGeometry>,
    /// MLP sub-module geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlp: Option<GeometryModule>,
}

/// Attention head geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AttentionGeometry {
    /// Attention module path.
    pub module: String,
    /// Output projection path (the concatenated-head input lives here).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub o_proj: Option<String>,
    /// Number of query heads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_heads: Option<usize>,
    /// Number of key/value heads.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_kv_heads: Option<usize>,
    /// Per-head width.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<usize>,
    /// Width of the concatenated head output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_width: Option<usize>,
    /// Width of the attention input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_width: Option<usize>,
}

/// An addressable module with an optional output width.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct GeometryModule {
    /// Stable short id (module path or role-like label).
    pub id: String,
    /// Module path.
    pub path: String,
    /// Optional role label from the declaration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Output width, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<usize>,
}

/// One execution-level intervention.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResolvedInterventionSpec {
    /// Arm label.
    pub id: String,
    /// Exact module path accepted by `named_modules()`.
    pub module: String,
    /// Execution primitive (`ablate`).
    pub primitive: String,
    /// Last-dimension slice.
    pub slice: ResolvedSlice,
    /// `input` or `output`.
    #[serde(rename = "where")]
    pub where_: String,
}

/// Last-dimension slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ResolvedSlice {
    /// `[lo, hi)`.
    pub dim: [usize; 2],
}

/// A plan produced by the control plane before sending a worker request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct InterventionPlan {
    /// Schema id.
    pub schema: String,
    /// Model identity.
    pub model: String,
    /// Resolved execution-level primitives.
    pub primitives: Vec<ResolvedInterventionSpec>,
    /// Source geometry digest or path, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_geometry: Option<String>,
}

impl InterventionGeometry {
    /// Structural validation. Unknown fields are allowed; inconsistent known
    /// fields are not.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if self.schema != SCHEMA_INTERVENTION_GEOMETRY {
            errors.push(format!(
                "schema 必须是 {SCHEMA_INTERVENTION_GEOMETRY}，得到 {}",
                self.schema
            ));
        }
        if self.model.trim().is_empty() {
            errors.push("model 不能为空".into());
        }
        let mut indices = BTreeSet::new();
        let mut paths = BTreeSet::new();
        for layer in &self.layers {
            if !indices.insert(layer.index) {
                errors.push(format!("layer index {} 重复", layer.index));
            }
            if layer.path.trim().is_empty() {
                errors.push(format!("layer {} 的 path 为空", layer.index));
            } else if !paths.insert(layer.path.as_str()) {
                errors.push(format!("layer path `{}` 重复", layer.path));
            }
            if let Some(attention) = &layer.attention {
                if let (Some(heads), Some(head_dim), Some(width)) = (
                    attention.n_heads,
                    attention.head_dim,
                    attention.output_width,
                ) {
                    if heads * head_dim != width {
                        errors.push(format!(
                            "layer {} attention：n_heads({}) × head_dim({}) != output_width({})",
                            layer.index, heads, head_dim, width
                        ));
                    }
                }
                if attention.head_dim == Some(0) || attention.n_heads == Some(0) {
                    errors.push(format!("layer {} attention 的 head 几何为零", layer.index));
                }
            }
        }
        for module in &self.modules {
            if module.id.trim().is_empty() || module.path.trim().is_empty() {
                errors.push("module 的 id/path 不能为空".into());
            }
        }
        errors
    }

    /// Layer by index.
    pub fn layer(&self, index: usize) -> Option<&GeometryLayer> {
        self.layers.iter().find(|layer| layer.index == index)
    }

    /// Module by id or path.
    pub fn module(&self, id: &str) -> Option<&GeometryModule> {
        self.modules
            .iter()
            .find(|module| module.id == id || module.path == id)
    }
}

impl InterventionPlan {
    /// Structural validation.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if self.schema != SCHEMA_INTERVENTION_PLAN {
            errors.push(format!(
                "schema 必须是 {SCHEMA_INTERVENTION_PLAN}，得到 {}",
                self.schema
            ));
        }
        if self.model.trim().is_empty() {
            errors.push("model 不能为空".into());
        }
        if self.primitives.is_empty() {
            errors.push("primitives 不能为空".into());
        }
        for primitive in &self.primitives {
            if primitive.module.trim().is_empty() {
                errors.push(format!("primitive `{}` 的 module 为空", primitive.id));
            }
            if primitive.slice.dim[0] >= primitive.slice.dim[1] {
                errors.push(format!(
                    "primitive `{}` 的 slice 必须满足 lo < hi，得到 {:?}",
                    primitive.id, primitive.slice.dim
                ));
            }
            if primitive.where_ != "input" && primitive.where_ != "output" {
                errors.push(format!(
                    "primitive `{}` 的 where 只能是 input/output，得到 {}",
                    primitive.id, primitive.where_
                ));
            }
        }
        errors
    }
}

/// A parameter/activation region: a module plus an explicit last-dim slice.
pub const SCHEMA_REGION_UNIT: &str = "atlas.region_unit/1";

/// One addressed region. It is a descriptor, not a measured value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RegionUnit {
    /// Schema id.
    pub schema: String,
    /// Stable region id.
    pub id: String,
    /// Module path or tensor key.
    pub module: String,
    /// Last-dimension slice `[lo, hi)`.
    pub dim: [usize; 2],
    /// Coordinate frame, when the producer can state one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// Role label, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: BTreeMap<String, Value>,
}

impl RegionUnit {
    /// Structural validation.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if self.schema != SCHEMA_REGION_UNIT {
            errors.push(format!(
                "schema 必须是 {SCHEMA_REGION_UNIT}，得到 {}",
                self.schema
            ));
        }
        if self.id.trim().is_empty() || self.module.trim().is_empty() {
            errors.push("id/module 不能为空".into());
        }
        if self.dim[0] >= self.dim[1] {
            errors.push(format!(
                "dim 必须满足 lo < hi，得到 [{}, {}]",
                self.dim[0], self.dim[1]
            ));
        }
        errors
    }
}

/// A mechanism candidate with explicit target, control and evidence.
pub const SCHEMA_MECHANISM_CANDIDATE: &str = "atlas.mechanism_candidate/1";

/// One synthetic-or-real mechanism claim. `supported` requires a control and
/// evidence; a claim without a control cannot be stronger than `undetermined`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MechanismCandidate {
    /// Schema id.
    pub schema: String,
    /// Model identity.
    pub model: String,
    /// The claim, stated as a testable sentence.
    pub claim: String,
    /// Target region or module.
    pub target: String,
    /// Control region or module.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control: Option<String>,
    /// Measured effect of the target intervention.
    pub effect: f64,
    /// Measured effect of the control intervention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub control_effect: Option<f64>,
    /// Unit of both effects.
    pub unit: String,
    /// Evidence references (artifacts, commands, logs).
    #[serde(default)]
    pub evidence: Vec<String>,
    /// `supported` / `rejected` / `undetermined`.
    pub status: String,
    /// Why the status was chosen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: BTreeMap<String, Value>,
}

impl MechanismCandidate {
    /// Structural validation; `supported` cannot be asserted without a control
    /// and evidence.
    pub fn validate(&self) -> Vec<String> {
        let mut errors = Vec::new();
        if self.schema != SCHEMA_MECHANISM_CANDIDATE {
            errors.push(format!(
                "schema 必须是 {SCHEMA_MECHANISM_CANDIDATE}，得到 {}",
                self.schema
            ));
        }
        if self.model.trim().is_empty() || self.claim.trim().is_empty() {
            errors.push("model/claim 不能为空".into());
        }
        if self.target.trim().is_empty() || self.unit.trim().is_empty() {
            errors.push("target/unit 不能为空".into());
        }
        if !self.effect.is_finite() {
            errors.push("effect 必须是有限数".into());
        }
        if let Some(control_effect) = self.control_effect {
            if !control_effect.is_finite() {
                errors.push("control_effect 必须是有限数".into());
            }
        }
        match self.status.as_str() {
            "supported" => {
                if self.control.is_none() || self.control_effect.is_none() {
                    errors.push("supported 必须给出 control 与 control_effect".into());
                }
                if self.evidence.is_empty() {
                    errors.push("supported 必须给出 evidence".into());
                }
                if let Some(control_effect) = self.control_effect {
                    if self.effect.abs() <= control_effect.abs() {
                        errors.push(
                            "supported 要求 |effect| > |control_effect|，否则无法区分目标与对照"
                                .into(),
                        );
                    }
                }
            }
            "rejected" | "undetermined" => {
                if self.reason.as_deref().unwrap_or("").trim().is_empty() {
                    errors.push(format!("{} 必须给出 reason", self.status));
                }
            }
            other => errors.push(format!(
                "未知 status `{other}`（允许 supported/rejected/undetermined）"
            )),
        }
        errors
    }
}

#[cfg(test)]
mod geometry_tests;
