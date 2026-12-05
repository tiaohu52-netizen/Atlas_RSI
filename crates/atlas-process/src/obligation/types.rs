use std::collections::BTreeMap;

use atlas_core::OpenName;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Required evidence for an obligation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RequiredEvidence {
    /// Observation kinds that must be bound.
    #[serde(default)]
    pub observation_kinds: Vec<OpenName>,
    /// Comparison relations that must be bound.
    #[serde(default)]
    pub comparison_relations: Vec<String>,
    /// Whether a counterfactual observation is required.
    #[serde(default)]
    pub counterfactual_required: bool,
    /// Whether negative cases are required.
    #[serde(default)]
    pub negative_cases_required: bool,
    /// Whether an independent verifier is required.
    #[serde(default)]
    pub independent_verifier_required: bool,
}

/// One obligation record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExplanationObligation {
    /// Schema id.
    pub schema: String,
    /// Obligation id.
    pub id: String,
    /// Subject (function candidate, unit, claim, session).
    pub subject_id: String,
    /// Open proposition kind.
    pub proposition_kind: OpenName,
    /// Producing operation/session id.
    pub owner: String,
    /// Subject content digest.
    pub candidate_digest: String,
    /// Required evidence.
    pub required_evidence: RequiredEvidence,
    /// Bound evidence refs keyed by observation kind/relation/`counterfactual`/`negative_cases`.
    #[serde(default)]
    pub evidence_bindings: BTreeMap<String, Vec<String>>,
    /// Independent verifier refs.
    #[serde(default)]
    pub verifier_refs: Vec<String>,
    /// Dependency obligation ids.
    #[serde(default)]
    pub dependency_obligation_refs: Vec<String>,
    /// Counterexample refs.
    #[serde(default)]
    pub counterexample_refs: Vec<String>,
    /// Authorities that are needed but unavailable.
    #[serde(default)]
    pub unavailable_authority: Vec<String>,
    /// Known unresolved items.
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Declared status.
    pub status: String,
    /// Minimal condition to become `locally_closed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unlock_condition: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

/// A set of obligations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationLedger {
    /// Schema id.
    pub schema: String,
    /// Obligations.
    #[serde(default)]
    pub obligations: Vec<ExplanationObligation>,
}

/// One obligation view with declared and effective status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationView {
    /// Obligation id.
    pub id: String,
    /// Subject.
    pub subject_id: String,
    /// Status declared by the producer.
    pub declared_status: String,
    /// Status after evidence/dependency checks.
    pub effective_status: String,
    /// Conditional unlock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unlock_condition: Option<String>,
    /// Known unresolved items.
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Unavailable authorities.
    #[serde(default)]
    pub unavailable_authority: Vec<String>,
    /// Evidence/dependency gaps.
    #[serde(default)]
    pub missing_evidence: Vec<String>,
}

/// One gap row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationGap {
    /// Obligation id.
    pub obligation_id: String,
    /// Subject.
    pub subject_id: String,
    /// Unresolved items.
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Unavailable authorities.
    #[serde(default)]
    pub unavailable_authority: Vec<String>,
    /// Missing evidence/dependencies.
    #[serde(default)]
    pub missing_evidence: Vec<String>,
    /// Minimal unlock condition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unlock_condition: Option<String>,
}

/// One node in the dependency graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationNode {
    /// Obligation id.
    pub id: String,
    /// Subject.
    pub subject_id: String,
    /// Effective status.
    pub status: String,
}

/// One dependency edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationEdge {
    /// Dependency id.
    pub from: String,
    /// Dependent id.
    pub to: String,
}

/// Dependency graph report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationDependencyGraph {
    /// Nodes.
    #[serde(default)]
    pub nodes: Vec<ObligationNode>,
    /// Edges.
    #[serde(default)]
    pub edges: Vec<ObligationEdge>,
    /// Nodes with no incoming edge.
    #[serde(default)]
    pub roots: Vec<String>,
    /// Cycles, each as an id path.
    #[serde(default)]
    pub cycles: Vec<Vec<String>>,
}

/// Query report shared by `obligation.status/gaps/dependency_graph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObligationReport {
    /// Schema id.
    pub schema: String,
    /// `status` / `gaps` / `dependency_graph`.
    pub query: String,
    /// Subject filter, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subject_id: Option<String>,
    /// Obligation views.
    #[serde(default)]
    pub obligations: Vec<ObligationView>,
    /// Gap rows.
    #[serde(default)]
    pub gaps: Vec<ObligationGap>,
    /// Dependency graph, when requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<ObligationDependencyGraph>,
    /// `ok` / `undetermined` / `error`.
    pub status: String,
    /// Why not ok.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}
