//! 工具参数：每个工具的入参形状与叙述卡。

use super::*;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct EnvironmentArgs {}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct GuideArgs {}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct DoctorArgs {}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct CatalogArgs {
    /// Look up a single operation and its variants.
    pub(super) operation: Option<String>,
    /// List operations with this output schema.
    pub(super) output_schema: Option<String>,
    /// List operations belonging to this component, for example model.
    pub(super) component: Option<String>,
    /// Inventory every declared operation, the planner's eligible subset, formulas,
    /// Worker operations, backend manifests and native CLI command groups.
    #[serde(default)]
    pub(super) coverage: bool,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct SchemaArgs {
    /// Schema ID (for example atlas.specimen_lab_request/1) or registry kind.
    pub(super) schema: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct InvokeArgs {
    pub(super) invocation: Invocation,
    pub(super) variant: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct CheckArgs {
    pub(super) artifact: Value,
    pub(super) kind: Option<String>,
    /// Model edit receipts reference this store. Defaults to the server's task store.
    pub(super) store: Option<PathBuf>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct WatchArgs {
    pub(super) id: String,
    /// Cursor returned by a previous watch call; omit to start from the beginning.
    #[serde(default)]
    pub(super) cursor: Option<Value>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct FocusArgs {
    /// Model spec of the current research object: a local path or an `hf:` name.
    pub(super) model: Option<String>,
    /// Frame file: a JSON array of token ids, or an object carrying `input_ids`.
    pub(super) frame: Option<String>,
    /// Device the research should run on.
    pub(super) device: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct NarrateArgs {
    /// The narration card to publish.
    pub(super) card: NarrationCard,
    /// Evidence receipt file. The host hashes these bytes and only then marks the card
    /// verified; without it the card stays unverified.
    pub(super) evidence: Option<String>,
}

/// Mirror of `atlas_core::dynamics::NarrationReading`. It only publishes the card shape;
/// the runtime always re-reads the contract from atlas-core.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct NarrationCard {
    /// What this narration explains (receipt, probe, edit, gap, comparison).
    pub(super) subject: String,
    /// `sha256:<64 lowercase hex>` digest binding the card to real evidence.
    pub(super) evidence_digest: String,
    /// Evidence tier carried by the evidence: P0, P1, P2, P3 or P4.
    pub(super) precision: String,
    /// Statement tier: certified, proposed, undetermined, needs_backend, observed, refuted
    /// or rejected.
    pub(super) status: String,
    /// One-line plain-language summary.
    pub(super) title: String,
    /// Narration body: what happened, what it means, what to check.
    pub(super) body: String,
    /// Structured conditions the measurement belongs to (model, session, measurement, run).
    #[serde(default)]
    pub(super) conditions: BTreeMap<String, String>,
    /// The next action the user could take.
    #[serde(default)]
    pub(super) next: Option<String>,
}
