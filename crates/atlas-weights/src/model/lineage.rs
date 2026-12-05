//! 版本血缘：从链根到指定版本的整条清单链。

use atlas_store::Store;
use serde::{Deserialize, Serialize};

use super::{ModelError, ModelRef, ModelVersion, SCHEMA_MODEL_LINEAGE_REPORT};

/// Lineage report: every manifest from the chain root to the requested version.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelLineageReport {
    /// Contract identifier; the lineage report schema.
    pub schema: String,
    /// Manifests ordered root first, requested version last.
    pub value: Vec<ModelVersion>,
}

/// Walk the parent chain of a version from the root to that version.
///
/// Content addressing proves the chain acyclic: a manifest's digest is the
/// hash of its own bytes, so no manifest can contain its own digest. Each
/// entry carries its full tensor map and edit receipt, giving the caller the
/// per-generation evidence without a separate query per ancestor.
///
/// The chain records what each edit actually modified ("apply-against").
/// Derived candidates replay a seed's program against the seed's parent, so
/// arms of a search are siblings of the seed and do not deepen this chain;
/// the generation sequence lives in search reports and task records.
pub fn model_lineage(store: &Store, version: &ModelRef) -> Result<ModelLineageReport, ModelError> {
    let mut chain = Vec::new();
    let mut cursor = version.clone();
    loop {
        let manifest = ModelVersion::load(store, &cursor)?;
        let Some(parent) = manifest.parent.clone() else {
            chain.push(manifest);
            break;
        };
        cursor = parent;
        chain.push(manifest);
    }
    chain.reverse();
    Ok(ModelLineageReport {
        schema: SCHEMA_MODEL_LINEAGE_REPORT.into(),
        value: chain,
    })
}

