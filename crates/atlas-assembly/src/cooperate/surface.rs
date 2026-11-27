//! A search projection, not a replacement catalog. Invocations always use the original catalog.

use super::ports::operation_spec;
use crate::{Availability, Catalog, CompositionDefinition};
use atlas_capability::OperationSpec;
use std::collections::BTreeSet;

// These two entry points themselves invoke cooperation. All other eligible
// operations, including approved user compositions, are discovered from data.
const REENTRANT: [&str; 2] = ["capability.cooperate", "recursion.specimen_lab"];

pub(super) fn planning_surface(
    catalog: &Catalog,
    omitted: &[String],
) -> Result<(Vec<OperationSpec>, Vec<String>), String> {
    let mut leaves = BTreeSet::new();
    let mut definitions = Vec::new();
    let manifest = catalog.operations();
    for op in &manifest {
        if !op.read_only || !op.deterministic || op.availability != Availability::Ready
            || REENTRANT.contains(&op.id.as_str())
        {
            continue;
        }
        if let Some(def) = catalog.composition(&op.id) {
            if def.locked_operations.iter().all(|(id, locked)| {
                catalog.operation(id).map(|current| &current.version) == Some(locked)
            }) {
                definitions.push(def);
            }
        } else {
            leaves.insert(op.id.clone());
        }
    }
    let eligible = admit_compositions(&leaves, &definitions, &BTreeSet::new());
    let omitted: BTreeSet<_> = omitted.iter().cloned().collect();
    for id in &omitted {
        if catalog.operation(id).is_none() {
            return Err(format!("cannot omit unknown catalog operation `{id}`"));
        }
        if !eligible.contains(id) {
            return Err(format!("cannot measure removal of `{id}`: already ineligible before omission"));
        }
    }
    let excluded = if omitted.is_empty() {
        Vec::new()
    } else {
        let remaining = admit_compositions(&leaves, &definitions, &omitted);
        eligible.difference(&remaining).cloned().collect()
    };
    // Explicit omissions and their otherwise eligible wrappers stay in `ops`;
    // enumerate records their exclusion. Intrinsically ineligible declarations
    // are not part of the removal experiment in the first place.
    let operations = manifest.into_iter()
        .filter(|op| eligible.contains(&op.id))
        .map(operation_spec)
        .collect::<Result<_, _>>()?;
    Ok((operations, excluded))
}

// Approve a wrapper only after *every* step is admitted. A stale, absent,
// cyclic or excluded dependency cannot be hidden behind a ready outer manifest.
fn admit_compositions(
    leaves: &BTreeSet<String>,
    definitions: &[&CompositionDefinition],
    omitted: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut admitted: BTreeSet<_> = leaves.difference(omitted).cloned().collect();
    let mut pending: Vec<_> = definitions.iter().copied()
        .filter(|def| !omitted.contains(&def.id)).collect();
    loop {
        let previous = pending.len();
        pending.retain(|def| {
            if def.steps.iter().all(|step| admitted.contains(&step.operation)) {
                admitted.insert(def.id.clone());
                false
            } else {
                true
            }
        });
        if pending.is_empty() || pending.len() == previous {
            return admitted;
        }
    }
}
