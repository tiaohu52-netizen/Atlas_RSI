//! Effects for the implementation the current catalog will actually dispatch, including
//! nested composition steps that are evaluated even when their output is not exported.
use super::Catalog;
use crate::{Availability, Operation};
use std::collections::BTreeSet;

fn check(op: &Operation) -> Result<(), String> {
    if !op.read_only || !op.deterministic || op.availability == Availability::Unavailable {
        return Err(format!(
            "operation '{}' is unavailable, mutable or nondeterministic",
            op.id
        ));
    }
    Ok(())
}

impl Catalog {
    /// Guard every dispatch through this snapshot, including calls from native coordinators.
    /// A normal catalog retains its regular read and write operations.
    pub fn enforce_pure_execution(&mut self) {
        self.pure_execution = true;
    }

    /// Resolve effects from the same live operations, locked definitions, and optional
    /// alternate adapter used on invocation. Shared leaves are examined once per check.
    pub fn require_pure(&self, id: &str, variant: Option<&str>) -> Result<(), String> {
        let lookup = |name: &str| {
            self.operation(name)
                .ok_or_else(|| format!("unknown operation '{name}'"))
        };
        let root = lookup(id)?;
        check(root)?;
        if let Some(name) = variant {
            let adapter = self
                .variants
                .get(id)
                .and_then(|entries| entries.get(name))
                .ok_or_else(|| format!("unknown variant '{name}' for '{id}'"))?;
            let component = adapter.component();
            let mut versions = component.operations.iter().filter(|op| op.id == id);
            let implementation = versions
                .next()
                .ok_or_else(|| format!("variant '{name}' lost '{id}'"))?;
            if versions.next().is_some()
                || implementation.inputs != root.inputs
                || implementation.output != root.output
            {
                return Err(format!(
                    "ambiguous or changed contract for '{id}' variant '{name}'"
                ));
            }
            // The named adapter executes directly; further dispatch through this catalog
            // remains guarded. A variant may have different effects from its default route.
            return check(implementation);
        }
        let mut entered = BTreeSet::new();
        let mut checked = BTreeSet::new();
        let mut work = vec![(id, false)];
        while let Some((name, exiting)) = work.pop() {
            if exiting {
                entered.remove(name);
                checked.insert(name);
                continue;
            }
            if checked.contains(name) {
                continue;
            }
            if !entered.insert(name) {
                return Err(format!("cycle in composition at '{name}'"));
            }
            check(lookup(name)?)?;
            work.push((name, true));
            if let Some(definition) = self.composition(name) {
                for step in definition.steps.iter().rev() {
                    let actual = lookup(&step.operation)?;
                    if definition.locked_operations.get(&step.operation) != Some(&actual.version) {
                        return Err(format!(
                            "'{name}' step '{}' has a stale operation version",
                            step.id
                        ));
                    }
                    work.push((&step.operation, false));
                }
            }
        }
        Ok(())
    }
}
