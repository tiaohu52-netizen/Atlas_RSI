//! Request-local or approved declarations can add individual operation routes. Unlike
//! replacing a component, installing one formula method must not erase its siblings.

use super::*;

impl Catalog {
    /// Add new operation implementations without replacing any existing route or composition.
    /// A method manifest is atomic: one duplicate invalidates the whole addition.
    pub fn register_operation_adapter(&mut self, adapter: Arc<dyn ComponentAdapter>) -> Result<(), String> {
        let component = adapter.component();
        let mut ids = BTreeSet::new();
        for op in &component.operations {
            if self.operation(&op.id).is_some() || !ids.insert(&op.id) {
                return Err(format!("operation `{}` already declared", op.id));
            }
        }
        for op in &component.operations {
            let owner = self.components.entry(op.component.clone()).or_insert_with(|| Component {
                id: op.component.clone(), version: component.version.clone(), operations: vec![],
                non_authorities: component.non_authorities.clone(),
            });
            owner.operations.push(op.clone());
            self.operations.insert(op.id.clone(), op.clone());
            self.additional.insert(op.id.clone(), Arc::clone(&adapter));
        }
        for owner in component.operations.iter().map(|op| &op.component).collect::<BTreeSet<_>>() {
            if let Some(c) = self.components.get_mut(owner) {
                c.operations.sort_by(|a,b| a.id.cmp(&b.id));
            }
        }
        Ok(())
    }
}
