//! 组合定义面：组合登记、查询与移除（连同它的 operation 路由）。

use super::*;

impl Catalog {
    /// Register a composition as a first-class operation.
    ///
    /// The definition is validated structurally, every step operation must
    /// already exist, every binding must match its declared port schema and
    /// resolve to a global input or a step in the same DAG, and cycles are
    /// rejected. Step order is not a dependency order: the composer may run
    /// consumers before producers, so registration checks the graph, not the
    /// textual order.
    pub fn register_composition(
        &mut self,
        mut definition: CompositionDefinition,
    ) -> Result<CompositionDefinition, Vec<String>> {
        let mut errors = match definition.validate() {
            Ok(()) => Vec::new(),
            Err(errors) => errors,
        };
        if self.operations.contains_key(&definition.id) || self.compositions.contains_key(&definition.id)
        {
            errors.push(format!("operation id `{}` 已被占用", definition.id));
        }
        for step in &definition.steps {
            match self.operations.get(&step.operation) {
                Some(operation) => match definition.locked_operations.get(&step.operation) {
                    Some(locked) if locked != &operation.version => errors.push(format!(
                        "step `{}` 锁定 operation `{}` 版本 {}，当前 catalog 是 {}",
                        step.id, step.operation, locked, operation.version
                    )),
                    Some(_) => {}
                    None => {
                        definition
                            .locked_operations
                            .insert(step.operation.clone(), operation.version.clone());
                    }
                },
                None => errors.push(format!(
                    "step `{}` 引用了当前 catalog 不存在的 operation `{}`",
                    step.id, step.operation
                )),
            }
        }
        errors.extend(crate::discovery::composition_check::validate(&definition, self));
        if !errors.is_empty() {
            return Err(errors);
        }
        let operation = definition.operation();
        let mut component = self
            .components
            .get("composition")
            .cloned()
            .unwrap_or_else(|| Component {
                id: "composition".into(),
                version: "1".into(),
                operations: Vec::new(),
                non_authorities: vec![
                    "model execution".into(),
                    "automatic intervention".into(),
                    "training".into(),
                    "capability discovery beyond the registered catalog".into(),
                ],
            });
        component.operations.push(operation.clone());
        component
            .operations
            .sort_by(|left, right| left.id.cmp(&right.id));
        self.components.insert("composition".into(), component);
        self.operations.insert(definition.id.clone(), operation);
        self.compositions
            .insert(definition.id.clone(), definition.clone());
        Ok(definition)
    }

    /// Registered composition definition by operation id.
    pub fn composition(&self, id: &str) -> Option<&CompositionDefinition> {
        self.compositions.get(id)
    }

    /// All registered composition definitions in deterministic id order.
    pub fn compositions(&self) -> Vec<CompositionDefinition> {
        self.compositions.values().cloned().collect()
    }

    /// Remove a component and all its operation routes.
    pub fn remove(&mut self, id: &str) -> Option<Component> {
        if id == "composition" {
            let ids: Vec<String> = self.compositions.keys().cloned().collect();
            for composition_id in ids {
                self.compositions.remove(&composition_id);
                self.operations.remove(&composition_id);
            }
            return self.components.remove(id);
        }
        if let Some(definition) = self.compositions.remove(id) {
            let operation = self.operations.remove(id)?;
            if let Some(component) = self.components.get_mut("composition") {
                component.operations.retain(|item| item.id != id);
                if component.operations.is_empty() {
                    self.components.remove("composition");
                }
            }
            return Some(Component {
                id: definition.id,
                version: definition.version,
                operations: vec![operation],
                non_authorities: vec!["model execution".into(), "automatic intervention".into()],
            });
        }
        self.adapters.remove(id);
        self.additional.retain(|op, _| self.operations.get(op).is_some_and(|o| o.component != id));
        let removed = self.components.remove(id)?;
        self.operations
            .retain(|_, operation| operation.component != id);
        Some(removed)
    }
}
