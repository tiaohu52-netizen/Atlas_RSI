//! 统一调用面：operation 路由、variant 分派与组合执行。

use super::*;
use super::validation::validate_inputs;

impl Catalog {
    /// Uniform invocation without artifact storage.
    pub fn invoke(
        &self,
        id: &str,
        inputs: &BTreeMap<String, crate::TypedValue>,
    ) -> crate::OperationResult {
        self.invoke_with_store(id, inputs, None)
    }

    /// Uniform invocation with the caller's artifact store.
    pub fn invoke_with_store(
        &self,
        id: &str,
        inputs: &BTreeMap<String, crate::TypedValue>,
        store: Option<&Store>,
    ) -> crate::OperationResult {
        let Some(operation) = self.operations.get(id) else {
            return crate::OperationResult {
                schema: crate::SCHEMA_OPERATION_RESULT.into(),
                operation: id.into(),
                status: ResultStatus::Error,
                output: None,
                issues: vec![crate::AssemblyIssue {
                    code: "unknown_operation".into(),
                    path: id.into(),
                    message: "operation is not in the current catalog".into(),
                    unlock: "inspect atlas component catalog --json or supply the needed component"
                        .into(),
                }],
                provenance: Value::Null,
            };
        };
        if self.pure_execution {
            if let Err(reason) = self.require_pure(id, None) {
                return crate::adapters::adapter::failure(operation, ResultStatus::Error,
                    "impure_operation", id, reason, "use a deterministic, read-only provider");
            }
        }
        if operation.availability == crate::Availability::Unavailable {
            return crate::adapters::adapter::failure(
                operation,
                ResultStatus::NeedsComponent,
                "unavailable",
                &operation.id,
                "operation is declared but unavailable",
                operation
                    .missing
                    .as_deref()
                    .unwrap_or("enable the component feature or backend"),
            );
        }
        if let Err(result) = validate_inputs(operation, inputs) {
            return result;
        }
        if let Some(definition) = self.compositions.get(id) {
            return self.invoke_composition(definition, inputs, store);
        }
        let Some(adapter) = self.additional.get(id).or_else(|| self.adapters.get(&operation.component)) else {
            return crate::adapters::adapter::failure(
                operation,
                ResultStatus::NeedsComponent,
                "component_removed",
                &operation.component,
                "operation exists but its component adapter was removed",
                "restore the component adapter or retain the missing result",
            );
        };
        adapter.invoke_with_store(self, operation, inputs, store)
    }

    /// Invoke one explicit alternate implementation of an operation.
    ///
    /// The default route is never changed by registering a variant. The result
    /// provenance records which variant ran; an unknown variant is an error,
    /// not a silent fallback to the default.
    pub fn invoke_variant(
        &self,
        id: &str,
        variant: &str,
        inputs: &BTreeMap<String, crate::TypedValue>,
    ) -> crate::OperationResult {
        let Some(operation) = self.operations.get(id) else {
            return crate::OperationResult {
                schema: SCHEMA_OPERATION_RESULT.into(),
                operation: id.into(),
                status: ResultStatus::Error,
                output: None,
                issues: vec![crate::AssemblyIssue {
                    code: "unknown_operation".into(),
                    path: id.into(),
                    message: "operation is not in the current catalog".into(),
                    unlock: "inspect atlas component catalog --json or supply the needed component"
                        .into(),
                }],
                provenance: Value::Null,
            };
        };
        if self.pure_execution {
            if let Err(reason) = self.require_pure(id, Some(variant)) {
                return crate::adapters::adapter::failure(operation, ResultStatus::Error,
                    "impure_operation", id, reason, "use a deterministic, read-only provider");
            }
        }
        if operation.availability == crate::Availability::Unavailable {
            return crate::adapters::adapter::failure(
                operation,
                ResultStatus::NeedsComponent,
                "unavailable",
                &operation.id,
                "operation is declared but unavailable",
                operation
                    .missing
                    .as_deref()
                    .unwrap_or("enable the component feature or backend"),
            );
        }
        if let Err(result) = validate_inputs(operation, inputs) {
            return result;
        }
        let Some(adapter) = self
            .variants
            .get(id)
            .and_then(|entries| entries.get(variant))
        else {
            return crate::adapters::adapter::failure(
                operation,
                ResultStatus::Error,
                "unknown_variant",
                variant,
                format!("operation `{id}` 没有注册 variant `{variant}`"),
                "inspect atlas component catalog --json for available variants",
            );
        };
        let mut result = adapter.invoke_in(self, operation, inputs);
        if let Value::Object(provenance) = &mut result.provenance {
            provenance.insert("variant".into(), Value::String(variant.to_string()));
        }
        result
    }

    fn invoke_composition(
        &self,
        definition: &CompositionDefinition,
        inputs: &BTreeMap<String, crate::TypedValue>,
        store: Option<&Store>,
    ) -> crate::OperationResult {
        for (operation_id, locked) in &definition.locked_operations {
            match self.operations.get(operation_id) {
                Some(current) if &current.version == locked => {}
                Some(current) => {
                    return crate::adapters::adapter::failure(
                        &definition.operation(),
                        ResultStatus::Error,
                        "version_drift",
                        operation_id,
                        format!(
                            "组合 `{}` 锁定 operation `{}` 版本 {}，当前 catalog 是 {}",
                            definition.id, operation_id, locked, current.version
                        ),
                        "re-register the composition against the current catalog",
                    )
                }
                None => {
                    return crate::adapters::adapter::failure(
                        &definition.operation(),
                        ResultStatus::NeedsComponent,
                        "missing_operation",
                        operation_id,
                        format!(
                            "组合 `{}` 依赖的 operation `{}` 不在当前 catalog",
                            definition.id, operation_id
                        ),
                        "restore the component or re-register the composition",
                    )
                }
            }
        }
        let composition = definition.to_composition(inputs.clone());
        let result = crate::channels::compose::compose(self, store, &composition);
        let complete = result.complete;
        let operation = definition.operation();
        // A declared typed output makes the composition a producer of a domain schema:
        // the value handed back is that step's value, while every step receipt stays in
        // provenance. Without the declaration the FC1 result envelope is returned.
        let typed = match &definition.typed_output {
            Some(typed) if complete => match result.outputs.get(&typed.step) {
                Some(value) if value.schema == typed.schema => Some(Ok(value.clone())),
                Some(value) => Some(Err(format!(
                    "组合 `{}` 的 step `{}` 实际输出 {}，typed_output 声明 {}",
                    definition.id, typed.step, value.schema, typed.schema
                ))),
                None => Some(Err(format!(
                    "组合 `{}` 声明 typed_output step `{}`，但结果里没有该输出",
                    definition.id, typed.step
                ))),
            },
            Some(_) => None,
            None => None,
        };
        let output = match typed {
            Some(Err(message)) => {
                return crate::adapters::adapter::failure(
                    &operation,
                    ResultStatus::Error,
                    "typed_output_unresolved",
                    &definition.id,
                    message,
                    "重新用 capability crystallize 生成组合定义，或修正 typed_output",
                );
            }
            Some(Ok(value)) => Some(value),
            None => Some(crate::TypedValue {
                schema: SCHEMA_COMPOSITION_RESULT.into(),
                value: serde_json::to_value(&result).unwrap_or(Value::Null),
            }),
        };
        let mut operation_result = crate::OperationResult {
            schema: SCHEMA_OPERATION_RESULT.into(),
            operation: definition.id.clone(),
            status: if complete { ResultStatus::Ready } else { ResultStatus::NeedsInput },
            output,
            issues: Vec::new(),
            provenance: json!({
                "component": "composition",
                "operation_version": definition.version,
                "complete": complete,
                "typed_output": definition.typed_output.clone(),
                "locked_operations": definition.locked_operations,
                "steps": result.steps.iter().map(|step| json!({
                    "id": step.id,
                    "status": step.result.status,
                    "provenance": step.result.provenance,
                    "evidence": step.result.provenance.get("evidence").cloned().unwrap_or_else(|| Value::Array(Vec::new())),
                })).collect::<Vec<_>>(),
                "evidence": result.steps.iter().flat_map(|step| step.result.provenance.get("evidence").and_then(Value::as_array).cloned().unwrap_or_default()).collect::<Vec<_>>(),
            }),
        };
        if !complete {
            operation_result.issues.push(crate::AssemblyIssue {
                code: "composition_incomplete".into(),
                path: definition.id.clone(),
                message: "composition did not produce all requested outputs".into(),
                unlock: "supply the missing inputs or resolve blocked steps".into(),
            });
        }
        operation_result
    }
}
