//! Dynamic `ComponentAdapter` exposing registered CLI command groups as catalog operations.
//!
//! 命令组登记在 `atlas-cli/data/command_routes.json`——这张表就是 PR 入口：登记一个组，
//! 目录自动暴露 `native.<group>`，`atlas component invoke`、MCP `atlas_invoke` 与任务
//! `invoke` 步骤即刻可达。执行走与任务 `kind:"native"` 相同的面（`atlas <group> <args>`
//! 子进程），输出统一为 `{group, argv, exit, stdout, stderr}`。

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::adapters::adapter::{failure, operation, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};

/// One registered CLI command group (`native.<group>`).
#[derive(Clone, Debug)]
pub struct NativeGroupSpec {
    /// Catalog operation ID (`native.<group>`).
    pub id: String,
    /// CLI group name (the `atlas <group>` first token).
    pub group: String,
    /// Human-readable summary built from the command-routes registry.
    pub description: String,
    /// Registry note on how agents normally reach this group.
    #[allow(dead_code)]
    pub agent_access: String,
}

/// One native group invocation request.
pub struct NativeGroupInvocation {
    /// CLI group name.
    pub group: String,
    /// Argument vector passed to `atlas <group> <args…>`.
    pub argv: Vec<String>,
}

/// Executor bridge: runs the group exactly like task `kind:"native"` steps do.
pub type NativeGroupExecutor =
    std::sync::Arc<dyn Fn(&NativeGroupInvocation) -> Result<Value, String> + Send + Sync>;

/// Adapter registering one or more `NativeGroupSpec` entries under component `native`.
pub struct NativeGroupAdapter {
    specs: BTreeMap<String, NativeGroupSpec>,
    executor: NativeGroupExecutor,
}

impl NativeGroupAdapter {
    /// Construct the adapter from registered groups and a live executor bridge.
    pub fn new(specs: Vec<NativeGroupSpec>, executor: NativeGroupExecutor) -> Self {
        let mut by_id = BTreeMap::new();
        for spec in specs {
            by_id.insert(spec.id.clone(), spec);
        }
        Self {
            specs: by_id,
            executor,
        }
    }
}

impl ComponentAdapter for NativeGroupAdapter {
    fn component(&self) -> Component {
        let operations = self
            .specs
            .values()
            .map(|spec| {
                let group = spec.id.split_once('.').map(|(_, g)| g).unwrap_or(&spec.id);
                let mut op = operation(
                    "native",
                    group,
                    &[(
                        "argv",
                        "application/json",
                        "命令行参数数组（不含组名）；空数组等价于该组 --help",
                    )],
                    ("output", "application/json", &spec.description),
                    true,
                    None,
                );
                // 组命令可能写盘、非确定：不冒充只读或确定性。
                op.deterministic = false;
                op.read_only = false;
                op
            })
            .collect();
        Component {
            id: "native".into(),
            version: "1".into(),
            operations,
            non_authorities: vec![
                "native.<group> 通过 atlas 子进程执行原组命令，输出为 {group, argv, exit, stdout, stderr}；登记面在 atlas-cli/data/command_routes.json。".into(),
            ],
        }
    }

    fn invoke(
        &self,
        op: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let Some(spec) = self.specs.get(&op.id) else {
            return failure(
                op,
                ResultStatus::Error,
                "unknown_operation",
                &op.id,
                format!("`{}` 未在 native adapter 中登记", op.id),
                "检查 atlas-cli/data/command_routes.json",
            );
        };
        let argv = match inputs.get("argv") {
            None => Vec::new(),
            Some(TypedValue { value, .. }) => match value.as_array() {
                Some(items) => items
                    .iter()
                    .map(|item| item.as_str().unwrap_or_default().to_string())
                    .collect::<Vec<_>>(),
                None => {
                    return failure(
                        op,
                        ResultStatus::Error,
                        "argv_invalid",
                        "argv",
                        "argv 必须是字符串数组",
                        "提交 {\"argv\": [\"子命令\", ...]}；组名不需要重复",
                    );
                }
            },
        };
        if let Some(item) = argv.iter().find(|item| item.is_empty()) {
            return failure(
                op,
                ResultStatus::Error,
                "argv_invalid",
                "argv",
                format!("argv 含空参数：{item:?}"),
                "去掉空字符串参数",
            );
        }
        let invocation = NativeGroupInvocation {
            group: spec.group.clone(),
            argv,
        };
        match (self.executor)(&invocation) {
            Ok(value) => OperationResult {
                schema: crate::SCHEMA_OPERATION_RESULT.into(),
                operation: op.id.clone(),
                status: ResultStatus::Ready,
                output: Some(TypedValue {
                    schema: op.output.schema.clone(),
                    value,
                }),
                issues: Vec::new(),
                provenance: json!({
                    "component": op.component,
                    "version": op.version,
                    "bridge": "native_group_adapter",
                }),
            },
            Err(reason) => failure(
                op,
                ResultStatus::Error,
                "native_group_failed",
                "stderr",
                reason,
                "查看 atlas <group> --help 或 stderr 输出",
            ),
        }
    }
}
