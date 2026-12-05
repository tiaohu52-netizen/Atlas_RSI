//! Component catalog: operations are data, not hardcoded top-level subcommands.

use crate::adapters::adapter::ComponentAdapter;
use crate::adapters::native_adapter::{NativeGroupAdapter, NativeGroupSpec};
use crate::adapters::worker_adapter::{WorkerOperationAdapter, WorkerOperationSpec};
use crate::shared_plan::SharedWorkerExecutor;
use crate::adapters::native_adapter::NativeGroupExecutor;
use crate::{
    Component, CompositionDefinition, Operation, ResultStatus, SCHEMA_COMPOSITION_RESULT,
    SCHEMA_OPERATION_RESULT,
};
use atlas_store::Store;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
mod additional;
mod composition;
mod invocation;
mod pure;
mod queries;
mod registration;
mod validation;

/// An immutable snapshot of currently available components.
#[derive(Clone, Default)]
pub struct Catalog {
    components: BTreeMap<String, Component>,
    operations: BTreeMap<String, Operation>,
    adapters: BTreeMap<String, Arc<dyn ComponentAdapter>>,
    additional: BTreeMap<String, Arc<dyn ComponentAdapter>>,
    compositions: BTreeMap<String, CompositionDefinition>,
    variants: BTreeMap<String, BTreeMap<String, Arc<dyn ComponentAdapter>>>,
    pure_execution: bool,
    worker_bridge: Option<SharedWorkerExecutor>,
}
