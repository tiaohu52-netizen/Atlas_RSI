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
mod pure;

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

impl Catalog {
    /// Empty catalog for optional builds and negative tests.
    pub fn new() -> Self {
        Self::default()
    }

    /// Catalog assembled from features, not from a CLI command list.
    pub fn discover() -> Self {
        let mut catalog = Self::new();
        #[cfg(feature = "process")]
        catalog.register(crate::execution::process::ProcessAdapter);
        #[cfg(feature = "semantic")]
        catalog.register(crate::execution::semantic::SemanticAdapter);
        #[cfg(feature = "core_components")]
        catalog.register(crate::core_components::CoreComponents);
        #[cfg(feature = "core_components")]
        catalog.register(crate::adapters::research_components::ResearchExperiments);
        #[cfg(feature = "ledger_components")]
        catalog.register(crate::ledger_components::LedgerComponents);
        #[cfg(feature = "prescribe_components")]
        catalog.register(crate::prescribe_components::PrescribeComponents);
        #[cfg(feature = "envelope_components")]
        catalog.register(crate::envelope_components::EnvelopeComponents);
        #[cfg(feature = "session_components")]
        catalog.register(crate::session_components::SessionComponents);
        #[cfg(feature = "structure_components")]
        catalog.register(crate::structure_components::StructureComponents);
        #[cfg(feature = "normalize_components")]
        catalog.register(crate::normalize_components::NormalizeComponents);
        #[cfg(feature = "weights_components")]
        catalog.register(crate::adapters::weights_components::WeightsComponents);
        #[cfg(feature = "weights_components")]
        catalog.register(crate::adapters::model_components::ModelComponents);
        #[cfg(feature = "experiment_components")]
        catalog.register(crate::execution::experiment::ExperimentAdapter);
        #[cfg(feature = "task_components")]
        catalog.register(crate::execution::task::TaskAdapter);
        #[cfg(feature = "witness_components")]
        catalog.register(crate::execution::witness::WitnessAdapter);
        #[cfg(feature = "aux_components")]
        {
            catalog.register(crate::adapters::aux_components::BudgetComponents);
            catalog.register(crate::adapters::aux_components::CapcurveComponents);
            catalog.register(crate::adapters::aux_components::RoutestatComponents);
            catalog.register(crate::adapters::aux_components::CapabilityLedgerComponents);
        }
        #[cfg(feature = "jseries_components")]
        {
            catalog.register(crate::adapters::jseries_components::QuantizationComponents);
            catalog.register(crate::adapters::jseries_components::PruneComponents);
            catalog.register(crate::adapters::jseries_components::TokenizerComponents);
            catalog.register(crate::adapters::jseries_components::ScalingComponents);
            catalog.register(crate::adapters::jseries_components::MergeComponents);
            catalog.register(crate::adapters::jseries_components::ParamBudgetComponents);
            catalog.register(crate::adapters::jseries_components::RepresentationComponents);
        }
        #[cfg(feature = "analysis_components")]
        catalog.register(crate::adapters::analysis_components::AnalysisComponents);
        #[cfg(feature = "spectral_components")]
        catalog.register(crate::adapters::spectral_components::SpectralComponents);
        #[cfg(feature = "numeric_components")]
        catalog.register(crate::adapters::numeric_components::NumericComponents);
        #[cfg(feature = "lowrank_components")]
        catalog.register(crate::adapters::lowrank_components::LowrankComponents);
        #[cfg(feature = "normdyn_components")]
        catalog.register(crate::adapters::normdyn_components::NormdynComponents);
        #[cfg(feature = "learning_components")]
        catalog.register(crate::adapters::learning_components::LearningComponents);
        #[cfg(feature = "optimizer_components")]
        catalog.register(crate::adapters::optimizer_components::OptimizerComponents);
        #[cfg(feature = "attention_components")]
        catalog.register(crate::adapters::attention_components::AttentionComponents);
        #[cfg(feature = "cost_components")]
        catalog.register(crate::adapters::cost_components::CostComponents);
        #[cfg(feature = "equivalence_components")]
        catalog.register(crate::adapters::equivalence_components::EquivalenceComponents);
        #[cfg(feature = "capability_components")]
        catalog.register(crate::adapters::capability_components::CapabilityComponents);
        #[cfg(feature = "uncertainty_components")]
        catalog.register(crate::adapters::uncertainty_components::UncertaintyComponents);
        #[cfg(feature = "provenance_components")]
        catalog.register(crate::adapters::provenance_components::ProvenanceComponents);
        // X 系列研究裁决接入（X1–X10）：执行面（L2 激活 / L3 生成 / L4 梯度 / L5 训练）
        // 的测量、干预与归因组件。全部为纯算术；缺真实模型后端时如实 `needs_backend`。
        #[cfg(feature = "causal_effect_components")]
        catalog.register(crate::adapters::causal_effect_components::CausalEffectComponents);
        #[cfg(feature = "context_task_components")]
        catalog.register(crate::adapters::context_task_components::ContextTaskComponents);
        #[cfg(feature = "predictive_uncertainty_components")]
        catalog.register(crate::adapters::predictive_uncertainty_components::PredictiveUncertaintyComponents);
        #[cfg(feature = "training_dynamics_components")]
        catalog.register(crate::adapters::training_dynamics_components::TrainingDynamicsComponents);
        #[cfg(feature = "attribution_components")]
        catalog.register(crate::adapters::attribution_components::AttributionComponents);
        #[cfg(feature = "alignment_state_components")]
        catalog.register(crate::adapters::alignment_state_components::AlignmentStateComponents);
        #[cfg(feature = "layerwise_prediction_components")]
        catalog.register(crate::adapters::layerwise_prediction_components::LayerwisePredictionComponents);
        #[cfg(feature = "sparse_features_components")]
        catalog.register(crate::adapters::sparse_features_components::SparseFeaturesComponents);
        #[cfg(feature = "input_attribution_components")]
        catalog.register(crate::adapters::input_attribution_components::InputAttributionComponents);
        // K 系列研究裁决接入（K38–K41）：AD 舍入误差 / Krylov 收敛 / FFT 精确计数 /
        // JL 草图复杂度。均落在既有 cost / compute / lowrank 组件内，复用既有声明追加
        // operation，避免整组替换时丢失既有路由。顺序必须为 aderr → krylov → fftcount → sketch。
        #[cfg(feature = "aderr_components")]
        catalog.register(crate::adapters::aderr_components::AderrComponents);
        #[cfg(feature = "krylov_components")]
        catalog.register(crate::adapters::krylov_components::KrylovComponents);
        #[cfg(feature = "fftcount_components")]
        catalog.register(crate::adapters::fftcount_components::FftcountComponents);
        #[cfg(feature = "sketch_components")]
        catalog.register(crate::adapters::sketch_components::SketchComponents);
        // M 系列研究裁决接入（M4 / M6 / M13 / M16 / M19）：均为新组件，不替换既有路由。
        #[cfg(feature = "order_components")]
        catalog.register(crate::adapters::order_components::OrderComponents);
        #[cfg(feature = "spectrum_components")]
        catalog.register(crate::adapters::spectrum_components::SpectrumComponents);
        #[cfg(feature = "revision_components")]
        catalog.register(crate::adapters::revision_components::RevisionComponents);
        #[cfg(feature = "sufficiency_components")]
        catalog.register(crate::adapters::sufficiency_components::SufficiencyComponents);
        #[cfg(feature = "errorbudget_components")]
        catalog.register(crate::adapters::errorbudget_components::ErrorBudgetComponents);
        // langplane 研究裁决接入（LP1 / LP3）：黑盒行为契约与访问面类型演算。
        #[cfg(feature = "behavior_contract_components")]
        catalog.register(crate::adapters::behavior_contract_components::BehaviorContractComponents);
        #[cfg(feature = "access_level_components")]
        catalog.register(crate::adapters::access_level_components::AccessLevelComponents);
        // 残差组合交互测量（P2）：非加性残差读数。
        #[cfg(feature = "composition_components")]
        catalog.register(crate::adapters::composition_components::CompositionComponents);
        // 投机解码测量（G3）。
        #[cfg(feature = "specdecode_components")]
        catalog.register(crate::adapters::specdecode_components::SpecdecodeComponents);
        // RSI 基座（P1）：命题组件。在 inquiry 快照之前注册，使开放问题能引用命题操作。
        #[cfg(feature = "proposition_components")]
        catalog.register(crate::adapters::proposition_components::PropositionComponents);
        // RSI 基座（P4）：裁判自校准。同样在 inquiry 快照之前注册。
        #[cfg(feature = "foundry_components")]
        catalog.register(crate::adapters::foundry_components::FoundryComponents);
        #[cfg(feature = "math_methods")]
        crate::math_methods::register_bundled(&mut catalog)
            .expect("shipped mathematical methods must satisfy their compiled signatures");
        // inquiry 的 plan 要对照**真实已注册目录**，所以它最后注册：快照在其它组件
        // 都进来之后生成，inquiry 自己的声明补进快照以避开注册顺序的鸡生蛋。
        // 快照内容全部来自目录数据（id / 端口 / schema / 自报可用性），没有名单。
        #[cfg(feature = "inquiry_components")]
        {
            let declared = crate::adapters::inquiry_components::declared_component();
            let snapshot =
                crate::adapters::inquiry_components::catalog_snapshot(&catalog, &declared.operations);
            catalog.register(crate::adapters::inquiry_components::InquiryComponents::with_catalog(
                snapshot,
            ));
        }
        catalog
    }

    /// Add/replace a component as one unit; duplicate operation ids are rejected.
    pub fn register<A: ComponentAdapter + 'static>(&mut self, adapter: A) {
        self.register_shared(Arc::new(adapter));
    }

    /// Attach a caller-owned read-only pure worker bridge for `SharedPlan` and `cooperate`.
    pub fn set_worker_bridge(&mut self, bridge: Option<SharedWorkerExecutor>) {
        self.worker_bridge = bridge;
    }

    /// Borrow the attached worker bridge, if the entry layer configured one.
    pub fn worker_bridge(&self) -> Option<&SharedWorkerExecutor> {
        self.worker_bridge.as_ref()
    }

    /// Dynamically register discovered Python Worker operations under the `worker` component.
    pub fn register_worker_operations(
        &mut self,
        specs: Vec<WorkerOperationSpec>,
        executor: SharedWorkerExecutor,
    ) -> Result<(), String> {
        if specs.is_empty() {
            return Ok(());
        }
        let adapter = Arc::new(WorkerOperationAdapter::new(specs, executor));
        self.register_operation_adapter(adapter)?;
        self.refresh_inquiry_snapshot();
        Ok(())
    }

    /// Dynamically register CLI command groups under the native component.
    ///
    /// 登记面是 atlas-cli/data/command_routes.json；这里把已登记的组挂成目录操作
    /// native.<group>，执行桥由入口层注入。
    pub fn register_native_groups(
        &mut self,
        specs: Vec<NativeGroupSpec>,
        executor: NativeGroupExecutor,
    ) -> Result<(), String> {
        if specs.is_empty() {
            return Ok(());
        }
        let adapter = Arc::new(NativeGroupAdapter::new(specs, executor));
        self.register_operation_adapter(adapter)?;
        self.refresh_inquiry_snapshot();
        Ok(())
    }

    /// Promote validated, read-only methods from a manifest into this live catalog session.
    pub fn promote_math_manifest(
        &mut self,
        manifest: &crate::math_methods::MathMethodManifest,
    ) -> Result<Vec<String>, String> {
        crate::math_methods::register_new_methods(self, manifest)
    }

    /// Compile and promote newly discovered RSI formulas `(name, source, kind)` into this live catalog.
    pub fn promote_discovered_formulas(
        &mut self,
        formulas: &[(&str, &str, &str)],
    ) -> Result<Vec<String>, String> {
        let manifest = crate::math_methods::discovered_formulas_manifest(formulas)?;
        crate::math_methods::register_new_methods(self, &manifest)
    }

    /// Promote a crystallized or caller-approved composition idempotently into this catalog session.
    pub fn promote_composition(
        &mut self,
        definition: CompositionDefinition,
    ) -> Result<bool, Vec<String>> {
        if let Some(existing) = self.compositions.get(&definition.id) {
            let same_body = existing.version == definition.version
                && existing.inputs == definition.inputs
                && existing.steps == definition.steps
                && existing.outputs == definition.outputs
                && existing.typed_output == definition.typed_output
                && (definition.locked_operations.is_empty()
                    || existing.locked_operations == definition.locked_operations);
            if same_body {
                return Ok(false);
            }
            return Err(vec![format!(
                "conflicting composition already promoted for `{}`",
                definition.id
            )]);
        }
        self.register_composition(definition)?;
        self.refresh_inquiry_snapshot();
        Ok(true)
    }

    /// T2-16：批准组合注册后重建 inquiry 的目录快照。
    ///
    /// `Catalog::discover()` 里 inquiry 最后注册，快照只含编译期组件；
    /// `ATLAS_COMPOSITIONS` 的批准组合在其后才进目录。不重建的话 inquiry.plan
    /// 对照的操作面比 capability plan/audit 实际使用的少掉全部批准组合。
    /// 本方法用**当前**目录（含组合）重生成快照并重新注册 inquiry；
    /// 快照内容仍然全部来自目录数据，没有名单。
    #[cfg(feature = "inquiry_components")]
    pub fn refresh_inquiry_snapshot(&mut self) {
        let declared = crate::adapters::inquiry_components::declared_component();
        let snapshot =
            crate::adapters::inquiry_components::catalog_snapshot(self, &declared.operations);
        self.register(crate::adapters::inquiry_components::InquiryComponents::with_catalog(
            snapshot,
        ));
    }

    /// 无 inquiry 组件的构建里是空操作（保持调用方无条件可调）。
    #[cfg(not(feature = "inquiry_components"))]
    pub fn refresh_inquiry_snapshot(&mut self) {}

    /// Register an adapter, splitting family declarations into logical owners.
    ///
    /// A family adapter may implement several sibling namespaces (compute,
    /// explore, tokens, ...). Each namespace remains independently removable;
    /// registration never changes the operation's owning component.
    pub fn register_shared(&mut self, adapter: Arc<dyn ComponentAdapter>) {
        let declared = adapter.component();
        let mut grouped: BTreeMap<String, Vec<Operation>> = BTreeMap::new();
        let mut declared_ids = BTreeSet::new();
        for operation in &declared.operations {
            assert!(
                declared_ids.insert(operation.id.clone()),
                "duplicate operation in one declaration: {}",
                operation.id
            );
            if let Some(existing) = self.operations.get(&operation.id) {
                // Re-registering the same owner replaces its routes as a unit
                // (including contract versions). A different owner claiming the
                // id must declare the exact same operation or be rejected.
                if existing.component != operation.component {
                    assert!(
                        existing == operation,
                        "conflicting operation registration: {}",
                        operation.id
                    );
                }
            }
            grouped
                .entry(operation.component.clone())
                .or_default()
                .push(operation.clone());
        }
        if grouped.is_empty() {
            self.adapters
                .insert(declared.id.clone(), Arc::clone(&adapter));
            self.components.insert(declared.id.clone(), declared);
            return;
        }
        for (owner, operations) in grouped {
            let replaced: BTreeSet<_> = self.operations.values()
                .filter(|operation| operation.component == owner)
                .map(|operation| operation.id.clone())
                .collect();
            self.additional.retain(|id, _| !replaced.contains(id));
            // A re-registered component replaces its previous routes as one unit:
            // stale operation ids must not outlive the adapter that served them.
            self.operations
                .retain(|_, operation| operation.component != owner);
            for operation in &operations {
                self.operations
                    .insert(operation.id.clone(), operation.clone());
            }
            self.adapters.insert(owner.clone(), Arc::clone(&adapter));
            self.components.insert(
                owner.clone(),
                Component {
                    id: owner,
                    version: declared.version.clone(),
                    operations,
                    non_authorities: declared.non_authorities.clone(),
                },
            );
        }
    }

    /// Register an adapter as an explicit alternate implementation for the
    /// operations it declares. The default route is untouched; callers must
    /// select the variant by name and the result records which one ran.
    pub fn register_variant(
        &mut self,
        variant: &str,
        adapter: Arc<dyn ComponentAdapter>,
    ) -> Result<(), Vec<String>> {
        if variant.trim().is_empty() {
            return Err(vec!["variant 名不能为空".into()]);
        }
        let declared = adapter.component();
        let mut errors = Vec::new();
        for operation in &declared.operations {
            match self.operations.get(&operation.id) {
                Some(existing) => {
                    if existing.inputs != operation.inputs || existing.output != operation.output {
                        errors.push(format!(
                            "variant `{variant}` 的 operation `{}` 与默认实现的输入/输出端口不一致",
                            operation.id
                        ));
                    }
                }
                None => {
                    errors.push(format!(
                        "variant `{variant}` 声明了当前 catalog 不存在的 operation `{}`",
                        operation.id
                    ));
                }
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        for operation in &declared.operations {
            self.variants
                .entry(operation.id.clone())
                .or_default()
                .insert(variant.to_string(), Arc::clone(&adapter));
        }
        Ok(())
    }

    /// Variant names registered for one operation.
    pub fn variants(&self, id: &str) -> Vec<String> {
        self.variants
            .get(id)
            .map(|entries| entries.keys().cloned().collect())
            .unwrap_or_default()
    }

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
        errors.extend(crate::index::composition_check::validate(&definition, self));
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

    /// Current parallel component descriptors.
    pub fn components(&self) -> Vec<Component> {
        self.components.values().cloned().collect()
    }

    /// Operation descriptor by stable id.
    pub fn operation(&self, id: &str) -> Option<&Operation> {
        self.operations.get(id)
    }

    /// Current operation descriptors in deterministic id order.
    pub fn operations(&self) -> Vec<Operation> {
        self.matching_operations(None, None)
    }

    /// Find operations by component id and/or output schema.
    pub fn matching_operations(&self, component: Option<&str>, output_schema: Option<&str>) -> Vec<Operation> {
        self.operations.values().filter(|operation| {
            component.map_or(true, |id| operation.component == id)
                && output_schema.map_or(true, |schema| operation.output.schema == schema)
        }).cloned().collect()
    }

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

    /// Machine-readable catalog including absent-feature explanations.
    pub fn manifest(&self) -> Value {
        let variants: Vec<Value> = self
            .variants
            .iter()
            .flat_map(|(operation, entries)| {
                entries.keys().map(move |variant| {
                    json!({"operation": operation, "variant": variant})
                })
            })
            .collect();
        serde_json::json!({
            "schema": crate::SCHEMA_ASSEMBLY,
            "components": self.components(),
            "operations": self.operations(),
            "variants": variants,
            "authority": "Typed operations declare their own effects. Model writes require explicit invocation. Training and external actions remain caller-owned.",
        })
    }
}

fn validate_inputs(
    operation: &Operation,
    inputs: &BTreeMap<String, crate::TypedValue>,
) -> Result<(), crate::OperationResult> {
    for port in &operation.inputs {
        if port.required && !inputs.contains_key(&port.name) {
            return Err(crate::adapters::adapter::failure(
                operation,
                ResultStatus::NeedsInput,
                "needs_input",
                &port.name,
                format!("missing required `{}`", port.name),
                "bind a typed input or preserve the missing result",
            ));
        }
        if let Some(input) = inputs.get(&port.name) {
            if input.schema != port.schema {
                return Err(crate::adapters::adapter::failure(
                    operation,
                    ResultStatus::Error,
                    "schema_mismatch",
                    &port.name,
                    format!("expected {}, got {}", port.schema, input.schema),
                    "use the declared schema or an explicit, validated adapter/transport",
                ));
            }
        }
    }
    for name in inputs.keys() {
        if !operation.inputs.iter().any(|port| &port.name == name) {
            return Err(crate::adapters::adapter::failure(
                operation,
                ResultStatus::Error,
                "unknown_input",
                name,
                "input is not declared by this operation",
                "remove the binding or update the operation contract",
            ));
        }
    }
    // T2-15：跨端口约束在统一入口重查（与规划器同一实现），
    // exactly_one 类操作不得被双绑定或空绑定放行到组件内部。
    let bound: std::collections::BTreeSet<String> = inputs.keys().cloned().collect();
    if !atlas_assembly_contract::port_constraints_hold(&operation.constraints, &bound) {
        let detail = operation
            .constraints
            .iter()
            .filter(|constraint| {
                !atlas_assembly_contract::port_kind_holds(
                    &constraint.kind,
                    &constraint.ports,
                    &bound,
                )
            })
            .map(|constraint| format!("{}({})", constraint.kind, constraint.ports.join(",")))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(crate::adapters::adapter::failure(
            operation,
            ResultStatus::Error,
            "constraint_violated",
            "inputs",
            format!("cross-port constraint violated: {detail}"),
            "bind exactly the roles the declared constraints require",
        ));
    }
    Ok(())
}
