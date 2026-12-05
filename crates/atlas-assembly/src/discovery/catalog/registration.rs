//! 目录登记面：组件发现、适配器注册、实时提升与 worker 桥绑定。

use super::*;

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
        #[cfg(feature = "handcalc_components")]
        catalog.register(crate::handcalc_components::HandcalcComponents);
        // W7 web 组件：面板声明与诚实校验的唯一来源（只声明与校验，不渲染）。
        #[cfg(feature = "web_components")]
        catalog.register(crate::adapters::web_components::WebComponents);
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
        #[cfg(feature = "train_components")]
        catalog.register(crate::adapters::train_components::TrainComponents);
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
}
