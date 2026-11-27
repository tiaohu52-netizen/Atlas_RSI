use atlas_assembly::*;
use serde_json::json;
use std::collections::BTreeMap;

fn value(schema: &str, value: serde_json::Value) -> InputValue {
    inline(schema, value)
}

fn named(name: &str, schema: &str) -> InputValue {
    InputValue::Named {
        name: name.into(),
        schema: schema.into(),
    }
}

fn direct(schema: &str, value: serde_json::Value) -> TypedValue {
    TypedValue {
        schema: schema.into(),
        value,
    }
}

fn step(id: &str, operation: &str, inputs: BTreeMap<String, InputValue>) -> CompositionStep {
    CompositionStep {
        id: id.into(),
        operation: operation.into(),
        inputs,
    }
}

fn run(
    catalog: &Catalog,
    inputs: BTreeMap<String, InputValue>,
    steps: Vec<CompositionStep>,
    outputs: Vec<&str>,
) -> CompositionResult {
    compose(
        catalog,
        None,
        &Composition {
            schema: "atlas.assembly.composition/1".into(),
            id: "cross-component-derivation".into(),
            inputs,
            steps,
            outputs: outputs.into_iter().map(Into::into).collect(),
        },
    )
}

fn readout(id: &str, scalar: f64) -> serde_json::Value {
    json!({
        "key": id, "kind": "scalar", "unit": "count", "shape": [1], "values": [scalar],
        "caliber": {
            "estimator": "fixture", "rowset": "fixture", "n": 1,
            "aggregation": "mean", "scope": "not_applicable", "extra": {}
        }
    })
}

#[test]
fn all_existing_computational_families_are_in_one_catalog() {
    let manifest = Catalog::discover().manifest();
    let operations = manifest["operations"].as_array().unwrap();
    for expected in [
        "compute.evaluate",
        "compute.solve",
        "compute.compare",
        "compute.dispatch",
        "compute.instantiate_bound",
        "compute.iterative_refinement",
        "compute.iterative_convergence",
        "space.diagnose",
        "explore.delta",
        "explore.delta_delta",
        "explore.relative",
        "explore.sign",
        "explore.sign_set",
        "selfmeasure.plan",
        "selfmeasure.inspect",
        "ledger.plan_queries",
        "ledger.audit",
        "ledger.build_role",
        "ledger.build_report",
        "ledger.build_program",
        "prescribe.ngram_eval",
        "prescribe.fitness",
        "prescribe.coupling",
        "prescribe.projection",
        "prescribe.variance",
        "prescribe.verdict",
        "merge.analyze",
        "representation.compare",
        "flow.validate",
        "tokens.coverage",
        "backend.resolve",
        "backend.validate_result",
        "role.compute",
        "check.artifact",
        "process.benchmark",
        "semantic.project",
        "structure.canonical.compare",
        "weights.structure",
        "weights.discover",
        "weights.spectrum",
        "quantization.error_envelope",
        "prune.candidates",
        "param_budget.decompose",
        "tokenizer.artifact_census",
        "tokenizer.artifact_overlap",
        "tokenizer.sample_estimate",
        "scaling.fit",
        "spectral.reference",
        "spectral.deviation",
        "numeric.bound",
        "lowrank.bound",
        "normdyn.recurrence",
        "learning.bound",
        "learning.grade",
        "learning.gap",
        "optimizer.stability",
        "optimizer.rate",
        "optimizer.precondition",
        "attention.rope",
        "attention.resolution",
        "attention.saturation",
        "attention.linear_state",
        "attention.gqa",
        "cost.op",
        "cost.io",
        "cost.fusion",
        "cost.checkpoint",
        "cost.ad",
        "equivalence.divergence",
        "equivalence.coverage",
        "routestat.moe_load",
        "learning.local_rademacher",
        "learning.fast_rate",
        "learning.complexity_profile",
        "attention.alibi_decay",
        "attention.rope_extrapolation",
        "attention.length_shift",
        "uncertainty.pce",
        "uncertainty.sobol",
        "uncertainty.morris",
        "uncertainty.matrix_concentration",
        "spectral.eigen_condition",
        "lowrank.randnla",
        "lowrank.sparse_recovery",
        "learning.label_noise",
        "learning.mutual_information",
        "learning.gnn_expressivity",
        "lowrank.tensor_identifiability",
        "lowrank.compressed_sensing_bound",
        "learning.communication_query_lower_bounds",
        "learning.game_complexity",
        "learning.causal_identifiability",
        "learning.dp_composition",
        "optimizer.stationary_point_bound",
        "learning.posterior_contraction",
        "learning.rl_sample_complexity",
        "learning.regret_bound",
        "normdyn.dynamic_isometry",
        "normdyn.activation_sparsity",
        "learning.ntk_gradient_flow",
        "attention.quantized_training",
        "learning.distillation_error",
        "attention.sparse_attention_expressivity",
        "attention.random_feature_attention",
        "normdyn.depth_separation",
        "attention.lipschitz_constant",
        "normdyn.initialization_spectrum",
        "attention.online_softmax_error",
        "attention.positional_algebra",
        "attention.state_space_model",
        "attention.circuit_complexity",
        "analysis.abstract_interpretation",
        "numeric.differential_testing_power",
        "structure.program_synthesis",
        "structure.data_race",
        "numeric.reproducibility",
        "structure.format_semantics",
        "cost.allocator_fragmentation",
        "structure.ssa_form",
        "structure.symbolic_execution",
        "structure.bisimulation",
        "structure.rewriting",
        "structure.optimization_legality",
        "structure.model_checking",
        "structure.program_verification",
        "structure.type_system",
        "compute.approximate_counting",
        "uncertainty.random_walk_mixing",
        "compute.network_flow_duality",
        "learning.online_regret",
        "compute.amortized_analysis",
        "compute.oracle_complexity",
        "cost.cache_io",
        "cost.parallel_complexity",
        "compute.streaming_bound",
        "compute.approximation_ratio",
        "uncertainty.regularization_error",
        "numeric.sde_convergence",
        "cost.fft",
        "uncertainty.mixing_time",
        "uncertainty.covariance_shrinkage",
        "uncertainty.fem_error",
        "cost.fmm",
        "uncertainty.qmc_discrepancy",
        "uncertainty.quadrature_error",
        "compute.pde_stability",
        "compute.ode_stability",
        "numeric.verified_bound",
        "numeric.lattice_reduction",
        "uncertainty.kernel_approximation",
        "cost.multigrid",
        "spectral.matrix_function",
        "compute.lp_complexity",
        "lowrank.tensor_rank",
        "cost.mm_complexity",
        "cost.fill",
        "machine.run",
        "rsi.discovery",
        "rsi.exhaustive",
        "rsi.project",
        "rsi.storage",
        "model.create",
        "model.import",
        "model.tensor",
        "model.inspect",
        "model.lineage",
        "model.capture",
        "model.edit",
        "model.scale_edit",
        "model.mutate",
        "model.crossover",
        "model.search",
        "model.export",
        "model.measure",
        "model.trajectory",
    ] {
        assert!(
            operations
                .iter()
                .any(|operation| operation["id"] == expected),
            "missing operation {expected}"
        );
    }
    // 写操作必须显式登记：只有这里列出的 id 才允许 read_only == false；
    // 其余任何操作静默获得写权限都会在这里被拦下。
    let write_operations = [
        "model.create",
        "model.import",
        "model.edit",
        "model.export",
        "model.scale_edit",
        "model.mutate",
        "model.crossover",
        "model.search",
    ];
    for operation in operations {
        let id = operation["id"].as_str().unwrap_or_default();
        // The exhaustive report includes observed wall time and evaluations per second.
        assert_eq!(operation["deterministic"], id != "rsi.exhaustive", "{id}");
        assert_eq!(
            operation["read_only"],
            !write_operations.contains(&id),
            "operation {id} 的 read_only 与登记不一致"
        );
    }
}

#[test]
fn token_stream_to_ngram_to_delta_to_sign_is_a_real_three_stage_composition() {
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "train".into(),
        value("atlas.token_streams/1", json!([[1, 2, 1, 2]])),
    );
    inputs.insert(
        "holdout".into(),
        value("atlas.token_streams/1", json!([[1, 2, 3, 4]])),
    );
    inputs.insert("order".into(), value("atlas.value.count/1", json!(2)));
    inputs.insert("vocab".into(), value("atlas.value.count/1", json!(8)));
    inputs.insert(
        "a".into(),
        value("atlas.explore_readout/1", readout("a", 2.0)),
    );
    inputs.insert(
        "b".into(),
        value("atlas.explore_readout/1", readout("a", 5.0)),
    );
    let steps = vec![
        step(
            "ngram",
            "prescribe.ngram_eval",
            BTreeMap::from([
                ("train".into(), named("train", "atlas.token_streams/1")),
                ("holdout".into(), named("holdout", "atlas.token_streams/1")),
                ("order".into(), named("order", "atlas.value.count/1")),
                ("vocab_size".into(), named("vocab", "atlas.value.count/1")),
            ]),
        ),
        step(
            "coverage",
            "tokens.coverage",
            BTreeMap::from([(
                "request".into(),
                value(
                    "atlas.tokens.coverage_input/1",
                    json!({
                        "train": [[1, 2, 1, 2]], "holdout": [[1, 2, 3, 4]], "vocab_size": 8, "top_k": 8
                    }),
                ),
            )]),
        ),
        step(
            "difference",
            "explore.delta",
            BTreeMap::from([
                ("a".into(), named("a", "atlas.explore_readout/1")),
                ("b".into(), named("b", "atlas.explore_readout/1")),
            ]),
        ),
        step(
            "sign",
            "explore.sign",
            BTreeMap::from([(
                "delta".into(),
                InputValue::Step {
                    step: "difference".into(),
                    pointer: "".into(),
                    schema: "atlas.explore_delta/1".into(),
                },
            )]),
        ),
    ];
    let result = run(
        &Catalog::discover(),
        inputs,
        steps,
        vec!["ngram", "coverage", "sign"],
    );
    assert!(result.complete, "{:#?}", result);
    let nll = result.outputs["ngram"].value["nll_per_token"]
        .as_f64()
        .unwrap();
    // 首 token 只有 unigram，乘 discount^(order-1)：2/4*0.4=0.2；
    // bigram (1,2) 在训练里出现过 ⇒ 概率 1、NLL 0；3 与 4 未见 ⇒ 0.1/(4+0.1*8)。
    let expected_nll = (-(0.2f64.ln()) - 2.0 * (0.1f64 / 4.8f64).ln()) / 4.0;
    assert!(
        (nll - expected_nll).abs() < 1e-12,
        "nll={nll}, expected={expected_nll}"
    );
    let coverage = &result.outputs["coverage"].value;
    assert_eq!(coverage["train"]["n_tokens"], 4);
    assert_eq!(coverage["holdout"]["n_tokens"], 4);
    assert_eq!(coverage["comparison"]["holdout_unseen_in_train"], 2);
    assert_eq!(coverage["comparison"]["holdout_unseen_rate"], 0.5);
    assert_eq!(result.outputs["sign"].value["n_positions"], 1);
    assert_eq!(result.outputs["sign"].value["n_positive"], 1);
}

#[test]
fn sign_set_keeps_multi_delta_semantics_without_relabelling() {
    let left: atlas_explore::Readout = serde_json::from_value(readout("a", 2.0)).unwrap();
    let right: atlas_explore::Readout = serde_json::from_value(readout("a", 5.0)).unwrap();
    let delta = atlas_explore::delta(&left, &right).unwrap();
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "deltas".into(),
        value("atlas.explore_delta_set/1", json!([delta.clone(), delta])),
    );
    let result = run(
        &Catalog::discover(),
        inputs,
        vec![step(
            "sign",
            "explore.sign_set",
            BTreeMap::from([(
                "deltas".into(),
                named("deltas", "atlas.explore_delta_set/1"),
            )]),
        )],
        vec!["sign"],
    );
    assert!(result.complete, "{:#?}", result);
    assert_eq!(result.outputs["sign"].value["n_positive"], 2);
    assert_eq!(result.outputs["sign"].value["n_unanimous"], 1);
}

#[test]
fn compute_consumes_a_previous_computation_and_preserves_needs_backend() {
    let computation = json!({
        "schema": "atlas.computation/2",
        "id": "assembly-two-stage",
        "objects": [{"id": "m", "kind": "model", "identity": {"modules": ["embed", "block.0", "block.1"]}, "visibility": "white"}],
        "nodes": [
            {"id": "modules", "op": "atlas.object.facet", "level": "l1", "args": [{"port": "model", "object": "m"}], "params": {"facet": "modules"}, "outputs": [{"name": "modules", "identity": {"unit": "module", "estimator": "atlas.internal"}}]},
            {"id": "count", "op": "atlas.length", "level": "l2", "args": [{"port": "items", "node": "modules", "output": "modules"}], "outputs": [{"name": "count", "identity": {"unit": "count", "estimator": "atlas.internal"}}]}
        ],
        "outputs": [{"id": "o.modules", "node": "count", "port": "count", "quantity": "model.modules", "pathway": "declaration", "scope": "not_applicable", "unit": "count", "estimator": "atlas.internal", "model": "m"}]
    });
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "computation".into(),
        value("atlas.computation/2", computation),
    );
    let first = run(
        &Catalog::discover(),
        inputs.clone(),
        vec![
            step(
                "sum",
                "compute.evaluate",
                BTreeMap::from([(
                    "computation".into(),
                    named("computation", "atlas.computation/2"),
                )]),
            ),
            step(
                "dispatch",
                "compute.dispatch",
                BTreeMap::from([(
                    "computation".into(),
                    named("computation", "atlas.computation/2"),
                )]),
            ),
        ],
        vec!["sum", "dispatch"],
    );
    assert!(first.complete, "{:#?}", first);
    assert_eq!(first.outputs["sum"].value["outputs"][0]["value"], 3.0);
    assert!(first.outputs["dispatch"].value["needs_backend"]
        .as_array()
        .unwrap()
        .is_empty());

    let mut inputs = BTreeMap::new();
    inputs.insert("computation".into(), value("atlas.computation/2", json!({
        "schema": "atlas.computation/2", "id": "external-computation",
        "objects": [{"id": "m", "kind": "model", "identity": {"modules": ["embed"]}, "visibility": "white"}],
        "nodes": [{"id": "obs", "op": "external.read", "level": "l0", "args": [], "outputs": [{"name": "obs", "identity": {"unit": "nat", "estimator": "external"}}]}],
        "outputs": [{"id": "o.obs", "node": "obs", "port": "obs", "quantity": "model.obs", "pathway": "external", "scope": "not_applicable", "unit": "nat", "estimator": "external", "model": "m"}]
    })));
    let second = run(
        &Catalog::discover(),
        inputs,
        vec![step(
            "external",
            "compute.evaluate",
            BTreeMap::from([(
                "computation".into(),
                named("computation", "atlas.computation/2"),
            )]),
        )],
        vec!["external"],
    );
    assert!(second.complete, "{:#?}", second);
    assert_eq!(
        second.outputs["external"].value["outputs"][0]["status"],
        "needs_backend"
    );
    assert!(second.outputs["external"].value["outputs"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("external.read"));
}

#[test]
fn missing_upstream_and_missing_component_do_not_produce_downstream_values() {
    let catalog = Catalog::discover();
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "a".into(),
        value("atlas.explore_readout/1", readout("a", 2.0)),
    );
    let result = run(
        &catalog,
        inputs,
        vec![
            step(
                "difference",
                "explore.delta",
                BTreeMap::from([
                    ("a".into(), named("a", "atlas.explore_readout/1")),
                    (
                        "b".into(),
                        InputValue::Missing {
                            schema: "atlas.explore_readout/1".into(),
                            reason: "awaiting measured arm".into(),
                        },
                    ),
                ]),
            ),
            step(
                "sign",
                "explore.sign",
                BTreeMap::from([(
                    "delta".into(),
                    InputValue::Step {
                        step: "difference".into(),
                        pointer: "".into(),
                        schema: "atlas.explore_delta/1".into(),
                    },
                )]),
            ),
            step("unknown", "not_installed.compute", BTreeMap::new()),
        ],
        vec!["difference", "sign", "unknown"],
    );
    assert!(!result.complete);
    assert!(result.outputs.is_empty());
    for receipt in &result.steps {
        assert_ne!(receipt.result.status, ResultStatus::Ready);
        assert!(receipt.result.output.is_none());
        assert!(!receipt.result.issues.is_empty());
    }
}

#[test]
fn downstream_semantic_and_role_adapters_are_real() {
    // The semantic operation is routed by the catalog; its own contract tests
    // cover projection arithmetic. The recovered full invoke fixture was only
    // a fragment, so this integration test checks the route without pretending
    // to replay a measurement we do not have.
    assert!(Catalog::discover().operation("semantic.project").is_some());

    let role_inputs = BTreeMap::from([(
        "input".into(),
        direct(
            atlas_role::SCHEMA_IMPACT_INPUT,
            json!({
                "schema": "atlas.role.impacts.input/1",
                "records": [{"id": "region-a", "delta_loss": 1.0, "delta_loss_per_batch": [1, 1], "cost_forward": 4.0, "p": 0.05}]
            }),
        ),
    )]);
    let role = Catalog::discover().invoke("role.compute", &role_inputs);
    assert_eq!(role.status, ResultStatus::Ready, "{:#?}", role);
    assert_eq!(
        role.output.unwrap().value["priorities"][0]["priority"],
        0.25
    );
}

#[test]
fn weights_structure_routes_the_datafied_name_matcher() {
    // llama 家族合成索引（索引级事实，无载荷）：期望层类型分布与 FIXTURE_SPECS 一致。
    let mut tensors = serde_json::Map::new();
    tensors.insert("token_embd.weight".into(), json!([512, 128]));
    tensors.insert("output_norm.weight".into(), json!([512]));
    tensors.insert("output.weight".into(), json!([512, 128]));
    for i in 0..12 {
        let pre = format!("blk.{i}.");
        for (name, dims) in [
            ("attn_norm.weight", json!([512])),
            ("post_attention_norm.weight", json!([512])),
            ("attn_q.weight", json!([512, 512])),
            ("attn_k.weight", json!([512, 128])),
            ("attn_v.weight", json!([512, 128])),
            ("attn_output.weight", json!([512, 512])),
            ("ffn_gate.weight", json!([512, 128])),
            ("ffn_up.weight", json!([512, 128])),
            ("ffn_down.weight", json!([128, 512])),
        ] {
            tensors.insert(format!("{pre}{name}"), dims);
        }
    }
    let inputs = BTreeMap::from([(
        "index".into(),
        direct(
            atlas_weights::schema::SCHEMA_WEIGHT_INDEX,
            json!({
                "schema": "atlas.weight_index/1",
                "origin": "fixture:dense_llama",
                "kind": "gguf",
                "metadata": {
                    "general.architecture": "llama",
                    "llama.block_count": 12,
                    "llama.embedding_length": 512,
                    "llama.attention.head_count": 4,
                    "llama.attention.head_count_kv": 1,
                    "llama.context_length": 256,
                    "tokenizer.ggml.tokens.length": 128
                },
                "tensors": tensors
            }),
        ),
    )]);
    let result = Catalog::discover().invoke("weights.structure", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{:#?}", result);
    let value = result.output.unwrap().value;
    assert_eq!(value["architecture"], "llama");
    assert_eq!(value["n_layers"], 12);
    assert_eq!(value["n_unmapped"], 0);
    assert_eq!(
        value["layer_kinds"],
        json!({"attention-like+mlp-like+norm-like": 12})
    );
    assert_eq!(value["width"], 512);
    assert_eq!(value["vocab_size"], 128);
}

#[test]
fn weights_discover_returns_shape_candidates_without_family_registration() {
    let mut tensors = serde_json::Map::new();
    for layer in 0..3 {
        for expert in 0..4 {
            let prefix = format!("opaque.{layer}.{expert}");
            tensors.insert(format!("{prefix}.a"), json!([8, 16]));
            tensors.insert(format!("{prefix}.b"), json!([16, 8]));
        }
    }
    let inputs = BTreeMap::from([(
        "index".into(),
        direct(
            atlas_weights::schema::SCHEMA_WEIGHT_INDEX,
            json!({
                "schema": "atlas.weight_index/1",
                "origin": "fixture:anonymous-shapes",
                "kind": "safetensors",
                "metadata": {},
                "tensors": tensors
            }),
        ),
    )]);
    let result = Catalog::discover().invoke("weights.discover", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(
        output.schema,
        atlas_weights::schema::SCHEMA_WEIGHT_DISCOVERY
    );
    assert_eq!(output.value["tensor_count"], 24);
    assert!(output.value["numeric_slot_bundles"]
        .as_array()
        .unwrap()
        .iter()
        .any(|bundle| {
            bundle["coordinate_rank"] == 2
                && bundle["instances"] == 12
                && bundle["shape_consistent"] == true
        }));
}

#[test]
fn disabled_optional_components_are_missing_not_unknown() {
    let mut catalog = Catalog::new();
    struct Unavailable;
    impl ComponentAdapter for Unavailable {
        fn component(&self) -> Component {
            Component {
                id: "unavailable".into(),
                version: "1".into(),
                operations: vec![operation(
                    "unavailable",
                    "compute",
                    &[],
                    ("result", "atlas.value.json/1", "declared output"),
                    false,
                    Some("enable its backend"),
                )],
                non_authorities: vec!["model execution".into()],
            }
        }
        fn invoke(&self, _: &Operation, _: &BTreeMap<String, TypedValue>) -> OperationResult {
            panic!("an unavailable operation must not be invoked")
        }
    }
    catalog.register(Unavailable);
    let result = catalog.invoke("unavailable.compute", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::NeedsComponent);
    assert_eq!(result.issues[0].code, "unavailable");
}

/// 待复算的比较声明：两侧身份一致，容差显式给出（Atlas 不预置容差）。
fn comparison_declaration(left: f64, right: f64) -> serde_json::Value {
    json!({
        "schema": "atlas.comparison/1",
        "id": "assembly-compare",
        "attempted_operation": "atlas.compare.equal_within_tolerance",
        "left": {
            "artifact": "fixture://left", "output": "o.value",
            "identity": {"quantity": "fixture.value", "scope": "n/a", "unit": "ratio", "estimator": "fixture"},
            "value": left
        },
        "right": {
            "artifact": "fixture://right", "output": "o.value",
            "identity": {"quantity": "fixture.value", "scope": "n/a", "unit": "ratio", "estimator": "fixture"},
            "value": right
        },
        "relation": {
            "relation": "equal_within_tolerance",
            "domain": "fixture 域",
            "tolerance": 1e-9,
            "proof_input": {
                "argv": ["atlas", "check", "fixture"],
                "dataset": "fixture://comparison"
            }
        },
        "execution_status": "ok",
        "payload_kind": "point",
        "relation_outcome": "undetermined",
        "transport_candidate": "not_required",
        "transport_validation": "not_applicable",
        "unexplained": [],
        "provenance": {
            "produced_by": "assembly test",
            "argv": ["atlas", "compute", "compare", "fixture://left", "fixture://right"],
            "meta": {
                "derivation": {"kind": "fixture-comparison", "version": "1"},
                "claim_boundary": {"level": "synthetic", "statement": "fixture comparison only"}
            }
        }
    })
}

fn compare(declaration: serde_json::Value) -> OperationResult {
    let inputs = BTreeMap::from([(
        "comparison".into(),
        direct("atlas.comparison/1", declaration),
    )]);
    Catalog::discover().invoke("compute.compare", &inputs)
}

#[test]
fn compute_compare_recomputes_the_relation_and_keeps_caller_declared_gaps() {
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["unexplained"] = json!(["调用方声明的缺口：拒绝把候选映射升级为已验证"]);
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Ready, "{:#?}", compared);
    let comparison = compared.output.unwrap().value;
    assert_eq!(
        comparison["relation_outcome"],
        "approximate_within_tolerance"
    );
    assert_eq!(comparison["difference"], 0.0);
    assert_eq!(
        comparison["unexplained"],
        json!(["调用方声明的缺口：拒绝把候选映射升级为已验证"])
    );

    // 缺容差时 verdict 自己产生缺口；调用方的缺口追加在后，不替换它。
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["relation"]
        .as_object_mut()
        .unwrap()
        .remove("tolerance");
    declaration["unexplained"] = json!(["调用方声明的缺口"]);
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Ready, "{:#?}", compared);
    let comparison = compared.output.unwrap().value;
    assert_eq!(comparison["relation_outcome"], "undetermined");
    assert_eq!(comparison["execution_status"], "undetermined");
    assert_eq!(
        comparison["unexplained"],
        json!(["tolerance", "调用方声明的缺口"])
    );
}

#[test]
fn compute_compare_keeps_evidenced_external_relation_claims_instead_of_downgrading_them() {
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["relation"] = json!({
        "relation": "external_two_one_sided_test",
        "domain": "fixture 域",
        "proof": "preregistration:fixture",
        "meta": {
            "proof_input": {
                "argv": ["atlas", "check", "fixture"],
                "dataset": "fixture://comparison"
            }
        }
    });
    declaration["attempted_operation"] = json!("atlas.compare.external_two_one_sided_test");
    declaration["relation_outcome"] = json!("empirical_equivalence_supported");
    declaration["reference"] =
        json!({"kind": "ideal", "value": 0.0, "unit": "ratio", "source": "fixture-null"});
    declaration["uncertainty"] = json!({"kind": "external", "source": "fixture-ci"});
    declaration["unexplained"] = json!(["外部检验由声明方执行，Atlas 不复算"]);
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Ready, "{:#?}", compared);
    let comparison = compared.output.unwrap().value;
    assert_eq!(
        comparison["relation_outcome"],
        "empirical_equivalence_supported"
    );
    assert!(comparison["unexplained"][0]
        .as_str()
        .unwrap()
        .contains("external_two_one_sided_test"));
    assert_eq!(
        comparison["unexplained"][1],
        "外部检验由声明方执行，Atlas 不复算"
    );

    // 外部统计结论不是口号：缺 reference / uncertainty / proof 必须被自检拒绝。
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["relation"] = json!({"relation": "external_two_one_sided_test", "domain": "fixture 域", "proof": "preregistration:fixture"});
    declaration["relation_outcome"] = json!("empirical_equivalence_supported");
    declaration["uncertainty"] = json!({"kind": "external", "source": "fixture-ci"});
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Error, "{:#?}", compared);
    assert_eq!(compared.issues[0].code, "comparison_self_check");
    assert!(
        compared.issues[0].message.contains("reference"),
        "{:#?}",
        compared
    );
}

#[test]
fn compute_compare_rejects_self_contradictory_evidence_instead_of_stamping_it() {
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["unexplained"] = json!([""]);
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Error, "{:#?}", compared);
    assert_eq!(compared.issues[0].code, "comparison_self_check");
    assert!(
        compared.issues[0].message.contains("unexplained[0]"),
        "{:#?}",
        compared
    );

    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["transport_validation"] = json!("validated");
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Error, "{:#?}", compared);
    assert_eq!(compared.issues[0].code, "comparison_self_check");
    assert!(
        compared.issues[0].message.contains("reference"),
        "{:#?}",
        compared
    );
}
// —— 2026-11-03 接入的四个组件：inquiry / capability / uncertainty / provenance ——
// 这些测试只钉住**接线与目录注入**：判定内核的硬规则在各自 crate 的 tests 里。

const NEW_COMPONENT_OPERATIONS: [&str; 13] = [
    "inquiry.define",
    "inquiry.plan",
    "inquiry.answer",
    "inquiry.refine",
    "capability.negotiate",
    "capability.explain",
    "capability.route",
    "uncertainty.declare",
    "uncertainty.propagate",
    "uncertainty.explain",
    "provenance.resolve",
    "provenance.witness",
    "provenance.compare",
];

#[test]
fn the_four_wired_components_are_in_the_default_catalog() {
    let catalog = Catalog::discover();
    for id in NEW_COMPONENT_OPERATIONS {
        let operation = catalog
            .operation(id)
            .unwrap_or_else(|| panic!("`{id}` 不在默认目录"));
        assert_eq!(
            operation.availability,
            Availability::Ready,
            "{id} 应当可路由"
        );
        // 端口 schema 必须是注册表里真实存在的 kind（由 registry 侧的闸保证）。
        for port in operation
            .inputs
            .iter()
            .chain(std::iter::once(&operation.output))
        {
            assert!(
                port.schema.starts_with("atlas."),
                "{id} 端口 {port:?} 没有契约"
            );
        }
    }
    // 只扩充不缩窄：原有组件一个都不能少。
    for component in [
        "compute",
        "envelope",
        "task",
        "witness",
        "structure",
        "weights",
    ] {
        assert!(
            catalog.components().iter().any(|item| item.id == component),
            "组件 `{component}` 被接线挤掉了"
        );
    }
}

#[test]
fn inquiry_plan_resolves_against_the_injected_registered_catalog() {
    // 计划引用的是目录里**真实存在**的 operation 与端口名；未注册的那条必须点名。
    let request = json!({
        "schema": "atlas.inquiry_request/1",
        "inquiry": {
            "schema": "atlas.inquiry/1",
            "id": "wiring.check",
            "question_kind": "react",
            "statement": "这个合成推导值是多少？",
            "answer_form": "value",
            "required_evidence": "computed",
            "unknowns": [{"name": "sum", "quantity": "fixture.sum"}],
            "steps": [
                {"id": "eval", "operation": "compute.evaluate", "serves": "sum",
                 "inputs": {"computation": "literal:{}"}},
                {"id": "fwd", "operation": "model.forward", "serves": "sum"}
            ]
        }
    });
    let inputs = BTreeMap::from([("request".into(), direct("atlas.inquiry_request/1", request))]);
    let planned = Catalog::discover().invoke("inquiry.plan", &inputs);
    assert_eq!(planned.status, ResultStatus::Ready, "{:#?}", planned);
    let plan = planned.output.unwrap().value;
    assert_eq!(plan["catalog_origin"], "registered_catalog", "{plan:#?}");
    assert!(
        plan["catalog_operations"].as_u64().unwrap() >= 71,
        "{plan:#?}"
    );
    assert_eq!(
        plan["steps"][0]["catalog_availability"], "ready",
        "{plan:#?}"
    );
    assert_eq!(
        plan["steps"][1]["status"], "unregistered_operation",
        "{plan:#?}"
    );
    assert_eq!(plan["execution"], "not_started", "计划本身从不执行任何东西");
    assert!(plan["unregistered_operations"]
        .as_array()
        .unwrap()
        .contains(&json!("model.forward")));
}

#[test]
fn inquiry_answer_without_observations_keeps_the_definition_and_stays_unanswered() {
    // 没有任何实测回执 ⇒ 只能部分答案 / needs_backend，绝不产出 answered。
    let inquiry = json!({
        "schema": "atlas.inquiry/1", "id": "wiring.answer", "question_kind": "reflect",
        "statement": "真实模型上这个量是多少？", "answer_form": "value",
        "required_evidence": "measured",
        "unknowns": [{"name": "y", "quantity": "readout.nll"}],
        "steps": [{"id": "s1", "operation": "model.forward", "serves": "y", "predicted": 0.5}]
    });
    let plan = json!({"schema": "atlas.inquiry_plan/1", "inquiry": "wiring.answer",
                      "status": "needs_backend",
                      "steps": [{"id": "s1", "operation": "model.forward", "serves": "y",
                                 "required_evidence": "measured", "status": "needs_backend",
                                 "catalog_availability": "absent", "predicted": 0.5}],
                      "edges": [],
                      "catalog_origin": "declared", "catalog_operations": 0,
                      "unregistered_operations": [], "deferred_steps": [],
                      "unserved_unknowns": [], "evidence_note": "x", "execution": "not_started"});
    let request = json!({"schema": "atlas.inquiry_request/1", "inquiry": inquiry, "plan": plan});
    let inputs = BTreeMap::from([("request".into(), direct("atlas.inquiry_request/1", request))]);
    let answered = Catalog::discover().invoke("inquiry.answer", &inputs);
    let value = answered.output.as_ref().unwrap().value.clone();
    assert_ne!(value["status"], json!("answered"), "{value:#?}");
    assert_eq!(
        value["evidence_ceiling"], "none",
        "无回执就没有证据上限可声称"
    );
    assert!(value["candidates"].as_array().unwrap().is_empty());
    assert_eq!(
        value["inquiry_definition"]["id"], "wiring.answer",
        "定义必须原样保留"
    );
    assert_eq!(
        value["predictions"].as_array().unwrap().len(),
        1,
        "预测要登记，不能当证据"
    );
}

#[test]
fn capability_negotiate_names_the_blocked_declaration_instead_of_answering() {
    // 「参数面可读」不等于「前向可执行」：declared 的非 ready 状态必须原样传播成阻塞边。
    let request = json!({
        "schema": "atlas.capability_request/1", "id": "wiring.capability",
        "question": "这个模型能跑前向吗？",
        "targets": [{"quantity": "readout.logits", "required_surfaces": ["activations"],
                     "requires_model_access": true}],
        "surfaces": [{"surface": "activations", "status": "not_ready",
                      "declared": {"execution": "not_ready"}}],
        "required_evidence": "measured"
    });
    let inputs = BTreeMap::from([(
        "request".into(),
        direct("atlas.capability_request/1", request),
    )]);
    let catalog = Catalog::discover();
    let negotiated = catalog.invoke("capability.negotiate", &inputs);
    assert_eq!(negotiated.status, ResultStatus::Ready, "{:#?}", negotiated);
    let contract = negotiated.output.as_ref().unwrap().value.clone();
    assert_eq!(
        contract["targets"][0]["status"], "needs_backend",
        "{contract:#?}"
    );
    assert!(!contract["targets"][0]["gaps"]
        .as_array()
        .unwrap()
        .is_empty());
    assert_eq!(
        contract["question"], "这个模型能跑前向吗？",
        "能力不足不删问题"
    );

    // 解释只摊开缺口，不新增判定。
    let explain_inputs = BTreeMap::from([(
        "contract".into(),
        direct("atlas.capability_contract/1", contract),
    )]);
    let explained = catalog.invoke("capability.explain", &explain_inputs);
    assert_eq!(explained.status, ResultStatus::Ready, "{:#?}", explained);

    // 没有任何目标量 ⇒ undetermined，不是 answerable。
    let empty = json!({"schema": "atlas.capability_request/1", "id": "wiring.capability.empty"});
    let result = catalog.invoke(
        "capability.negotiate",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.capability_request/1", empty),
        )]),
    );
    assert_eq!(result.output.unwrap().value["status"], "undetermined");
}

#[test]
fn uncertainty_propagate_refuses_to_assume_independence() {
    let request = json!({
        "schema": "atlas.error_budget_request/1", "id": "wiring.budget", "target": "f2",
        "inputs": [
            {"name": "a", "value": 1.0, "unit": "scalar", "components": ["sa"]},
            {"name": "b", "value": 2.0, "unit": "scalar", "components": ["sb"]}
        ],
        "derivation": [
            {"id": "f1", "formula": "formula f1(a: scalar, b: scalar) -> scalar = a + b", "unit": "scalar", "depends": ["a", "b"]},
            {"id": "f2", "formula": "formula f2(f1: scalar) -> scalar = 2 * f1", "unit": "scalar", "depends": ["f1"]}
        ],
        "components": [
            {"name": "sa", "kind": "measurement", "applies_to": ["a"],
             "uncertainty": {"kind": "sd", "value": 0.1, "unit": "scalar", "n": 10, "method": "fixture"}},
            {"name": "sb", "kind": "measurement", "applies_to": ["b"],
             "uncertainty": {"kind": "sd", "value": 0.2, "unit": "scalar", "n": 10, "method": "fixture"}}
        ]
    });
    let catalog = Catalog::discover();
    let inputs = BTreeMap::from([(
        "request".into(),
        direct("atlas.error_budget_request/1", request),
    )]);
    let declared = catalog.invoke("uncertainty.declare", &inputs);
    assert_eq!(declared.status, ResultStatus::Ready, "{:#?}", declared);
    let propagated = catalog.invoke("uncertainty.propagate", &inputs);
    assert_eq!(propagated.status, ResultStatus::Ready, "{:#?}", propagated);
    let budget = propagated.output.as_ref().unwrap().value.clone();
    assert_eq!(budget["independence"], "not_assumed", "{budget:#?}");
    assert!(budget["undeclared_pairs"].as_array().unwrap().len() >= 1);
    assert!(
        budget["distribution"]["sd"].is_null(),
        "未声明相关性就不给合成标准差"
    );
    assert_eq!(budget["value"], 6.0, "目标值仍由公式 AST 算出");

    let explain_inputs =
        BTreeMap::from([("budget".into(), direct("atlas.error_budget/1", budget))]);
    let explained = catalog.invoke("uncertainty.explain", &explain_inputs);
    assert_eq!(explained.status, ResultStatus::Ready, "{:#?}", explained);
}

#[test]
fn provenance_witness_and_resolve_refuse_to_invent_identity() {
    // 没有见证来源 ⇒ 不出见证，也不产出一条空身份顶替。
    let empty = json!({
        "schema": "atlas.provenance_witness_request/1", "subject": "fixture.weights",
        "digest_algorithms": [{"name": "sha256", "hex_length": 64}], "sources": []
    });
    let catalog = Catalog::discover();
    let result = catalog.invoke(
        "provenance.witness",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.provenance_witness_request/1", empty),
        )]),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert_eq!(result.issues[0].code, "no_witness");
    assert!(result.output.is_none(), "缺失误报成答案就是违规");

    // 有内容 ⇒ 出可复算见证，强度按声明的算法长度分级。
    let content = json!({
        "schema": "atlas.provenance_witness_request/1", "subject": "fixture.weights",
        "digest_algorithms": [{"name": "sha256", "hex_length": 64}],
        "sources": [{"content": {"name": "fixture", "shape": [2, 2]}}],
        "locator": "fixture://weights"
    });
    let witnessed = catalog.invoke(
        "provenance.witness",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.provenance_witness_request/1", content),
        )]),
    );
    assert_eq!(witnessed.status, ResultStatus::Ready, "{witnessed:#?}");
    let witness_value = witnessed.output.unwrap().value;
    assert_eq!(witness_value["basis"], "computed");
    assert_eq!(witness_value["strength"], "full_content_digest");

    // 只有名字证据 + 缺适用维度 ⇒ 整体 undetermined，逐 subject 判定保留。
    let resolve = json!({
        "schema": "atlas.provenance_request/1", "id": "wiring.provenance",
        "digest_algorithms": [{"name": "sha256", "hex_length": 64}],
        "subjects": [{"subject": "model.weights",
                      "left": {"name": "same-name"}, "right": {"name": "same-name"}}],
        "dimensions": [{"name": "corpus", "left": null, "right": null}]
    });
    let resolved = catalog.invoke(
        "provenance.resolve",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.provenance_request/1", resolve),
        )]),
    );
    assert_eq!(resolved.status, ResultStatus::Ready, "{:#?}", resolved);
    let resolution = resolved.output.as_ref().unwrap().value.clone();
    assert_eq!(resolution["status"], "undetermined", "{resolution:#?}");
    assert_eq!(
        resolution["subjects"][0]["verdict"]["status"], "unknown",
        "同名不证明同一"
    );
    assert_eq!(resolution["subjects"][0]["left"]["strength"], "missing");

    // 直接比较两侧已解析身份：短摘要相等也只给 unknown，不升级为 same。
    let compare = json!({
        "schema": "atlas.identity_compare_request/1",
        "digest_algorithms": [{"name": "sha256", "hex_length": 64}],
        "left": {"schema": "atlas.identity/1", "subject": "s", "basis": "declared",
                 "strength": "short_or_declared", "digest": "abcdef0123", "algorithm": "sha256"},
        "right": {"schema": "atlas.identity/1", "subject": "s", "basis": "declared",
                  "strength": "short_or_declared", "digest": "abcdef0123", "algorithm": "sha256"}
    });
    let compared = catalog.invoke(
        "provenance.compare",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.identity_compare_request/1", compare),
        )]),
    );
    assert_eq!(compared.status, ResultStatus::Ready, "{:#?}", compared);
    assert_eq!(
        compared.output.unwrap().value["verdict"]["status"],
        "unknown",
        "短摘要相等不得升级为 same"
    );
}
