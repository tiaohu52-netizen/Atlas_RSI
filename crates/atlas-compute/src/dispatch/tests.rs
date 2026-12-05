    use super::*;
    use crate::contract::{
        Computation, ComputationInput, ComputationNode, ComputationOutput, ComputationProvenance,
        ComputeStatus, NodeArg, NodePort, OutputResult,
    };
    use atlas_core::Scope;

    /// 四行语料，写进临时目录。
    ///
    /// 以前这里指向一个旧工作区的绝对路径，那让测试依赖
    /// 「某台机器上恰好存在那个文件」：换机器就变成 internal 读不到语料、
    /// 外部值全被采纳，断言跟着错。测试自己的夹具必须自己造。
    fn corpus_uri() -> String {
        let dir = std::env::temp_dir().join(format!(
            "atlas-compute-dispatch-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("建临时目录");
        let path = dir.join("sample.txt");
        std::fs::write(&path, "a\nb\nc\nd\n").expect("写语料");
        path.to_string_lossy().to_string()
    }

    fn input(id: &str, uri: &str) -> ComputationInput {
        ComputationInput {
            id: id.to_string(),
            role: "corpus".to_string(),
            object: None,
            uri: Some(uri.to_string()),
            format: Some("text_utf8".to_string()),
            fingerprint: None,
            unit: None,
            value: None,
            tensor: None,
            uncertainty: None,
            meta: Map::new(),
        }
    }

    fn node(id: &str, op: &str, args: Vec<NodeArg>, unit: Unit, port: &str) -> ComputationNode {
        ComputationNode {
            id: id.to_string(),
            op: op.to_string(),
            level: if op.to_string().starts_with("atlas.") {
                crate::identity::Level::L2
            } else {
                crate::identity::Level::L1
            },
            operand_identity: None,
            args,
            params: Map::new(),
            outputs: vec![NodePort::new(port.to_string(), unit)],
            meta: Map::new(),
        }
    }

    fn arg_input(id: &str) -> NodeArg {
        NodeArg {
            port: "corpus".to_string(),
            input: Some(id.to_string()),
            node: None,
            object: None,
            output: String::new(),
            meta: Map::new(),
        }
    }

    fn output(id: &str, node: &str, quantity: &str, unit: Unit) -> ComputationOutput {
        ComputationOutput {
            id: id.to_string(),
            node: node.to_string(),
            port: String::new(),
            quantity: quantity.to_string(),
            pathway: Some("test".to_string()),
            scope: Some(Scope::Train),
            unit: Some(unit),
            estimator: Some("test".to_string()),
            model: None,
            corpus: None,
            condition: None,
            variable: None,
            task: None,
            frame: None,
            require_reference: false,
            reference: None,
            uncertainty: None,
            meta: Map::new(),
        }
    }

    fn computation() -> Computation {
        Computation {
            schema: crate::SCHEMA_COMPUTATION.to_string(),
            id: "merge".to_string(),
            inputs: vec![input("c0", &corpus_uri())],
            objects: Vec::new(),
            nodes: vec![
                node(
                    "lines",
                    "corpus.line_count",
                    vec![arg_input("c0")],
                    Unit::Count,
                    "count",
                ),
                node(
                    "entropy",
                    "model.attention_entropy",
                    vec![],
                    Unit::Nat,
                    "entropy",
                ),
            ],
            outputs: vec![
                output("o.lines", "lines", "corpus.line_count", Unit::Count),
                output("o.entropy", "entropy", "model.attention_entropy", Unit::Nat),
            ],
            provenance: ComputationProvenance::default(),
            meta: Map::new(),
        local_formulas: Vec::new(),
        }
    }

    fn attest_external_result(
        result: &mut ComputationResult,
        request: &ComputationDispatch,
        backend: &str,
    ) {
        result.provenance.receipt = Some(crate::contract::ExecutionReceipt {
            backend: backend.to_string(),
            request_digest: crate::contract::ExecutionReceipt::request_digest(request),
            computation: result.computation.clone(),
            shard: None,
            inputs_digest: crate::contract::ExecutionReceipt::resolved_inputs_digest(&request.resolved),
            outputs_digest: crate::contract::ExecutionReceipt::outputs_digest(&result.outputs),
            attempt: "fixture-attempt-1".to_string(),
            independent: true,
            meta: Map::new(),
        });
    }

    fn output_result(
        id: &str,
        status: BackendStatus,
        value: Option<Value>,
        unit: Unit,
    ) -> OutputResult {
        OutputResult {
            id: id.to_string(),
            quantity: if id == "o.lines" {
                "corpus.line_count".to_string()
            } else {
                "model.attention_entropy".to_string()
            },
            pathway: "test".to_string(),
            scope: Scope::Train,
            unit: Some(unit),
            estimator: "test".to_string(),
            model: None,
            corpus: None,
            condition: None,
            variable: None,
            task: None,
            frame: None,
            level: crate::identity::Level::L2,
            reference: None,
            uncertainty: None,
            undetermined: None,
            derivation: Some(crate::contract::Derivation {
                local_formulas_digest: None,
                value: value.clone(),
                method: serde_json::json!({"fixture": "external-result"}).to_string(),
                inputs: Vec::new(),
                reference: None,
                uncertainty: None,
                provenance: crate::contract::DerivationProvenance {
                    computation: "merge".to_string(),
                    node: id.to_string(),
                    port: "value".to_string(),
                    evaluator: "fixture.external".to_string(),
                },
                claim_boundary: crate::contract::ClaimBoundary {
                    level: crate::identity::Level::L2,
                    statement: "fixture test result only".to_string(),
                },
            }),
            status: status.clone(),
            value,
            kind: crate::value::ValueKind::Point,
            values: Vec::new(),
            min: None,
            max: None,
            reason: if status.is_ok() {
                None
            } else {
                Some("外部没有实现".to_string())
            },
            meta: Map::new(),
        }
    }

    #[test]
    fn dispatch_carries_the_whole_package_and_resolved_values() {
        let computation = computation();
        let internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        let dispatch = build(&computation, &internal);
        assert!(
            dispatch.violations().is_empty(),
            "{:?}",
            dispatch.violations()
        );
        assert_eq!(dispatch.computation.id, "merge");
        assert_eq!(
            dispatch.resolved["lines"]["count"].value,
            serde_json::json!(4)
        );
        assert_eq!(dispatch.needs_backend[0].node, "entropy");
    }

    #[test]
    fn merge_adopts_external_values_for_gaps() {
        let computation = computation();
        let mut internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        // 内部一侧没有耗时读数：总耗时不可知，不能按 0 相加。
        internal.result.provenance.elapsed_ms = None;
        let dispatch = build(&computation, &internal);
        let mut external = ComputationResult {
            schema: crate::SCHEMA_COMPUTATION_RESULT.to_string(),
            computation: "merge".to_string(),
            status: ComputeStatus::Ok,
            outputs: vec![
                output_result(
                    "o.lines",
                    BackendStatus::Ok,
                    Some(serde_json::json!(4)),
                    Unit::Count,
                ),
                output_result(
                    "o.entropy",
                    BackendStatus::Ok,
                    Some(serde_json::json!(0.75)),
                    Unit::Nat,
                ),
            ],
            provenance: EvaluationProvenance {
                evaluator: "fixture".to_string(),
                elapsed_ms: Some(2),
                ..EvaluationProvenance::default()
            },
            meta: Map::new(),
        };
        attest_external_result(&mut external, &dispatch, "fixture");
        let merged = merge(&computation, &internal, &external, "fixture", &dispatch, Some(2)).unwrap();
        assert_eq!(merged.status, ComputeStatus::Ok);
        assert_eq!(merged.outputs[0].value, Some(serde_json::json!(4)));
        assert_eq!(merged.outputs[1].value, Some(serde_json::json!(0.75)));
        assert!(merged.provenance.needs_backend.is_empty());
        assert_eq!(merged.meta["adopted_outputs"], 1);
        assert_eq!(
            merged.provenance.elapsed_ms, None,
            "内部耗时未测时总耗时必须未知，不能把缺失折成 0"
        );
    }

    #[test]
    fn merge_rejects_disagreement() {
        let computation = computation();
        let internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        let dispatch = build(&computation, &internal);
        let external = ComputationResult {
            schema: crate::SCHEMA_COMPUTATION_RESULT.to_string(),
            computation: "merge".to_string(),
            status: ComputeStatus::Ok,
            outputs: vec![
                output_result("o.lines", BackendStatus::Ok, Some(serde_json::json!(5)), Unit::Count),
                output_result("o.entropy", BackendStatus::Ok, Some(serde_json::json!(0.75)), Unit::Nat),
            ],
            provenance: EvaluationProvenance { evaluator: "fixture".to_string(), receipt: None, ..EvaluationProvenance::default() },
            meta: Map::new(),
        };
        let merged = merge(&computation, &internal, &external, "fixture", &dispatch, None).unwrap();
        assert_eq!(merged.status, ComputeStatus::Error);
        assert!(merged.outputs[0].reason.as_deref().unwrap().contains("内外结果不一致"));
    }

    #[test]
    fn resolved_and_dispatched_node_is_a_contradiction() {
        let computation = computation();
        let internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        let mut dispatch = build(&computation, &internal);
        assert!(dispatch.violations().is_empty());
        dispatch.needs_backend.push(NeedsBackend {
            node: "lines".to_string(),
            op: "corpus.line_count".to_string(),
            reason: "重复登记".to_string(),
            ports: vec!["count".to_string()],
            unlock: vec!["去掉重复的 needs_backend 登记".to_string()],
            already_computed: Vec::new(),
        });
        assert!(
            dispatch
                .violations()
                .iter()
                .any(|item| item.contains("既算完又待外部执行")),
            "{:?}",
            dispatch.violations()
        );
    }

    #[test]
    fn merge_rejects_missing_outputs() {
        let computation = computation();
        let internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        let dispatch = build(&computation, &internal);
        let external = ComputationResult {
            schema: crate::SCHEMA_COMPUTATION_RESULT.to_string(),
            computation: "merge".to_string(),
            status: ComputeStatus::Ok,
            outputs: vec![],
            provenance: EvaluationProvenance { evaluator: "fixture".to_string(), receipt: None, ..EvaluationProvenance::default() },
            meta: Map::new(),
        };
        assert!(merge(&computation, &internal, &external, "fixture", &dispatch, None).is_err());
    }

    #[test]
    fn merge_adopts_set_shapes_and_keeps_provenance() {
        let computation = computation();
        let internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        let dispatch = build(&computation, &internal);
        let mut external = ComputationResult {
            schema: crate::SCHEMA_COMPUTATION_RESULT.to_string(),
            computation: "merge".to_string(),
            status: ComputeStatus::Ok,
            outputs: vec![
                output_result(
                    "o.lines",
                    BackendStatus::Ok,
                    Some(serde_json::json!(4)),
                    Unit::Count,
                ),
                output_result(
                    "o.entropy",
                    BackendStatus::Ok,
                    Some(serde_json::json!(1.0)),
                    Unit::Nat,
                ),
            ],
            provenance: EvaluationProvenance {
                evaluator: "external.exec/1".to_string(),
                elapsed_ms: Some(9),
                nodes_total: 2,
                nodes_evaluated: 2,
                needs_backend: Vec::new(),
                receipt: None,
                meta: Map::new(),
            },
            meta: Map::new(),
        };
        external.outputs[1].kind = crate::value::ValueKind::Set;
        external.outputs[1].value = None;
        external.outputs[1].values = vec![serde_json::json!(1.0), serde_json::json!(2.0)];
        external.outputs[1]
            .derivation
            .as_mut()
            .expect("fixture derivation")
            .value = None;
        attest_external_result(&mut external, &dispatch, "exec/1");

        let merged = merge(&computation, &internal, &external, "exec/1", &dispatch, None).unwrap();
        assert_eq!(merged.status, ComputeStatus::Ok);
        let entropy = merged
            .outputs
            .iter()
            .find(|item| item.id == "o.entropy")
            .unwrap();
        assert_eq!(entropy.kind, crate::value::ValueKind::Set);
        assert_eq!(entropy.values.len(), 2);
        assert_eq!(entropy.meta["source"], "external:exec/1");
        assert_eq!(entropy.meta["external_evaluator"], "external.exec/1");
        assert_eq!(entropy.meta["external_elapsed_ms"], 9);
        assert_eq!(merged.meta["adopted_outputs"], 1);
        assert!(merged.violations().is_empty(), "{:?}", merged.violations());
    }

    #[test]
    fn point_and_set_cannot_both_be_right() {
        let computation = computation();
        let internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        let dispatch = build(&computation, &internal);
        let mut external = ComputationResult {
            schema: crate::SCHEMA_COMPUTATION_RESULT.to_string(),
            computation: "merge".to_string(),
            status: ComputeStatus::Partial,
            outputs: vec![
                output_result(
                    "o.lines",
                    BackendStatus::Ok,
                    Some(serde_json::json!(4)),
                    Unit::Count,
                ),
                output_result("o.entropy", BackendStatus::NeedsBackend, None, Unit::Nat),
            ],
            provenance: EvaluationProvenance {
                evaluator: "external.exec/1".to_string(),
                receipt: None,
                ..EvaluationProvenance::default()
            },
            meta: Map::new(),
        };
        external.outputs[0].kind = crate::value::ValueKind::Set;
        external.outputs[0].value = None;
        external.outputs[0].values = vec![serde_json::json!(4), serde_json::json!(5)];
        external.outputs[0]
            .derivation
            .as_mut()
            .expect("fixture derivation")
            .value = None;

        let merged = merge(&computation, &internal, &external, "exec/1", &dispatch, None).unwrap();
        assert_eq!(merged.status, ComputeStatus::Error);
        let lines = merged
            .outputs
            .iter()
            .find(|item| item.id == "o.lines")
            .unwrap();
        assert_eq!(lines.meta["source"], "conflict");
        assert!(lines
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("不一致"));
    }

    fn chained_computation() -> Computation {
        let mut value = computation();
        value.nodes.push(node(
            "depends_on_line",
            "model.probe_a",
            vec![NodeArg {
                port: "x".to_string(),
                input: None,
                node: Some("lines".to_string()),
                object: None,
                output: "count".to_string(),
                meta: Map::new(),
            }],
            Unit::Ratio,
            "a",
        ));
        value.nodes.push(node(
            "independent",
            "model.probe_b",
            vec![NodeArg {
                port: "x".to_string(),
                input: None,
                node: Some("lines".to_string()),
                object: None,
                output: "count".to_string(),
                meta: Map::new(),
            }],
            Unit::Ratio,
            "b",
        ));
        value.nodes.push(node(
            "downstream",
            "model.probe_c",
            vec![NodeArg {
                port: "x".to_string(),
                input: None,
                node: Some("depends_on_line".to_string()),
                object: None,
                output: "a".to_string(),
                meta: Map::new(),
            }],
            Unit::Ratio,
            "c",
        ));
        value
            .outputs
            .push(output("o.a", "depends_on_line", "probe.a", Unit::Ratio));
        value
            .outputs
            .push(output("o.b", "independent", "probe.b", Unit::Ratio));
        value
            .outputs
            .push(output("o.c", "downstream", "probe.c", Unit::Ratio));
        value
    }

    #[test]
    fn shards_are_independent_and_precompute_upstreams() {
        let computation = chained_computation();
        let internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        let dispatch = build(&computation, &internal);
        assert!(
            dispatch.violations().is_empty(),
            "{:?}",
            dispatch.violations()
        );
        assert_eq!(dispatch.shards.len(), 3, "{:?}", dispatch.shards);
        let first = &dispatch.shards[0];
        assert_eq!(first.nodes, vec!["depends_on_line", "downstream"]);
        assert_eq!(
            first.resolved_inputs["lines"]["count"].value,
            serde_json::json!(4)
        );
        assert_eq!(dispatch.shards[1].nodes, vec!["entropy"]);
        let third = &dispatch.shards[2];
        assert_eq!(third.nodes, vec!["independent"]);
        assert_eq!(
            third.resolved_inputs["lines"]["count"].value,
            serde_json::json!(4)
        );
    }

    #[test]
    fn proposals_are_registered_never_executed() {
        let computation = computation();
        let internal = crate::evaluate::evaluate_with_values(&computation).unwrap();
        let mut dispatch = build(&computation, &internal);
        dispatch.proposals.push(Proposal {
            id: "p1".to_string(),
            intent: "train".to_string(),
            nodes: vec!["entropy".to_string()],
            rationale: "外部测量缺失，先补齐熵再谈训练".to_string(),
            authority: ProposalAuthority {
                proposer: "atlas".to_string(),
                requires: "user".to_string(),
            },
            meta: Map::new(),
        });
        assert!(
            dispatch.violations().is_empty(),
            "{:?}",
            dispatch.violations()
        );

        dispatch.proposals[0].authority.requires = String::new();
        assert!(dispatch
            .violations()
            .iter()
            .any(|item| item.contains("裁定归属")));

        dispatch.proposals[0].authority.requires = "user".to_string();
        dispatch.proposals[0].nodes = vec!["not_a_node".to_string()];
        assert!(dispatch
            .violations()
            .iter()
            .any(|item| item.contains("不是已声明节点")));
    }
