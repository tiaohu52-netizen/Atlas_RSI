//! 分片派发的单元测试：合成派发包，不碰外部进程。
//!
//! 合成夹具刻意只依赖内部算子 `atlas.const`（真的能算出值），其余节点用未知
//! op 让内部如实记 `needs_backend`——这样分片、覆盖、缺输出都能在没有外部
//! 执行器的情况下被检查。

use super::*;
use crate::contract::{
    ComputationNode, ComputationProvenance, ComputationResult, ComputeStatus,
    EvaluationProvenance, NodeArg, NodePort, OutputResult,
};
use crate::evaluate::{evaluate_with_values, Evaluation};
use crate::identity::Level;
use crate::{SCHEMA_COMPUTATION, SCHEMA_COMPUTATION_RESULT};
use atlas_backend::BackendStatus;
use serde_json::json;

/// 造一个节点；`ports` 是（端口名, 单位）。
fn node(
    id: &str,
    op: &str,
    args: Vec<NodeArg>,
    params: Map<String, Value>,
    ports: &[(&str, atlas_core::Unit)],
) -> ComputationNode {
    ComputationNode {
        id: id.to_string(),
        op: op.to_string(),
        level: if op.starts_with("atlas.") {
            Level::L2
        } else {
            Level::L1
        },
        operand_identity: None,
        args,
        params,
        outputs: ports
            .iter()
            .map(|(name, unit)| NodePort::new(*name, unit.clone()))
            .collect(),
        meta: Map::new(),
    }
}

fn arg_node(node: &str, output: &str) -> NodeArg {
    NodeArg {
        port: "x".to_string(),
        input: None,
        node: Some(node.to_string()),
        object: None,
        output: output.to_string(),
        meta: Map::new(),
    }
}

fn declared(
    id: &str,
    node: &str,
    port: &str,
    quantity: &str,
    unit: atlas_core::Unit,
) -> ComputationOutput {
    ComputationOutput {
        id: id.to_string(),
        node: node.to_string(),
        port: port.to_string(),
        quantity: quantity.to_string(),
        pathway: Some("test".to_string()),
        scope: Some(atlas_core::Scope::Train),
        unit: Some(unit),
        estimator: Some("fixture.shard".to_string()),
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

/// 两片夹具：`base` 内部算完；`solo` 依赖 base，`combo` 依赖 solo；
/// `entropy` 与 `down` 相连，且 `down` 依赖 `entropy`。
/// 待执行节点 = {combo, solo, down, entropy}，切出两片。
fn computation() -> Computation {
    let mut const_params = Map::new();
    const_params.insert("value".to_string(), Value::from(4));
    Computation {
        schema: SCHEMA_COMPUTATION.to_string(),
        id: "shards".to_string(),
        objects: Vec::new(),
        inputs: Vec::new(),
        nodes: vec![
            node(
                "base",
                "atlas.const",
                Vec::new(),
                const_params,
                &[("value", atlas_core::Unit::Count)],
            ),
            node(
                "combo",
                "model.combo",
                vec![arg_node("solo", "value")],
                Map::new(),
                &[("a", atlas_core::Unit::Count)],
            ),
            node(
                "solo",
                "model.solo",
                vec![arg_node("base", "value")],
                Map::new(),
                &[("value", atlas_core::Unit::Count)],
            ),
            node(
                "down",
                "model.downstream",
                vec![arg_node("entropy", "entropy")],
                Map::new(),
                &[("value", atlas_core::Unit::Nat)],
            ),
            node(
                "entropy",
                "model.attention_entropy",
                Vec::new(),
                Map::new(),
                &[("entropy", atlas_core::Unit::Nat)],
            ),
        ],
        outputs: vec![
            declared("o.base", "base", "value", "fixture.const", atlas_core::Unit::Count),
            declared("o.combo", "combo", "a", "model.combo", atlas_core::Unit::Count),
            declared("o.solo", "solo", "value", "model.solo", atlas_core::Unit::Count),
            declared(
                "o.down",
                "down",
                "value",
                "model.downstream",
                atlas_core::Unit::Nat,
            ),
            declared(
                "o.entropy",
                "entropy",
                "entropy",
                "model.attention_entropy",
                atlas_core::Unit::Nat,
            ),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

/// 单片夹具：一个内部节点 + 一个待执行节点。
fn single_computation() -> Computation {
    let mut const_params = Map::new();
    const_params.insert("value".to_string(), Value::from(4));
    Computation {
        schema: SCHEMA_COMPUTATION.to_string(),
        id: "single".to_string(),
        objects: Vec::new(),
        inputs: Vec::new(),
        nodes: vec![
            node(
                "base",
                "atlas.const",
                Vec::new(),
                const_params,
                &[("value", atlas_core::Unit::Count)],
            ),
            node(
                "entropy",
                "model.attention_entropy",
                Vec::new(),
                Map::new(),
                &[("entropy", atlas_core::Unit::Nat)],
            ),
        ],
        outputs: vec![
            declared("o.base", "base", "value", "fixture.const", atlas_core::Unit::Count),
            declared(
                "o.entropy",
                "entropy",
                "entropy",
                "model.attention_entropy",
                atlas_core::Unit::Nat,
            ),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

/// 零片夹具：全部由内部算完，没有待执行节点。
fn trivial_computation() -> Computation {
    let mut const_params = Map::new();
    const_params.insert("value".to_string(), Value::from(4));
    Computation {
        schema: SCHEMA_COMPUTATION.to_string(),
        id: "trivial".to_string(),
        objects: Vec::new(),
        inputs: Vec::new(),
        nodes: vec![node(
            "base",
            "atlas.const",
            Vec::new(),
            const_params,
            &[("value", atlas_core::Unit::Count)],
        )],
        outputs: vec![declared(
            "o.base",
            "base",
            "value",
            "fixture.const",
            atlas_core::Unit::Count,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
    local_formulas: Vec::new(),
    }
            }

fn prepare(computation: &Computation) -> (ComputationDispatch, Evaluation) {
    let evaluation = evaluate_with_values(computation).expect("内部求值");
    let dispatch = crate::dispatch::build(computation, &evaluation);
    assert!(
        dispatch.violations().is_empty(),
        "夹具派发不合格：{:?}",
        dispatch.violations()
    );
    (dispatch, evaluation)
}

/// 构造一片的外部结果：只回传 `ids` 里列出的输出，逐个 `ok`。
fn outcome(
    dispatch: &ComputationDispatch,
    shard_id: &str,
    backend: &str,
    ids: &[&str],
    value: f64,
) -> ShardOutcome {
    let mut outputs = Vec::new();
    for id in ids {
        let declaration = dispatch
            .computation
            .outputs
            .iter()
            .find(|item| &item.id == id)
            .unwrap_or_else(|| panic!("夹具里没有输出 `{id}`"));
        let identity = dispatch
            .computation
            .output_identity(declaration)
            .unwrap_or_else(|| panic!("输出 `{id}` 引用的端口不存在"));
        outputs.push(OutputResult {
            id: declaration.id.clone(),
            quantity: identity.quantity.clone().unwrap_or_default(),
            pathway: identity.pathway.clone(),
            scope: identity.scope.clone(),
            unit: Some(identity.unit.clone()),
            estimator: identity.estimator.clone(),
            model: identity.model.clone(),
            corpus: identity.corpus.clone(),
            condition: identity.condition.clone(),
            variable: identity.variable.clone(),
            task: identity.task.clone(),
            frame: identity.frame.clone(),
            level: Level::L1,
            reference: declaration.reference.clone(),
            uncertainty: declaration.uncertainty.clone(),
            undetermined: None,
            derivation: Some(crate::contract::Derivation {
                local_formulas_digest: None,
                value: Some(Value::from(value)),
                method: serde_json::json!({"fixture": "shard-result"}).to_string(),
                inputs: Vec::new(),
                reference: declaration.reference.clone(),
                uncertainty: declaration.uncertainty.clone(),
                provenance: crate::contract::DerivationProvenance {
                    computation: dispatch.computation.id.clone(),
                    node: declaration.node.clone(),
                    port: declaration.port.clone(),
                    evaluator: "fixture.shard".to_string(),
                },
                claim_boundary: crate::contract::ClaimBoundary {
                    level: Level::L1,
                    statement: "fixture shard result only".to_string(),
                },
            }),
            status: BackendStatus::Ok,
            value: Some(Value::from(value)),
            kind: crate::value::ValueKind::Point,
            values: Vec::new(),
            min: None,
            max: None,
            reason: None,
            meta: Map::new(),
        });
    }
    let status = ComputationResult::status_of(&outputs);
    let mut result = ComputationResult {
            schema: SCHEMA_COMPUTATION_RESULT.to_string(),
            computation: dispatch.computation.id.clone(),
            status,
            outputs,
            provenance: EvaluationProvenance {
                evaluator: "fixture.shard".to_string(),
                elapsed_ms: Some(3),
                ..EvaluationProvenance::default()
            },
            meta: Map::new(),
        };
    let spec = dispatch.shards.iter().find(|item| item.id == shard_id).unwrap();
    let packet = build_shard(dispatch, shard_id).unwrap();
    result.provenance.receipt = Some(crate::contract::ExecutionReceipt {
        backend: backend.to_string(),
        request_digest: crate::contract::ExecutionReceipt::request_digest(&packet),
        computation: result.computation.clone(),
        shard: Some(shard_id.to_string()),
        inputs_digest: crate::contract::ExecutionReceipt::resolved_inputs_digest(&spec.resolved_inputs),
        outputs_digest: crate::contract::ExecutionReceipt::outputs_digest(&result.outputs),
        attempt: format!("fixture-{shard_id}-1"),
        independent: true,
        meta: Map::new(),
    });
    ShardOutcome {
        backend: backend.to_string(),
        shard_id: shard_id.to_string(),
        result,
        elapsed_ms: Some(3),
    }
}

#[test]
fn two_shards_cover_every_needs_backend_node_without_overlap() {
    let (dispatch, _) = prepare(&computation());
    let plan = shard(&dispatch).expect("切分");
    assert_eq!(plan.shards.len(), 2, "应切成两片：{:?}", plan.shards);

    let mut union: BTreeSet<&str> = BTreeSet::new();
    let mut total = 0usize;
    for spec in &plan.shards {
        for id in &spec.nodes {
            assert!(union.insert(id.as_str()), "节点 `{id}` 出现在多片");
            total += 1;
        }
    }
    let covered: BTreeSet<&str> = union;
    let expected: BTreeSet<&str> = ["combo", "down", "entropy", "solo"].into_iter().collect();
    assert_eq!(covered, expected, "并集必须覆盖全部 needs_backend 节点");
    assert_eq!(total, expected.len(), "分片节点不得重复");
    let listed: BTreeSet<&str> = plan.needs_backend.iter().map(String::as_str).collect();
    assert_eq!(listed, expected);

    // 同输入同输出：计划必须确定。
    assert_eq!(plan, shard(&dispatch).expect("再切一次"));
}

#[test]
fn shard_packet_carries_subgraph_resolved_inputs_and_sub_outputs() {
    let (dispatch, _) = prepare(&computation());
    let packet = build_shard(&dispatch, "shard.1").expect("打片");
    assert_eq!(packet.schema, SCHEMA_COMPUTATION_SHARD);
    assert_eq!(packet.shard.id, "shard.1");
    assert_eq!(
        packet.shard.nodes,
        vec!["combo".to_string(), "solo".to_string()]
    );
    assert_eq!(
        packet.shard.outputs,
        vec!["o.combo".to_string(), "o.solo".to_string()]
    );
    assert_eq!(packet.outputs.len(), 2, "子输出声明必须完整带上");
    assert_eq!(
        packet.shard.resolved_inputs["base"]["value"].value,
        Value::from(4),
        "solo 依赖的内部已解值必须进 resolved_inputs"
    );
    assert!(
        packet.violations().is_empty(),
        "分片包自检：{:?}",
        packet.violations()
    );
    // 计算包本身仍是完整的 /2，不裁剪。
    assert_eq!(packet.computation.schema, SCHEMA_COMPUTATION);
    assert_eq!(packet.computation.nodes.len(), 5);
    let text = serde_json::to_string(&packet).expect("序列化");
    assert!(text.contains(SCHEMA_COMPUTATION_SHARD));

    let err = build_shard(&dispatch, "shard.404").expect_err("未知分片必须报错");
    assert!(err.contains("没有分片"), "{err}");
}

#[test]
fn missing_output_in_a_shard_result_marks_the_package_error_and_names_it() {
    let (dispatch, evaluation) = prepare(&computation());
    // shard.1 负责 o.combo / o.solo，这里只回传 combo。
    let first = outcome(&dispatch, "shard.1", "b1", &["o.combo"], 1.0);
    let second = outcome(
        &dispatch,
        "shard.2",
        "b2",
        &["o.down", "o.entropy"],
        0.5,
    );
    let merged = merge_shards(&dispatch, &evaluation, &[first, second]).expect("合并不该崩");

    assert_eq!(merged.status, ComputeStatus::Error);
    let omitted = merged
        .outputs
        .iter()
        .find(|item| item.id == "o.solo")
        .expect("输出必须仍然登记");
    assert_eq!(omitted.status, BackendStatus::Error);
    let reason = omitted.reason.as_deref().unwrap_or_default();
    assert!(reason.contains("o.solo"), "原因必须指名缺哪个输出：{reason}");
    assert!(reason.contains("缺输出"), "{reason}");
    assert_eq!(merged.meta["missing_outputs"], json!(["o.solo"]));
    // 其它片成功不能掩盖这一片缺失：整包仍是 error。
    assert_ne!(merged.status, ComputeStatus::Ok);
    assert!(merged.violations().is_empty(), "{:?}", merged.violations());
}

#[test]
fn cross_shard_dependency_between_pending_nodes_is_refused() {
    let (mut dispatch, _) = prepare(&computation());
    // 把「down ↔ entropy」这个连通分量强行拆成两片：down 依赖待执行节点
    // entropy，却不在同一片 —— 片间未解析依赖，必须明确报错。
    dispatch.shards = vec![
        DispatchShard {
            id: "shard.1".to_string(),
            nodes: vec!["combo".to_string(), "solo".to_string()],
            ops: vec!["model.combo".to_string(), "model.solo".to_string()],
            resolved_inputs: dispatch.shards[0].resolved_inputs.clone(),
            meta: Map::new(),
        },
        DispatchShard {
            id: "shard.2".to_string(),
            nodes: vec!["entropy".to_string()],
            ops: vec!["model.attention_entropy".to_string()],
            resolved_inputs: BTreeMap::new(),
            meta: Map::new(),
        },
        DispatchShard {
            id: "shard.3".to_string(),
            nodes: vec!["down".to_string()],
            ops: vec!["model.downstream".to_string()],
            resolved_inputs: BTreeMap::new(),
            meta: Map::new(),
        },
    ];
    let err = shard(&dispatch).expect_err("片间依赖必须被拒绝");
    assert!(err.contains("片间存在未解析依赖"), "{err}");
    assert!(err.contains("down") && err.contains("entropy"), "{err}");
}

#[test]
fn a_computation_without_gaps_has_no_shards_and_merges_to_internal() {
    let computation = trivial_computation();
    let (dispatch, evaluation) = prepare(&computation);
    let plan = shard(&dispatch).expect("零片计划");
    assert!(plan.shards.is_empty());
    assert!(plan.needs_backend.is_empty());

    let merged = merge_shards(&dispatch, &evaluation, &[]).expect("零片合并");
    assert_eq!(merged.status, ComputeStatus::Ok);
    assert_eq!(merged.outputs[0].value, Some(Value::from(4)));
    assert_eq!(merged.meta["shards"], json!([]));
    assert_eq!(merged.meta["adopted_outputs"], 0);
    assert!(merged.violations_against(&computation).is_empty());
}

#[test]
fn a_single_shard_adopts_external_values_and_keeps_backend_provenance() {
    let computation = single_computation();
    let (dispatch, mut evaluation) = prepare(&computation);
    // 内部一侧没有耗时读数：总耗时不可知，不能按 0 相加。
    evaluation.result.provenance.elapsed_ms = None;
    let plan = shard(&dispatch).expect("单片计划");
    assert_eq!(plan.shards.len(), 1);
    assert_eq!(plan.shards[0].outputs, vec!["o.entropy".to_string()]);

    let external = outcome(&dispatch, "shard.1", "b1", &["o.entropy"], 0.75);
    let merged = merge_shards(&dispatch, &evaluation, &[external]).expect("单片合并");
    assert_eq!(merged.status, ComputeStatus::Ok);
    let entropy = merged
        .outputs
        .iter()
        .find(|item| item.id == "o.entropy")
        .unwrap();
    assert_eq!(entropy.value, Some(Value::from(0.75)));
    assert_eq!(entropy.meta["backend"], "b1");
    assert_eq!(merged.meta["adopted_outputs"], 1);
    assert_eq!(merged.meta["shards"][0]["backend"], "b1");
    assert_eq!(merged.meta["shards"][0]["id"], "shard.1");
    assert_eq!(merged.meta["shards"][0]["status"], "ok");
    assert_eq!(merged.provenance.meta["shards"][0]["backend"], "b1");
    assert!(merged.provenance.needs_backend.is_empty());
    assert_eq!(merged.provenance.evaluator, "atlas.internal+shards");
    assert_eq!(
        merged.provenance.elapsed_ms, None,
        "内部耗时未测时总耗时必须未知，不能把缺失折成 0"
    );
    assert!(merged.violations_against(&computation).is_empty());
}

#[test]
fn a_shard_without_any_outcome_is_an_error_not_a_silent_pass() {
    let (dispatch, evaluation) = prepare(&computation());
    let only_first = outcome(&dispatch, "shard.1", "b1", &["o.combo", "o.solo"], 1.0);
    let merged = merge_shards(&dispatch, &evaluation, &[only_first]).expect("合并");
    assert_eq!(merged.status, ComputeStatus::Error);
    for id in ["o.down", "o.entropy"] {
        let item = merged.outputs.iter().find(|item| item.id == id).unwrap();
        assert_eq!(item.status, BackendStatus::Error);
        let reason = item.reason.as_deref().unwrap_or_default();
        assert!(reason.contains("没有回传结果"), "{id}：{reason}");
    }
    assert_eq!(
        merged.meta["missing_outputs"],
        json!(["o.down", "o.entropy"])
    );
}

#[test]
fn a_shard_result_that_claims_a_foreign_output_is_refused() {
    let (dispatch, evaluation) = prepare(&computation());
    // shard.1 只装 combo / solo；它回传 o.entropy 就是越界代算。
    let first = outcome(
        &dispatch,
        "shard.1",
        "b1",
        &["o.combo", "o.solo", "o.entropy"],
        1.0,
    );
    let err = merge_shards(&dispatch, &evaluation, &[first]).expect_err("越界输出必须被拒绝");
    assert!(err.contains("o.entropy"), "{err}");
    assert!(err.contains("不在本片"), "{err}");
}

#[test]
fn a_shard_result_with_a_rewritten_identity_is_refused() {
    let (dispatch, evaluation) = prepare(&computation());
    let mut first = outcome(&dispatch, "shard.1", "b1", &["o.combo"], 1.0);
    // 量名换了就是换了一个量：不能当同一测量身份的结果合并。
    first.result.outputs[0].quantity = "model.combo.fake".to_string();
    let err = merge_shards(&dispatch, &evaluation, &[first]).expect_err("身份不实必须被拒绝");
    assert!(err.contains("测量身份"), "{err}");
    assert!(err.contains("o.combo"), "{err}");
}
