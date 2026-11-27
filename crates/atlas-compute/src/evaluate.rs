//! 内部求值器：Atlas 自己能算的算术在这里算完，算不了的按节点交出去。
//!
//! 已实现的算子（开放词表里的一小段，不是封闭集合）：
//!
//! | op | 操作数 | 输出 |
//! | --- | --- | --- |
//! | `corpus.line_count` | 一份带 uri 的输入 | 行数，`count` |
//! | `corpus.utf8_bytes` | 一份带 uri 的输入 | 字节数，`count` |
//! | `corpus.utf8_chars` | 一份带 uri 的输入 | Unicode 字符数，`count` |
//! | `corpus.distinct_lines` | 一份带 uri 的输入 | 不同行数，`count` |
//! | `atlas.object.facet` | 一个 L0 对象 + `params.facet/path` | 声明的 facet |
//! | `atlas.object.has` | 一个 L0 对象 + `params.facet` | 是否存在，`boolean` |
//! | `atlas.length` | 1 个数组 / 字符串 | 元素数，`count` |
//! | `atlas.overlap_count` | 2 个同单位数组 | 共享不同元素数，`count` |
//! | `atlas.const` | 无；`params.value` 是数值 | 声明单位 |
//! | `atlas.add` | ≥1 个同单位数值 | 同单位 |
//! | `atlas.sub` | 2 个同单位数值 | 同单位 |
//! | `atlas.ratio` | 2 个同单位数值 | `ratio` |
//! | `atlas.share` | 2 个同单位数值 | `share` |
//! | `atlas.affine` | 1 个数值 + `params.a/b` | 同单位 `a*x+b` |
//!
//! 数值可以是标量，也可以是同构的数字数组（逐元素运算）；单位必须逐项一致。
//!
//! 未知 op **不是错误**：它是合法的模型表达，Atlas 只是当下没有实现。
//! 该节点记 `needs_backend`，`provenance.needs_backend` 会给出 node / op /
//! reason / ports，外部执行器据此可以只接这一段（将来直接接整包）。
//!
//! 状态传播：依赖失败 → 依赖方不再假装能算，按最具体的上游原因记
//! `error` > `needs_backend` > `missing`。
//!
//! # 对象层
//!
//! L0 对象是坐标，不是值。`atlas.object.*` 只读对象**声明的** facet：
//! white / grey 可读，black 拒绝（黑盒只允许行为等价查询），可见度未声明
//! 记 `missing`。缺 facet 不补默认值——缺就是缺。

use std::collections::BTreeMap;
use std::time::Instant;

use atlas_backend::{
    ComponentProtocol,
    internal, BackendRequest, BackendStatus, CorpusRef, ModelRef, RequestProvenance,
};
use atlas_core::Unit;
use serde_json::{Map, Value};

use crate::contract::{
    Computation, ComputationInput, ComputationNode, ComputationResult, EvaluationProvenance,
    NeedsBackend, OutputResult,
};
use crate::identity::{ComputationObject, Level, Uncertainty, Undetermined};
use crate::SCHEMA_COMPUTATION_RESULT;

mod context;
mod object_ops;
mod operands;
mod ops;
mod uncertainty;
mod slice_ops;

pub(crate) use ops::evaluate_node;

/// 求值器名字（写进 provenance）。
pub const EVALUATOR: &str = "atlas.internal";

/// 求值失败的状态与原因。
#[derive(Debug, Clone)]
pub(crate) struct Failure {
    pub(crate) status: BackendStatus,
    pub(crate) reason: String,
}

pub(crate) fn needs_backend(reason: impl Into<String>) -> Failure {
    Failure {
        status: BackendStatus::NeedsBackend,
        reason: reason.into(),
    }
}

/// 延迟状态要继续，缺的是什么：未声明的算子要求先定义；已声明的算子要求补操作数/后端。
fn unlock_for(node: &ComputationNode, formulas: &atlas_formula::Library) -> Vec<String> {
    if formulas.op_decl(&node.op).is_none() {
        vec![
            "在 formulas/*.atlas（或文档的 meta.formula_sources）里 declare 该 op 的签名、\
             @level 与 @effect；或由外部执行器按端口契约执行"
                .to_string(),
        ]
    } else {
        vec![format!(
            "为 `{}` 提供缺失的操作数（张量 / 对象 / 上游值）或对应的外部后端",
            node.op
        )]
    }
}

/// 已经算出的部分：已成功的上游节点与直接输入。
fn already_computed(
    node: &ComputationNode,
    statuses: &BTreeMap<String, (BackendStatus, Option<String>)>,
) -> Vec<String> {
    node.args
        .iter()
        .filter_map(|arg| {
            if let Some(id) = &arg.node {
                statuses
                    .get(id)
                    .filter(|(status, _)| status.is_ok())
                    .map(|_| format!("node:{id}"))
            } else {
                arg.input.as_ref().map(|id| format!("input:{id}"))
            }
        })
        .collect()
}

pub(crate) fn error(reason: impl Into<String>) -> Failure {
    Failure {
        status: BackendStatus::Error,
        reason: reason.into(),
    }
}

pub(crate) fn missing(reason: impl Into<String>) -> Failure {
    Failure {
        status: BackendStatus::Missing,
        reason: reason.into(),
    }
}

/// 一次求值的输入环境：输入声明、已算出的上游值、L0 对象。
///
/// 三者分开保存在借用里，避免求值过程中复制整包；`values` 随拓扑推进增长，
/// `inputs` / `objects` 只读。
pub(crate) struct Env<'a> {
    pub(crate) inputs: &'a BTreeMap<&'a str, &'a ComputationInput>,
    pub(crate) values: &'a BTreeMap<(String, String), (Value, Unit)>,
    pub(crate) objects: &'a BTreeMap<&'a str, &'a ComputationObject>,
    pub(crate) formulas: &'a atlas_formula::Library,
}

impl<'a> Env<'a> {
    pub(crate) fn new(
        inputs: &'a BTreeMap<&'a str, &'a ComputationInput>,
        values: &'a BTreeMap<(String, String), (Value, Unit)>,
        objects: &'a BTreeMap<&'a str, &'a ComputationObject>,
        formulas: &'a atlas_formula::Library,
    ) -> Self {
        Self {
            inputs,
            values,
            objects,
            formulas,
        }
    }

    /// 按 id 取对象。
    pub(crate) fn object(&self, id: &str) -> Option<&'a ComputationObject> {
        self.objects.get(id).copied()
    }
}

/// 一次内部求值的完整产出：公开结果 + 每个节点端口的真实数值。
///
/// `resolved` 是跨执行器协作的接口：外部执行器拿到整包时，可以直接引用
/// 内部已经算出的上游值，而不必重算或猜。
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// 逐输出结果（公开契约）。
    pub result: ComputationResult,
    /// (node id, port) → (value, unit)，包含未登记为输出的中间节点。
    pub resolved: BTreeMap<(String, String), (Value, Unit)>,
    /// Observation context and its declared input lineage, by resolved port.
    pub resolved_meta: BTreeMap<(String, String), Map<String, Value>>,
}

/// 只取公开结果。
pub fn evaluate(computation: &Computation) -> Result<ComputationResult, String> {
    evaluate_with_values(computation).map(|evaluation| evaluation.result)
}

/// 求值并保留全部节点数值。
pub fn evaluate_with_values(computation: &Computation) -> Result<Evaluation, String> {
    let violations = computation.violations();
    if !violations.is_empty() {
        return Err(format!("计算包不合格，拒绝求值：{}", violations.join("；")));
    }
    let formulas = computation.formula_library()?;

    let started = Instant::now();
    let inputs: BTreeMap<&str, &ComputationInput> = computation
        .inputs
        .iter()
        .map(|input| (input.id.as_str(), input))
        .collect();
    let objects: BTreeMap<&str, &ComputationObject> = computation
        .objects
        .iter()
        .map(|object| (object.id.as_str(), object))
        .collect();
    let mut values: BTreeMap<(String, String), (Value, Unit)> = BTreeMap::new();
    let mut propagated: BTreeMap<(String, String), Option<Uncertainty>> = BTreeMap::new();
    let mut lineage: BTreeMap<(String, String), BTreeMap<String, f64>> = BTreeMap::new();
    let mut uncertainty_reasons: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut statuses: BTreeMap<String, (BackendStatus, Option<String>)> = BTreeMap::new();
    let mut needs: Vec<NeedsBackend> = Vec::new();
    // 同一表达式在一次求值内只算一次：相同 op / 参数 / 操作数来源 / 输出身份的
    // 节点共享结果。语料读取这类昂贵操作因此不会重复执行。
    let mut cache: BTreeMap<String, (Value, Unit)> = BTreeMap::new();
    let mut cache_hits = 0u64;

    let order = topological_order(computation)?;
    for position in order {
        let node = &computation.nodes[position];
        let dependency = dependency_failure(node, &statuses);
        if let Some(failure) = dependency {
            if failure.status == BackendStatus::NeedsBackend {
                // 依赖待外部执行的节点也属于待执行集合：否则分片会漏掉它，
                // 外部执行器永远拿不到这条本可随上游一起完成的算术。
                needs.push(NeedsBackend {
                    node: node.id.clone(),
                    op: node.op.clone(),
                    reason: failure.reason.clone(),
                    ports: node.outputs.iter().map(|port| port.name.clone()).collect(),
                    unlock: unlock_for(node, &formulas),
                    already_computed: already_computed(node, &statuses),
                });
            }
            statuses.insert(node.id.clone(), (failure.status, Some(failure.reason)));
            continue;
        }
        let signature = node_signature(node);
        if let Some((value, unit)) = signature.as_ref().and_then(|key| cache.get(key)).cloned() {
            let port = &node.outputs[0];
            let key = (node.id.clone(), port.name.clone());
            values.insert(key.clone(), (value, unit));
            let (uncertainty, sources, reason) = uncertainty::propagate_uncertainty(node, computation, &inputs, &values, &propagated, &lineage, &formulas);
        propagated.insert(key.clone(), uncertainty);
        lineage.insert(key.clone(), sources);
        if let Some(reason) = reason { uncertainty_reasons.insert(key, reason); }
        statuses.insert(node.id.clone(), (BackendStatus::Ok, None));
        cache_hits += 1;
            continue;
        }
        let outcome = evaluate_node(node, &Env::new(&inputs, &values, &objects, &formulas));
        match outcome {
            Ok((value, unit)) => {
                let port = &node.outputs[0];
                let key = (node.id.clone(), port.name.clone());
                if let Some(key_signature) = signature {
                    cache.insert(key_signature, (value.clone(), unit.clone()));
                }
                values.insert(key.clone(), (value, unit));
                let (uncertainty, sources, reason) = uncertainty::propagate_uncertainty(
                    node,
                    computation,
                    &inputs,
                    &values,
                    &propagated,
                    &lineage,
                    &formulas,
                );
                propagated.insert(key.clone(), uncertainty);
                if let Some(reason) = reason {
                    uncertainty_reasons.insert(key.clone(), reason);
                }
                lineage.insert(key, sources);
                statuses.insert(node.id.clone(), (BackendStatus::Ok, None));
            }
            Err(failure) => {
                if failure.status == BackendStatus::NeedsBackend {
                    needs.push(NeedsBackend {
                        node: node.id.clone(),
                        op: node.op.clone(),
                        reason: failure.reason.clone(),
                        ports: node.outputs.iter().map(|port| port.name.clone()).collect(),
                        unlock: unlock_for(node, &formulas),
                        already_computed: already_computed(node, &statuses),
                    });
                }
                statuses.insert(node.id.clone(), (failure.status, Some(failure.reason)));
            }
        }
    }

    let mut outputs = Vec::with_capacity(computation.outputs.len());
    for declared in &computation.outputs {
        let Some(port) = computation.output_port(declared) else {
            return Err(format!(
                "输出 `{}` 的端口在校验后仍无法解析（这是 Atlas 的 bug）",
                declared.id
            ));
        };
        let (status, reason) = statuses.get(&declared.node).cloned().unwrap_or_else(|| {
            (
                BackendStatus::Error,
                Some(format!("节点 `{}` 没有被求值", declared.node)),
            )
        });
        let (value, unit) = if status.is_ok() {
            match values.get(&(declared.node.clone(), port.name.clone())) {
                Some((value, unit)) => (Some(value.clone()), Some(unit.clone())),
                None => (None, Some(port.identity.unit.clone())),
            }
        } else {
            (None, Some(port.identity.unit.clone()))
        };
        let missing_value = value.is_none();
        let final_status = if missing_value && status.is_ok() {
            BackendStatus::Error
        } else {
            status
        };
        let level = computation
            .nodes
            .iter()
            .find(|node| node.id == declared.node)
            .map(|node| node.level.clone())
            .unwrap_or(Level::Unknown);
        let (final_status, value, undetermined) =
            if final_status.is_ok() && declared.missing_required_reference() {
                (
                    BackendStatus::Undetermined,
                    None,
                    Some(Undetermined {
                        reason: "输出声明的裁定需要 reference".to_string(),
                        missing: vec!["reference".to_string()],
                    }),
                )
            } else {
                (final_status, value, None)
            };
        // 端口携带身份，输出只补 quantity：省略的字段在这里从端口补齐。
        let identity = declared.resolved_identity(Some(port));
        let output_uncertainty = propagated
            .get(&(declared.node.clone(), port.name.clone()))
            .cloned()
            .flatten();
        outputs.push(OutputResult {
            id: declared.id.clone(),
            quantity: identity.quantity.clone().unwrap_or_default(),
            pathway: identity.pathway.clone(),
            scope: identity.scope.clone(),
            unit,
            estimator: identity.estimator.clone(),
            model: identity.model.clone(),
            corpus: identity.corpus.clone(),
            condition: identity.condition.clone(),
            variable: identity.variable.clone(),
            task: identity.task.clone(),
            frame: identity.frame.clone(),
            level: level.clone(),
            reference: declared.reference.clone(),
            uncertainty: output_uncertainty.clone(),
            undetermined,
            derivation: Some(build_derivation(
                computation,
                declared,
                port,
                &inputs,
                &values,
                final_status.is_ok().then_some(value.clone()).flatten(),
                output_uncertainty,
                level.clone(),
            )),
            status: final_status.clone(),
            value,
            kind: crate::value::ValueKind::Point,
            values: Vec::new(),
            min: None,
            max: None,
            reason: if final_status.is_ok() {
                None
            } else {
                Some(reason.unwrap_or_else(|| if declared.missing_required_reference() {
                    "输出声明的裁定需要 reference".to_string()
                } else { "没有产出值".to_string() }))
            },
            meta: {
                let mut meta = context::output_metadata(declared.meta.clone(), context::metadata(computation, &declared.node, &formulas));
                if let Some(reason) = uncertainty_reasons.get(&(declared.node.clone(), port.name.clone())) {
                    meta.insert("uncertainty_missing_reason".to_string(), Value::String(reason.clone()));
                }
                meta
            },
        });
    }

    let nodes_evaluated = statuses
        .values()
        .filter(|(status, _)| status.is_ok())
        .count() as u64;
    let mut provenance_meta = Map::new();
    provenance_meta.insert("cache_hits".to_string(), Value::from(cache_hits));
    let status = ComputationResult::status_of(&outputs);
    let provenance = EvaluationProvenance {
        evaluator: EVALUATOR.to_string(),
        elapsed_ms: Some(started.elapsed().as_millis() as u64),
        nodes_total: computation.nodes.len() as u64,
        nodes_evaluated,
        needs_backend: needs,
        receipt: None,
        meta: provenance_meta,
    };
    let resolved_meta = values.keys().filter_map(|(node, port)| {
        let meta = context::metadata(computation, node, &formulas);
        (!meta.is_empty()).then(|| ((node.clone(), port.clone()), meta))
    }).collect();
    Ok(Evaluation {
        resolved_meta,
        result: ComputationResult {
            schema: SCHEMA_COMPUTATION_RESULT.to_string(),
            computation: computation.id.clone(),
            status,
            outputs,
            provenance,
            meta: Map::new(),
        },
        resolved: values,
    })
}

fn build_derivation(
    computation: &Computation,
    declared: &crate::contract::ComputationOutput,
    port: &crate::contract::NodePort,
    inputs: &BTreeMap<&str, &ComputationInput>,
    values: &BTreeMap<(String, String), (Value, Unit)>,
    value: Option<Value>,
    uncertainty: Option<Uncertainty>,
    level: Level,
) -> crate::contract::Derivation {
    let node = computation.nodes.iter().find(|node| node.id == declared.node);
    let method = node
        .map(|node| serde_json::to_string(&(node.op.clone(), node.params.clone())).unwrap_or_default())
        .unwrap_or_default();
    let inputs = node
        .map(|node| node.args.iter().filter_map(|arg| {
            let id = arg.input.clone().or_else(|| arg.node.as_ref().map(|n| format!("node:{n}:{}", if arg.output.is_empty() { port.name.clone() } else { arg.output.clone() })))?;
            let key = arg.node.as_ref().and_then(|n| {
                if arg.output.is_empty() {
                    values.iter().find_map(|((node, _port), value)| (node == n).then_some(value))
                } else {
                    values.get(&(n.clone(), arg.output.clone()))
                }
            });
            let direct = arg.input.as_ref().and_then(|id| inputs.get(id.as_str())).and_then(|input| {
                input.value.as_ref().zip(input.unit.as_ref()).map(|(value, unit)| (value.clone(), unit.clone()))
            });
            let snapshot = key.map(|(v, u)| (v.clone(), u.clone())).or(direct);
            Some(crate::contract::DerivationInput { id, value: snapshot.as_ref().map(|(v, _)| v.clone()), unit: snapshot.map(|(_, u)| u) })
        }).collect()).unwrap_or_default();
    crate::contract::Derivation {
        value,
        method,
        inputs,
        reference: declared.reference.clone(),
        uncertainty,
        local_formulas_digest: computation.local_formulas_digest(),
        provenance: crate::contract::DerivationProvenance {
            computation: computation.id.clone(),
            node: declared.node.clone(),
            port: port.name.clone(),
            evaluator: EVALUATOR.to_string(),
        },
        claim_boundary: crate::contract::ClaimBoundary {
            level,
            statement: "仅支持按 method 与 inputs 回放该 computation 输出；不扩展到未声明的因果或泛化 claim".to_string(),
        },
    }
}

/// 节点表达式身份：同一身份在一次求值内可复用结果。
///
/// 不包含节点 id（它只是图里的位置），但包含输出身份（单位 / 估计器 /
/// scope / 条件），因此「同样的算术但不同测量身份」不会被错误合并。
fn node_signature(node: &ComputationNode) -> Option<String> {
    let identities: Vec<&crate::identity::ValueIdentity> =
        node.outputs.iter().map(|port| &port.identity).collect();
    let value =
        serde_json::to_value((&node.op, &node.level, &node.args, &node.params, identities)).ok()?;
    // 身份串不出（非有限数等）就放弃节点级复用，而不是得到错误身份。
    crate::value::canonical_json(&value).ok()
}

/// 依赖失败传播：按最具体的上游原因阻断下游。
fn dependency_failure(
    node: &ComputationNode,
    statuses: &BTreeMap<String, (BackendStatus, Option<String>)>,
) -> Option<Failure> {
    let mut worst: Option<(u8, String)> = None;
    for arg in &node.args {
        let Some(node_id) = arg.node.as_deref() else {
            continue;
        };
        let Some((status, reason)) = statuses.get(node_id) else {
            continue;
        };
        if status.is_ok() {
            continue;
        }
        let rank = match status {
            BackendStatus::Error => 3,
            BackendStatus::NeedsBackend | BackendStatus::Undetermined => 2,
            BackendStatus::Missing => 1,
            BackendStatus::Ok => 0,
            BackendStatus::Other(_) => 3,
        };
        let reason = format!(
            "依赖节点 `{node_id}` 未产出（{}：{}）",
            status.as_str(),
            reason.as_deref().unwrap_or("没有原因")
        );
        if worst
            .as_ref()
            .map(|(current, _)| rank > *current)
            .unwrap_or(true)
        {
            worst = Some((rank, reason));
        }
    }
    worst.map(|(rank, reason)| Failure {
        status: match rank {
            3 => BackendStatus::Error,
            2 => BackendStatus::NeedsBackend,
            _ => BackendStatus::Missing,
        },
        reason,
    })
}

/// 拓扑顺序；校验通过后必然存在。
///
/// 区间求解器与求值器共用同一份排序，避免两套图遍历出现分歧。
pub(crate) fn topological_order(computation: &Computation) -> Result<Vec<usize>, String> {
    let index: BTreeMap<&str, usize> = computation
        .nodes
        .iter()
        .enumerate()
        .map(|(position, node)| (node.id.as_str(), position))
        .collect();
    let mut done = vec![false; computation.nodes.len()];
    let mut order = Vec::with_capacity(computation.nodes.len());
    while order.len() < computation.nodes.len() {
        let mut progressed = false;
        for (position, node) in computation.nodes.iter().enumerate() {
            if done[position] {
                continue;
            }
            let ready = node.args.iter().all(|arg| match arg.node.as_deref() {
                Some(id) if !id.trim().is_empty() => {
                    index.get(id).map(|target| done[*target]).unwrap_or(true)
                }
                _ => true,
            });
            if ready {
                done[position] = true;
                order.push(position);
                progressed = true;
            }
        }
        if !progressed {
            return Err("节点图有环，无法拓扑排序（校验应已拦住）".to_string());
        }
    }
    Ok(order)
}

/// 交给 internal handler 的一次调用；算不了的量原样交回原因。
pub(crate) fn corpus_request(
    node: &ComputationNode,
    input: &ComputationInput,
    uri: &str,
) -> BackendRequest {
    BackendRequest {
        protocol: ComponentProtocol::default(),
        schema: atlas_backend::SCHEMA_BACKEND_REQUEST.to_string(),
        backend: EVALUATOR.to_string(),
        quantity: node.op.clone(),
        pathway: "file".to_string(),
        model: ModelRef {
            id: node.id.clone(),
            uri: None,
            format: None,
            meta: Map::new(),
        },
        corpus: Some(CorpusRef {
            id: input.id.clone(),
            uri: Some(uri.to_string()),
            format: input.format.clone(),
            language: None,
            meta: Map::new(),
        }),
        unit: None,
        seed: None,
        steps: None,
        params: Map::new(),
        provenance: RequestProvenance::default(),
        meta: Map::new(),
    }
}

/// 调用 internal `corpus.file` 并把状态翻成内部 Failure。
pub(crate) fn corpus_handler(
    node: &ComputationNode,
    input: &ComputationInput,
    uri: &str,
) -> Result<(Value, Unit), Failure> {
    let request = corpus_request(node, input, uri);
    let result = internal::invoke_handler("corpus.file", &request);
    match result.status {
        BackendStatus::Ok => {
            let value = result
                .value
                .ok_or_else(|| error("internal handler 返回 ok 却没有值"))?;
            let unit = result
                .unit
                .ok_or_else(|| error("internal handler 返回 ok 却没有单位"))?;
            Ok((value, unit))
        }
        BackendStatus::Missing => Err(missing(
            result
                .reason
                .unwrap_or_else(|| "语料没有提供这个量".to_string()),
        )),
        BackendStatus::NeedsBackend => Err(needs_backend(
            result
                .reason
                .unwrap_or_else(|| "内部 handler 不认识这个量".to_string()),
        )),
        BackendStatus::Error => Err(error(
            result
                .reason
                .unwrap_or_else(|| "内部 handler 执行失败".to_string()),
        )),
        other => Err(error(format!("未知状态 `{}`", other.as_str()))),
    }
}

#[cfg(test)]
mod tests;
