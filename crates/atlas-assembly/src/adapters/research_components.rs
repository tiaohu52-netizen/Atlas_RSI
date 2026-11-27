//! Typed entry points for the existing in-memory RSI experiments and their independent checks.

use super::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
#[cfg(feature = "capability_components")]
use atlas_capability::{CapabilityClosureRequest, SCHEMA_CLOSURE_REQUEST};
use atlas_recursion::rsi::specimen_lab::SCHEMA_SPECIMEN_LAB_REPORT;
use atlas_recursion::rsi::*;
use serde::{de::DeserializeOwned, Serialize};
use std::collections::BTreeMap;

type Inputs = BTreeMap<String, TypedValue>;

struct Experiment {
    id: &'static str,
    input: &'static str,
    output: &'static str,
    description: &'static str,
    deterministic: bool,
    run: fn(&Operation, &Inputs) -> OperationResult,
}

// This declaration binds each input/output contract to the same calculator and postcheck as the CLI.
macro_rules! experiment {
    ($id:literal, $input:expr, $output:expr, $description:literal, $deterministic:literal, $run:expr, $check:path) => {
        Experiment {
            id: $id,
            input: $input,
            output: $output,
            description: $description,
            deterministic: $deterministic,
            run: |op, inputs| checked(op, inputs, $run, $check),
        }
    };
}

const EXPERIMENTS: &[Experiment] = &[
    experiment!(
        "machine.run",
        SCHEMA_MACHINE_REQUEST,
        SCHEMA_MACHINE_REPORT,
        "压缩、尺度公式发现与共进化的联合实验及逐项证据",
        true,
        run_machine,
        machine_violations
    ),
    experiment!(
        "rsi.run",
        SCHEMA_RSI_REQUEST,
        SCHEMA_RSI_REPORT,
        "基于显式捕获、划分和候选预算的 RSI 回路",
        true,
        run_rsi,
        rsi_report_violations
    ),
    experiment!(
        "rsi.exhaustive",
        SCHEMA_RSI_EXHAUSTIVE_REQUEST,
        SCHEMA_RSI_EXHAUSTIVE,
        "对提交的捕获穷举程序，报告含本次挂钟耗时",
        false,
        run_exhaustive,
        exhaustive_violations
    ),
    experiment!(
        "rsi.discovery",
        SCHEMA_RSI_DISCOVERY_REQUEST,
        SCHEMA_RSI_DISCOVERY,
        "编译候选公式并在封存划分检验",
        true,
        run_discovery,
        discovery_violations
    ),
    experiment!(
        "rsi.jump",
        SCHEMA_RSI_JUMP_REQUEST,
        SCHEMA_RSI_JUMP,
        "比较调用者声明的发现种子与任务面",
        true,
        run_jump,
        jump_violations
    ),
    experiment!(
        "rsi.curriculum",
        SCHEMA_RSI_CURRICULUM_REQUEST,
        SCHEMA_RSI_CURRICULUM,
        "跨难度阶段比较程序和真实读数",
        true,
        run_curriculum,
        curriculum_violations
    ),
    experiment!(
        "rsi.coevolve",
        SCHEMA_COEVOLUTION_REQUEST,
        SCHEMA_COEVOLUTION_REPORT,
        "在指定挑战序列上比较仪器和构造器更新",
        true,
        run_coevolution,
        coevolution_violations
    ),
    experiment!(
        "rsi.emerge",
        SCHEMA_EMERGENCE_REQUEST,
        SCHEMA_EMERGENCE_REPORT,
        "在声明的尺度、数据族和封存划分上测公式",
        true,
        run_emergence,
        emergence_violations
    ),
    experiment!(
        "rsi.storage",
        SCHEMA_STORAGE_REQUEST,
        SCHEMA_STORAGE_REPORT,
        "实测提交矩阵上的编解码、载荷和重构误差",
        true,
        run_storage,
        storage_violations
    ),
    experiment!(
        "rsi.project",
        SCHEMA_PROJECTION_REQUEST,
        SCHEMA_PROJECTION_REPORT,
        "按给定目标轨迹计算投影和对照",
        true,
        run_projection,
        projection_violations
    ),
    #[cfg(feature = "capability_components")]
    experiment!(
        "rsi.debts",
        SCHEMA_CLOSURE_REQUEST,
        SCHEMA_DEBT_LEDGER,
        "从显式能力闭包请求核算缺失边",
        true,
        |req| Ok(inventory_debts(req)),
        debt_ledger_violations
    ),
    #[cfg(feature = "capability_components")]
    experiment!(
        "rsi.proposals",
        SCHEMA_CLOSURE_REQUEST,
        SCHEMA_RSI_PROPOSALS,
        "基于能力闭包提出补测计划",
        true,
        |req: &CapabilityClosureRequest| Ok(run_proposals(&RsiProposalsRequest {
            closure: req.clone()
        })),
        proposals_violations
    ),
    experiment!(
        "rsi.architecture",
        SCHEMA_TOPOLOGY_REAL_REQUEST,
        SCHEMA_TOPOLOGY_REAL,
        "从提交的配置推导拓扑，在请求种子上构造受控权重",
        true,
        run_topology_real,
        topology_real_violations
    ),
    experiment!(
        "rsi.train",
        SCHEMA_TOPOLOGY_TRAIN_REQUEST,
        SCHEMA_TOPOLOGY_TRAIN,
        "在调用方声明的标本拓扑、优化参数和步数下测 BF16 梯度",
        true,
        run_topology_train,
        topology_train_violations
    ),
    experiment!(
        "rsi.substrate",
        SCHEMA_SUBSTRATE_REQUEST,
        SCHEMA_SUBSTRATE_REPORT,
        "在声明的矩阵族、搜索空间和真值上检验数值方法",
        true,
        run_substrate,
        substrate_violations
    ),
    experiment!(
        "rsi.digest_emergence",
        SCHEMA_EMERGENCE_REPORT,
        SCHEMA_CONTEXT_DIGEST,
        "消费涌现终端报告，登记目录级必需消费边，使活体合并能够真实销账",
        true,
        run_context_digest,
        context_digest_violations
    ),
    experiment!(
        "rsi.digest_storage",
        SCHEMA_STORAGE_REPORT,
        SCHEMA_CONTEXT_DIGEST,
        "消费存储终端报告，登记目录级必需消费边，使活体合并能够真实销账",
        true,
        run_context_digest,
        context_digest_violations
    ),
    experiment!(
        "rsi.digest_topology",
        SCHEMA_TOPOLOGY_TRAIN,
        SCHEMA_CONTEXT_DIGEST,
        "消费训练动力学终端报告，登记目录级必需消费边，使活体合并能够真实销账",
        true,
        run_context_digest,
        context_digest_violations
    ),
    experiment!(
        "rsi.digest_specimen",
        SCHEMA_SPECIMEN_LAB_REPORT,
        SCHEMA_CONTEXT_DIGEST,
        "消费标本实验终端报告，登记目录级必需消费边，使活体合并能够真实销账",
        true,
        run_context_digest,
        context_digest_violations
    ),
];

pub(crate) struct ResearchExperiments;

impl ComponentAdapter for ResearchExperiments {
    fn component(&self) -> Component {
        let operations = EXPERIMENTS
            .iter()
            .map(|method| {
                let (component, name) = method
                    .id
                    .split_once('.')
                    .expect("declared component.operation");
                let mut op = operation(
                    component,
                    name,
                    &[("request", method.input, "显式实验输入与条件")],
                    ("report", method.output, method.description),
                    true,
                    None,
                );
                op.deterministic = method.deterministic;
                op
            })
            .collect();
        Component {
            id: "rsi".into(),
            version: "1".into(),
            operations,
            non_authorities: vec![
                "editing a caller's checkpoint".into(),
                "external training".into(),
                "generalization beyond the supplied experimental conditions".into(),
            ],
        }
    }

    fn invoke(&self, op: &Operation, inputs: &Inputs) -> OperationResult {
        match EXPERIMENTS.iter().find(|method| method.id == op.id) {
            Some(experiment) => (experiment.run)(op, inputs),
            None => failure(
                op,
                ResultStatus::Error,
                "unknown_operation",
                "operation",
                "未登记的研究操作",
                "查询当前组件目录",
            ),
        }
    }
}

fn checked<I: DeserializeOwned, O: Serialize>(
    op: &Operation,
    inputs: &Inputs,
    calculate: fn(&I) -> Result<O, RsiError>,
    validate: fn(&O) -> Vec<String>,
) -> OperationResult {
    let request = match parse(op, inputs, "request") {
        Ok(request) => request,
        Err(result) => return result,
    };
    let result = match calculate(&request) {
        Ok(result) => result,
        Err(error) => {
            return failure(
                op,
                ResultStatus::Error,
                "research_request",
                "request",
                error.reason(),
                "核对提交的实验条件",
            )
        }
    };
    let issues = validate(&result);
    if !issues.is_empty() {
        return failure(
            op,
            ResultStatus::Error,
            "research_verification",
            "report",
            issues.join("；"),
            "核对实验结果与复算证据",
        );
    }
    match serde_json::to_value(result) {
        Ok(value) => ready(op, value, inputs),
        Err(error) => failure(
            op,
            ResultStatus::Error,
            "serialization",
            "report",
            error.to_string(),
            "核对结果契约",
        ),
    }
}
