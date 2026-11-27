//! 问题编译器（`atlas-inquiry`）接入唯一入口：开放问题 → 引用**已注册 operation**
//! 的计划 → 部分答案 / `needs_backend` / `undetermined`。
//!
//! 定义与执行分离落在端口上：
//! - `inquiry.define` 只校验并保留定义，不执行任何东西，也不看目录；
//! - `inquiry.plan` 对照**真实已注册目录**解析步骤。目录快照由唯一入口在
//!   `Catalog::discover()` 时注入（也可以由请求信封自己声明一份）；本文件里
//!   没有任何 operation 名单，快照内容全部来自目录数据本身。目录既没注入
//!   也没声明时返回 `needs_input` 并点名缺 `catalog`，**不**把「看不到目录」
//!   说成「operation 不存在」；
//! - `inquiry.answer` 只把执行回执合成答案；计划里的预测一律记在
//!   `predictions`，永不升级为证据，所以没有实测回执时最多是部分答案或
//!   `needs_backend`；
//! - `inquiry.refine` 从答案的具名缺口推出下一版问题定义（`revision` 递增），
//!   不删未被回答的未知量。
//!
//! 非权威：不执行模型、不选后端、不替调用方决定问题该不该放弃。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Availability, Catalog, Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_inquiry::{
    answer, define, missing_answer_inputs, plan, refine, Inquiry, InquiryAnswer, InquiryRequest,
    OperationCatalog, OperationDecl, PortDecl, SCHEMA_ANSWER, SCHEMA_INQUIRY,
    SCHEMA_OPERATION_CATALOG, SCHEMA_PLAN, SCHEMA_REQUEST,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 问题定义、计划、答案与精化。
pub struct InquiryComponents {
    /// 唯一入口注入的真实已注册目录快照；`None` = 没有注入（不假装是空目录）。
    injected: Option<OperationCatalog>,
}

impl InquiryComponents {
    /// 用当前已注册目录的快照构造（`Catalog::discover()` 的注入路径）。
    pub fn with_catalog(injected: OperationCatalog) -> Self {
        Self {
            injected: Some(injected),
        }
    }

    /// 只做端口登记的实例：目录只能来自请求信封声明。
    pub fn declaration_only() -> Self {
        Self { injected: None }
    }

    /// 目录解析：请求信封声明优先，其次唯一入口注入的快照；两者都没有就点名。
    fn catalog_for(
        &self,
        op: &Operation,
        request: &InquiryRequest,
    ) -> Result<OperationCatalog, OperationResult> {
        if let Some(catalog) = request.catalog.clone().or_else(|| self.injected.clone()) {
            return Ok(catalog);
        }
        Err(failure(
            op,
            ResultStatus::NeedsInput,
            "needs_catalog",
            "catalog",
            "没有可对照的 operation 目录：请求信封未声明 `catalog`，本次调用也没有注入已注册目录",
            "绑定 atlas.operation_catalog/1（例如 `atlas component catalog` 的快照），或经唯一入口调用以注入已注册目录；不要把缺目录当成 operation 不存在",
        ))
    }
}

impl Default for InquiryComponents {
    fn default() -> Self {
        Self::declaration_only()
    }
}

/// 本组件的 operation 与端口声明（schema id 全部取自 `atlas-inquiry` 的注册数据）。
pub fn declared_component() -> Component {
    Component {
        id: "inquiry".into(),
        version: "1".into(),
        operations: vec![
            operation(
                "inquiry",
                "define",
                &[(
                    "inquiry",
                    SCHEMA_INQUIRY,
                    "开放问题定义：question_kind、绑定、未知量、预算与要求证据等级（开放词表）",
                )],
                (
                    "inquiry",
                    SCHEMA_INQUIRY,
                    "校验后的问题定义；无效也原样保留并具名缺陷，不因执行条件缺失删定义",
                ),
                true,
                None,
            ),
            operation(
                "inquiry",
                "plan",
                &[(
                    "request",
                    SCHEMA_REQUEST,
                    "请求信封：问题定义 +（可选）自声明的 operation 目录快照",
                )],
                (
                    "plan",
                    SCHEMA_PLAN,
                    "引用已注册 operation 的 DAG：未注册/缺后端/预算截断全部点名，计划本身不执行任何东西",
                ),
                true,
                None,
            ),
            operation(
                "inquiry",
                "answer",
                &[(
                    "request",
                    SCHEMA_REQUEST,
                    "请求信封：问题定义 + 同源计划 + 执行回执（observations）",
                )],
                (
                    "answer",
                    SCHEMA_ANSWER,
                    "由回执支撑的答案或部分答案；预测只进 predictions，无回执时 needs_backend/undetermined",
                ),
                true,
                None,
            ),
            operation(
                "inquiry",
                "refine",
                &[
                    (
                        "request",
                        SCHEMA_REQUEST,
                        "请求信封：待精化的问题定义（与新回执）",
                    ),
                    (
                        "answer",
                        SCHEMA_ANSWER,
                        "上一轮答案：它的 unresolved 与具名缺口决定下一步问什么",
                    ),
                ],
                (
                    "inquiry",
                    SCHEMA_INQUIRY,
                    "下一版问题定义：revision 递增，未答的未知量与原步骤 id 都保留",
                ),
                true,
                None,
            ),
        ],
        non_authorities: vec![
            "model execution".into(),
            "backend selection".into(),
            "deciding whether the caller should keep the question".into(),
            "treating a plan prediction as evidence".into(),
            "dropping definitions or unknowns that current capability cannot serve".into(),
            "ranking questions or folding them into one scalar score".into(),
        ],
    }
}

impl ComponentAdapter for InquiryComponents {
    fn component(&self) -> Component {
        declared_component()
    }

    fn invoke(
        &self,
        op: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let result = match op.id.as_str() {
            "inquiry.define" => parse::<Inquiry>(op, inputs, "inquiry")
                .map(|inquiry| json!(define(&inquiry))),
            "inquiry.plan" => (|| {
                let request = parse::<InquiryRequest>(op, inputs, "request")?;
                let inquiry = request.inquiry.clone().ok_or_else(|| {
                    failure(
                        op,
                        ResultStatus::NeedsInput,
                        "needs_inquiry",
                        "request.inquiry",
                        "请求信封里没有问题定义；计划不能凭空生成步骤",
                        &format!("绑定 `{SCHEMA_INQUIRY}` 的问题定义后重新 plan"),
                    )
                })?;
                let catalog = self.catalog_for(op, &request)?;
                Ok(json!(plan(&inquiry, &catalog)))
            })(),
            "inquiry.answer" => (|| {
                let request = parse::<InquiryRequest>(op, inputs, "request")?;
                if let Some(missing) = missing_answer_inputs(&request) {
                    return Err(failure(
                        op,
                        ResultStatus::NeedsInput,
                        "needs_answer_inputs",
                        "request",
                        format!(
                            "合成答案缺少：{}；缺的边点名而不当成空答案",
                            missing.join("、")
                        ),
                        "绑定问题定义与同源 inquiry_plan（回执 observations 可缺，那会走 needs_backend 路径）",
                    ));
                }
                let inquiry = request
                    .inquiry
                    .clone()
                    .expect("missing_answer_inputs 已确认 inquiry 存在");
                let planned = request
                    .plan
                    .clone()
                    .expect("missing_answer_inputs 已确认 plan 存在");
                Ok(json!(answer(&request, &planned, &inquiry)))
            })(),
            "inquiry.refine" => (|| {
                let request = parse::<InquiryRequest>(op, inputs, "request")?;
                let previous = parse::<InquiryAnswer>(op, inputs, "answer")?;
                let inquiry = request.inquiry.clone().ok_or_else(|| {
                    failure(
                        op,
                        ResultStatus::NeedsInput,
                        "needs_inquiry",
                        "request.inquiry",
                        "精化需要上一版问题定义；没有它就无从保留未知量",
                        &format!("绑定 `{SCHEMA_INQUIRY}` 的问题定义"),
                    )
                })?;
                Ok(json!(refine(&request, &inquiry, &previous)))
            })(),
            other => Err(failure(
                op,
                ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 inquiry 组件的操作表"),
                "使用 catalog 声明的 operation id",
            )),
        };
        match result {
            Ok(value) => ready(op, value, inputs),
            Err(failure) => failure,
        }
    }
}

/// 由当前已注册目录生成 `atlas.operation_catalog/1` 快照。
///
/// id、组件、版本、端口名与端口 schema 逐项取自目录数据；`availability` 是目录
/// 自报状态的字符串回显（`ready` / `unavailable`），本函数不做任何推断。
/// `extra` 用于把尚未注册进去的组件声明一并带上（注册顺序的鸡生蛋问题）。
pub fn catalog_snapshot(catalog: &Catalog, extra: &[Operation]) -> OperationCatalog {
    let mut entries: BTreeMap<String, OperationDecl> = BTreeMap::new();
    for operation in catalog.operations().iter().chain(extra.iter()) {
        if entries.contains_key(&operation.id) {
            continue;
        }
        entries.insert(
            operation.id.clone(),
            OperationDecl {
                id: operation.id.clone(),
                component: operation.component.clone(),
                version: Some(operation.version.clone()),
                inputs: operation
                    .inputs
                    .iter()
                    .map(port_decl)
                    .collect(),
                output: Some(port_decl(&operation.output)),
                availability: match operation.availability {
                    Availability::Ready => "ready".into(),
                    Availability::Unavailable => "unavailable".into(),
                },
                missing: operation.missing.clone(),
            },
        );
    }
    let operations: Vec<OperationDecl> = entries.into_values().collect();
    let count = operations.len();
    OperationCatalog {
        schema: SCHEMA_OPERATION_CATALOG.into(),
        origin: "registered_catalog".into(),
        generated_by: Some(format!("atlas component catalog（{count} 个 operation）")),
        operations,
    }
}

fn port_decl(port: &crate::Port) -> PortDecl {
    PortDecl {
        name: port.name.clone(),
        schema: port.schema.clone(),
        required: port.required,
    }
}
