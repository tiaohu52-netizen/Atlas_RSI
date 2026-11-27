//! 能力协商与能力图（`atlas-capability`）接入唯一入口。
//!
//! 十一个操作都是纯判定/纯算术，不执行模型，也不持有目录：操作面、回执、地图全部是输入数据。
//! - `capability.negotiate`：逐目标量给 `answerable` / `partial` / `needs_backend` /
//!   `undetermined`，并把缺的边、被阻塞的声明字段（带 JSON 路径）逐条点名；
//!   能力不足时 `question` 原样回显，**问题定义不删**。
//! - `capability.explain`：只把契约里的缺口摊开成人话，不新增判定、不改状态。
//! - `capability.route`：按声明给出候选路由；没有候选的量记在 `no_route`，
//!   候选顺序只反映声明事实，不是质量结论。
//! - `capability.basis`：从声明的 L1 tap 候选求最小测量基，覆盖不了的 want 带原因。
//! - `capability.closure`：从已持有的值算不动点闭包，每个可达 schema 附一条独立见证计划。
//! - `capability.crystallize`：从 `atlas.shared_plan_receipt/1` 挖掘重复路径，产出组合**提案**；
//!   不注册、不执行，注册走 composition 静态校验 + 用户裁定。
//! - `capability.resolve_backend`：把结构化缺口路由成后端提案，恒 `executed=false`。
//! - `capability.hypothesize`（P6）：从结构 + 证据归纳语义假设提案；结构未稳定 ⇒ premature，
//!   永远 `authority=proposal`，不冒充新发现。
//! - `capability.collect_receipts`（P6）：把入口层从 store/session 读出的回执校验、筛选、
//!   按内容摘要去重，产出可寻址的共享可执行见证；核不读盘、不发明回执。
//! - `capability.basis_cost_select`（P6）：在声明成本与逐维预算下选测量基，最小化**调用方
//!   声明的单个成本维**；缺成本点名 unpriced 不补 0，超预算留 Pareto 前沿，不发明权重/总分。
//!
//! CLI 侧的 `atlas capability closure|crystallize|basis` 负责把当前 Catalog 的操作面、
//! 版本与执行回执注入请求；组件本身不做隐式目录查询，因此产物可以独立重放。
//!
//! 本文件不含模型格式名、家族名或访问面名单：通路、格式、面全部来自输入声明，
//! 真实 manifest（`backends/*.json`）由调用方作为数据喂进来。
//!
//! 非权威：不执行模型、不选模型、不授予访问权；`answerable` 只表示「按声明可答」，
//! 不等于「已观测」。

use crate::adapters::adapter::{failure, operation, parse, ready, ComponentAdapter};
use crate::{Component, Operation, OperationResult, ResultStatus, TypedValue};
use atlas_capability::{
    basis_cost, basis_cost_select, capability_closure, collect_receipts, crystallize, explain,
    hypothesize, measurement_basis_from, negotiate, resolve_backend, route, BackendRouteRequest,
    BasisCostRequest, BasisCostSelectRequest, CapabilityClosureRequest, CapabilityContract,
    CapabilityRequest, CrystallizeRequest, ExecutabilityMap, HypothesizeRequest,
    MeasurementBasisRequest, ReceiptCollectionRequest, SCHEMA_BACKEND_RESOLUTION,
    SCHEMA_BACKEND_ROUTE_REQUEST, SCHEMA_BASIS_COST_FACE, SCHEMA_BASIS_COST_REQUEST,
    SCHEMA_BASIS_COST_SELECTION, SCHEMA_BASIS_COST_SELECT_REQUEST, SCHEMA_CAPABILITY_CLOSURE,
    SCHEMA_CLOSURE_REQUEST, SCHEMA_CONTRACT, SCHEMA_CRYSTALLIZE_REQUEST, SCHEMA_EXECUTABILITY_MAP,
    SCHEMA_EXPLANATION, SCHEMA_HYPOTHESIZE_REQUEST, SCHEMA_MEASUREMENT_BASIS,
    SCHEMA_MEASUREMENT_BASIS_REQUEST, SCHEMA_PLAN_CRYSTAL, SCHEMA_RECEIPT_COLLECTION,
    SCHEMA_RECEIPT_COLLECTION_REQUEST, SCHEMA_REQUEST, SCHEMA_ROUTE, SCHEMA_SEMANTIC_HYPOTHESIS,
};
use serde_json::json;
use std::collections::BTreeMap;

/// 访问面与能力协商组件。
pub struct CapabilityComponents;

impl ComponentAdapter for CapabilityComponents {
    fn component(&self) -> Component {
        Component {
            id: "capability".into(),
            version: "1".into(),
            operations: vec![
                operation(
                    "capability", "cooperate",
                    &[("request", atlas_capability::cooperation::SCHEMA_COOPERATION_REQUEST,
                        "named inputs, target schemas and bounded search; discover or evaluate")],
                    ("report", atlas_capability::cooperation::SCHEMA_COOPERATION_REPORT,
                        "alternative plans, missing edges, root values and actual shared execution"), true, None,
                ),
                operation(
                    "capability",
                    "negotiate",
                    &[(
                        "request",
                        SCHEMA_REQUEST,
                        "目标量 + 声明的访问面 + provider/adapter 声明 + 预算与证据等级要求（全开放词表）",
                    )],
                    (
                        "contract",
                        SCHEMA_CONTRACT,
                        "逐量结论：answerable/partial/needs_backend/undetermined，缺的边与被阻塞的声明字段都点名",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "explain",
                    &[(
                        "contract",
                        SCHEMA_CONTRACT,
                        "capability.negotiate 产出的契约；解释不引入新判定",
                    )],
                    (
                        "explanation",
                        SCHEMA_EXPLANATION,
                        "逐量「为什么是这个状态 / 补什么才能变」+ 缺失访问面与阻塞字段汇总",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "route",
                    &[(
                        "request",
                        SCHEMA_REQUEST,
                        "同一份协商请求；路由候选与 negotiate 共用判定口径",
                    )],
                    (
                        "route",
                        SCHEMA_ROUTE,
                        "按声明给出的候选路由；无候选的量进 no_route，顺序不解读成优劣",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "basis",
                    &[(
                        "request",
                        SCHEMA_MEASUREMENT_BASIS_REQUEST,
                        "候选 L1 tap + 目标 wants + 声明的操作端口面（CLI 从 Catalog 注入）+ 精确搜索上限",
                    )],
                    (
                        "basis",
                        SCHEMA_MEASUREMENT_BASIS,
                        "最小 L1 测量基：covered/uncovered 带原因、每个 covered 的 L2 派生计划、exact/greedy 与近似比声明",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "closure",
                    &[(
                        "request",
                        SCHEMA_CLOSURE_REQUEST,
                        "已持有的 schema + 声明的操作端口（含跨端口约束）+ 深度/节点预算",
                    )],
                    (
                        "closure",
                        SCHEMA_CAPABILITY_CLOSURE,
                        "不动点闭包：每个可达 schema 附一条最短见证计划；预算截断进 frontier 而不是假装完整",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "crystallize",
                    &[(
                        "request",
                        SCHEMA_CRYSTALLIZE_REQUEST,
                        "共享计划执行回执（计划 + 结果 + 观测条件）+ 支持度阈值 + 当前操作版本",
                    )],
                    (
                        "crystal",
                        SCHEMA_PLAN_CRYSTAL,
                        "重复路径的结晶提案：结构化路径/摘要/支持度/条件分布/lineage/组合定义；只是提案，不是注册",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "resolve_backend",
                    &[
                        (
                            "request",
                            SCHEMA_BACKEND_ROUTE_REQUEST,
                            "结构化缺口（missing/unlocks/computed_so_far）+ 版本信息",
                        ),
                        (
                            "map",
                            SCHEMA_EXECUTABILITY_MAP,
                            "版本化可执行性事实；每行必须回指一次真实协商/执行收据",
                        ),
                    ],
                    (
                        "resolution",
                        SCHEMA_BACKEND_RESOLUTION,
                        "四态结论 + 按可核对事实排序的提案；恒 executed=false，执行需用户批准",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "hypothesize",
                    &[(
                        "request",
                        SCHEMA_HYPOTHESIZE_REQUEST,
                        "现象/对照/反事实预测/待补L1/可证伪条件/替代解释 + 结构提案指针与稳定性（语义提案必须基于结构）",
                    )],
                    (
                        "hypothesis",
                        SCHEMA_SEMANTIC_HYPOTHESIS,
                        "语义假设提案：status 由结构稳定性+待补L1重算（premature/proposed/testable），authority 恒 proposal，不冒充新发现",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "basis_cost",
                    &[(
                        "request",
                        SCHEMA_BASIS_COST_REQUEST,
                        "已求解测量基 + 调用方声明的逐 tap 成本（开放成本维）+ 出处；只登记选中 tap 的声明成本，缺声明者点名",
                    )],
                    (
                        "basis_cost_face",
                        SCHEMA_BASIS_COST_FACE,
                        "测量基成本声明面：cost_face/missing_taps/complete 由内嵌基+声明成本复算；不补 0、不聚合标量、不改基选择算法",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "collect_receipts",
                    &[(
                        "request",
                        SCHEMA_RECEIPT_COLLECTION_REQUEST,
                        "入口层读出的回执来源（source_ref + receipt）+ 调用方声明的筛选（计划 id/roots/条件子集）+ 出处",
                    )],
                    (
                        "receipt_collection",
                        SCHEMA_RECEIPT_COLLECTION,
                        "共享可执行见证集合：按内容摘要去重、内嵌完整回执供离线复算；被拒来源具名保留，计数守恒；核不读盘不发明回执",
                    ),
                    true,
                    None,
                ),
                operation(
                    "capability",
                    "basis_cost_select",
                    &[(
                        "request",
                        SCHEMA_BASIS_COST_SELECT_REQUEST,
                        "测量基请求（candidates/targets/操作面/exact_limit）+ 声明逐 tap 成本 + 声明目标成本维 + 声明逐维预算上限",
                    )],
                    (
                        "basis_cost_selection",
                        SCHEMA_BASIS_COST_SELECTION,
                        "成本感知测量基：selected/covered/uncovered/cost_totals/budget_lines/unpriced/frontier 全部由内嵌请求复算；缺成本不补 0，超预算留前沿，贪心不声称最优",
                    ),
                    true,
                    None,
                ),
            ],
            non_authorities: vec![
                "model execution".into(),
                "model selection".into(),
                "granting or revoking access".into(),
                "returning a blanket `unsupported` instead of naming the missing edge".into(),
                "inventing access surfaces, routes or alternatives the caller did not declare".into(),
                "dropping a question because current capability cannot serve it".into(),
                "presenting a semantic hypothesis as a confirmed discovery (always authority=proposal)".into(),
                "opening a semantic hypothesis before its structural basis is stable".into(),
                "inventing cost dimensions or aggregating declared costs into a scalar (basis_cost records caller-declared cost data only)".into(),
                "filling a missing tap cost with zero (basis_cost names missing taps instead)".into(),
                "reading the store or session itself (collect_receipts consumes receipts the entry layer already read)".into(),
                "inventing a receipt or an execution that did not happen (collect_receipts only validates, filters and deduplicates)".into(),
                "claiming two byte-identical receipts are two verified executions (receipt identity is content digest until the receipt contract carries an execution id)".into(),
                "inventing cost weights or aggregating cost dimensions into a total score (basis_cost_select minimizes one caller-declared dimension only)".into(),
                "pricing a missing cost as zero (basis_cost_select names unpriced candidates and leaves the gap)".into(),
            ],
        }
    }

    fn invoke_in(&self, catalog: &crate::Catalog, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        self.invoke_with_store(catalog, op, inputs, None)
    }

    fn invoke_with_store(&self, catalog: &crate::Catalog, op: &Operation,
        inputs: &BTreeMap<String, TypedValue>, store: Option<&atlas_store::Store>) -> OperationResult {
        if op.id != "capability.cooperate" { return self.invoke(op, inputs); }
        let req = match parse::<atlas_capability::cooperation::CooperationRequest>(op, inputs, "request") {
            Ok(req) => req, Err(result) => return result,
        };
        let bridge = catalog
            .worker_bridge()
            .map(|executor| executor.as_ref() as &crate::WorkerBridge<'_>);
        match crate::cooperate::run_with_store_and_bridge(catalog, &req, store, bridge) {
            Ok(report) => ready(op, json!(report), inputs),
            Err(reason) => failure(op, ResultStatus::Error, "cooperation_request", "request", reason,
                "inspect the declared inputs, targets and search limits"),
        }
    }

    fn invoke(
        &self,
        operation: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        let result = match operation.id.as_str() {
            "capability.negotiate" => parse::<CapabilityRequest>(operation, inputs, "request")
                .map(|request| json!(negotiate(&request))),
            "capability.explain" => parse::<CapabilityContract>(operation, inputs, "contract")
                .map(|contract| json!(explain(&contract))),
            "capability.route" => parse::<CapabilityRequest>(operation, inputs, "request")
                .map(|request| json!(route(&request))),
            "capability.basis" => {
                parse::<MeasurementBasisRequest>(operation, inputs, "request")
                    .map(|request| json!(measurement_basis_from(&request)))
            }
            "capability.closure" => {
                parse::<CapabilityClosureRequest>(operation, inputs, "request")
                    .map(|request| json!(capability_closure(&request)))
            }
            "capability.crystallize" => parse::<CrystallizeRequest>(operation, inputs, "request")
                .map(|request| json!(crystallize(&request))),
            "capability.resolve_backend" => parse::<BackendRouteRequest>(operation, inputs, "request")
                .and_then(|request| {
                    parse::<ExecutabilityMap>(operation, inputs, "map")
                        .map(|map| json!(resolve_backend(&request, &map)))
                }),
            "capability.hypothesize" => parse::<HypothesizeRequest>(operation, inputs, "request")
                .and_then(|request| {
                    hypothesize(request).map(|h| json!(h)).map_err(|error| {
                        failure(
                            operation,
                            ResultStatus::Error,
                            "capability_hypothesis_invalid",
                            "request",
                            error.reason(),
                            "supply phenomenon/control/counterfactual_prediction/falsifiable_condition/structure_ref/provenance; status is recomputed from structural stability and pending L1",
                        )
                    })
                }),
            "capability.basis_cost" => parse::<BasisCostRequest>(operation, inputs, "request")
                .and_then(|request| {
                    basis_cost(request).map(|face| json!(face)).map_err(|error| {
                        failure(
                            operation,
                            ResultStatus::Error,
                            "capability_basis_cost_invalid",
                            "request",
                            error.reason(),
                            "supply a solved measurement basis + caller-declared per-tap costs + provenance; cost_face/missing_taps/complete are recomputed from the embedded basis and declared costs",
                        )
                    })
                }),
            "capability.collect_receipts" => parse::<ReceiptCollectionRequest>(operation, inputs, "request")
                .and_then(|request| {
                    collect_receipts(request).map(|collection| json!(collection)).map_err(|error| {
                        failure(
                            operation,
                            ResultStatus::Error,
                            "capability_receipt_collection_invalid",
                            "request",
                            error.reason(),
                            "supply receipt sources (source_ref + receipt) read by the entry layer + declared filter + provenance; witnesses/rejected/duplicates/counts are recomputed from the embedded sources",
                        )
                    })
                }),
            "capability.basis_cost_select" => parse::<BasisCostSelectRequest>(operation, inputs, "request")
                .and_then(|request| {
                    basis_cost_select(request).map(|selection| json!(selection)).map_err(|error| {
                        failure(
                            operation,
                            ResultStatus::Error,
                            "capability_basis_cost_select_invalid",
                            "request",
                            error.reason(),
                            "supply a measurement basis request + caller-declared per-tap costs + one declared objective dimension + optional per-dimension budgets + provenance; every conclusion is recomputed from the embedded request",
                        )
                    })
                }),
            other => Err(failure(
                operation,
                ResultStatus::Error,
                "unknown_operation",
                other,
                format!("`{other}` 不在 capability 组件的操作表"),
                "使用 catalog 声明的 operation id",
            )),
        };
        match result {
            Ok(value) => ready(operation, value, inputs),
            Err(failure) => failure,
        }
    }
}
