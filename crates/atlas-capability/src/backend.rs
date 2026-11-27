//! `needs_backend` 的结构化路由：缺什么、补上能走到哪、已算出什么，以及
//! 可执行性地图如何决定四态。
//!
//! 命名事实：`atlas.backend/1` 与 `atlas.backend_request/1` 已由
//! `atlas-backend` 占用（描述具体后端的 quantity/model/pathway 执行请求）。
//! 本模块描述的是**能力缺口**，因此请求契约用
//! `atlas.capability_backend_request/1`，不覆盖既有 wire 契约。
//!
//! 三条纪律：
//! 1. 四态只由可核对的地图行决定：`answerable` 必须有同 code_version /
//!    catalog_digest / environment 的 `answerable` 行且带回收据；
//! 2. 提案永远是提案：`resolve_backend` 不执行任何后端，输出恒为
//!    `executed=false` 且 `approval_required=true`；
//! 3. 缺就点名：没有行覆盖的缺口进 `uncovered`，证据不足进 `gaps`，
//!    不把 `needs_backend` 升级成 `answerable`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// 结构化缺口请求的 schema id。
pub const SCHEMA_BACKEND_ROUTE_REQUEST: &str = "atlas.capability_backend_request/1";
/// 路由结论的 schema id。
pub const SCHEMA_BACKEND_RESOLUTION: &str = "atlas.backend_resolution/1";
/// 可执行性地图的 schema id。
pub const SCHEMA_EXECUTABILITY_MAP: &str = "atlas.executability_map/1";

/// 四态；与协商口径一致。
pub const STATUS_ANSWERABLE: &str = "answerable";
/// 部分缺口有可执行路线。
pub const STATUS_PARTIAL: &str = "partial";
/// 当前没有可执行路线，必须补后端。
pub const STATUS_NEEDS_BACKEND: &str = "needs_backend";
/// 请求本身不足以判定（没声明缺口、或地图行缺证据）。
pub const STATUS_UNDETERMINED: &str = "undetermined";

const GAP_KINDS: [&str; 3] = ["schema", "surface", "estimator"];

/// 一个具名缺口。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BackendGap {
    /// `schema` / `surface` / `estimator`。
    pub kind: String,
    /// 缺的 schema、访问面或估计器 id（开放词表）。
    pub id: String,
    /// 哪些 operation 需要它。
    pub required_by: Vec<String>,
}

/// 补上缺口能走到哪。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BackendUnlocks {
    /// 补上后新增可达的 schema。
    #[serde(default)]
    pub target_schemas: Vec<String>,
    /// 能提供的最高证据等级声明；空或 `none` = 不声称。
    #[serde(default)]
    pub evidence_ceiling: String,
}

/// 已经算出来的部分。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ComputedArtifact {
    /// artifact 指针（路径、uri 或 digest）。
    pub artifact: String,
    /// `ready` / `cached` / 任意声明状态。
    pub status: String,
}

/// 路线请求的版本信息；地图必须逐字段匹配才可消费。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BackendRouteProvenance {
    /// 代码版本（地图按此失效）。
    pub code_version: String,
    /// catalog 摘要（注册 operation/端口/schema 内容）。
    pub catalog_digest: String,
    /// 环境指纹（设备、运行时、worker 版本……由调用方定义）。
    pub environment: String,
}

/// `atlas.capability_backend_request/1`：把 `needs_backend` 从自由文本升级为请求对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendRouteRequest {
    /// Schema id; must equal [`SCHEMA_BACKEND_ROUTE_REQUEST`].
    pub schema: String,
    /// 请求 id。
    pub id: String,
    /// 具名缺口；空 = 没有后端需求，结论只能 `undetermined`。
    pub missing: Vec<BackendGap>,
    /// 补上缺口能走到哪。
    pub unlocks: BackendUnlocks,
    /// 已算出的部分；允许为空（确实什么都还没算）。
    pub computed_so_far: Vec<ComputedArtifact>,
    /// 被阻断的计划指针。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_plan: Option<String>,
    /// 版本信息；地图按它匹配。
    pub provenance: BackendRouteProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 地图的一行：一次真实协商/执行留下的可执行性事实。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutabilityRow {
    /// 代码版本。
    pub code_version: String,
    /// catalog 摘要。
    pub catalog_digest: String,
    /// 环境指纹。
    pub environment: String,
    /// provider id。
    pub provider: String,
    /// 实际（准备）执行的 operation id。
    pub operation: String,
    /// 该路线需要的访问面。
    #[serde(default)]
    pub surfaces: Vec<String>,
    /// 该路线能产出的 schema。
    #[serde(default)]
    pub produces: Vec<String>,
    /// 该路线能提供的估计器。
    #[serde(default)]
    pub estimators: Vec<String>,
    /// 观测到的证据等级；空 = 未声明。
    #[serde(default)]
    pub evidence_grade: String,
    /// 观测状态：`answerable` / `partial` / `needs_backend` / `undetermined`。
    pub status: String,
    /// 回收据指针；每行必须指向一次真实协商/执行。
    pub evidence: String,
    /// 成本声明（开放维度）。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.executability_map/1`：版本化的可执行性事实。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ExecutabilityMap {
    /// Schema id; must equal [`SCHEMA_EXECUTABILITY_MAP`].
    pub schema: String,
    /// 行；空 = 没有任何实测。
    #[serde(default)]
    pub rows: Vec<ExecutabilityRow>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ExecutabilityMap {
    /// 与请求版本完全相同的行。
    pub fn matching<'a>(&'a self, request: &BackendRouteRequest) -> Vec<&'a ExecutabilityRow> {
        self.rows
            .iter()
            .filter(|row| {
                row.code_version == request.provenance.code_version
                    && row.catalog_digest == request.provenance.catalog_digest
                    && row.environment == request.provenance.environment
            })
            .collect()
    }
}

/// 一条由地图行导出的后端提案；它不是执行结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendProposal {
    /// 稳定 id：provider|operation|evidence。
    pub id: String,
    /// provider id。
    pub provider: String,
    /// operation id。
    pub operation: String,
    /// 该行覆盖的缺口 id（`schema:` / `surface:` / `estimator:` 前缀）。
    pub covers: Vec<String>,
    /// 观测状态。
    pub status: String,
    /// 证据等级。
    #[serde(default)]
    pub evidence_grade: String,
    /// 回收据指针。
    pub evidence: String,
    /// 成本声明。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 执行前必须由用户批准；本组件不会把它改成 approved。
    pub approval: String,
    /// 恒为 false：解析不执行后端。
    pub executed: bool,
}

/// 一条路线缺口。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ResolutionGap {
    /// `no_route` / `missing_evidence` / `evidence_below_requirement` /
    /// `no_backend_need` / `version_mismatch`。
    pub kind: String,
    /// 位置。
    pub edge: String,
    /// 说明。
    pub detail: String,
    /// 解锁条件。
    pub unlock: String,
}

/// `atlas.backend_resolution/1`：四态 + 提案列表 + 缺口；从不执行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendResolution {
    /// Schema id; must equal [`SCHEMA_BACKEND_RESOLUTION`].
    pub schema: String,
    /// 被解析的请求；规则按它重放。
    pub request: BackendRouteRequest,
    /// 被消费的地图；规则按它重放并核对每行回收据。
    pub map: ExecutabilityMap,
    /// `answerable` / `partial` / `needs_backend` / `undetermined`。
    pub status: String,
    /// 候选路线，按可核对事实排序（状态、provider、operation、证据）。
    pub proposals: Vec<BackendProposal>,
    /// 没有任何匹配行覆盖的缺口 id。
    pub uncovered: Vec<String>,
    /// 具名缺口与解锁条件。
    pub gaps: Vec<ResolutionGap>,
    /// 命中行声明的证据等级（排序去重，逗号连接；无则 `none`）。
    pub evidence_ceiling: String,
    /// 只要存在提案就为 true。
    pub approval_required: bool,
    /// 恒为 false。
    pub executed: bool,
    /// 口径说明。
    pub note: String,
}

/// Stable key of a gap (`kind:id`), shared by producers and checks.
pub fn gap_edge(gap: &BackendGap) -> String {
    format!("{}:{}", gap.kind, gap.id)
}

fn row_covers(row: &ExecutabilityRow, gap: &BackendGap) -> bool {
    match gap.kind.as_str() {
        "schema" => row.produces.iter().any(|item| item == &gap.id),
        "surface" => row.surfaces.iter().any(|item| item == &gap.id),
        "estimator" => row.estimators.iter().any(|item| item == &gap.id),
        _ => false,
    }
}

fn proposal_from(row: &ExecutabilityRow, gaps: &[BackendGap]) -> Option<BackendProposal> {
    if row.evidence.trim().is_empty() || row.status == STATUS_UNDETERMINED {
        return None;
    }
    let covers: Vec<String> = gaps
        .iter()
        .filter(|gap| row_covers(row, gap))
        .map(gap_edge)
        .collect();
    if covers.is_empty() {
        return None;
    }
    Some(BackendProposal {
        id: format!("{}|{}|{}", row.provider, row.operation, row.evidence),
        provider: row.provider.clone(),
        operation: row.operation.clone(),
        covers,
        status: row.status.clone(),
        evidence_grade: row.evidence_grade.clone(),
        evidence: row.evidence.clone(),
        cost: row.cost.clone(),
        approval: "required".into(),
        executed: false,
    })
}

fn rank(status: &str) -> u8 {
    match status {
        STATUS_ANSWERABLE => 0,
        STATUS_PARTIAL => 1,
        _ => 2,
    }
}

/// 解析一条结构化后端请求；只读地图，不执行任何后端。
pub fn resolve_backend(
    request: &BackendRouteRequest,
    map: &ExecutabilityMap,
) -> BackendResolution {
    let mut gaps: Vec<ResolutionGap> = Vec::new();
    let mut uncovered: Vec<String> = Vec::new();
    if request.missing.is_empty() {
        gaps.push(ResolutionGap {
            kind: "no_backend_need".into(),
            edge: request.id.clone(),
            detail: "请求没有声明任何缺口；无法把它当成 needs_backend 路由".into(),
            unlock: "先在 capability.negotiate 得到具名缺口，再发起后端路由".into(),
        });
        return BackendResolution {
            schema: SCHEMA_BACKEND_RESOLUTION.into(),
            request: request.clone(),
            map: map.clone(),
            status: STATUS_UNDETERMINED.into(),
            proposals: Vec::new(),
            uncovered: Vec::new(),
            gaps,
            evidence_ceiling: "none".into(),
            approval_required: false,
            executed: false,
            note: "解析只读地图；不执行后端、不选择模型、不授予访问权".into(),
        };
    }

    let rows = map.matching(request);
    let missing_evidence: Vec<String> = rows
        .iter()
        .filter(|row| row.evidence.trim().is_empty())
        .map(|row| format!("{}|{}", row.provider, row.operation))
        .collect();
    for key in &missing_evidence {
        gaps.push(ResolutionGap {
            kind: "missing_evidence".into(),
            edge: format!("row:{key}"),
            detail: "地图行没有回指真实协商/执行收据；该行不构成可执行性证据".into(),
            unlock: "补上 evidence 指针，或删除该行".into(),
        });
    }

    let mut proposals: Vec<BackendProposal> = rows
        .iter()
        .filter_map(|row| proposal_from(row, &request.missing))
        .collect();
    proposals.sort_by(|left, right| {
        rank(&left.status)
            .cmp(&rank(&right.status))
            .then_with(|| left.provider.cmp(&right.provider))
            .then_with(|| left.operation.cmp(&right.operation))
            .then_with(|| left.evidence.cmp(&right.evidence))
    });
    proposals.dedup_by(|left, right| left.id == right.id);

    for gap in &request.missing {
        if !proposals
            .iter()
            .any(|proposal| proposal.covers.contains(&gap_edge(gap)))
        {
            uncovered.push(gap_edge(gap));
            gaps.push(ResolutionGap {
                kind: "no_route".into(),
                edge: gap_edge(gap),
                detail: format!(
                    "地图里没有同版本行覆盖缺口 `{}`（required_by: {}）",
                    gap_edge(gap),
                    gap.required_by.join(", ")
                ),
                unlock: format!("为 `{}` 声明并实测一条后端路线", gap.id),
            });
        }
    }

    let answerable_covers: BTreeSet<String> = proposals
        .iter()
        .filter(|proposal| proposal.status == STATUS_ANSWERABLE)
        .flat_map(|proposal| proposal.covers.iter().cloned())
        .collect();
    let covered_answerable = request
        .missing
        .iter()
        .filter(|gap| answerable_covers.contains(&gap_edge(gap)))
        .count();
    let ceilings: BTreeSet<String> = proposals
        .iter()
        .filter(|proposal| proposal.status == STATUS_ANSWERABLE)
        .map(|proposal| proposal.evidence_grade.clone())
        .filter(|grade| !grade.is_empty())
        .collect();
    let evidence_ceiling = if ceilings.is_empty() {
        "none".into()
    } else {
        ceilings.iter().cloned().collect::<Vec<_>>().join(",")
    };
    let ceiling = request.unlocks.evidence_ceiling.as_str();
    let ceiling_ok = ceiling.is_empty()
        || ceiling == "none"
        || ceilings.contains(ceiling);
    if !ceiling_ok && !ceilings.is_empty() {
        gaps.push(ResolutionGap {
            kind: "evidence_below_requirement".into(),
            edge: format!("unlocks.evidence_ceiling={ceiling}"),
            detail: format!(
                "可执行行只声明证据等级 `{evidence_ceiling}`；读参数面不等于前向证据"
            ),
            unlock: "提供能达到该证据等级的路线，或降低声明并写明适用域".into(),
        });
    }

    let status = if !missing_evidence.is_empty() {
        STATUS_UNDETERMINED
    } else if covered_answerable == request.missing.len() && ceiling_ok {
        STATUS_ANSWERABLE
    } else if covered_answerable > 0 {
        STATUS_PARTIAL
    } else {
        STATUS_NEEDS_BACKEND
    };

    BackendResolution {
        schema: SCHEMA_BACKEND_RESOLUTION.into(),
        request: request.clone(),
        map: map.clone(),
        status: status.into(),
        approval_required: !proposals.is_empty(),
        proposals,
        uncovered,
        gaps,
        evidence_ceiling,
        executed: false,
        note: "解析只读地图；不执行后端、不选择模型、不授予访问权；任何执行都需要用户批准".into(),
    }
}

/// 请求自身是否具备诚实路由所需的字段组。
///
/// 返回的空列表表示：`missing` / `unlocks` / `computed_so_far` / `provenance`
/// 都在，缺口 kind 合法，且未把缺的访问面越级声明成证据。
pub fn backend_request_violations(request: &BackendRouteRequest) -> Vec<String> {
    let mut messages = Vec::new();
    if request.schema != SCHEMA_BACKEND_ROUTE_REQUEST {
        messages.push(format!(
            "schema 必须是 {SCHEMA_BACKEND_ROUTE_REQUEST}，得到 {}",
            request.schema
        ));
    }
    if request.id.trim().is_empty() {
        messages.push("id 不能为空".into());
    }
    if request.provenance.code_version.trim().is_empty()
        || request.provenance.catalog_digest.trim().is_empty()
        || request.provenance.environment.trim().is_empty()
    {
        messages.push("provenance 的 code_version/catalog_digest/environment 都不能为空".into());
    }
    if request.missing.is_empty() {
        messages.push("missing 不能为空：没有缺口就没有后端需求".into());
    }
    for gap in &request.missing {
        if !GAP_KINDS.contains(&gap.kind.as_str()) {
            messages.push(format!("缺口 `{}` 的 kind 必须是 schema/surface/estimator", gap.id));
        }
        if gap.id.trim().is_empty() {
            messages.push("缺口 id 不能为空".into());
        }
        if gap.required_by.is_empty() {
            messages.push(format!("缺口 `{}` 没有 required_by", gap.id));
        }
    }
    for artifact in &request.computed_so_far {
        if artifact.artifact.trim().is_empty() {
            messages.push("computed_so_far 含空 artifact 指针".into());
        }
    }
    let ceiling = request.unlocks.evidence_ceiling.trim();
    if !ceiling.is_empty() && ceiling != "none" {
        let declared = request.missing.iter().any(|gap| gap.kind == "surface");
        if !declared {
            messages.push(format!(
                "unlocks.evidence_ceiling=`{ceiling}` 但没有声明任何 surface 缺口；不得凭空声称证据等级"
            ));
        }
    }
    messages
}

#[cfg(test)]
mod tests;
