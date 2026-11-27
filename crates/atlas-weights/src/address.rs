//! `atlas.weight_address_book/1`：可编辑方向清单（权重空间编程的「符号表」）。
//!
//! 输入是容器索引事实（`atlas.weight_index/1`）加两份**可选**证据：
//! 种植真值指针（`atlas.planted_truth/1` 的行）与可识别性证书摘要。
//! 输出逐张量登记：
//!
//! - **坐标**：行/列维（来自索引形状，不猜语义）；
//! - **编辑资格**：2-D 张量才可承载 `ΔW = α·Σ cₖ uₖ vₖᵀ`；其余 `not_matrix`；
//! - **真值背书**：有种植真值行指向该张量 ⇒ `planted_truth`，并给出指针；
//!   没有 ⇒ `undetermined`（不补默认、不猜角色）；
//! - **可识别性**：调用方提供证书摘要时原样登记；缺 ⇒ `missing`。
//!   本模块不重算可识别性（那需要测量秩，属于 foundry 的证书核）。
//!
//! # 诚实边界
//!
//! 名字只是定位符。`addressable` 只表示「形状上可承载低秩编辑且有真值指针」，
//! **不表示**该方向的语义已被前向观测确认——语义确认属于 L2 测量与替代证书。
//! 清单不读 payload、不加载模型、不执行前向。

use serde::{Deserialize, Serialize};

use crate::discovery::discover_weight_structure;
use crate::schema::{SCHEMA_WEIGHT_ADDRESS_BOOK, SCHEMA_WEIGHT_ADDRESS_REQUEST};
use crate::WeightIndex;

/// 一条种植真值指针（与 `atlas.planted_truth/1` 的行同形子集）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TruthPointer {
    /// 量名。
    pub quantity: String,
    /// 位置（张量名或模块定位）。
    pub location: String,
    /// 真值文件指针（`<path>#/rows/<i>`）。
    pub truth_ref: String,
}

/// 可识别性证书摘要（调用方从 foundry 证书摘录；本模块不重算）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct IdentifiabilitySummary {
    /// 证书覆盖的位置（张量名 / 模块定位）。
    pub location: String,
    /// 证书状态（identifiable / gauge_only / …，原样透传）。
    pub status: String,
    /// 证书文件指针。
    pub certificate_ref: String,
}

/// 寻址请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AddressBookRequest {
    /// 固定为 [`SCHEMA_WEIGHT_ADDRESS_REQUEST`]。
    pub schema: String,
    /// 容器索引事实。
    pub index: WeightIndex,
    /// 种植真值指针（可选；缺 = 全部张量无真值背书）。
    #[serde(default)]
    pub truth_pointers: Vec<TruthPointer>,
    /// 可识别性证书摘要（可选；缺 = 全部 missing）。
    #[serde(default)]
    pub identifiability: Vec<IdentifiabilitySummary>,
}

/// 一个张量的寻址登记。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AddressEntry {
    /// 张量名（定位符）。
    pub tensor: String,
    /// 索引形状（原样）。
    pub shape: Vec<i64>,
    /// 行数（2-D 时 = shape[0]；否则 null）。
    pub rows: Option<i64>,
    /// 列数（2-D 时 = shape[1]；否则 null）。
    pub cols: Option<i64>,
    /// 编辑资格：`matrix` / `not_matrix`。
    pub editability: String,
    /// 真值背书：`planted_truth` / `undetermined`。
    pub truth_backing: String,
    /// 指向该张量的真值指针（可多条）。
    pub truth_refs: Vec<TruthPointer>,
    /// 可识别性：`certified` / `missing`。
    pub identifiability_state: String,
    /// 证书摘要（可多条）。
    pub identifiability_certs: Vec<IdentifiabilitySummary>,
    /// 是否属于重复路径槽（来自 discover 的 repeated_groups）。
    pub in_repeated_group: bool,
}

/// 寻址清单产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightAddressBook {
    /// 固定为 [`SCHEMA_WEIGHT_ADDRESS_BOOK`]。
    pub schema: String,
    /// 工件来源（原样回传）。
    pub origin: String,
    /// 容器类型。
    pub kind: String,
    /// 逐张量登记（按张量名排序）。
    pub entries: Vec<AddressEntry>,
    /// 可编辑（matrix 且有真值背书）的张量数。
    pub addressable_with_truth: usize,
    /// 仅形状可编辑（无真值背书）的张量数。
    pub addressable_shape_only: usize,
    /// 非矩阵张量数。
    pub not_matrix: usize,
    /// 显式限制。
    pub limitations: Vec<String>,
    /// 源请求（完整回嵌，使产物可被 `atlas check` 独立重放）。
    pub source_request: AddressBookRequest,
}

/// 位置字符串是否指向某张量名（精确相等，或 `layer{i}.{role}` 形式由调用方
/// 在指针里写成张量名；本模块只做精确匹配与 `<tensor>/input` 后缀剥离）。
fn location_matches(location: &str, tensor: &str) -> bool {
    if location == tensor {
        return true;
    }
    // 测量定位常带 `/input`、`/output` 后缀（如 `layer0.self_attn.o_proj/input`）。
    // 只剥离一层后缀再比较；不做模糊匹配。
    match location.split_once('/') {
        Some((base, _)) => base == tensor,
        None => false,
    }
}

/// 编译寻址清单。纯函数：同一输入必得同一输出。
pub fn compile_address_book(request: &AddressBookRequest) -> WeightAddressBook {
    let discovery = discover_weight_structure(&request.index);
    // 收集重复路径槽里的样本张量名（discover 只保留样本，这里如实登记样本级）。
    let repeated_samples: std::collections::BTreeSet<&str> = discovery
        .repeated_groups
        .iter()
        .flat_map(|g| g.samples.iter().map(|s| s.as_str()))
        .collect();

    let mut entries = Vec::new();
    let mut with_truth = 0usize;
    let mut shape_only = 0usize;
    let mut not_matrix = 0usize;

    for (tensor, shape) in &request.index.tensors {
        let is_matrix = shape.len() == 2 && shape.iter().all(|d| *d > 0);
        let (rows, cols) = if is_matrix {
            (Some(shape[0]), Some(shape[1]))
        } else {
            (None, None)
        };
        let truth_refs: Vec<TruthPointer> = request
            .truth_pointers
            .iter()
            .filter(|p| location_matches(&p.location, tensor))
            .cloned()
            .collect();
        let certs: Vec<IdentifiabilitySummary> = request
            .identifiability
            .iter()
            .filter(|c| location_matches(&c.location, tensor))
            .cloned()
            .collect();
        let truth_backing = if truth_refs.is_empty() { "undetermined" } else { "planted_truth" };
        let identifiability_state = if certs.is_empty() { "missing" } else { "certified" };
        if !is_matrix {
            not_matrix += 1;
        } else if !truth_refs.is_empty() {
            with_truth += 1;
        } else {
            shape_only += 1;
        }
        entries.push(AddressEntry {
            tensor: tensor.clone(),
            shape: shape.clone(),
            rows,
            cols,
            editability: if is_matrix { "matrix" } else { "not_matrix" }.into(),
            truth_backing: truth_backing.into(),
            truth_refs,
            identifiability_state: identifiability_state.into(),
            identifiability_certs: certs,
            in_repeated_group: repeated_samples.contains(tensor.as_str()),
        });
    }

    WeightAddressBook {
        schema: SCHEMA_WEIGHT_ADDRESS_BOOK.into(),
        origin: request.index.origin.clone(),
        kind: request.index.kind.clone(),
        entries,
        addressable_with_truth: with_truth,
        addressable_shape_only: shape_only,
        not_matrix,
        limitations: vec![
            "editability is shape-level only; semantic confirmation requires L2 measurement".into(),
            "truth backing comes from caller-supplied planted-truth pointers, not from names".into(),
            "identifiability summaries are passed through; this operation does not recompute measurement rank".into(),
            "repeated-group membership is sample-level (discover keeps bounded samples)".into(),
        ],
        source_request: request.clone(),
    }
}

/// 检查规则核：重算清单并核对计数与逐行登记（供 `weights.address_sound`）。
pub fn address_book_violations(request: &AddressBookRequest, book: &WeightAddressBook) -> Vec<String> {
    let mut violations = Vec::new();
    let recomputed = compile_address_book(request);
    if recomputed.entries.len() != book.entries.len() {
        violations.push("entries 数量与重算不一致".into());
        return violations;
    }
    for (a, b) in recomputed.entries.iter().zip(&book.entries) {
        if a != b {
            violations.push(format!("张量 {} 的登记与重算不一致", a.tensor));
        }
    }
    if recomputed.addressable_with_truth != book.addressable_with_truth {
        violations.push("addressable_with_truth 与重算不一致".into());
    }
    if recomputed.addressable_shape_only != book.addressable_shape_only {
        violations.push("addressable_shape_only 与重算不一致".into());
    }
    if recomputed.not_matrix != book.not_matrix {
        violations.push("not_matrix 与重算不一致".into());
    }
    violations
}

#[cfg(test)]
mod tests;