//! 切片可比性闸：`graph.parameter_frame_comparability` / `graph.vector_frame_comparability`。
//!
//! 设计（DESIGN_INTERNAL_SPACE_20261025 §2.4 / §3.2 / §3.3）要求：两个切片相减、
//! 求距离或求夹角，必须
//!
//! 1. `frame` **完全相等**（含变换链）；
//! 2. `transforms` 列表**按顺序**相等；
//! 3. `shape` **完全相等**（不做隐式广播）。
//!
//! 任何一条不满足就**拒绝建边**，输出 `incomparable`，不静默换算。执行口径与
//! `graph.unit_equality` 相同：同一条 [`crate::Computation::graph_violations`] 通道、
//! 同一个 [`GraphViolation`] 结构、同一处 `atlas compute check|run` 闸门——
//! 不另写一套校验框架。
//!
//! # 三态，不是两态
//!
//! 设计 §1.2 明确「没有登记约束的字段不参与身份检查，也不静默通过——它的状态是
//! `undetermined`」，所以这里区分三种结果：
//!
//! | 声明状况 | 结果 |
//! |---|---|
//! | 两侧都声明且相等 | 满足（不产生违规） |
//! | 两侧都声明且不同 | `incomparable`，理由点名是 frame / transforms / shape 哪一条、两侧各是什么 |
//! | 至少一侧没声明 | `undetermined`，理由点名缺哪个维度 + 解锁条件 |
//!
//! 「没声明」既不折叠成通过，也不谎报成「不同」。§2.3 规定空字符串 frame 等于未声明；
//! §3.3 允许同一个切片自比较，那种情况本规则不介入。
//!
//! # 声明从哪儿读
//!
//! `frame` 与 `transforms` 是 `atlas-space` 的 `ParameterSlice` / `VectorSlice` **声明的字段**
//! （见 [`crate::slice_address`] 模块头），本规则只读声明出来的值：切片声明
//! （`inputs[].meta.slice` 或平铺的 `inputs[].meta`）里的 `frame` / `transforms`，加上张量地址
//! 自己声明的 `TensorRef.frame`。两侧都声明才谈相等；缺声明的一侧不冒充相等，也不冒充不等。

use std::collections::BTreeMap;

use super::{violation_unlocked, GraphViolation};
use crate::contract::{ComputationInput, ComputationNode, NodeArg};
use crate::slice_address::{self, SliceFamily, SliceOperand};

/// 一个维度上两侧声明的比对结果。
enum Facet {
    /// 两侧都声明且相等。
    Equal,
    /// 两侧都声明但不同：不可比。
    Differs { left: String, right: String },
    /// 至少一侧没声明：无法断言（哪一侧缺由这里给出）。
    Undeclared { left_missing: bool, right_missing: bool },
}

/// 该节点是否受切片可比性闸约束，以及用哪条规则（family 从 IR 声明读出）。
fn rule_for(op: &str, formulas: &atlas_formula::Library) -> Option<(&'static str, SliceFamily)> {
    let meta = crate::op_meta::slice_operator(op, formulas)?;
    if !meta.comparability {
        return None;
    }
    let rule = match meta.family {
        SliceFamily::Parameter => super::RULE_PARAMETER_FRAME,
        SliceFamily::Vector => super::RULE_VECTOR_FRAME,
    };
    Some((rule, meta.family))
}

pub(super) fn violations(
    node: &ComputationNode,
    inputs: &BTreeMap<&str, &ComputationInput>,
    formulas: &atlas_formula::Library,
) -> Vec<GraphViolation> {
    let Some((rule, family)) = rule_for(&node.op, formulas) else {
        return Vec::new();
    };
    if node.args.len() < 2 {
        return Vec::new();
    }
    // 先把每个操作数读成切片声明；读不通的是「声明写坏了」而不是「缺声明」，
    // 如实报 `undetermined`，不静默跳过这一对。
    let mut operands: Vec<SliceOperand> = Vec::with_capacity(node.args.len());
    for (index, arg) in node.args.iter().enumerate() {
        match declared(arg, inputs, family) {
            Ok(operand) => operands.push(operand),
            Err(reason) => {
                return vec![violation_unlocked(
                    rule,
                    format!(
                        "undetermined：节点 `{}`（`{}`）的第 {index} 个操作数不是可解读的切片声明——{reason}",
                        node.id, node.op
                    ),
                    vec![format!(
                        "把第 {index} 个操作数写成 {} 声明，或给出指向它的 `tensor` 地址",
                        family.contract()
                    )],
                )];
            }
        }
    }
    let first = &operands[0];
    let mut out = Vec::new();
    for (index, operand) in operands.iter().enumerate().skip(1) {
        // §3.3：未声明 frame 的切片「只允许同 id 自比较」。这里只豁免「谁都说不清」的结果；
        // 两侧真声明出不同的 frame / 变换链 / 形状，同一个 id 也照样不可比。
        let self_compare = first.same_reference(operand);
        let mut differs = Vec::new();
        let mut undeclared = Vec::new();
        for (facet, result) in [
            ("frame", compare_frame(first, operand)),
            ("transforms", compare_transforms(first, operand)),
            ("shape", compare_shape(first, operand)),
        ] {
            match result {
                Facet::Equal => {}
                Facet::Differs { left, right } => {
                    differs.push(format!("{facet} `{left}` 对 `{right}`"));
                }
                Facet::Undeclared {
                    left_missing,
                    right_missing,
                } => {
                    // §3.3 只赦免「同一 id 自比较时 frame / 变换链没声明」；
                    // 形状一致（§2.4.3「不做隐式广播」）没有例外，缺声明照样要报。
                    if self_compare && facet != "shape" {
                        continue;
                    }
                    let mut sides = Vec::new();
                    if left_missing {
                        sides.push(format!("第 0 个操作数 `{}`", first.locator));
                    }
                    if right_missing {
                        sides.push(format!("第 {index} 个操作数 `{}`", operand.locator));
                    }
                    undeclared.push((facet, sides));
                }
            }
        }
        if !differs.is_empty() {
            out.push(violation_unlocked(
                rule,
                format!(
                    "incomparable：节点 `{}`（`{}`）的第 {index} 个操作数与第 0 个操作数不在同一\
                     坐标系，差异在 {}；同 frame / 同有序变换链 / 同形状是这类算术的前提，\
                     Atlas 不静默换算，也不隐式广播",
                    node.id,
                    node.op,
                    differs.join(" / ")
                ),
                unlock(&differs),
            ));
        }
        for (facet, sides) in undeclared {
            out.push(violation_unlocked(
                rule,
                format!(
                    "undetermined：节点 `{}`（`{}`）的第 {index} 个操作数与第 0 个操作数的可比性\
                     无法断言——`{facet}` 没有双方声明（缺声明的一侧：{}）；\
                     设计规定空 frame = 未声明，Atlas 不猜两个未声明的切片是否同系",
                    node.id,
                    node.op,
                    sides.join("；"),
                ),
                unlock(&[format!("{facet} 缺声明")]),
            ));
        }
    }
    out
}

/// 解锁条件：写清楚要补什么声明（设计 §10.2 的诊断层），而不是「报错再说」。
fn unlock(facets: &[String]) -> Vec<String> {
    let mut out: Vec<String> = facets
        .iter()
        .map(|facet| format!("把两侧 {facet} 对齐或补齐声明，再建这条边"))
        .collect();
    out.push(
        "如果两者本就来自不同坐标系，先声明并验证一条 VectorTransport / 变换边再比较；\
         可比性不成立时不能直接相减"
            .to_string(),
    );
    out
}

fn declared(
    arg: &NodeArg,
    inputs: &BTreeMap<&str, &ComputationInput>,
    family: SliceFamily,
) -> Result<SliceOperand, String> {
    let input_id = arg.input.as_deref().ok_or_else(|| {
        "操作数没有引用输入；切片寻址算子的操作数必须是切片声明（或指向它的张量地址）".to_string()
    })?;
    let input = inputs
        .get(input_id)
        .ok_or_else(|| format!("引用的输入 `{input_id}` 不存在（校验应已拦住）"))?;
    slice_address::declare(input, family)
}

/// `frame` 只在双方都声明时才谈相等；空串在上游已按未声明处理。
fn compare_frame(left: &SliceOperand, right: &SliceOperand) -> Facet {
    match (left.frame.as_ref(), right.frame.as_ref()) {
        (Some(a), Some(b)) if a == b => Facet::Equal,
        (Some(a), Some(b)) => Facet::Differs {
            left: a.clone(),
            right: b.clone(),
        },
        _ => Facet::Undeclared {
            left_missing: left.frame.is_none(),
            right_missing: right.frame.is_none(),
        },
    }
}

/// 有序变换链：`dequant→rotate_half` 与 `rotate_half→dequant` 不是同一条链。
fn compare_transforms(left: &SliceOperand, right: &SliceOperand) -> Facet {
    match (left.transforms.as_ref(), right.transforms.as_ref()) {
        (Some(a), Some(b)) if a == b => Facet::Equal,
        (Some(a), Some(b)) => Facet::Differs {
            left: render_chain(a),
            right: render_chain(b),
        },
        _ => Facet::Undeclared {
            left_missing: left.transforms.is_none(),
            right_missing: right.transforms.is_none(),
        },
    }
}

/// 形状必须完全相等：设计 §2.4.3 明写「不做隐式广播」。
fn compare_shape(left: &SliceOperand, right: &SliceOperand) -> Facet {
    match (left.shape.as_ref(), right.shape.as_ref()) {
        (Some(a), Some(b)) if a == b => Facet::Equal,
        (Some(a), Some(b)) => Facet::Differs {
            left: render_shape(a),
            right: render_shape(b),
        },
        _ => Facet::Undeclared {
            left_missing: left.shape.is_none(),
            right_missing: right.shape.is_none(),
        },
    }
}

fn render_chain(chain: &[String]) -> String {
    if chain.is_empty() {
        return "空链（声明为未变换）".to_string();
    }
    chain.join("→")
}

fn render_shape(shape: &[u64]) -> String {
    shape
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join("×")
}
