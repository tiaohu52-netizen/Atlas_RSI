//! `atlas.computation_result/2` 的跨字段校验。
//!
//! 两层分开：
//!
//! - [`ComputationResult::violations`]：只读结果自身。schema、逐输出的状态与载荷
//!   自洽、整包状态是否等于逐输出推出的状态。**不需要计算包**，所以任何外部执行器
//!   的产物都能单独过这一道闸。
//! - [`ComputationResult::violations_against`]：再加上「必须回显计算包的测量身份」。
//!   这一层需要计算包，因为身份是**被声明过**的：结果不能接近似值。
//!
//! 两层守同一条纪律：`ok` 必须带值带单位；非 `ok` 必须带原因且不得带值。

use std::collections::{BTreeMap, BTreeSet};

use atlas_backend::BackendStatus;

use crate::contract::{Computation, ComputationOutput, ComputationResult, OutputResult};
use crate::value::ValueKind;
use crate::SCHEMA_COMPUTATION_RESULT;

impl ComputationResult {
    /// 只读结果自洽性；返回空表示通过。
    ///
    /// 检查项：
    ///
    /// 1. `schema` 精确等于 `atlas.computation_result/2`；
    /// 2. `computation` 非空；
    /// 3. 逐输出：id 非空且唯一；`ok` 带值带单位；非 `ok` 带原因且不带值；
    /// 4. 整包 `status` 等于逐输出推出的状态（[`Self::status_of`]）；
    /// 5. 解形态与载荷一致：`value` 只属于 `point`，`min`/`max` 只属于 `interval`，
    ///    `values` 只属于 `set` / `cone`。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_COMPUTATION_RESULT {
            out.push(format!(
                "schema 必须是 `{SCHEMA_COMPUTATION_RESULT}`，收到 `{}`；请写对版本或升级 Atlas",
                self.schema
            ));
        }
        if self.computation.trim().is_empty() {
            out.push("computation 为空；结果必须回显它算的是哪盘算术".to_string());
        }

        let mut seen = BTreeSet::new();
        for (index, item) in self.outputs.iter().enumerate() {
            let at = format!("outputs[{index}]");
            if item.id.trim().is_empty() {
                out.push(format!("{at}.id 为空；输出 id 必须非空"));
            } else if !seen.insert(item.id.as_str()) {
                out.push(format!("{at}.id `{}` 重复；输出 id 必须唯一", item.id));
            }
            out.extend(output_violations(&at, item));
        }

        for (index, need) in self.provenance.needs_backend.iter().enumerate() {
            if need.unlock.is_empty() {
                out.push(format!(
                    "needs_backend[{index}] `{}`（`{}`）缺 unlock：延迟状态必须写明\
                     补什么才能继续，不能只给一句原因",
                    need.node, need.op
                ));
            }
        }

        if let Some(receipt) = &self.provenance.receipt {
            out.extend(receipt.violations().into_iter().map(|item| format!("provenance.receipt: {item}")));
        }
        let derived = Self::status_of(&self.outputs);
        if derived != self.status {
            out.push(format!(
                "status 为 `{}`，但逐输出推出的是 `{}`（阈值：两者必须相等）；\
                 整包状态由逐输出状态推出，不能手写",
                self.status.as_str(),
                derived.as_str()
            ));
        }
        out
    }

    /// 在自洽性之外，再核对「必须回显计算包」的测量身份。
    ///
    /// 这是外部执行器的准入闸：`atlas compute run --backend` 先过它再合并，
    /// 不合格就整体报错，而不是把不相干的结果混进来。
    pub fn violations_against(&self, computation: &Computation) -> Vec<String> {
        let mut out = self.violations();
        if self.computation != computation.id {
            out.push(format!(
                "computation 为 `{}`，计算包 id 为 `{}`（阈值：两者相等）；结果必须原样回显",
                self.computation, computation.id
            ));
        }

        let declared: BTreeMap<&str, &ComputationOutput> = computation
            .outputs
            .iter()
            .map(|item| (item.id.as_str(), item))
            .collect();
        let mut covered = BTreeSet::new();
        for (index, item) in self.outputs.iter().enumerate() {
            let at = format!("outputs[{index}]");
            match declared.get(item.id.as_str()) {
                None => out.push(format!(
                    "{at}.id `{}` 不在 computation.outputs；结果不得发明输出",
                    item.id
                )),
                Some(declaration) => {
                    covered.insert(declaration.id.as_str());
                    if declaration.require_reference && item.status.is_ok()
                        && (declaration.missing_required_reference() || declaration.reference != item.reference) {
                        out.push(format!("{at} 声明的裁定需要计算包指定的 reference"));
                    }
                    match computation.output_identity(declaration) {
                        Some(identity) => out.extend(identity_violations(&at, &identity, item)),
                        None => out.push(format!(
                            "{at} 的输出 `{}` 引用的节点 / 端口不存在（校验应已拦住）",
                            declaration.id
                        )),
                    }
                }
            }
        }
        for declaration in &computation.outputs {
            if !covered.contains(declaration.id.as_str()) {
                out.push(format!(
                    "计算包声明了输出 `{}`，结果里没有它（阈值：每条声明输出都要有记录）；\
                     算不了就写 needs_backend，不能省略",
                    declaration.id
                ));
            }
        }
        out
    }
}

/// 逐输出的状态与载荷自洽。
fn output_violations(at: &str, item: &OutputResult) -> Vec<String> {
    let mut out = Vec::new();
    for (field, reference) in [("task", &item.task), ("frame", &item.frame)] {
        if reference
            .as_deref()
            .is_some_and(|value| value.trim().is_empty())
        {
            out.push(format!("{at}.{field} 是空字符串；删掉该字段或给出真实身份"));
        }
    }
    if item.quantity.trim().is_empty() {
        out.push(format!("{at}.quantity 为空；测量输出必须有量名"));
    }
    if item.estimator.trim().is_empty() {
        out.push(format!("{at}.estimator 为空；口径必须能指向可复跑的实现"));
    }

    if item.status == BackendStatus::Ok {
        if item.value.is_none() && item.kind == ValueKind::Point {
            out.push(format!(
                "{at}.value 缺失（阈值：`ok` 且 kind=point 必须带值）；\
                 算不出来就改状态，不要留空值"
            ));
        }
        if item.unit.is_none() {
            out.push(format!(
                "{at}.unit 缺失（阈值：`ok` 必须有单位）；无量纲写 `scalar`"
            ));
        }
        if item.reason.is_some() && item.kind != ValueKind::Region {
            out.push(format!(
                "{at}.reason 在 `ok` 时不该出现（阈值：0 条）；\
                 只有 kind=region 允许说明「为什么只能给区域」"
            ));
        }
    } else {
        if item.value.is_some()
            || !item.values.is_empty()
            || item.min.is_some()
            || item.max.is_some()
        {
            out.push(format!(
                "{at} 状态为 `{}` 却带值（阈值：非 ok 不得带 value / values / min / max）；\
                 算不出就是算不出，删掉载荷或改状态",
                item.status.as_str()
            ));
        }
        if item
            .reason
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            out.push(format!(
                "{at}.reason 缺失（阈值：非 ok 必须有非空原因）；\
                 写清是缺能力、缺依赖还是执行失败"
            ));
        }
    }

    match item.kind {
        ValueKind::Point => {
            if !item.values.is_empty() || item.min.is_some() || item.max.is_some() {
                out.push(format!(
                    "{at} 的 kind=point 却带了 values / min / max（阈值：point 只允许 value）；\
                     解形态换了就把 kind 一起改"
                ));
            }
        }
        ValueKind::Set => {
            if item.value.is_some() || item.min.is_some() || item.max.is_some() {
                out.push(format!(
                    "{at} 的 kind=set 却带了 value / min / max（阈值：只允许 values）；\
                     解形态换了就把 kind 一起改"
                ));
            }
            match item
                .values
                .iter()
                .map(|value| crate::value::canonical_json(value))
                .collect::<Result<BTreeSet<String>, _>>()
            {
                Ok(distinct) => {
                    if item.values.len() < 2 {
                        out.push(format!(
                            "{at} 的 kind=set 只有 {} 个候选（阈值：至少要有两个候选）；\
                             只有一个就写 point，没有就写 empty",
                            item.values.len()
                        ));
                    } else if distinct.len() != item.values.len() {
                        out.push(format!(
                            "{at} 的 values 有重复（阈值：每个候选唯一）；\
                             去重，或把重复解释成同一个候选"
                        ));
                    }
                }
                Err(reason) => out.push(format!(
                    "{at} 的 values 无法稳定序列化（{reason}）；\
                     非有限数不是读数，不能作为候选"
                )),
            }
        }
        ValueKind::Cone => {
            if item.value.is_some() || item.min.is_some() || item.max.is_some() {
                out.push(format!(
                    "{at} 的 kind=cone 却带了 value / min / max（阈值：只允许 values）；\
                     锥只由生成元张成"
                ));
            }
            if item.values.is_empty() {
                out.push(format!(
                    "{at} 的 kind=cone 至少需要一个生成元（阈值：≥ 1）；\
                     没有生成元的锥是空锥，写 empty"
                ));
            }
            for (index, generator) in item.values.iter().enumerate() {
                if !super::is_numeric_value(generator) {
                    out.push(format!(
                        "{at}.values[{index}] 的生成元必须逐个是数字（阈值：全部为数字）；\
                         锥是数值对象的非负组合，符号名不能当生成元"
                    ));
                }
            }
        }
        ValueKind::Interval => {
            if item.value.is_some() || !item.values.is_empty() {
                out.push(format!(
                    "{at} 的 kind=interval 却带了 value / values（阈值：只允许 min / max）；\
                     区间不是点，也不是候选集"
                ));
            }
            match (item.min, item.max) {
                (Some(min), Some(max)) if min > max => out.push(format!(
                    "{at} 的区间下界 {min} 大于上界 {max}（阈值：min ≤ max）；检查反解方向"
                )),
                (Some(_), Some(_)) => {}
                _ => out.push(format!(
                    "{at} 的 kind=interval 必须给两端（阈值：min 与 max 都要有且有限）；\
                     缺一端就是无界，请改成 region 并写明原因"
                )),
            }
        }
        ValueKind::Region => {
            if item.value.is_some() {
                out.push(format!(
                    "{at} 的 kind=region 却带了点值（阈值：region 只描述区域，不给点）"
                ));
            }
            if item
                .reason
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
            {
                out.push(format!(
                    "{at} 的 kind=region 但没有 reason（阈值：非空原因）；\
                     不可枚举的区域必须说明为什么只能给区域"
                ));
            }
        }
        ValueKind::Other(_) => { /* 未知形态由消费方解释，不在这里判违规 */ }
    }
    if let Some(derivation) = &item.derivation {
        out.extend(derivation.violations(&format!("{at}.derivation")));
        if derivation.value != item.value {
            out.push(format!(
                "{at}.derivation.value 与输出 value 不一致；派生声明必须绑定实际产出值"
            ));
        }
        if derivation.reference != item.reference {
            out.push(format!(
                "{at}.derivation.reference 与输出 reference 不一致；派生必须回显同一参照"
            ));
        }
        if derivation.uncertainty != item.uncertainty {
            out.push(format!(
                "{at}.derivation.uncertainty 与输出 uncertainty 不一致；派生必须回显同一不确定性"
            ));
        }
        if derivation.claim_boundary.level != item.level {
            out.push(format!(
                "{at}.derivation.claim_boundary.level 与输出 level 不一致；claim 边界必须绑定结果级别"
            ));
        }
    }
    out
}

/// 输出必须如实回显计算包里声明的测量身份。
///
/// **为什么逐字段比而不是只比单位**：单位相等但 estimator 不同，两个数就不能相减；
/// scope 不同就不能跨口径判断。身份是可比性的前提，近似值在这里没有位置。
///
/// `level` 不参与跨包比对：声明侧没有 `level` 字段，级别由节点的算术来源决定
/// （见 `graph.level_discipline`），结果只需如实回显节点级别。
pub(crate) fn identity_violations(
    at: &str,
    declared: &crate::identity::ValueIdentity,
    item: &OutputResult,
) -> Vec<String> {
    let mut out = Vec::new();
    let declared_quantity = declared.quantity.as_deref().unwrap_or_default();
    if item.quantity != declared_quantity {
        out.push(format!(
            "{at}.quantity 为 `{}`，声明为 `{declared_quantity}`（阈值：必须逐字相同）；\
             换了量名就是换了一个量，请新建输出",
            item.quantity
        ));
    }
    if item.pathway != declared.pathway {
        out.push(format!(
            "{at}.pathway 为 `{}`，声明为 `{}`（阈值：必须相同）",
            item.pathway, declared.pathway
        ));
    }
    if item.scope != declared.scope {
        out.push(format!(
            "{at}.scope 为 `{}`，声明为 `{}`（阈值：必须相同）；\
             跨口径的值不能在这个输出里混用",
            item.scope.as_str(),
            declared.scope.as_str()
        ));
    }
    if item.estimator != declared.estimator {
        out.push(format!(
            "{at}.estimator 为 `{}`，声明为 `{}`（阈值：必须相同）；\
             不同估计器的同名词不得相减或聚合",
            item.estimator, declared.estimator
        ));
    }
    if let Some(actual) = item.unit.as_ref() {
        if actual.as_str() != declared.unit.as_str() {
            out.push(format!(
                "{at}.unit 为 `{}`，声明为 `{}`（阈值：必须逐字相同）；不做隐式换算",
                actual.as_str(),
                declared.unit.as_str()
            ));
        }
    }
    for (field, declared_value, actual_value) in [
        ("model", &declared.model, &item.model),
        ("corpus", &declared.corpus, &item.corpus),
        ("condition", &declared.condition, &item.condition),
        ("variable", &declared.variable, &item.variable),
        ("task", &declared.task, &item.task),
        ("frame", &declared.frame, &item.frame),
    ] {
        if declared_value != actual_value {
            out.push(format!(
                "{at}.{field} 为 {}, 声明为 {}（阈值：必须相同）；引用换了就是换了一盘算术",
                show(actual_value.as_deref()),
                show(declared_value.as_deref())
            ));
        }
    }
    out
}

/// `Option<&str>` 的可读渲染（缺失写「空」，不写机器味道的 `None`）。
fn show(value: Option<&str>) -> String {
    match value {
        Some(value) => format!("`{value}`"),
        None => "空".to_string(),
    }
}

/// 端口身份与登记输出的一致性（给 [`crate::Computation::contract_violations`] 用）。
///
/// 端口是节点**声明**的身份，输出是把它**登记**成测量。两者不一致意味着端口的
/// 量纲 / 口径被输出悄悄改写了 —— 那会让上游算好的值在登记时换义。
///
/// 端口上的空值表示「这一维未声明」（`quantity` 可省、`pathway` 可为空、
/// `estimator` 为 `unknown`、`scope` 为 `n/a`），此时不比对。
pub(crate) fn compare_port_identity(
    at: &str,
    port: &crate::identity::ValueIdentity,
    output: &ComputationOutput,
    out: &mut Vec<String>,
) {
    if let Some(quantity) = port.quantity.as_deref() {
        if !quantity.trim().is_empty() && quantity != output.quantity {
            out.push(format!(
                "{at}.quantity 为 `{}`，被取端口声明的是 `{quantity}`（阈值：两者相等）；\
                 端口说了算什么，输出不能改名",
                output.quantity
            ));
        }
    }
    if let Some(pathway) = &output.pathway {
        if !port.pathway.trim().is_empty() && port.pathway != *pathway {
            out.push(format!(
                "{at}.pathway 为 `{pathway}`，被取端口声明的是 `{}`（阈值：两者相等）",
                port.pathway
            ));
        }
    }
    if let Some(scope) = &output.scope {
        if port.scope.as_str() != "n/a" && port.scope != *scope {
            out.push(format!(
                "{at}.scope 为 `{}`，被取端口声明的是 `{}`（阈值：两者相等）",
                scope.as_str(),
                port.scope.as_str()
            ));
        }
    }
    if let Some(estimator) = &output.estimator {
        if port.estimator != "unknown" && port.estimator != *estimator {
            out.push(format!(
                "{at}.estimator 为 `{estimator}`，被取端口声明的是 `{}`（阈值：两者相等）；\
                 不同估计器不可比",
                port.estimator
            ));
        }
    }
    // 对象引用只在端口**声明过**时比对：端口留空表示「它不钉对象」，而输出
    // 登记时通常要写明这次用的是哪个模型 / 语料。把「未声明」当成「必须为空」
    // 会逼着输出丢掉引用，那反而违反「测量必须有身份」。
    for (field, declared_value, actual_value) in [
        ("model", &port.model, &output.model),
        ("corpus", &port.corpus, &output.corpus),
        ("condition", &port.condition, &output.condition),
        ("variable", &port.variable, &output.variable),
        ("task", &port.task, &output.task),
        ("frame", &port.frame, &output.frame),
    ] {
        if let Some(declared_value) = declared_value {
            if declared_value != actual_value.as_ref().unwrap_or(declared_value) {
                out.push(format!(
                    "{at}.{field} 为 {}, 被取端口声明的是 `{declared_value}`（阈值：两者相等）",
                    show(actual_value.as_deref())
                ));
            }
        }
    }
}
