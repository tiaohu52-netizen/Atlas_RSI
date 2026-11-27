//! `atlas.query_result/1` 的校验：先自洽，再与查询核对。

use std::collections::BTreeSet;

use super::*;

impl QueryResult {
    /// 不依赖查询上下文的自洽校验；返回全部违规（空 = 通过）。
    ///
    /// 覆盖 / 单位 / 绑定 ground 由 [`Self::violations_against`] 追加；本方法不假装验证跨包一致性。
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_QUERY_RESULT {
            out.push(format!(
                "schema 必须是 `{SCHEMA_QUERY_RESULT}`，收到 `{}`",
                self.schema
            ));
        }

        let mut seen = BTreeSet::new();
        for (index, item) in self.outputs.iter().enumerate() {
            let at = format!("outputs[{index}]");
            if item.output.trim().is_empty() {
                out.push(format!("{at}.output 为空；结果必须指向一条输出"));
            }
            if !seen.insert(item.output.as_str()) {
                out.push(format!(
                    "{at}.output `{}` 重复；每条输出只能出现一次",
                    item.output
                ));
            }
            check_solution(&at, item, &mut out);
            if item.observed + item.unobserved != self.provenance.assignments_surviving as usize {
                out.push(format!(
                    "{at}.observed({})+unobserved({}) 不等于 assignments_surviving={}；计数必须守恒",
                    item.observed, item.unobserved, self.provenance.assignments_surviving
                ));
            }
        }

        check_identifiability_shape(&self.identifiability, &mut out);

        if self.provenance.solver.trim().is_empty() {
            out.push("provenance.solver 为空；结果必须说明是谁解的".to_string());
        }
        if self.provenance.assignments_evaluated > self.provenance.assignments_total {
            out.push(format!(
                "provenance.assignments_evaluated={} 大于 assignments_total={}；计数不可能成立",
                self.provenance.assignments_evaluated, self.provenance.assignments_total
            ));
        }
        if self.provenance.assignments_surviving > self.provenance.assignments_evaluated {
            out.push(format!(
                "provenance.assignments_surviving={} 大于 assignments_evaluated={}；存活数不能超过枚举数",
                self.provenance.assignments_surviving, self.provenance.assignments_evaluated
            ));
        }

        check_status(&self.outputs, &self.status, &mut out);
        out
    }

    /// 结果与查询逐字段核对；返回全部违规（空 = 通过）。
    ///
    /// 在 [`Self::violations`] 的自洽校验之上，追加需要外部查询上下文的规则：
    /// id 回显、输出覆盖与单位、绑定 ground。后者无法从结果自身验证。
    pub fn violations_against(&self, query: &Query) -> Vec<String> {
        let mut out = self.violations();
        if self.id != query.id {
            out.push(format!(
                "id `{}` 与查询 `{}` 不一致；请原样回显",
                self.id, query.id
            ));
        }

        let computation = &query.computation;
        let mut seen = BTreeSet::new();
        for (index, item) in self.outputs.iter().enumerate() {
            let at = format!("outputs[{index}]");
            seen.insert(item.output.as_str());
            match computation
                .outputs
                .iter()
                .find(|declared| declared.id == item.output)
            {
                None => out.push(format!(
                    "{at}.output `{}` 不在 computation.outputs；结果不得发明输出",
                    item.output
                )),
                Some(declared) => {
                    // 输出可以省略单位，由端口补齐；比对的是生效身份。
                    let unit = computation
                        .output_identity(declared)
                        .map(|identity| identity.unit);
                    if let Some(unit) = unit {
                        if item.unit != unit {
                            out.push(format!(
                                "{at}.unit `{}` 与声明单位 `{}` 不一致",
                                item.unit.as_str(),
                                unit.as_str()
                            ));
                        }
                    }
                }
            }
        }
        for declared in &computation.outputs {
            if !seen.contains(declared.id.as_str()) {
                out.push(format!(
                    "输出 `{}` 在结果里缺失；每条声明输出都必须有解",
                    declared.id
                ));
            }
        }

        check_identifiability_grounding(computation, &self.identifiability, &mut out);
        out
    }
}

fn check_solution(at: &str, item: &QueryOutput, out: &mut Vec<String>) {
    match &item.kind {
        SolutionKind::Point => {
            if item.value.is_none() {
                out.push(format!("{at} kind=point 但 value 缺失；唯一解必须给出值"));
            }
            if !item.values.is_empty() {
                out.push(format!("{at} kind=point 却带了 values；唯一解只能给 value"));
            }
        }
        SolutionKind::Set => {
            if item.value.is_some() {
                out.push(format!("{at} kind=set 却带了 value；集合解只能给 values"));
            }
            if item.values.len() < 2 {
                out.push(format!(
                    "{at} kind=set 但 values.len()={}；集合解至少要有 2 个不同值",
                    item.values.len()
                ));
            }
        }
        SolutionKind::Interval => {
            if item.value.is_some() || !item.values.is_empty() {
                out.push(format!(
                    "{at} kind=interval 却带了 value/values；区间解只给 min/max"
                ));
            }
            match (item.min, item.max) {
                (Some(low), Some(high)) => {
                    if !low.is_finite() || !high.is_finite() {
                        out.push(format!(
                            "{at} kind=interval 的端点非有限；无界解应记 region"
                        ));
                    } else if low > high {
                        out.push(format!(
                            "{at} kind=interval 的 min={low} 大于 max={high}；空解应记 empty"
                        ));
                    }
                }
                _ => out.push(format!(
                    "{at} kind=interval 但 min/max 缺失；有界连续解必须给出两端"
                )),
            }
        }
        SolutionKind::Region | SolutionKind::Empty | SolutionKind::Unknown => {
            if item.value.is_some() || !item.values.is_empty() {
                out.push(format!(
                    "{at} kind={} 却带了 value/values；不可枚举的解不得冒充点集",
                    item.kind.as_str()
                ));
            }
            if !item
                .reason
                .as_deref()
                .map(|reason| !reason.trim().is_empty())
                .unwrap_or(false)
            {
                out.push(format!(
                    "{at} kind={} 但没有 reason；必须说明为什么不可枚举 / 为空",
                    item.kind.as_str()
                ));
            }
        }
        SolutionKind::Other(name) => out.push(format!(
            "{at}.kind `{}` 未知；结果不得发明 Atlas 不认识的解类别",
            name.as_str()
        )),
    }
}

/// 只依赖结果自身的绑定状态形状校验（含 free_inputs 与绑定状态一致）。
fn check_identifiability_shape(identifiability: &Identifiability, out: &mut Vec<String>) {
    let mut seen = BTreeSet::new();
    let mut free_states = BTreeSet::new();
    for (index, state) in identifiability.bindings.iter().enumerate() {
        let at = format!("identifiability.bindings[{index}]");
        if !seen.insert(state.input.as_str()) {
            out.push(format!(
                "{at}.input `{}` 重复；每个 input 只能有一条绑定状态",
                state.input
            ));
        }
        match state.kind.as_str() {
            "bound" | "domain" | "interval" | "free" => {}
            other => out.push(format!(
                "{at}.kind `{other}` 不合法；只允许 bound / domain / interval / free"
            )),
        }
        check_binding_bounds(at.as_str(), state, out);
        if state.identified && state.remaining.len() > 1 {
            out.push(format!(
                "{at}.identified=true 但 remaining.len()={}；可辨识时最多剩一个表示",
                state.remaining.len()
            ));
        }
        if state.kind == "free" {
            free_states.insert(state.input.as_str());
            if !state.remaining.is_empty() {
                out.push(format!(
                    "{at} 是 free 绑定却给了 remaining；未知量没有有限候选"
                ));
            }
        }
    }
    let mut listed = BTreeSet::new();
    for (index, input) in identifiability.free_inputs.iter().enumerate() {
        if !free_states.contains(input.as_str()) {
            out.push(format!(
                "identifiability.free_inputs[{index}] `{input}` 不是 free 绑定；列表必须与绑定状态一致"
            ));
        }
        if !listed.insert(input.as_str()) {
            out.push(format!(
                "identifiability.free_inputs[{index}] `{input}` 重复；请去重"
            ));
        }
    }
    for input in free_states {
        if !listed.contains(input) {
            out.push(format!(
                "free 绑定 `{input}` 未列入 identifiability.free_inputs；free 输入必须显式报告"
            ));
        }
    }
}

/// 需要 computation 的绑定 ground 校验：输入存在、每条输入都有状态。
/// 连续绑定的区间形状：端点有序；identified 必须收缩到单点。
fn check_binding_bounds(at: &str, state: &BindingState, out: &mut Vec<String>) {
    match (state.low, state.high) {
        (Some(low), Some(high)) => {
            if !low.is_finite() || !high.is_finite() {
                out.push(format!("{at}.low/high 含非有限数；无界请省略两端"));
            } else if low > high {
                out.push(format!("{at}.low={low} 大于 high={high}；请让下界 ≤ 上界"));
            } else if state.identified && low != high {
                out.push(format!(
                    "{at}.identified=true 但区间 [{low}, {high}] 不是单点；不唯一不得报可辨识"
                ));
            }
        }
        (None, None) => {}
        _ => out.push(format!(
            "{at}.low/high 必须同时给出或同时省略；半个区间无法解释"
        )),
    }
    if state.kind == "interval" {
        if state.identified && state.low.is_none() {
            out.push(format!(
                "{at} identified=true 但没有端点；可辨识必须给出单点"
            ));
        }
        if state.low.is_none() && state.reason.is_none() {
            out.push(format!(
                "{at} 是 interval 绑定却没有端点也没有 reason；空区间必须说明原因"
            ));
        }
    }
}

fn check_identifiability_grounding(
    computation: &Computation,
    identifiability: &Identifiability,
    out: &mut Vec<String>,
) {
    let input_ids: BTreeSet<&str> = computation
        .inputs
        .iter()
        .map(|input| input.id.as_str())
        .collect();
    let mut seen = BTreeSet::new();
    for (index, state) in identifiability.bindings.iter().enumerate() {
        let at = format!("identifiability.bindings[{index}]");
        if !input_ids.contains(state.input.as_str()) {
            out.push(format!(
                "{at}.input `{}` 不在 computation.inputs；不得发明输入",
                state.input
            ));
        }
        seen.insert(state.input.as_str());
    }
    for input in &computation.inputs {
        if !seen.contains(input.id.as_str()) {
            out.push(format!(
                "identifiability.bindings 缺少 input `{}`；bound 输入也必须报告",
                input.id
            ));
        }
    }
}

fn check_status(outputs: &[QueryOutput], status: &QueryStatus, out: &mut Vec<String>) {
    let any_non_unique = outputs.iter().any(|item| {
        matches!(
            item.kind,
            SolutionKind::Interval | SolutionKind::Region | SolutionKind::Unknown
        )
    });
    if any_non_unique && *status == QueryStatus::Ok {
        out.push("status=ok 但存在 interval / region / unknown 输出；ok 只留给唯一解".to_string());
    }
    let all_point_set = outputs
        .iter()
        .all(|item| matches!(item.kind, SolutionKind::Point | SolutionKind::Set));
    let unobserved: usize = outputs.iter().map(|item| item.unobserved).sum();
    if all_point_set
        && unobserved == 0
        && matches!(status, QueryStatus::Empty | QueryStatus::Unknown)
    {
        out.push(format!(
            "status={} 与逐输出不一致；所有输出都是 point/set 且无未观测",
            status.as_str()
        ));
    }
}
