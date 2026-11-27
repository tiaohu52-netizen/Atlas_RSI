//! 求解结果的成形：把引擎收敛后的区间、绑定状态与失败原因写成查询输出。
//!
//! 与 `Engine` 同一个模块树（子模块可以看父模块的私有项），拆文件只是把
//! "传播" 与 "报告" 两件事分开，不引入第二套判定规则。

use super::*;

impl<'a> Engine<'a> {
    pub(super) fn finalize(&self, query: &Query) -> (Vec<QueryOutput>, Vec<Option<BackendStatus>>) {
        let mut outputs = Vec::with_capacity(query.computation.outputs.len());
        let mut dominant = Vec::with_capacity(query.computation.outputs.len());
        for declared in &query.computation.outputs {
            let mut row = QueryOutput {
                output: declared.id.clone(),
                // 输出可以省略单位；生效单位来自端口。
                unit: query
                    .computation
                    .output_identity(declared)
                    .map(|identity| identity.unit)
                    .or_else(|| declared.unit.clone())
                    .unwrap_or_else(|| Unit::from_name("")),
                kind: SolutionKind::Unknown,
                value: None,
                values: Vec::new(),
                min: None,
                max: None,
                reason: None,
                observed: 0,
                unobserved: 0,
            };
            let mut status = None;
            if !self.feasible {
                row.kind = SolutionKind::Empty;
                row.reason = Some(
                    self.empty_reason
                        .clone()
                        .unwrap_or_else(|| "约束不可满足".to_string()),
                );
            } else if let Some(position) = self.node_index.get(declared.node.as_str()).copied() {
                if let Some(issue) = &self.issues[position] {
                    status = Some(issue.status.clone());
                    row.reason = Some(format!("{}：{}", issue.status.as_str(), issue.reason));
                    row.unobserved = 1;
                } else if let Some(port) = query.computation.output_port(declared) {
                    if let Some(interval) = self.ports[position].get(&port.name).copied() {
                        row.observed = 1;
                        // 点解必须由操作数推出来；只是被目标边界钉住的不算（不猜）。
                        let justified = self.derived[position]
                            .get(&port.name)
                            .copied()
                            .is_some_and(|image| image.is_point());
                        match output_kind(interval, justified) {
                            OutputKind::Point(value) => {
                                row.kind = SolutionKind::Point;
                                row.value = Some(value);
                            }
                            OutputKind::Interval(low, high) => {
                                row.kind = SolutionKind::Interval;
                                row.min = Some(low);
                                row.max = Some(high);
                            }
                            OutputKind::Region(reason) => {
                                row.kind = SolutionKind::Region;
                                row.reason = Some(reason);
                            }
                            OutputKind::Empty(reason) => {
                                row.kind = SolutionKind::Empty;
                                row.reason = Some(reason);
                            }
                        }
                    } else {
                        status = Some(BackendStatus::Missing);
                        row.reason = Some(format!(
                            "节点 `{}` 没有产出端口 `{}` 的区间",
                            declared.node, port.name
                        ));
                        row.unobserved = 1;
                    }
                } else {
                    status = Some(BackendStatus::Error);
                    row.reason = Some(format!(
                        "输出 `{}` 的端口无法解析（这是 Atlas 的 bug）",
                        declared.id
                    ));
                    row.unobserved = 1;
                }
            } else {
                status = Some(BackendStatus::Error);
                row.reason = Some(format!("输出 `{}` 的节点不存在", declared.id));
                row.unobserved = 1;
            }
            outputs.push(row);
            dominant.push(status);
        }
        (outputs, dominant)
    }

    /// 逐输入绑定状态：bound / interval / free 的可行集。
    pub(super) fn binding_states(&self, query: &Query) -> Vec<BindingState> {
        query
            .computation
            .inputs
            .iter()
            .enumerate()
            .map(|(index, input)| {
                let binding = query
                    .bindings
                    .iter()
                    .find(|binding| binding.input() == input.id.as_str());
                match binding {
                    Some(QueryBinding::Interval { .. }) => {
                        let interval = self
                            .feasible
                            .then_some(self.input_intervals[index])
                            .flatten();
                        match interval.filter(|item| !item.is_empty()) {
                            Some(interval) => BindingState {
                                input: input.id.clone(),
                                kind: "interval".to_string(),
                                identified: interval.is_point(),
                                remaining: Vec::new(),
                                low: Some(interval.low),
                                high: Some(interval.high),
                                reason: if interval.is_point() {
                                    None
                                } else {
                                    Some("连续可行区间；目标没有把输入钉到单点".to_string())
                                },
                            },
                            None => BindingState {
                                input: input.id.clone(),
                                kind: "interval".to_string(),
                                identified: false,
                                remaining: Vec::new(),
                                low: None,
                                high: None,
                                reason: Some("空区间：目标与可达范围不相交".to_string()),
                            },
                        }
                    }
                    Some(QueryBinding::Free { .. }) => {
                        let interval = self
                            .feasible
                            .then_some(self.input_intervals[index])
                            .flatten();
                        match interval {
                            Some(interval) if interval.is_bounded() => BindingState {
                                input: input.id.clone(),
                                kind: "free".to_string(),
                                identified: interval.is_point(),
                                remaining: Vec::new(),
                                low: Some(interval.low),
                                high: Some(interval.high),
                                reason: if interval.is_point() {
                                    None
                                } else {
                                    Some(
                                        "targets 把 free 输入收窄到有限区间，但仍不唯一"
                                            .to_string(),
                                    )
                                },
                            },
                            _ => BindingState {
                                input: input.id.clone(),
                                kind: "free".to_string(),
                                identified: false,
                                remaining: Vec::new(),
                                low: None,
                                high: None,
                                reason: Some("unbounded".to_string()),
                            },
                        }
                    }
                    _ => BindingState {
                        input: input.id.clone(),
                        kind: "bound".to_string(),
                        identified: true,
                        remaining: vec![input_value(input)],
                        low: None,
                        high: None,
                        reason: None,
                    },
                }
            })
            .collect()
    }
}


/// 最终输出的形态。
enum OutputKind {
    Point(Value),
    Interval(f64, f64),
    Region(String),
    Empty(String),
}

fn output_kind(interval: Interval, justified: bool) -> OutputKind {
    if interval.is_empty() {
        return OutputKind::Empty("可行区间为空".to_string());
    }
    if interval.is_point() && interval.low.is_finite() {
        if !justified {
            // 这个「点」只是目标自己给的边界：算术说不出它，操作数也没被钉住。
            // 报 point 就等于把问题的写法当成答案——记 region，并说清缺什么。
            return OutputKind::Region(format!(
                "目标把输出限制在单点 {}，但它不是从操作数区间推出来的：\
                 这条链既不可分离也判不出单调收缩，解未被确定（不猜）",
                interval.low
            ));
        }
        let Some(number) = Number::from_f64(interval.low) else {
            return OutputKind::Region("单点不是有限数".to_string());
        };
        return OutputKind::Point(Value::Number(number));
    }
    if interval.is_bounded() {
        return OutputKind::Interval(interval.low, interval.high);
    }
    OutputKind::Region(
        "解无界：free 输入未被 targets 收窄，或除法分母跨 0，区间无法收紧".to_string(),
    )
}
