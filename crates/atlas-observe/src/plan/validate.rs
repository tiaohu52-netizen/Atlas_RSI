//! 计划级结构校验与状态推导。

use std::collections::{BTreeMap, BTreeSet};

use atlas_backend::BackendStatus;

use super::enums::RecordProgress;
use super::document::ObservationPlan;
use super::node::ObservationNode;
use super::{CODE_ID, CODE_SCHEMA};
use crate::observation::{ObservationRecord, ObservationStatus};
use crate::violation::Violation;
use crate::SCHEMA_OBSERVATION_GRAPH;

impl ObservationPlan {
    /// 结构违规；返回空表示计划自洽。
    ///
    /// 只查字段之间的一致性，不查图闭包（那是 [`crate::closure_violations`]，
    /// 两者分开是因为「计划能不能执行」与「值有没有人用」是两个问题）。
    ///
    /// 每条违规带规则 id：级别 / 目标 / 采样 / 状态 / 成本 / 改写分别对应
    /// [`crate::closure::RULE_LEVEL`] / [`crate::closure::RULE_TARGET`] /
    /// [`crate::closure::RULE_SAMPLING`] / [`crate::closure::RULE_STATE`] /
    /// [`crate::closure::RULE_COST`] / [`crate::closure::RULE_TRANSFORM`]；
    /// schema 版本与 id 问题用 `schema.*` / `observe.id`。
    pub fn violations(&self) -> Vec<Violation> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_OBSERVATION_GRAPH {
            out.push(Violation::new(
                CODE_SCHEMA,
                "plan.schema",
                format!(
                    "必须是 `{SCHEMA_OBSERVATION_GRAPH}`，收到 `{}`（阈值：精确相等）；请写对版本或升级 Atlas",
                    self.schema
                ),
            ));
        }
        if self.id.trim().is_empty() {
            out.push(Violation::new(
                CODE_ID,
                "plan.id",
                "为空（阈值：非空）；计划必须有 id",
            ));
        } else if self.id.chars().any(char::is_control) {
            out.push(Violation::new(
                CODE_ID,
                "plan.id",
                "含控制字符（阈值：0 个控制字符）；id 必须是稳定可打印名字",
            ));
        }
        if self
            .model
            .as_deref()
            .is_some_and(|model| model.trim().is_empty())
        {
            out.push(Violation::new(
                CODE_ID,
                "plan.model",
                "是空字符串（阈值：非空或整段省略）；要么省略（不绑定模型），要么给出 L0 对象 id",
            ));
        }

        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let at = format!("nodes[{index}]");
            if !node.id.trim().is_empty() && !seen.insert(node.id.as_str()) {
                out.push(Violation::new(
                    CODE_ID,
                    format!("{at}.id"),
                    format!("`{}` 重复（阈值：节点 id 唯一）；改名或合并", node.id),
                ));
            }
            out.extend(node.violations(&at));
        }
        out
    }

    /// 结构违规的渲染文本（每条一行 `[code] subject: message`）。
    ///
    /// 给只看字符串的调用方（日志 / 终端）用；需要结构化数据请直接用
    /// [`Self::violations`]。
    pub fn violation_messages(&self) -> Vec<String> {
        self.violations()
            .iter()
            .map(Violation::render)
            .collect()
    }

    /// 从一份已经到达的观测记录推导计划整体状态。
    ///
    /// 推导顺序（先命中先返回）：
    /// 1. 计划本身 [`Self::violations`] 非空 → [`ObservationStatus::Error`]；
    /// 2. 没有节点且没有记录 → [`ObservationStatus::Missing`]（没有可观测的东西）；
    /// 3. 有 `running` 记录 → [`ObservationStatus::Running`]；
    /// 4. 有 `pending` 记录 → [`ObservationStatus::Pending`]；
    /// 5. 有 `error` 记录 → [`ObservationStatus::Error`]；
    /// 6. 有 `dropped` 记录 → [`ObservationStatus::Dropped`]；
    /// 7. 有 `needs_backend` 记录 → [`ObservationStatus::NeedsBackend`]；
    /// 8. 没有任何 `ok` 记录：全是 `undetermined` → `Undetermined`，
    ///    否则（missing / 只有计划外记录）→ `Missing`；
    /// 9. 有 `ok` 但混有 `undetermined` / `missing`，或有 primary 端口缺记录 /
    ///    缺 `ok` → [`ObservationStatus::Partial`]；
    /// 10. 否则 → [`ObservationStatus::Ok`]。
    ///
    /// 第 3/4 步刻意排在 5–8 之前：**流式没结束时不能下任何终态结论**，
    /// 尤其不能把「还没到」折叠成 `missing`。第 9 步的覆盖度只看 primary 端口：
    /// side / event / artifact 是合法 sink，没有被上报也不算缺口。
    pub fn status_of(&self, records: &[ObservationRecord]) -> ObservationStatus {
        if !self.violations().is_empty() {
            return ObservationStatus::Error;
        }
        let nodes: BTreeMap<&str, &ObservationNode> =
            self.nodes.iter().map(|node| (node.id.as_str(), node)).collect();
        if nodes.is_empty() && records.is_empty() {
            return ObservationStatus::Missing;
        }
        if records
            .iter()
            .any(|record| record.provenance.progress == RecordProgress::Running)
        {
            return ObservationStatus::Running;
        }
        if records
            .iter()
            .any(|record| record.provenance.progress == RecordProgress::Pending)
        {
            return ObservationStatus::Pending;
        }
        let any = |status: BackendStatus| records.iter().any(|record| record.status == status);
        if any(BackendStatus::Error) {
            return ObservationStatus::Error;
        }
        if records
            .iter()
            .any(|record| record.provenance.progress == RecordProgress::Dropped)
        {
            return ObservationStatus::Dropped;
        }
        if any(BackendStatus::NeedsBackend) {
            return ObservationStatus::NeedsBackend;
        }
        if !any(BackendStatus::Ok) {
            let only_undetermined = !records.is_empty()
                && records
                    .iter()
                    .all(|record| record.status == BackendStatus::Undetermined);
            return if only_undetermined {
                ObservationStatus::Undetermined
            } else {
                ObservationStatus::Missing
            };
        }
        if any(BackendStatus::Undetermined) || any(BackendStatus::Missing) {
            return ObservationStatus::Partial;
        }
        // 位置完全对不上计划的记录（例如节点 id 拼错）不该被当成覆盖；
        // 交给 `Observation::violations` 报错，这里只拒绝把它算成 ok。
        for record in records {
            if !record.node.trim().is_empty() && !nodes.contains_key(record.node.as_str()) {
                return ObservationStatus::Partial;
            }
        }
        // 每个节点的每个 primary 端口都应有一条 ok 记录；缺了就是 partial。
        let covered = |node: &ObservationNode| {
            node.outputs
                .iter()
                .filter(|port| port.kind.requires_consumer())
                .all(|port| {
                    records.iter().any(|record| {
                        record.node == node.id
                            && (record.port.is_empty() || record.port == port.name)
                            && record.status == BackendStatus::Ok
                    })
                })
        };
        if self.nodes.iter().all(covered) {
            ObservationStatus::Ok
        } else {
            ObservationStatus::Partial
        }
    }
}
