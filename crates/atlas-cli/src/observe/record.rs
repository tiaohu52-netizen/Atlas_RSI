//! `atlas observe record`：worker 事件流 → `atlas.observation/1`。
//!
//! 两遍法：第一遍逐行校验并收集**瘦记录**（丢掉 value / unit），只用来推整体
//! 状态；第二遍重新逐行读取，把完整记录**流式**写进产物。这样内存占用与事件里
//! 的数值体积无关，也不会有「失败时落半份产物」的中间态。
//!
//! 事件行是流式行（`atlas.observation_event/1`），不是产物：它允许 `progress`
//! 处于 `running` / `pending`，整体状态由 Rust 侧推导，worker 不代替控制面下结论。

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

use atlas_backend::BackendStatus;
use atlas_core::Unit;
use atlas_observe::{
    find_port, ObservationPhase, ObservationPlan, ObservationProvenance, ObservationRecord,
    ObservationStatus, RecordProgress, RecordProvenance, SCHEMA_OBSERVATION,
};
use serde::ser::{Serialize, SerializeSeq, Serializer};
use serde_json::{Map, Value};

use super::{all_violations, print_violations, read_plan};
use crate::{Args, Fault};

/// 事件行的 schema 标识（事件是流式行，不是产物，因此单独一个 id）。
const EVENT_SCHEMA: &str = "atlas.observation_event/1";

/// 一条 worker 事件：比最终记录宽松，缺的字段由计划补。
#[derive(serde::Deserialize)]
struct EventLine {
    #[serde(default)]
    schema: String,
    node: String,
    #[serde(default)]
    port: String,
    #[serde(default)]
    op: String,
    #[serde(default)]
    level: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    value: Option<Value>,
    #[serde(default)]
    unit: Option<Unit>,
    /// 线上允许 `null` / 缺省（生产方不知道 numel）；与 `atlas-core` 协议侧
    /// `sample_count: Option<u64>` 对齐，折叠时 `None → 0`（「0 = 未声明」）。
    #[serde(default)]
    sample_count: Option<u64>,
    #[serde(default)]
    window_start: Option<u64>,
    #[serde(default)]
    window_end: Option<u64>,
    #[serde(default)]
    state_version: Option<u64>,
    #[serde(default)]
    freshness: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    cost: Option<f64>,
    #[serde(default)]
    module_path: String,
    #[serde(default)]
    phase: Option<String>,
    #[serde(default)]
    backend: String,
    #[serde(default)]
    progress: Option<String>,
}

/// 把一行事件按计划折成一条记录；`Err` 是完整的「第 N 行…」中文原因。
fn fold_line(
    line_no: usize,
    raw: &EventLine,
    nodes: &BTreeMap<&str, &atlas_observe::ObservationNode>,
) -> Result<ObservationRecord, String> {
    let node = nodes.get(raw.node.as_str()).copied().ok_or_else(|| {
        format!(
            "第 {line_no} 行引用计划外的节点 `{}`：观测值不能凭空出现",
            raw.node
        )
    })?;
    if !raw.op.is_empty() && raw.op != node.op {
        return Err(format!(
            "第 {line_no} 行节点 `{}` 的 op 是 `{}`，计划里是 `{}`（阈值：两者相等）",
            raw.node, raw.op, node.op
        ));
    }
    if let Some(level) = &raw.level {
        if level != node.level.as_str() {
            return Err(format!(
                "第 {line_no} 行节点 `{}` 的 level 是 `{level}`，计划里是 `{}`（阈值：两者相等）",
                raw.node,
                node.level.as_str()
            ));
        }
    }
    let port = find_port(node, &raw.port).ok_or_else(|| {
        format!(
            "第 {line_no} 行节点 `{}` 的端口 `{}` 不在计划的 outputs 里（该节点有 {} 个端口）",
            raw.node,
            raw.port,
            node.outputs.len()
        )
    })?;
    if let Some(kind) = &raw.kind {
        if kind != port.kind.as_str() {
            return Err(format!(
                "第 {line_no} 行节点 `{}` 端口 `{}` 的 kind 是 `{kind}`，计划里是 `{}`",
                raw.node,
                port.name,
                port.kind.as_str()
            ));
        }
    }

    let status = raw
        .status
        .as_deref()
        .map(BackendStatus::from_name)
        .unwrap_or(BackendStatus::Ok);
    if status != BackendStatus::Ok && raw.value.is_some() {
        return Err(format!(
            "第 {line_no} 行节点 `{}` 状态为 `{}` 却带 value（阈值：只有 ok 带值）；\
             删掉 value 或改状态",
            raw.node,
            status.as_str()
        ));
    }
    if status == BackendStatus::Ok && raw.value.is_some() && raw.unit.is_none() {
        return Err(format!(
            "第 {line_no} 行节点 `{}` 有 value 却没有 unit（阈值：必须有单位）；无量纲写 `scalar`",
            raw.node
        ));
    }
    if status != BackendStatus::Ok
        && raw
            .reason
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
    {
        return Err(format!(
            "第 {line_no} 行节点 `{}` 状态为 `{}` 却没有 reason（阈值：非空原因）",
            raw.node,
            status.as_str()
        ));
    }

    let mut record = ObservationRecord::new(node.id.clone(), port.name.clone(), status);
    record.op = node.op.clone();
    record.level = node.level.clone();
    record.kind = port.kind.clone();
    record.value = raw.value.clone();
    record.unit = raw.unit.clone();
    // 线上 `sample_count` 可为 null / 缺省（生产方不知道 numel）；映射按
    // `atlas.observation/1` 自己的声明——「0 = 未声明」，不是补 0 猜样本数。
    record.sample_count = match raw.sample_count {
        Some(count) => count,
        None => 0,
    };
    record.window = match (raw.window_start, raw.window_end) {
        (Some(start), Some(end)) => Some(atlas_observe::Window { start, end }),
        _ => None,
    };
    record.state_version = raw.state_version;
    record.freshness = raw.freshness.clone();
    record.cost = raw.cost;
    record.reason = raw.reason.clone();
    record.provenance = RecordProvenance {
        target: node
            .target
            .as_ref()
            .map(|target| target.locator())
            .unwrap_or_default(),
        module_path: raw.module_path.clone(),
        phase: raw
            .phase
            .as_deref()
            .map(ObservationPhase::from_name)
            .unwrap_or_else(|| node.phase.clone()),
        capture: node.capture.clone(),
        backend: raw.backend.clone(),
        progress: raw
            .progress
            .as_deref()
            .map(RecordProgress::from_name)
            .unwrap_or(RecordProgress::Done),
        meta: Map::new(),
    };

    // 状态回填：计划声明了 state 的节点，ok 记录必须说明读到哪一版；
    // 要求 checkpoint 时还必须带摘要。缺了就说不清「这条读的是哪一版」。
    if let Some(state) = &node.state {
        if record.is_terminal() && record.status == BackendStatus::Ok {
            if record.state_version.is_none() {
                return Err(format!(
                    "第 {line_no} 行节点 `{}` 缺 state_version（阈值：状态 `{}` 的 ok 记录必须回填）；\
                     有值的状态读取必须说明读到的是哪一版",
                    raw.node, state.id
                ));
            }
            if state.checkpoint
                && record
                    .freshness
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .is_empty()
            {
                return Err(format!(
                    "第 {line_no} 行节点 `{}` 缺 freshness（阈值：状态 `{}` 要求 checkpoint 时必须给摘要）；\
                     补上检查点摘要，或删掉 state.checkpoint",
                    raw.node, state.id
                ));
            }
        }
    }
    Ok(record)
}

/// 第一遍：逐行校验 + 收集**瘦记录**（丢掉 value / unit）。
///
/// `status_of` 不读 value / unit，所以内存占用与事件里的数值体积无关：
/// 一个大数组不会因为要算整体状态而被完整留在内存里。
fn pass1(
    plan: &ObservationPlan,
    events: &str,
) -> Result<(Vec<String>, Vec<ObservationRecord>, ObservationStatus), Fault> {
    let nodes: BTreeMap<&str, &atlas_observe::ObservationNode> =
        plan.nodes.iter().map(|node| (node.id.as_str(), node)).collect();
    let file =
        File::open(events).map_err(|err| Fault::Runtime(format!("打开 {events} 失败：{err}")))?;
    let mut problems = Vec::new();
    let mut slim = Vec::new();
    let mut terminal_seen: BTreeSet<(String, String)> = BTreeSet::new();
    for (index, line) in BufReader::new(file).lines().enumerate() {
        let line_no = index + 1;
        let line = match line {
            Ok(line) => line,
            Err(err) => {
                problems.push(format!("第 {line_no} 行读取失败：{err}"));
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let raw: EventLine = match serde_json::from_str(trimmed) {
            Ok(raw) => raw,
            Err(err) => {
                problems.push(format!("第 {line_no} 行不是合法事件：{err}"));
                continue;
            }
        };
        if !raw.schema.is_empty() && raw.schema != EVENT_SCHEMA {
            problems.push(format!(
                "第 {line_no} 行的 schema 是 `{}`，不是 `{EVENT_SCHEMA}`",
                raw.schema
            ));
            continue;
        }
        let mut record = match fold_line(line_no, &raw, &nodes) {
            Ok(record) => record,
            Err(message) => {
                problems.push(message);
                continue;
            }
        };
        for violation in record.violations() {
            problems.push(format!("第 {line_no} 行：{}", violation.render()));
        }
        if record.is_terminal() && !terminal_seen.insert((record.node.clone(), record.port.clone()))
        {
            problems.push(format!(
                "第 {line_no} 行与前面的终态记录重复（同一节点 `{}` 端口 `{}`，阈值：终态唯一）；\
                 多次采样请用 window 表达",
                record.node, record.port
            ));
        }
        record.value = None;
        record.unit = None;
        slim.push(record);
    }
    let status = plan.status_of(&slim);
    Ok((problems, slim, status))
}

/// 第二遍：重新逐行读取，把完整记录**流式**写进产物（只留 1 条在内存里）。
///
/// 用 `SerializeSeq` 而不是手拼 JSON：手拼会在字段里出现引号 / 换行时出错，
/// 而记录里的 `reason` / `module_path` 完全可能含这些字符。
struct StreamedEvents<'a> {
    events: &'a str,
    nodes: BTreeMap<&'a str, &'a atlas_observe::ObservationNode>,
}

impl<'a> Serialize for StreamedEvents<'a> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let file = File::open(self.events).map_err(serde::ser::Error::custom)?;
        let mut seq = serializer.serialize_seq(None)?;
        for (index, line) in BufReader::new(file).lines().enumerate() {
            let line = line.map_err(serde::ser::Error::custom)?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let raw: EventLine = serde_json::from_str(trimmed).map_err(serde::ser::Error::custom)?;
            let record = fold_line(index + 1, &raw, &self.nodes)
                .map_err(serde::ser::Error::custom)?;
            seq.serialize_element(&record)?;
        }
        seq.end()
    }
}

/// 观测产物：`events` 是流式序列，其余字段一次性给出。
#[derive(serde::Serialize)]
struct ObservationDoc<'a> {
    schema: &'a str,
    id: String,
    plan: &'a str,
    events: StreamedEvents<'a>,
    provenance: ObservationProvenance,
    meta: Map<String, Value>,
}

pub(super) fn record(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json", "strict"])?;
    let plan_path = args.at(0, "观测计划")?;
    let events = args.required("events", "worker 事件 NDJSON 路径")?;
    let plan = read_plan(plan_path)?;

    // 计划不合格就不读事件：拿一份坏计划去解释事件只会放大错误。
    let plan_violations = all_violations(&plan);
    if !plan_violations.is_empty() {
        print_violations(&plan_violations);
        return Err(Fault::Runtime(format!(
            "{plan_path} 不合格：{} 条违规（见上），拒绝聚合",
            plan_violations.len()
        )));
    }

    let (problems, slim, status) = pass1(&plan, events)?;
    if !problems.is_empty() {
        print_violations(&problems);
        return Err(Fault::Runtime(format!(
            "事件流有 {} 条问题（见上），未写观测产物",
            problems.len()
        )));
    }

    let reported: BTreeSet<&str> = slim
        .iter()
        .filter(|record| record.is_terminal())
        .map(|record| record.node.as_str())
        .collect();
    let provenance = ObservationProvenance {
        evaluator: "atlas.observe.record".to_string(),
        elapsed_ms: 0,
        nodes_total: plan.nodes.len() as u64,
        nodes_reported: reported.len() as u64,
        cost_actual: None,
        cost_unit: String::new(),
        meta: Map::new(),
    };

    if let Some(out) = args.flag("out") {
        let nodes: BTreeMap<&str, &atlas_observe::ObservationNode> = plan
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node))
            .collect();
        let doc = ObservationDoc {
            schema: SCHEMA_OBSERVATION,
            id: format!("{}.observation", plan.id),
            plan: &plan.id,
            events: StreamedEvents {
                events,
                nodes,
            },
            provenance: provenance.clone(),
            meta: Map::new(),
        };
        let tmp = format!("{out}.tmp");
        let file = File::create(&tmp)
            .map_err(|err| Fault::Runtime(format!("写 {tmp} 失败：{err}")))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &doc)
            .map_err(|err| Fault::Runtime(format!("序列化观测产物失败：{err}")))?;
        writer
            .write_all(b"\n")
            .and_then(|_| writer.flush())
            .map_err(|err| Fault::Runtime(format!("写 {tmp} 失败：{err}")))?;
        drop(writer);
        std::fs::rename(&tmp, out)
            .map_err(|err| Fault::Runtime(format!("落盘 {out} 失败：{err}")))?;
    }

    let failed = status == ObservationStatus::Error
        || (args.switch("strict") && status != ObservationStatus::Ok);
    if args.switch("json") {
        let summary = serde_json::json!({
            "ok": !failed,
            "status": status.as_str(),
            "records": slim.len(),
            "nodes_reported": reported.len(),
            "out": args.flag("out"),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".to_string())
        );
    } else {
        println!(
            "[record] {} 条记录，{} / {} 节点上报，整体状态 {}",
            slim.len(),
            reported.len(),
            plan.nodes.len(),
            status.as_str()
        );
    }
    if failed {
        Err(Fault::Runtime(format!(
            "观测产物状态为 `{}`",
            status.as_str()
        )))
    } else {
        Ok(())
    }
}
