//! 报告类型、违规消息与产物种类。

use serde::Serialize;
use serde_json::Value;

// ---------------------------------------------------------------------------
// 产物种类
// ---------------------------------------------------------------------------

/// bundle 产物种类。
pub const KIND_BUNDLE: &str = "bundle";
/// snapshot 产物种类。
pub const KIND_SNAPSHOT: &str = "snapshot";
/// scene 产物种类。
pub const KIND_SCENE: &str = "scene";
/// protocol 产物种类（NDJSON 的一行）。
pub const KIND_PROTOCOL: &str = "protocol";
/// 「适用于任何产物种类」的规则标记。
pub const KIND_ANY: &str = "any";
/// 推不出产物种类时用的占位种类（契约层会明确降级告警，不崩）。
pub const KIND_UNKNOWN: &str = "unknown";

/// 模型清单（适配器扫出来的结构事实；与自测量声明是两个概念）。
pub const KIND_MODEL_MANIFEST: &str = "model_manifest";

// ---------------------------------------------------------------------------
// 违规与规则
// ---------------------------------------------------------------------------

/// 一条违规。
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Violation {
    /// 触发违规的规则 id。
    pub rule_id: String,
    /// 位置（如 `edges[0].to`）。
    pub at: String,
    /// 消息：同时含数值阈值与修法动词。
    pub message: String,
}

/// 一条规则。
///
/// **为什么 `check` 收 `Value` 而不是类型化产物**：规则要在「产物已被解析、但可能不合约」的
/// 状态下运行。那时用类型反序列化，不合约的产物要么反序列化失败、要么被 serde 填成默认值，
/// 违规反而被吞掉。收 `Value` ⇒ 规则只能报告它能**证明**的违规，看不清就不报。
pub struct Rule {
    /// 规则 id（全局唯一，进 JSON 报告）。
    pub id: String,
    /// 适用产物种类（`bundle` / `scene` / `snapshot` / `protocol` / `any`）。
    pub kind: String,
    /// 阈值：消息的第一半，必须含数值。
    pub threshold: String,
    /// 修法：消息的第二半，必须是可执行的动作。
    pub remediation: String,
    /// 检查函数：收到解析后的产物，返回全部违规。
    pub check: fn(&Value) -> Vec<Violation>,
}

// ---------------------------------------------------------------------------
// 消息构造（唯一出口）
// ---------------------------------------------------------------------------

/// 构造违规消息：**阈值 + 修法**，位置是可选补充。
///
/// **为什么必须是唯一出口**：消息是契约（PROTOCOL §3）——
/// 每条违规消息都得同时含数值阈值与修法动词。
/// 散着写早晚出现「只说了不合法、没说怎么改」的消息，
/// 而这种消息看的人不知道该改什么，闸门就白设了。
pub fn format_message(threshold: &str, remediation: &str, at: &str) -> String {
    if at.is_empty() {
        format!("{threshold}：{remediation}")
    } else {
        format!("{threshold}：{remediation}（位置：{at}）")
    }
}

/// 造一条违规：消息统一走 [`format_message`]，规则 id 一并带上。
pub fn violation(rule_id: &str, threshold: &str, remediation: &str, at: &str) -> Violation {
    Violation {
        rule_id: rule_id.to_string(),
        at: at.to_string(),
        message: format_message(threshold, remediation, at),
    }
}

// ---------------------------------------------------------------------------
// 机器可读的报告
// ---------------------------------------------------------------------------

pub use atlas_assembly_contract::{CheckEntry, CheckReport, UNVERIFIED_SUFFIX};

// ---------------------------------------------------------------------------
// 判定标签（文本层与退出码消息的唯一出口）
// ---------------------------------------------------------------------------

/// 条目在文本层的标签：ok / unverified / fail。
///
/// 未验证不是失败：判据没有执行，渲染成 unverified 才不会把「没查」说成「查出错」。
pub fn entry_label(entry: &CheckEntry) -> &'static str {
    if entry.ok {
        "ok"
    } else if entry.is_unverified() {
        "unverified"
    } else {
        "fail"
    }
}

/// 报告整体标签：全通过 ok；只有未验证项 unverified；有真违例 fail。
pub fn report_label(report: &CheckReport) -> &'static str {
    if report.ok {
        "ok"
    } else if report.checks.iter().all(|entry| entry.ok || entry.is_unverified()) {
        "unverified"
    } else {
        "fail"
    }
}

/// 报告未通过时给调用方的消息：区分「没查」与「查出错」。
pub fn failure_message(report: &CheckReport) -> String {
    let failed = report
        .checks
        .iter()
        .filter(|entry| !entry.ok && !entry.is_unverified())
        .count();
    let unverified = report
        .checks
        .iter()
        .filter(|entry| entry.is_unverified())
        .count();
    match (failed, unverified) {
        (0, u) => format!("{u} 项检查未验证（判据未执行，不视为通过）"),
        (f, 0) => format!("{f} 项检查未通过"),
        (f, u) => format!("{f} 项检查未通过；另有 {u} 项未验证（判据未执行）"),
    }
}
