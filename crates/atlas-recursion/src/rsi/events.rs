//! RSI 生命周期事件与只读观察器。
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;

/// 生命周期事件的 schema id。
pub const SCHEMA_RSI_EVENT: &str = "atlas.rsi_event/1";
/// 由事件派生的触发器提案的 schema id。
pub const SCHEMA_RSI_TRIGGER_PROPOSAL: &str = "atlas.rsi_trigger_proposal/1";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
/// RSI 生命周期中可被观察的事件种类。
pub enum RsiEventKind {
    /// 债务盘点完成。
    DebtsInventoried,
    /// 因子采集完成。
    FactorsGathered,
    /// 因子打分完成。
    FactorsScored,
    /// 虚构模型提出一次编辑。
    VirtualEditProposed,
    /// 虚构模型编辑的实测结果已记录。
    VirtualEditObserved,
    /// 标本轮次已提交。
    SpecimenProposed,
    /// 共进化步骤完成。
    CoevolutionCompleted,
    /// 公式发现完成。
    FormulaDiscoveryCompleted,
    /// 跳转评估完成。
    JumpEvaluated,
    /// 实验室派发请求已发出。
    LabDispatchRequested,
    /// 实验室产物已观察。
    LabArtifactsObserved,
    /// 轮次反馈已生成。
    RoundFeedback,
    /// 闭环完成。
    LoopCompleted,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// 一条只读、可重放的生命周期事件。
pub struct RsiEvent {
    /// 事件 schema；必须等于 SCHEMA_RSI_EVENT，否则触发器拒绝消费。
    pub schema: String,
    /// 事件种类。
    pub kind: RsiEventKind,
    /// 所属 RSI 运行的摘要，在同一运行内稳定。
    pub run_digest: String,
    /// 运行内的轮次序号；与轮次无关的事件为空。
    pub round: Option<u32>,
    /// 产生本事件的前一事件摘要；链条起点为空。
    pub parent_digest: Option<String>,
    /// 本事件涉及的模型摘要；与模型无关的事件为空。
    pub model_digest: Option<String>,
    /// 事件状态词；新建事件为 observed。
    pub status: String,
    /// 事件可支持的证据精度标记；未声明时为空。
    pub precision: Option<String>,
    /// 事件权限；proposal 表示它只是提案，不构成执行。
    pub authority: String,
    /// 事件的生产者标识。
    pub provenance: String,
    /// 载荷规范化后的摘要，用于重放校验。
    pub payload_digest: String,
}

impl RsiEvent {
    /// 以载荷摘要构造一条 observed 状态的提案级事件。
    pub fn new(
        kind: RsiEventKind,
        run_digest: impl Into<String>,
        round: Option<u32>,
        payload: &impl Serialize,
    ) -> Self {
        let payload_digest = sha256_text(&canonical(payload));
        Self {
            schema: SCHEMA_RSI_EVENT.into(),
            kind,
            run_digest: run_digest.into(),
            round,
            parent_digest: None,
            model_digest: None,
            status: "observed".into(),
            precision: None,
            authority: "proposal".into(),
            provenance: "rsi.lifecycle".into(),
            payload_digest,
        }
    }
}

/// 只读事件观察器；实现者不改变事件内容。
pub trait RsiObserver: Send + Sync {
    /// 接收一条已构造的事件。
    fn observe(&self, event: &RsiEvent);
}

#[derive(Debug, Default, Clone)]
/// 把观察到的事件按到达顺序记录在内存里的观察器。
pub struct EventLogObserver {
    events: Arc<Mutex<Vec<RsiEvent>>>,
}

impl EventLogObserver {
    /// 返回已记录事件的副本；返回后追加的事件不进入本次结果。
    pub fn events(&self) -> Vec<RsiEvent> {
        self.events
            .lock()
            .expect("event log mutex poisoned")
            .clone()
    }
}

impl RsiObserver for EventLogObserver {
    fn observe(&self, event: &RsiEvent) {
        self.events
            .lock()
            .expect("event log mutex poisoned")
            .push(event.clone());
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
/// 由一条来源事件派生的触发器提案。
pub struct RsiTriggerProposal {
    /// 提案 schema；等于 SCHEMA_RSI_TRIGGER_PROPOSAL。
    pub schema: String,
    /// 来源事件的规范化摘要，同时是去重键。
    pub source_event_digest: String,
    /// 触发策略名。
    pub policy: String,
    /// 触发理由。
    pub reason: String,
    /// 请求摘要，把提案绑定到具体请求。
    pub request_digest: String,
    /// 提案权限；固定为 proposal，不构成执行。
    pub authority: String,
}

impl RsiTriggerProposal {
    /// 从来源事件构造提案；来源事件 schema 不是 SCHEMA_RSI_EVENT 时拒绝。
    pub fn from_event(
        event: &RsiEvent,
        policy: impl Into<String>,
        reason: impl Into<String>,
        request_digest: impl Into<String>,
    ) -> Result<Self, RsiError> {
        if event.schema != SCHEMA_RSI_EVENT {
            return Err(RsiError::Invalid("trigger 的来源事件 schema 不正确".into()));
        }
        Ok(Self {
            schema: SCHEMA_RSI_TRIGGER_PROPOSAL.into(),
            source_event_digest: sha256_text(&canonical(event)),
            policy: policy.into(),
            reason: reason.into(),
            request_digest: request_digest.into(),
            authority: "proposal".into(),
        })
    }
}

#[derive(Debug, Default)]
/// 按来源事件摘要去重的触发器。
pub struct RsiTriggerDeduper {
    seen: BTreeSet<String>,
}

impl RsiTriggerDeduper {
    /// 同一来源事件只返回一次提案；重复调用返回空。
    pub fn propose_once(
        &mut self,
        event: &RsiEvent,
        policy: impl Into<String>,
        reason: impl Into<String>,
        request_digest: impl Into<String>,
    ) -> Result<Option<RsiTriggerProposal>, RsiError> {
        let proposal = RsiTriggerProposal::from_event(event, policy, reason, request_digest)?;
        if !self.seen.insert(proposal.source_event_digest.clone()) {
            return Ok(None);
        }
        Ok(Some(proposal))
    }
}

/// 把事件依次交给每个观察器。
pub fn emit(observers: &[Arc<dyn RsiObserver>], event: RsiEvent) {
    for observer in observers {
        observer.observe(&event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observer_records_replayable_events() {
        let observer = EventLogObserver::default();
        let event = RsiEvent::new(RsiEventKind::FactorsGathered, "run", Some(1), &"payload");
        observer.observe(&event);
        assert_eq!(observer.events(), vec![event]);
    }

    #[test]
    fn trigger_source_event_is_deduplicated() {
        let event = RsiEvent::new(RsiEventKind::LoopCompleted, "run", None, &"payload");
        let mut deduper = RsiTriggerDeduper::default();
        assert!(deduper.propose_once(&event, "complete", "reason", "request").unwrap().is_some());
        assert!(deduper.propose_once(&event, "complete", "reason", "request").unwrap().is_none());
    }

    #[test]
    fn trigger_is_a_proposal_not_execution() {
        let event = RsiEvent::new(RsiEventKind::LoopCompleted, "run", None, &"payload");
        let proposal =
            RsiTriggerProposal::from_event(&event, "on_completion", "new evidence", "request")
                .unwrap();
        assert_eq!(proposal.authority, "proposal");
        assert_eq!(proposal.schema, SCHEMA_RSI_TRIGGER_PROPOSAL);
    }
}
