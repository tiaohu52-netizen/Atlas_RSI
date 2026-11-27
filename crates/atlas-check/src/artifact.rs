//! 一次检查里共享的产物视图。
//!
//! 语义 lint 层对同一份 `atlas.computation/2` 要跑 6 条图级规则；每条规则都
//! 需要同一份解析后的 [`Computation`]。以前每条规则各自
//! `from_value(artifact.clone())`，一个计算包过闸要解析 6 次。
//!
//! [`Artifact`] 把「原始 JSON」与「按需解析的结果」绑在一起：解析只发生一次，
//! 失败也缓存（包括失败原因），后续规则复用同一个结论。
//!
//! 为什么仍然保留原始 `Value`：规则要在产物**可能不合约**的状态下运行。
//! 解析失败不能被当成「没有违规」，各规则会把它记成一条明确违规。

use std::cell::OnceCell;
use std::ops::Deref;

use serde::Deserialize;
use serde_json::Value;

use atlas_compute::graph::GraphViolation;
use atlas_compute::Computation;

/// 一次检查里的产物：原始 JSON + 惰性解析与惰性图级判定。
pub struct Artifact<'a> {
    value: &'a Value,
    computation: OnceCell<Result<Computation, String>>,
    graph: OnceCell<Vec<GraphViolation>>,
}

impl<'a> Artifact<'a> {
    /// 包住一份产物。
    pub fn new(value: &'a Value) -> Self {
        Self {
            value,
            computation: OnceCell::new(),
            graph: OnceCell::new(),
        }
    }

    /// 原始产物。
    pub fn value(&self) -> &Value {
        self.value
    }

    /// 按 `atlas.computation/2` 解析；同一实例内只解析一次。
    ///
    /// 从 `&Value` 直接反序列化，而不是先 `clone` 整份 JSON：serde_json 的
    /// `&Value` 本身就是 `Deserializer`，省掉一次整包深拷贝（大产物上最贵的
    /// 单次分配）。
    pub fn computation(&self) -> Result<&Computation, &str> {
        self.computation
            .get_or_init(|| {
                Computation::deserialize(self.value).map_err(|err| err.to_string())
            })
            .as_ref()
            .map_err(String::as_str)
    }

    /// 图级违规；解析失败时返回 `Err(解析原因)`（规则各自把它记成一条明确违规）。
    ///
    /// 六条 `graph.*` 规则共用这一份结果：图级分析（闭包、动作语义、单位、
    /// 级别、可比性）只依赖图本身，跑一次就够。
    pub fn graph_violations(&self) -> Result<&[GraphViolation], &str> {
        let computation = self.computation()?;
        Ok(self
            .graph
            .get_or_init(|| computation.graph_violations())
            .as_slice())
    }
}

impl Deref for Artifact<'_> {
    type Target = Value;

    fn deref(&self) -> &Value {
        self.value
    }
}