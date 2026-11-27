//! 只读纯 worker 执行器桥。
//!
//! 运行器本身不实现 worker，也不假设 worker 幂等或确定。调用方通过
//! [`WorkerBridge`] 注入执行器；worker 输出的证据等级由调用方在注入处声明，
//! 运行器只记录 `bridge` 与 `op` 两字段作为 provenance，不把桥的输出升级成
//! 实测结论，也不为它推断幂等性或确定性。

use crate::TypedValue;
use std::collections::BTreeMap;
use std::sync::Arc;

/// 一次只读纯 worker 调用。
///
/// `op` 是共享计划节点声明的 operation（worker 节点的 `operation` 字段），
/// `inputs` 已按既有 `global:<name>` / `cell:<id>` 规则解析为类型化值，
/// `output_schema` 是调用节点声明的期望输出契约（供 Python 侧协商 `output_contract`）。
#[derive(Debug, Clone)]
pub struct WorkerCall {
    /// 节点声明的 worker 操作名。
    pub op: String,
    /// 已解析的类型化输入，角色名与节点 `inputs` 的键一致。
    pub inputs: BTreeMap<String, TypedValue>,
    /// 期望输出的契约 schema（为空或 `application/json` 时不强制协商 `output_contract`）。
    pub output_schema: String,
}

/// 调用方注入的只读纯 worker 执行器。
///
/// 桥只执行只读纯计算；运行器不假设其幂等或确定，worker 输出的证据等级由
/// 调用方声明。`Err` 表示这次调用失败，运行器会把它具名为非就绪步骤，绝不
/// 把错误转成数值或缓存命中。生命周期参数是桥被借用的有效期：运行器只在
/// 本次执行内调用桥，不要求闭包捕获 `'static`，本地计数器等短命状态可以直接被捕获。
pub type WorkerBridge<'bridge> = dyn Fn(&WorkerCall) -> Result<TypedValue, String> + 'bridge;

/// 可跨线程共享、由目录和协作规划持有的只读纯 worker 执行器句柄。
pub type SharedWorkerExecutor = Arc<dyn Fn(&WorkerCall) -> Result<TypedValue, String> + Send + Sync>;
