//! 派发包的输出身份：把省略的字段从被取端口补齐。
//!
//! 输出的身份可以由端口推导（见 `ComputationOutput::resolved_identity`），但派发包
//! 是给外部执行器的自包含输入：它读到的 `outputs[]` 必须写全，不能再去猜端口。

use crate::contract::Computation;

/// 在包内副本上补齐输出身份；原计算包保持不变。
pub(super) fn materialize(computation: &Computation) -> Computation {
    let mut packet = computation.clone();
    for output in &mut packet.outputs {
        let Some(identity) = computation.output_identity(output) else {
            continue;
        };
        if output.quantity.trim().is_empty() {
            output.quantity = identity.quantity.clone().unwrap_or_default();
        }
        output.pathway.get_or_insert(identity.pathway);
        output.scope.get_or_insert(identity.scope);
        output.unit.get_or_insert(identity.unit);
        output.estimator.get_or_insert(identity.estimator);
        if let Some(value) = identity.model {
            output.model.get_or_insert(value);
        }
        if let Some(value) = identity.corpus {
            output.corpus.get_or_insert(value);
        }
        if let Some(value) = identity.condition {
            output.condition.get_or_insert(value);
        }
        if let Some(value) = identity.variable {
            output.variable.get_or_insert(value);
        }
        if let Some(value) = identity.task {
            output.task.get_or_insert(value);
        }
        if let Some(value) = identity.frame {
            output.frame.get_or_insert(value);
        }
    }
    packet
            }
