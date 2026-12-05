//! factor 模块的单元测试：两种探针角色、信息增益、债务杠杆、近因排他与挑战阈值。
//!
//! 按被测职责拆成若干子模块：共享夹具在 support，探针池在 probe_pool，
//! 评分判据在 scoring，研究轮次选择在 selection，挑战派生在 challenge。

mod challenge;
mod probe_pool;
mod scoring;
mod selection;
mod support;
