//! K69 接入测试：闭式参照全部取自 `kernel.md` §8 的手算值，独立于被测实现。
//!
//! # 模块地图
//!
//! 本测试树按**被测职责**拆成下列子模块（**测试数量与断言一条未减**，只是换文件）：
//!
//! - [`helpers`]：测试夹具（构造请求、独立取值的 oracle）；
//! - [`hand_values`]：与手算值逐条核对；
//! - [`status_paths`]：状态路径与诚实边界（缺输入 / 未定 / 负结果）；
//! - [`formula_migration`]：P0-B 公式单一实现迁移测试；
//! - [`fallback_guard`]：公式失败绝不回退手写算式。

mod fallback_guard;
mod formula_migration;
mod hand_values;
mod helpers;
mod status_paths;
