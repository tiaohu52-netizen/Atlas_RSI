//! Wire contracts for the four evidence-envelope capabilities.
//!
//! 这个文件只声明**调用方说过的话**，不声明 Atlas 知道的东西：
//!
//! - 统计量身份、可接受状态、精度与截断由调用方声明；Atlas 不补默认值，也不因为
//!   某个名字看起来眼熟就认为它可算（见 ATLAS.md §1.4）。
//! - 每个能力是一对「请求契约 + 产物契约」：`*_request` 进、评估产物出，产物里保留
//!   判定所消费的声明，便于 `atlas check` 反查一致性。
//! - 阈值、容差、界、margin、结论标签全是输入字段。本 crate 没有任何与某次实验、
//!   某个模型或某种量化绑死的常量。
//!
//! 为什么单位是 `String` 而不是枚举：证据生产方自报单位标签（`ratio`、`nll`、
//! `nat/token`、`count*seconds`……），封闭枚举会把可声明的范围切成 Atlas 的知识边界。
//! 判定可比性时把标签交给 `atlas_core::Unit` 与 `atlas_formula::equivalent_units` 的
//! 单位代数去算，不在这里维护第二套单位规则。
//!
//! 字段名与 JSON 形状以当日真跑过的 `envelope.assess` 载荷为准
//! （`work/models_review_20261030/clover_envelope_request.json`）；类型不加
//! `deny_unknown_fields`，因为控制面要能读进别人写的产物。
mod answerable;
mod identity;
mod sensitivity;
mod validity;
mod witness;

pub use self::answerable::*;
pub use self::identity::*;
pub use self::sensitivity::*;
pub use self::validity::*;
pub use self::witness::*;
