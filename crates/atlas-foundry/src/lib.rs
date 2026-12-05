//! 模型铸造厂（P4）：把「构造对象 → 种植真值 → 回收判定」写成账本契约。
//!
//! 四个契约：
//! - [`model_spec`]：`atlas.model_spec/1`，描述要铸造的对象与其种植结构；
//! - [`truth`]：`atlas.planted_truth/1`，逐条种植真值（值 + 容差 + 容差来源）；
//! - [`report`]：`atlas.foundry_report/1`，回收报告（测量值、参照、状态与出处）；
//! - [`fuzz`]：`atlas.fuzz_report/1`，架构采样跑批的失败分类与覆盖。
//!
//! 加上 [`identifiability`]：`atlas.identifiability/1`，参数块的一阶可识别性证书
//! （`measured_rank + gauge_dim = ambient_dim` 的配平账）；[`axis_twins`]：
//! `atlas.foundry_axis_twins/1`，声明轴是否真的进入计算图的函数指纹检验；以及
//! [`validation`]：数学/声明/涌现验证与铸造报告的计数与容差判定。
//!
//! 加上 [`killrate_summary`]：`atlas.foundry_killrate_summary/1`，把调用方声明收口的
//! 各族杀伤率台账聚合成逐族 killed/vacuous/skipped 与缺报告点名（全族 vacuous=0 才算收口）。
//!
//! 本 crate 只做声明与判定，不加载模型、不产生动作。模型生成属于
//! `external/producers/` 的用户脚本，回收的测量属于 Atlas session 产物。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod axis_twins;
pub mod calibration;
pub mod fuzz;
pub mod identifiability;
pub mod killrate_summary;
pub mod killrate_validation;
pub mod model_spec;
pub mod report;
pub mod schema;
pub mod substitution;
pub mod truth;
pub mod validation;

pub use axis_twins::*;
pub use calibration::*;
pub use fuzz::*;
pub use identifiability::*;
pub use killrate_summary::*;
pub use model_spec::*;
pub use report::*;
pub use substitution::*;
pub use truth::*;
pub use killrate_validation::*;
pub use validation::*;

#[cfg(test)]
mod tests;
