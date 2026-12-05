//! Atlas component assembly contracts: operations, compositions and definitions.
//!
//! This crate contains only data contracts. Discovery, routing and execution
//! live in `atlas-assembly`; the registry consumes this crate so that the
//! artifacts can be validated without creating a dependency cycle.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod capability;
pub mod composition;
pub mod cooperative;
pub mod contract;
pub mod goal_relations;
pub mod index;
pub mod math_methods;
pub mod protocol;
pub mod report;
pub mod schema;
pub mod shared_plan;
pub mod web_schema;

pub use capability::*;
pub use composition::*;
pub use contract::*;
pub use index::*;
pub use protocol::*;
pub use report::*;
pub use shared_plan::*;
