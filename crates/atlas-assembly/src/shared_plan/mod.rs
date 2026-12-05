//! Shared typed-cell plans: explicit demand DAG + content-keyed cache.
//!
//! This is a composition runner, not a component: cells are typed values and
//! nodes invoke catalog operations through the existing uniform interface.
//! It never calls another component directly, never executes actions, and
//! never turns a missing/undetermined result into a cached value.

use crate::{Catalog, OperationResult, ResultStatus, TypedValue};
use atlas_store::Store;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub use atlas_assembly_contract::shared_plan::{
    DerivationRecord, SemanticIdentity, SharedDerivation, SharedNode, SharedPlan, SharedPlanResult,
    SharedStepResult, NODE_KIND_CATALOG, NODE_KIND_WORKER, SCHEMA_SHARED_PLAN,
    SCHEMA_SHARED_PLAN_RESULT,
};

mod cache;
mod derivation;
mod execution;
mod merge;
mod resolution;
mod runner;
mod worker;

pub use cache::SCHEMA_SHARED_CACHE;
use cache::{
    cache_entry_bytes, digest_bytes, digest_json, load_cache, save_cache, status_name, CacheEntry,
};
use derivation::try_derivations;
use execution::run_plan_internal;
pub use merge::{
    merge_shared_plans, merge_shared_plans_indexed, SharedRootIndex,
};
pub use runner::{
    run_shared_plan, run_shared_plan_with_cache_budget, run_shared_plan_with_options,
    run_shared_plan_with_options_and_bridge, run_shared_plan_with_worker_bridge,
};
pub use worker::{SharedWorkerExecutor, WorkerBridge, WorkerCall};
use resolution::ordering;

#[cfg(test)]
mod cache_version_tests;

#[cfg(test)]
mod worker_bridge_tests;
