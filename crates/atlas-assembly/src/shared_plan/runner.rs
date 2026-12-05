//! 共享计划的公开执行入口：缓存预算、worker 桥与运行选项的组合面。

use super::*;
use super::execution::run_plan_internal_with_bridge;

/// Execute the requested roots of a shared plan.
///
/// `store` is passed to catalog operations exactly as `component compose` does.
/// `cache_path` is a JSON manifest of semantic key -> typed value. If absent,
/// the run still shares values within the invocation but does not persist them.
pub fn run_shared_plan(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
) -> Result<SharedPlanResult, String> {
    run_shared_plan_with_options(catalog, store, plan, roots, cache_path, None)
}

/// Execute with an optional persistent-cache entry bound.
///
/// `cache_max_entries` keeps at most that many entries after the run, evicting
/// the least recently used first (ties broken by key). `None` keeps every
/// entry. The bound only applies when a persistent cache path is used.
pub fn run_shared_plan_with_options(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
) -> Result<SharedPlanResult, String> {
    run_shared_plan_with_options_and_bridge(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        None,
    )
}

/// 使用可选缓存条数上限和调用方注入的只读 worker 桥执行共享计划。
pub fn run_shared_plan_with_options_and_bridge(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
    bridge: Option<&WorkerBridge<'_>>,
) -> Result<SharedPlanResult, String> {
    run_shared_plan_with_worker_bridge(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        None,
        bridge,
    )
}

/// Execute with both entry-count and byte budgets on the persistent cache.
///
/// The byte estimate includes the cached value, its provenance, and the
/// semantic identity. When the budget cannot fit even one entry, that entry is
/// dropped instead of silently exceeding the bound.
pub fn run_shared_plan_with_cache_budget(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
    cache_max_bytes: Option<usize>,
) -> Result<SharedPlanResult, String> {
    run_plan_internal(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        cache_max_bytes,
        &BTreeMap::new(),
        true,
    )
}

/// 使用调用方注入的只读纯 worker 执行器桥执行共享计划。
///
/// 参数依次与 [`run_shared_plan_with_cache_budget`] 相同，并在末尾追加
/// `bridge`：只有 `kind = "worker"` 的节点经该桥执行。运行器不假设 worker
/// 幂等或确定；worker 输出的证据等级由调用方声明。未注入桥、worker 节点
/// 不是 `read` 效果或节点字段违规时，该节点具名为 `blocked`，不产出数值；
/// `kind = "catalog"` 节点走原有路径，与未使用桥时逐字一致。
pub fn run_shared_plan_with_worker_bridge(
    catalog: &Catalog,
    store: Option<&Store>,
    plan: &SharedPlan,
    roots: &[String],
    cache_path: Option<&Path>,
    cache_max_entries: Option<usize>,
    cache_max_bytes: Option<usize>,
    bridge: Option<&WorkerBridge<'_>>,
) -> Result<SharedPlanResult, String> {
    run_plan_internal_with_bridge(
        catalog,
        store,
        plan,
        roots,
        cache_path,
        cache_max_entries,
        cache_max_bytes,
        &BTreeMap::new(),
        true,
        bridge,
    )
}

