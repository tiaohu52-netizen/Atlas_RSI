//! 声明 ⇒ 观测计划的纯函数生成。

use std::collections::{BTreeMap, BTreeSet};

use crate::declaration::{
    DeclarationV3, InternalPathway, DECLARED_ONLY_ALIASES, KIND_DECLARED_ONLY,
    KIND_STATE_RECURRENCE, KIND_TABLE_LOOKUP, SCHEMA_DECLARATION_V3,
};
use crate::error::{PlanError, Result};
use crate::plan::{PlanBudget, PlanItem, PlanReport, PlanStatus};

/// 从声明生成观测计划（纯函数）。
///
/// 一个 quantity 出现在多层 ⇒ 多条计划项（SELFMEASURE §3「一条规则、多条实例」，
/// 这才是"穷尽"而不是"枚举"）。计划项按依赖排序：前置量先算。
///
/// 这版**不报错**：坏掉的声明会变成一条 `missing` 计划项，
/// 而不是让整个计划消失。要严格把关用 [`try_observation_plan`]。
pub fn observation_plan(declaration: &DeclarationV3) -> Vec<PlanItem> {
    observation_plan_with_budget(declaration, &PlanBudget::default()).items
}

/// 生成观测计划并按预算切分。
///
/// 缺失项（`missing`）**不占预算**：它跑不了也花不了算力，
/// 但必须留在计划里可见 —— 「取不到就说取不到」（SELFMEASURE §6.3）。
pub fn observation_plan_with_budget(
    declaration: &DeclarationV3,
    budget: &PlanBudget,
) -> PlanReport {
    apply_budget(build_items(declaration), budget)
}

/// 生成观测计划，并把声明本身的矛盾当错误报出来。
///
/// 严格版比 [`observation_plan`] 多做四件事：查 schema 版本、通路 id 重名、
/// 同一量同一通路的两条口径、依赖成环与依赖不存在；
/// 最后再自查每条计划项**指不回声明就报错**（SELFMEASURE §6.2）。
pub fn try_observation_plan(declaration: &DeclarationV3) -> Result<Vec<PlanItem>> {
    check_declaration(declaration)?;
    let items = build_items(declaration);
    if let Some(err) = grounding_violations(declaration, &items).into_iter().next() {
        return Err(err);
    }
    Ok(items)
}

/// 校验一组计划项是否都能指回声明。
///
/// 规则负例（给 atlas-check 用）：**计划项必须能指回声明里的某条通路 / 可观测量**，
/// 没有"我想测的"。指不回去 ⇒ 报错，不是把它从计划里悄悄删掉。
pub fn check_grounding(declaration: &DeclarationV3, items: &[PlanItem]) -> Result<()> {
    match grounding_violations(declaration, items).into_iter().next() {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// 列出所有指不回声明的计划项（一条不漏，不只报第一条）。
pub fn grounding_violations(declaration: &DeclarationV3, items: &[PlanItem]) -> Vec<PlanError> {
    let mut out = Vec::new();
    for (index, item) in items.iter().enumerate() {
        if let Some(pathway_id) = &item.pathway_id {
            if declaration.pathway(pathway_id).is_none() {
                out.push(PlanError::UngroundedPathway {
                    index,
                    pathway: pathway_id.clone(),
                });
            }
        }
        if declaration.observable(&item.quantity, &item.path).is_none() {
            out.push(PlanError::UngroundedQuantity {
                index,
                quantity: item.quantity.clone(),
                path: item.path.clone(),
            });
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 声明校验
// ---------------------------------------------------------------------------

fn check_declaration(declaration: &DeclarationV3) -> Result<()> {
    if !declaration.is_v3() {
        return Err(PlanError::UnsupportedSchema {
            expected: SCHEMA_DECLARATION_V3,
            actual: declaration.schema.clone(),
        });
    }

    let mut seen_ids: BTreeSet<&str> = BTreeSet::new();
    for pathway in &declaration.pathways {
        if !seen_ids.insert(pathway.id.as_str()) {
            return Err(PlanError::DuplicatePathwayId {
                id: pathway.id.clone(),
            });
        }
    }

    for (i, observable) in declaration.observables.iter().enumerate() {
        for other in declaration.observables.iter().skip(i + 1) {
            if observable.quantity == other.quantity && observable.path == other.path {
                let same_caliber = observable.unit == other.unit
                    && observable.estimator == other.estimator
                    && observable.scope == other.scope
                    && observable.axis == other.axis
                    && observable.depends_on == other.depends_on;
                if !same_caliber {
                    return Err(PlanError::ConflictingObservable {
                        quantity: observable.quantity.clone(),
                        path: observable.path.clone(),
                    });
                }
            }
        }
    }

    for observable in &declaration.observables {
        // 写的是具体通路 id 时不走模式解析。
        if declaration.pathway(observable.path.trim()).is_none() {
            let _ = parse_path_pattern(observable.path.trim()).map_err(|reason| {
                PlanError::InvalidPathPattern {
                    pattern: observable.path.clone(),
                    reason,
                }
            })?;
        }
    }

    let declared: BTreeSet<&str> = declaration
        .observables
        .iter()
        .map(|o| o.quantity.as_str())
        .collect();
    for observable in &declaration.observables {
        for dependency in &observable.depends_on {
            if !declared.contains(dependency.as_str()) {
                return Err(PlanError::UnknownDependency {
                    quantity: observable.quantity.clone(),
                    dependency: dependency.clone(),
                });
            }
        }
    }

    let mut resolver = LevelResolver::new(declaration);
    for observable in &declaration.observables {
        resolver
            .level_of(&observable.quantity)
            .map_err(|cycle| PlanError::DependencyCycle {
                cycle: cycle.join(" → "),
            })?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 计划项构造
// ---------------------------------------------------------------------------

fn build_items(declaration: &DeclarationV3) -> Vec<PlanItem> {
    let mut items: Vec<PlanItem> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();

    for observable in &declaration.observables {
        match resolve_path(declaration, &observable.path) {
            Resolution::Invalid(reason) => {
                let item = PlanItem {
                    quantity: observable.quantity.clone(),
                    path: observable.path.clone(),
                    pathway_id: None,
                    variable: None,
                    condition: None,
                    invocation: None,
                    extensions: Default::default(),
                    computes: observable.computes.clone(),
                    unit: observable.unit.clone(),
                    axis: observable.axis.clone(),
                    estimator: observable.estimator.clone(),
                    scope: observable.scope.clone(),
                    depends_on: observable.depends_on.clone(),
                    status: PlanStatus::Missing,
                    reason: Some(format!(
                        "该通路不提供此量：通路模式 `{}` 无法解析（{reason}）",
                        observable.path
                    )),
                };
                push_unique(&mut items, &mut seen, item);
            }
            Resolution::Unmatched => {
                let item = PlanItem {
                    quantity: observable.quantity.clone(),
                    path: observable.path.clone(),
                    pathway_id: None,
                    variable: None,
                    condition: None,
                    invocation: None,
                    extensions: Default::default(),
                    computes: observable.computes.clone(),
                    unit: observable.unit.clone(),
                    axis: observable.axis.clone(),
                    estimator: observable.estimator.clone(),
                    scope: observable.scope.clone(),
                    depends_on: observable.depends_on.clone(),
                    status: PlanStatus::Missing,
                    reason: Some(format!(
                        "该通路不提供此量：声明里没有与 `{}` 匹配的通路",
                        observable.path
                    )),
                };
                push_unique(&mut items, &mut seen, item);
            }
            Resolution::Matched(pathways) => {
                for pathway in pathways {
                    let (status, reason) = availability(pathway);
                    let item = PlanItem {
                        quantity: observable.quantity.clone(),
                        path: observable.path.clone(),
                        pathway_id: Some(pathway.id.clone()),
                        variable: None,
                        condition: None,
                        invocation: None,
                        extensions: Default::default(),
                        computes: observable.computes.clone(),
                        unit: observable.unit.clone(),
                        axis: observable.axis.clone(),
                        estimator: observable.estimator.clone(),
                        scope: observable.scope.clone(),
                        depends_on: observable.depends_on.clone(),
                        status,
                        reason,
                    };
                    push_unique(&mut items, &mut seen, item);
                }
            }
        }
    }

    sort_by_dependency(declaration, &mut items);
    items
}

/// 去重：同一条计划项只留一份。
///
/// 去重的键是**计划项的身份**（量 × 通路 × 口径 × 轴），不是量名 ——
/// 同一个量出现在不同层是**两条**不同的计划项，那正是"穷尽"要的。
fn push_unique(items: &mut Vec<PlanItem>, seen: &mut BTreeSet<String>, item: PlanItem) {
    if seen.insert(item_key(&item)) {
        items.push(item);
    }
}

fn item_key(item: &PlanItem) -> String {
    format!(
        "{}\u{1f}{}\u{1f}{}\u{1f}{:?}\u{1f}{}\u{1f}{:?}\u{1f}{}",
        item.quantity,
        item.path,
        item.pathway_id.as_deref().unwrap_or(""),
        item.unit,
        item.estimator,
        item.scope,
        item.axis.join("\u{1e}")
    )
}

/// 这条通路能不能提供这个量。
///
/// 三种"取不到"，都必须**说出来**（SELFMEASURE §6.3）：
/// 声明了但模型没实现、查表通路没有表、状态通路没有状态。
fn availability(pathway: &InternalPathway) -> (PlanStatus, Option<String>) {
    if is_declared_only(&pathway.kind) {
        return (
            PlanStatus::Missing,
            Some(format!(
                "该通路不提供此量：通路 `{}` 的 kind=`{}`（声明了但模型未实现）",
                pathway.id, pathway.kind
            )),
        );
    }
    if pathway.kind == KIND_TABLE_LOOKUP && pathway.table_ref.is_none() {
        return (
            PlanStatus::Missing,
            Some(format!(
                "该通路不提供此量：table_lookup 通路 `{}` 没有 table_ref",
                pathway.id
            )),
        );
    }
    if pathway.kind == KIND_STATE_RECURRENCE && pathway.state.is_none() {
        return (
            PlanStatus::Missing,
            Some(format!(
                "该通路不提供此量：state_recurrence 通路 `{}` 没有 state",
                pathway.id
            )),
        );
    }
    (PlanStatus::Ready, None)
}

fn is_declared_only(kind: &str) -> bool {
    kind == KIND_DECLARED_ONLY || DECLARED_ONLY_ALIASES.contains(&kind)
}

// ---------------------------------------------------------------------------
// 通路模式
// ---------------------------------------------------------------------------

/// 通路模式的层选择。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerSelector {
    /// 所有层（`L` / `*` / `all`）。
    All,
    /// 单层（`L3` / `3`）。
    One(u64),
    /// 闭区间（`L2-L5`）。
    Range(u64, u64),
}

/// 一条通路模式：`role[:层选择]`。
#[derive(Debug, Clone, PartialEq, Eq)]
struct PathPattern {
    /// 角色（如 `attention-like`）。
    role: String,
    /// 层选择。
    layer: LayerSelector,
}

impl PathPattern {
    fn matches(&self, pathway: &InternalPathway) -> bool {
        if pathway.role != self.role {
            return false;
        }
        match self.layer {
            LayerSelector::All => true,
            LayerSelector::One(layer) => pathway.layer() == Some(layer),
            LayerSelector::Range(lo, hi) => pathway
                .layer()
                .map(|layer| layer >= lo && layer <= hi)
                .unwrap_or(false),
        }
    }
}

/// 模式解析的结果。
enum Resolution<'a> {
    /// 解析出来了，匹配到这些通路。
    Matched(Vec<&'a InternalPathway>),
    /// 模式写坏了。
    Invalid(String),
    /// 模式合法，但一条通路都没匹配上。
    Unmatched,
}

/// 解析通路模式。
///
/// 写法：`<role>[:<层选择>]`，层选择可以是 `L`（所有层）、`L3`（第 3 层）、
/// `L2-L5`（闭区间）。缺省就是所有层 —— 声明里最常见的写法是
/// 「这个角色在每一层都算得出这个量」。
fn parse_path_pattern(pattern: &str) -> std::result::Result<PathPattern, String> {
    let trimmed = pattern.trim();
    if trimmed.is_empty() {
        return Err("通路模式为空".to_string());
    }
    let (role, selector) = match trimmed.split_once(':') {
        Some((role, selector)) => (role.trim(), selector.trim()),
        None => (trimmed, "L"),
    };
    if role.is_empty() {
        return Err("通路模式缺少角色".to_string());
    }
    Ok(PathPattern {
        role: role.to_string(),
        layer: parse_layer_selector(selector)?,
    })
}

fn parse_layer_selector(selector: &str) -> std::result::Result<LayerSelector, String> {
    if selector.is_empty()
        || selector == "L"
        || selector == "*"
        || selector.eq_ignore_ascii_case("all")
    {
        return Ok(LayerSelector::All);
    }
    let body = selector.strip_prefix('L').unwrap_or(selector);
    match body.split_once('-') {
        Some((low, high)) => {
            let low = low
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("层号不是数字：`{low}`"))?;
            let high = high
                .trim()
                .strip_prefix('L')
                .unwrap_or(high.trim())
                .parse::<u64>()
                .map_err(|_| format!("层号不是数字：`{high}`"))?;
            if low > high {
                return Err(format!("层区间反了：`{low}-{high}`"));
            }
            Ok(LayerSelector::Range(low, high))
        }
        None => {
            let layer = body
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("层号不是数字：`{body}`"))?;
            Ok(LayerSelector::One(layer))
        }
    }
}

/// 把通路模式解析成具体通路。
fn resolve_path<'a>(declaration: &'a DeclarationV3, pattern: &str) -> Resolution<'a> {
    let trimmed = pattern.trim();
    if trimmed.is_empty() {
        return Resolution::Invalid("通路模式为空".to_string());
    }
    // 先按 id 精确匹配：声明里写了具体通路 id 时，不该被当成角色模式去解析。
    if let Some(pathway) = declaration.pathways.iter().find(|p| p.id == trimmed) {
        return Resolution::Matched(vec![pathway]);
    }
    match parse_path_pattern(trimmed) {
        Ok(parsed) => {
            let matched: Vec<&InternalPathway> = declaration
                .pathways
                .iter()
                .filter(|pathway| parsed.matches(pathway))
                .collect();
            if matched.is_empty() {
                Resolution::Unmatched
            } else {
                Resolution::Matched(matched)
            }
        }
        Err(reason) => Resolution::Invalid(reason),
    }
}

// ---------------------------------------------------------------------------
// 依赖排序
// ---------------------------------------------------------------------------

/// 依赖层级求解器：前置量比自己低一层。
struct LevelResolver {
    deps: BTreeMap<String, Vec<String>>,
    memo: BTreeMap<String, usize>,
    stack: Vec<String>,
}

impl LevelResolver {
    fn new(declaration: &DeclarationV3) -> Self {
        let mut deps: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for observable in &declaration.observables {
            let entry = deps.entry(observable.quantity.clone()).or_default();
            for dependency in &observable.depends_on {
                if !entry.contains(dependency) {
                    entry.push(dependency.clone());
                }
            }
        }
        Self {
            deps,
            memo: BTreeMap::new(),
            stack: Vec::new(),
        }
    }

    /// 量的依赖层级。`Err` 是依赖环上的量序列。
    fn level_of(&mut self, quantity: &str) -> std::result::Result<usize, Vec<String>> {
        if let Some(level) = self.memo.get(quantity).copied() {
            return Ok(level);
        }
        if let Some(position) = self.stack.iter().position(|q| q.as_str() == quantity) {
            let mut cycle = self.stack[position..].to_vec();
            cycle.push(quantity.to_string());
            return Err(cycle);
        }
        self.stack.push(quantity.to_string());
        let deps = self.deps.get(quantity).cloned().unwrap_or_default();
        let mut level = 0usize;
        for dependency in deps {
            // 前置量自己不在声明里 ⇒ 不参与排序（严格版会另外报错）。
            if !self.deps.contains_key(&dependency) {
                continue;
            }
            let dependency_level = self.level_of(&dependency)?;
            level = level.max(dependency_level + 1);
        }
        self.stack.pop();
        self.memo.insert(quantity.to_string(), level);
        Ok(level)
    }
}

/// 按依赖排序：前置量先算。同层按量名 / 模式 / 通路 id 排，保证结果稳定。
fn sort_by_dependency(declaration: &DeclarationV3, items: &mut [PlanItem]) {
    let mut resolver = LevelResolver::new(declaration);
    let mut levels: BTreeMap<String, usize> = BTreeMap::new();
    for item in items.iter() {
        // 依赖成环时这一层排不出来：退化到 0，严格版会把环报成错误。
        let level = resolver.level_of(&item.quantity).unwrap_or(0);
        levels.entry(item.quantity.clone()).or_insert(level);
    }
    items.sort_by(|a, b| {
        let level_a = levels.get(&a.quantity).copied().unwrap_or(0);
        let level_b = levels.get(&b.quantity).copied().unwrap_or(0);
        level_a
            .cmp(&level_b)
            .then_with(|| a.quantity.cmp(&b.quantity))
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.pathway_id.cmp(&b.pathway_id))
    });
}

// ---------------------------------------------------------------------------
// 预算切分
// ---------------------------------------------------------------------------

fn apply_budget(items: Vec<PlanItem>, budget: &PlanBudget) -> PlanReport {
    let mut per_quantity: BTreeMap<String, usize> = BTreeMap::new();
    let mut kept: Vec<PlanItem> = Vec::new();
    let mut dropped: Vec<PlanItem> = Vec::new();
    let mut n_ready = 0usize;

    for item in items {
        if item.status == PlanStatus::Missing {
            // 缺失项不占预算：它跑不了也花不了算力，但必须留在计划里可见。
            kept.push(item);
            continue;
        }
        let count = per_quantity.get(&item.quantity).copied().unwrap_or(0);
        let over_cap = budget
            .max_per_quantity
            .map(|cap| count >= cap)
            .unwrap_or(false);
        if over_cap {
            dropped.push(item);
            continue;
        }
        per_quantity.insert(item.quantity.clone(), count + 1);
        if budget.max_items.map(|max| n_ready >= max).unwrap_or(false) {
            dropped.push(item);
            continue;
        }
        n_ready += 1;
        kept.push(item);
    }

    let n_missing = kept.iter().filter(|item| item.is_missing()).count();
    PlanReport {
        items: kept,
        dropped,
        n_ready,
        n_missing,
    }
}
