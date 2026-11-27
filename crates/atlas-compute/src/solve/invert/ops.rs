//! 区间正向规则与解析反演：**从 IR 表达式 AST 推导**，绝不逐算子名。
//!
//! 这是设计 §2.2 的落点。过去这里按 `"atlas.add" | "atlas.sub" | …` 分支；现在只有
//! 一条通道：把算子声明（或它引用的公式体）读成一个 [`Call`]，然后
//!
//! * 正向：[`atlas_formula::interval::eval`] 沿 AST 逐节点组合出像（保守外扩，1-ulp）；
//! * 反演：[`atlas_formula::interval::solve_var`] 沿 AST 把目标区间推回某个形参——
//!   单变量仿射与 `c * x`、`x / c` 这类可分离形态在这一条是**精确**的；
//! * 变长折叠（声明带 `@fold=`）：把目标沿折叠链一层层穿回去，每层用的还是同一条
//!   二元公式体的反演，不再另写一份加法/减法表；
//! * 单调但非仿射：[`contract_monotone`] 用 bisection 做**可靠收缩**（见其文档）；
//! * 判定不成立（既不可分离，也判不出单调）：**不产出计划**，输入保持原区间，调用方
//!   如实记 `region` / `undetermined`——判定失败返回原问题，不猜。
//!
//! 口径参数（`node.params` 里的 `a` / `b` / `floor` …）按名绑进同一个环境，与求值端
//! 共用 [`crate::op_meta::binding_plan`] 那一份绑定计划；常量源（声明 `@source=`）的
//! 区间就是那个字面量本身。

use std::collections::BTreeMap;

use atlas_backend::BackendStatus;
use atlas_formula::{ad, interval, Expr, Library};
use serde_json::Value as Json;

use crate::contract::{ComputationNode, NodeArg};
use crate::evaluate::Failure;
use crate::solve::interval::Interval;

/// 单调性判定的采样点数：操作数区间的端点 + 内点（固定网格，保守判定）。
const MONOTONICITY_SAMPLES: usize = 5;
/// bisection 深度上限：每次迭代把一条边界推进一半，`2^-48` 已小于 f64 相邻可表示数
/// 的相对间距（尾数 52 位），再深只剩浮点抖动。因此循环必然终止，且不假装比浮点更精确。
const MAX_BISECTION: usize = 48;

/// 一次区间调用需要的东西：AST、与节点操作数同序的变量名、来自 params 的字面量。
pub(super) struct Call {
    /// 要推导的表达式：公式体（折叠算子是那条二元公式的体）。
    body: Expr,
    /// 与 `node.args` 同序的变量名；非折叠算子就是形参名，折叠算子用合成名 `$argk`。
    names: Vec<String>,
    /// 由 `node.params` 提供的形参（名 → 值），绑成点区间。
    literals: Vec<(String, f64)>,
    /// 折叠算子：那条二元公式的两个形参名（左、右）。
    fold: Option<(String, String)>,
}

impl Call {
    fn is_fold(&self) -> bool {
        self.fold.is_some()
    }
}

/// 这个 op 有没有**从 IR 推导**的区间语义：有公式体（含折叠）就算有。
///
/// 结构内核（读语料、读对象、数形状）没有公式体，返回 `Err`：调用方走点求值路径，
/// 或如实记 `needs_backend`，不假装知道它的区间。
pub(super) fn call(node: &ComputationNode, library: &Library) -> Result<Call, Failure> {
    let error = |reason: String| Failure {
        status: BackendStatus::Error,
        reason,
    };
    let decl = library.op_decl(&node.op).ok_or_else(|| Failure {
        status: BackendStatus::NeedsBackend,
        reason: format!(
            "Atlas 内部求值器没有实现 op `{}`；区间求解不能反演未知语义",
            node.op
        ),
    })?;
    let Some(formula_name) = decl.formula.as_deref() else {
        return Err(Failure {
            status: BackendStatus::NeedsBackend,
            reason: format!(
                "op `{}` 是结构读数（声明里没有公式体）；它的区间来自产物本身，\
                 只能在收成点后由内建求值器读出",
                node.op
            ),
        });
    };
    let compiled = library
        .get(formula_name)
        .ok_or_else(|| error(format!("公式 `{formula_name}` 在编译后消失")))?;
    let params: Vec<String> = compiled
        .formula
        .params
        .iter()
        .map(|param| param.name.clone())
        .collect();
    let literals = literal_parameters(node, &params, library);
    if decl.fold_formula.is_some() {
        if params.len() != 2 {
            return Err(error(format!(
                "算子 `{}` 声明了折叠，但它引用的公式 `{formula_name}` 有 {} 个形参\
                 （折叠要求二元）",
                node.op,
                params.len()
            )));
        }
        return Ok(Call {
            body: compiled.formula.body.clone(),
            names: (0..node.args.len())
                .map(|index| format!("$arg{index}"))
                .collect(),
            literals,
            fold: Some((params[0].clone(), params[1].clone())),
        });
    }
    // 每个形参要么由操作数按位填上，要么由 `node.params` 按名绑成口径常量。
    // 之前这里要求「操作数个数 == 形参个数」，于是 `atlas.affine`（x, a, b）这种
    // 一个操作数 + 两个口径参数的公式在求解路径上直接被判不成立——求值路径能算、
    // 反演路径算不了，是同一条规则的第二个来源。
    let literal_names: Vec<&str> = literals.iter().map(|(name, _)| name.as_str()).collect();
    let expected = params.iter().filter(|name| !literal_names.contains(&name.as_str())).count();
    if node.args.len() != expected {
        return Err(error(format!(
            "节点 `{}` 给了 {} 个操作数，公式 `{formula_name}` 的签名里有 {} 个形参需要操作数             （其余 {} 个已由 params 按名绑定）",
            node.id,
            node.args.len(),
            expected,
            literal_names.len()
        )));
    }
    Ok(Call {
        body: compiled.formula.body.clone(),
        names: params
            .iter()
            .filter(|name| !literal_names.contains(&name.as_str()))
            .cloned()
            .collect(),
        literals,
        fold: None,
    })
}

/// 形参多于操作数时按名从 `node.params` 取值，绑成点区间（口径参数进 IR）。
///
/// 取不到、或取到的不是标量数（数组口径、字符串）就不绑：秩标量区间说不清它，
/// 交给点求值路径，不猜。
fn literal_parameters(node: &ComputationNode, params: &[String], library: &Library) -> Vec<(String, f64)> {
    if node.args.len() >= params.len() {
        return Vec::new();
    }
    let plan = crate::op_meta::binding_plan(
        &params.iter().map(String::as_str).collect::<Vec<_>>(),
        node.args.len(),
    );
    let mut out = Vec::new();
    for slot in plan {
        let crate::op_meta::Slot::Param(name) = slot else { continue };
        let Some(raw) = node.params.get(name.as_str()) else {
            continue;
        };
        let Some(value) = scalar_number(raw) else {
            continue;
        };
        out.push((name, value));
    }
    let _ = library;
    out
}

/// 标量数字（区间引擎只在秩标量上推导；数组不是这一个区间能说清的）。
fn scalar_number(value: &Json) -> Option<f64> {
    value.as_f64().filter(|item| item.is_finite())
}

/// 常量源（声明 `@source=`）的区间：那个字面量本身；不是常量源返回 `None`。
pub(super) fn literal_interval(node: &ComputationNode, library: &Library) -> Option<Interval> {
    let name = library.op_decl(&node.op)?.source_param.clone()?;
    scalar_number(node.params.get(name.as_str())?).map(Interval::point)
}

/// 环境：操作数区间 + 口径字面量（点）。`skip` 指出要把哪一条边留空（反演时用）。
fn environment<'a>(
    call: &'a Call,
    operands: &[Option<Interval>],
    skip: Option<usize>,
) -> Option<BTreeMap<&'a str, Interval>> {
    let mut env: BTreeMap<&'a str, Interval> = BTreeMap::new();
    for (index, (name, value)) in call.names.iter().zip(operands).enumerate() {
        if Some(index) == skip {
            continue;
        }
        let Some(item) = value else { return None };
        env.insert(name.as_str(), *item);
    }
    for (name, value) in &call.literals {
        env.entry(name.as_str()).or_insert(Interval::point(*value));
    }
    Some(env)
}

/// 正向：操作数区间 → 输出区间（逐 AST 节点组合，不逐公式名）。
pub(super) fn forward_interval(
    node: &ComputationNode,
    call: &Call,
    operands: &[Interval],
    library: &Library,
) -> Result<Interval, Failure> {
    let failure = |gap: interval::NotAnalyzable| Failure {
        status: BackendStatus::NeedsBackend,
        reason: format!("节点 `{}` 的区间传播：{}", node.id, gap.reason()),
    };
    if !call.is_fold() {
        let owned: Vec<Option<Interval>> = operands.iter().copied().map(Some).collect();
        let env = environment(call, &owned, None).expect("操作数区间由调用点给全");
        return interval::eval(&call.body, &env, library).map_err(failure);
    }
    // 折叠：同一条二元公式体从左到右折过去（`atlas.add` 的变长加法因此不是 Rust 算式）。
    let Some((left, right)) = &call.fold else {
        return Err(failure(interval::NotAnalyzable::Unsupported(
            "折叠算子缺少二元形参名".to_string(),
        )));
    };
    let mut current: Option<Interval> = None;
    for operand in operands {
        current = Some(match current {
            None => *operand,
            Some(acc) => {
                let mut env: BTreeMap<&str, Interval> = BTreeMap::new();
                env.insert(left.as_str(), acc);
                env.insert(right.as_str(), *operand);
                interval::eval(&call.body, &env, library).map_err(failure)?
            }
        });
    }
    current.ok_or_else(|| Failure {
        status: BackendStatus::Error,
        reason: format!("节点 `{}` 的折叠没有操作数可折", node.id),
    })
}

/// 一个节点的解析反演计划：`(操作数下标, 反推出的操作数区间)`。
pub(super) fn inverse_plans(
    node: &ComputationNode,
    output: Interval,
    call: &Call,
    mut operand: impl FnMut(&NodeArg) -> Option<Interval>,
    library: &Library,
) -> Vec<(usize, Interval)> {
    let mut known: Vec<Option<Interval>> = Vec::with_capacity(node.args.len());
    for arg in &node.args {
        known.push(operand(arg));
    }
    if call.is_fold() {
        return fold_plans(call, output, &known, library);
    }
    let mut plans = Vec::new();
    for index in 0..known.len() {
        let Some(name) = call.names.get(index) else { continue };
        // 其余操作数（含来自 params 的口径字面量）保持它们的区间；有一条不知道就不收缩。
        let Some(env) = environment(call, &known, Some(index)) else {
            continue;
        };
        let plan = interval::solve_var(&call.body, name, output, &env, library)
            .or_else(|| contract_monotone(&call.body, name, output, &env, library, known[index]));
        let Some(derived) = plan else { continue };
        let derived = match known[index] {
            Some(current) => {
                let narrowed = current.intersect(&derived);
                (narrowed != current).then_some(narrowed)
            }
            None => Some(derived),
        };
        if let Some(narrowed) = derived {
            plans.push((index, narrowed));
        }
    }
    plans
}

/// 变长折叠的反演：把目标沿折叠链一层层穿回去，每层都用同一条二元公式体。
///
/// 第 `k` 层是 `acc_k = f(acc_{k-1}, a_k)`：要 `acc_k ∈ required` 时
/// `a_k` 的可行区间 = 「左侧钉成 `acc_{k-1}` 后解右侧」，而传给下一层的 `acc_{k-1}`
/// 的要求 = 「右侧钉成 `a_k` 后解左侧」。任何一层穿不下去（既不可分离也判不出单调）
/// 就**停在那里**：更靠前的边保持原区间，不猜。
fn fold_plans(
    call: &Call,
    output: Interval,
    known: &[Option<Interval>],
    library: &Library,
) -> Vec<(usize, Interval)> {
    let Some((left, right)) = &call.fold else {
        return Vec::new();
    };
    if known.is_empty() || known.iter().any(Option::is_none) {
        // 有一条边的区间还不知道：中间累加值算不出来，整条链不收缩。
        return Vec::new();
    }
    let edges: Vec<Interval> = known.iter().map(|item| item.expect("上面已核对过")).collect();
    if edges.len() == 1 {
        // `add(x) = x`：结果要求直接落到这条边上。
        return vec![(0, edges[0].intersect(&output))];
    }
    // 前向中间值：acc[k] = f(acc[k-1], a_k)。
    let mut acc: Vec<Interval> = vec![edges[0]];
    for edge in &edges[1..] {
        let mut env: BTreeMap<&str, Interval> = BTreeMap::new();
        env.insert(left.as_str(), *acc.last().expect("至少有一个累加值"));
        env.insert(right.as_str(), *edge);
        let Ok(joined) = interval::eval(&call.body, &env, library) else {
            return Vec::new();
        };
        acc.push(joined);
    }
    let mut plans = Vec::new();
    let mut required = output;
    let mut threaded = true;
    for index in (1..acc.len()).rev() {
        let mut env: BTreeMap<&str, Interval> = BTreeMap::new();
        env.insert(left.as_str(), acc[index - 1]);
        if let Some(derived) = interval::solve_var(&call.body, right, required, &env, library) {
            let narrowed = edges[index].intersect(&derived);
            if narrowed != edges[index] {
                plans.push((index, narrowed));
            }
        }
        let mut env: BTreeMap<&str, Interval> = BTreeMap::new();
        env.insert(right.as_str(), edges[index]);
        match interval::solve_var(&call.body, left, required, &env, library) {
            Some(next) => required = next,
            None => {
                threaded = false;
                break;
            }
        }
    }
    if threaded {
        let narrowed = edges[0].intersect(&required);
        if narrowed != edges[0] {
            plans.push((0, narrowed));
        }
    }
    plans.sort_by_key(|(index, _)| *index);
    plans
}

/// 单调但非仿射的可靠收缩：bisection + `interval::eval`。
///
/// **为什么可靠**：每次只丢掉「这一半的像与目标区间不相交」的一半，而像由
/// `interval::eval` 给出——它把其余操作数的区间一并算进去，因此是真实值域的**上界**；
/// 上界都不与目标相交 ⇒ 这一半里确实没有解。丢一半只会让候选变窄，剩下的永远是解集
/// 的超集（sound）；bisection 只能逼近边界，所以不完备（incomplete）。
/// 收缩后向外放宽 1 ulp（[`Interval::widened`]），不把边界舍成恰好等于目标端点的假精确。
///
/// **单调判定干什么用**：不单调时解集可能是**不连通**的，一条区间只能给出它的 hull
/// （仍可靠，却含进非解）。设计的判据是「先做单调/仿射判定，判定失败返回原问题与
/// `undetermined`，不猜」，所以这里只在 [`derivative_is_monotone`] 成立时收缩，
/// 否则返回 `None`（不产出计划）。
fn contract_monotone(
    body: &Expr,
    name: &str,
    target: Interval,
    env: &BTreeMap<&str, Interval>,
    library: &Library,
    current: Option<Interval>,
) -> Option<Interval> {
    let operand = current?;
    if !operand.is_bounded() || operand.is_point() || target.is_empty() {
        return None;
    }
    if !derivative_is_monotone(body, name, operand, env, library) {
        return None;
    }
    let mut low = operand.low;
    let mut high = operand.high;
    for _ in 0..MAX_BISECTION {
        let middle = low + (high - low) / 2.0;
        // 浮点已经把区间压到相邻可表示数：再切就是抖动，停。
        if !(low < middle && middle < high) {
            break;
        }
        // 左半的像整体够不到目标下界 ⇒ 左半没有解，把下界推进到 middle。
        if let Some(image) = image_of(body, name, Interval::new(low, middle), env, library) {
            if image.high < target.low {
                low = middle;
                continue;
            }
        }
        // 右半的像整体在目标上界之上 ⇒ 右半没有解，把上界推进到 middle。
        if let Some(image) = image_of(body, name, Interval::new(middle, high), env, library) {
            if image.low > target.high {
                high = middle;
                continue;
            }
        }
        // 两半都可能含解：再切也只能给出更宽的 hull，就此停住（不完备，但可靠）。
        break;
    }
    let derived = Interval::new(low, high).widened();
    (derived != operand).then_some(derived)
}

/// 该形参在候选子区间上的像（其余形参保持它们的区间）；推不出来返回 `None`。
fn image_of(
    body: &Expr,
    name: &str,
    probe: Interval,
    env: &BTreeMap<&str, Interval>,
    library: &Library,
) -> Option<Interval> {
    let mut inner = env.clone();
    inner.insert(name, probe);
    interval::eval(body, &inner, library).ok()
}

/// 导数在候选区间上是否**保持定号**（保守判定：固定网格采样，其余操作数取端点组合）。
///
/// 取不出导数（[`ad::partial`] 说 `NotAnalyzable`，例如数组核）、或采样里出现 0
/// 都判成不单调：判不出来就不收缩，绝不靠「大概是单调的」往下算。
fn derivative_is_monotone(
    body: &Expr,
    name: &str,
    operand: Interval,
    env: &BTreeMap<&str, Interval>,
    library: &Library,
) -> bool {
    let others: Vec<(&str, [f64; 2])> = env
        .iter()
        .map(|(key, value)| (*key, [value.low, value.high]))
        .filter(|entry| entry.0 != name)
        .collect();
    let mut increasing = true;
    let mut decreasing = true;
    for step in 0..MONOTONICITY_SAMPLES {
        let fraction = step as f64 / (MONOTONICITY_SAMPLES as f64 - 1.0);
        let point = operand.low + (operand.high - operand.low) * fraction;
        for corners in corners(&others) {
            let mut bindings: BTreeMap<&str, ad::Dual> = BTreeMap::new();
            for ((key, endpoints), chosen) in others.iter().zip(&corners) {
                bindings.insert(key, ad::Dual::constant(endpoints[*chosen]));
            }
            match ad::partial(body, name, point, &bindings, library) {
                Ok(value) if value > 0.0 => decreasing = false,
                Ok(value) if value < 0.0 => increasing = false,
                // 驻点或取不出导数：既不能说升也不能说降——保守地判成不单调。
                _ => return false,
            }
        }
    }
    increasing || decreasing
}

/// 其余操作数端点下标的组合（0 = 下界，1 = 上界）。
///
/// 两个以内枚举全部角点；更多时只取「全下界」「全上界」两角——代价有界，
/// 而且保守方向是「判不出单调 ⇒ 不收缩」，不会把不安全的收缩蒙混过去。
fn corners(others: &[(&str, [f64; 2])]) -> Vec<Vec<usize>> {
    let count = others.len();
    if count == 0 {
        return vec![Vec::new()];
    }
    if count <= 2 {
        return (0..(1usize << count))
            .map(|mask| (0..count).map(|axis| (mask >> axis) & 1).collect())
            .collect();
    }
    vec![vec![0usize; count], vec![1usize; count]]
}
