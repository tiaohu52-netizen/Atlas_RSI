//! 公式发现：RSI 从原语组合**合成新公式**，对种植真值验证，sealed 泛化后注册。
//!
//! 宗旨（2026-11-16）：Atlas 要具备「一定意义的统计学或数学公式发现能力」。
//! 与 `enable_program`（启用库里已有公式）不同，这里**提出库里没有的新公式体**：
//!
//! 1. 靶子是 [`DISCOVERY_KINDS`]（谱隙 `spectral_gap`）——现有「矩阵→标量 /
//!    矩阵→向量→标量」程序空间算不出的量（`baseline_program_solved` 实测为证）。
//!    注：`trace` 看似也是靶子，但它已能被现有算子链（`eigvalsh`+`sum`）算出、
//!    `baseline_program_solved` 不为零，故**不在** [`DISCOVERY_KINDS`] 内；
//!    「靶子在程序空间之外」不是运气：靶子族在**种植时**就实测这条不变量。种植谱
//!    中心落在格点 `scale × (1 + 2b + 0.25 r)` 上，某些格点组合会让靶子真值**恰好**
//!    等于某个程序空间可算的量（极化度 `|mean − median|` 在 `r2 + r3 == 4 r1` 时
//!    正好等于 `median(列均值) = median(谱) / d`——那是格点恒等式，不是随机巧合），
//!    所以真值被程序空间解出就按格点穷举换一组中心重种（见 `tasks::plant_target`）；
//! 2. 候选公式体从原语（`eigvalsh` / `max` / `min` / `sum` / `mean` / `abs` …）**系统枚举**，
//!    不是手写答案；每条经 `Library::from_sources` 在定义期做语法 / 秩 / 量纲检查，非法即拒；
//! 3. 合法候选在公开 dev 上对种植真值求值，解出题的再上 sealed（ held-out 张量）验证泛化；
//! 4. 统计判据：sealed 解出率的 Wilson 95% 下界 > 0（零模型 = 随机公式解不出任何题），
//!    发现必须超零模型带。公式是闭式、在未见张量上求值，解出 sealed 即泛化，不是背答案。
//! 5. 接纳按**种类全解**：dev / sealed 任务族把 [`DISCOVERY_KINDS`] 循环混合，一条公式
//!    不可能同时解出几种不同的种植真值，所以不能要求它解出混合族的全部 sealed 题。
//!    对每个种类 k，取 `kind == k` 的子集：只有解出 `sealed_k` 的**全部**题、且在
//!    `dev_k` 上至少解出一题，k 才计入该公式的 `solves_kinds`。混合族里的逐种类全解与
//!    原来单一族的全解等价于同一强度（少数题上的巧合过不了该种类的全解），同时允许
//!    不同种类各自被接纳；`solves_kinds` 为空仍不接纳。
//!
//! 报告内嵌请求，`discovery_violations` 重跑整条发现并逐字段比对。

use std::collections::BTreeSet;

use atlas_formula::{Library, Rank, Value};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::{RsiError, RsiSplitSizes};
use crate::rsi::tasks::{
    atlas_programs, close, generate_family_kinds, program_solves, wilson_interval, RsiTask,
    RsiTaskFamily, DISCOVERY_KINDS,
};

/// 发现报告契约 id。
pub const SCHEMA_RSI_DISCOVERY: &str = "atlas.rsi_discovery/1";
/// Typed port for the existing RsiDiscoveryRequest payload.
pub const SCHEMA_RSI_DISCOVERY_REQUEST: &str = "atlas.rsi_discovery_request/1";

/// 一次公式发现的请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiDiscoveryRequest {
    /// 捕获种子。
    pub seed: u64,
    /// 难度旋钮。
    pub difficulty: u32,
    /// dev / sealed 三等分规模（train 面发现不用，置同值保持捕获形状）。
    pub split: RsiSplitSizes,
}

/// 一条发现的新公式（库里没有、在 held-out 上泛化、超零模型带）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DiscoveredFormula {
    /// 公式名。
    pub name: String,
    /// 完整公式源（可注册回公式库）。
    pub source: String,
    /// 公式体摘要。
    pub body_digest: String,
    /// dev 全族解出题数（按单条任务计数）。
    pub dev_solved: usize,
    /// dev 全族总题数。
    pub dev_total: usize,
    /// sealed 全族解出题数（按单条任务计数）。
    pub sealed_solved: usize,
    /// sealed 全族总题数。
    pub sealed_total: usize,
    /// sealed 全族解出率 Wilson 95% 下界（分母是全族 sealed 题数）。
    pub wilson_low: f64,
    /// sealed 全族解出率 Wilson 95% 上界（分母是全族 sealed 题数）。
    pub wilson_high: f64,
    /// 按**种类全解**计入的任务种类（排序）：该种类的 sealed 子集全部解出，且该种类
    /// 的 dev 子集至少解出一题。混合族里逐种类判定既避免少数题上的巧合，也避免把
    /// 不同种植真值混成一条不可实现的"全族全解"要求。
    pub solves_kinds: Vec<String>,
}

/// 一份可复算的公式发现报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiDiscovery {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: RsiDiscoveryRequest,
    /// 枚举的候选数。
    pub candidates_enumerated: usize,
    /// 通过定义期检查的候选数。
    pub candidates_compiled: usize,
    /// 定义期被拒的候选数。
    pub candidates_rejected: usize,
    /// 现有程序空间在发现靶子上解出的题数（ novelty 基线，应为 0）。
    pub baseline_program_solved: usize,
    /// 发现的新公式（泛化 + 超零模型）。
    pub discovered: Vec<DiscoveredFormula>,
    /// 发现摘要。
    pub discovery_digest: String,
}

/// 编译探针：能编译就算该原语具备探针声明的秩变换（分类器是公式编译器本身）。
fn probe_compiles(source: &str) -> bool {
    Library::from_sources(&[source]).is_ok()
}

/// 发现回路的编译包装：`u[,] -> u`，与 [`run_discovery`] 编出的候选端点同形。
fn candidate_source(body: &str) -> String {
    format!("formula __probe_candidate<u>(x: u[,]) -> u = {body}")
}

/// 候选体在发现回路的编译上下文里是否成立（语法 / 秩 / 量纲一次判完）。
fn candidate_compiles(body: &str) -> bool {
    probe_compiles(&candidate_source(body))
}

/// 从开放目录派生的一元算子词汇，按秩变换分档。
///
/// 名字只来自两处数据，Rust 侧不维护算子表：
/// * 公式库里**有公式体**的算子声明（`OpDecl::formula`）：表达式按公式名调用，所以
///   取公式名。`declare`-only 结构算子（`atlas.length` / `corpus.line_count` 这类带
///   点号、没有公式体的 `@op` id）不是表达式标识符，绝不写进候选体。
/// * 内核原语 [`atlas_formula::builtin_primitives`]：用编译探针按秩变换分类，
///   分类器是公式编译器本身。
#[derive(Debug, Default)]
struct Vocabulary {
    /// 秩 2 → 秩 1：谱 / 特征投影前段。
    stages: Vec<String>,
    /// 秩 1 → 秩 0：归约。
    reductions: Vec<String>,
    /// 秩 2 → 秩 2：逐元素段。
    elementwise: Vec<String>,
}

/// 读取 [`Vocabulary`]：三个集合都去重并排序，同一目录得到同一顺序。
fn expression_vocabulary() -> Vocabulary {
    let library = atlas_formula::library();
    let mut stages = BTreeSet::new();
    let mut reductions = BTreeSet::new();
    let mut elementwise = BTreeSet::new();
    for decl in library.ops() {
        if decl.arity != 1 {
            continue;
        }
        // 表达式调用按**公式名**解析；没有公式体的声明只在图里成立，写进表达式就是
        // 语法错误（带点号的名字）或未定义调用。它们不是「可调用词汇」。
        let Some(formula) = decl.formula.as_deref() else {
            continue;
        };
        let Some(param) = decl.signature.params.first() else {
            continue;
        };
        let slot = match (param.rank, decl.signature.ret.rank) {
            (Rank::Matrix, Rank::Vector) => &mut stages,
            (Rank::Vector, Rank::Scalar) => &mut reductions,
            (Rank::Matrix, Rank::Matrix) => &mut elementwise,
            _ => continue,
        };
        slot.insert(formula.to_string());
    }
    // 内核数学原语（eigvalsh / sum / median / norm_rows …）不在 `ops()` 的声明记录里，
    // 用**编译探针**分类：能编译成哪种秩变换就归入哪一档——分类器是公式编译器本身，
    // 这里不维护第二张秩表（`builtin_primitives` 是引擎内核集合的公开投影）。
    for name in atlas_formula::builtin_primitives() {
        let name = *name;
        if probe_compiles(&format!(
            "formula __probe_stage<u>(x: u[,]) -> u[] = {name}(x)"
        )) {
            stages.insert(name.to_string());
        }
        if probe_compiles(&format!(
            "formula __probe_reduce<u>(x: u[]) -> u = {name}(x)"
        )) {
            reductions.insert(name.to_string());
        }
        if probe_compiles(&format!(
            "formula __probe_element<u>(x: u[,]) -> u[,] = {name}(x)"
        )) {
            elementwise.insert(name.to_string());
        }
    }
    Vocabulary {
        stages: stages.into_iter().collect(),
        reductions: reductions.into_iter().collect(),
        elementwise: elementwise.into_iter().collect(),
    }
}

/// 系统枚举候选公式体（原语组合，不是手写答案）。
///
/// 首段算子与归约都从 [`expression_vocabulary`] 的开放目录派生：
/// 矩阵→向量（谱归约前段）、向量→标量（归约）、矩阵→矩阵（逐元素段）。
/// 公式库扩一条，候选空间自动多一条；这里只保留表达式语言自身的二元算子
/// `+ - * /`，没有第二张算子白名单。
///
/// 基线三类构件保持不变：`R(F(x))`、`R(E(x))`、`R1(F(x)) OP R2(F(x))`，外加两条
/// 语言级 Frobenius 形式 `sqrt(sum(x .* x))` / `sum(x .* x)`。
///
/// 扩展族的合成规则是**目录级编译探针选择**，不是按字典序截断：对目录里每一个
/// `(stage, reduction)` 组合都构造 `R(F(x))` 并试编译，编译器接受的项才进入扩展
/// 语法。这样公式名或内核名新增 / 删除时，扩展族随之伸缩；候选数有界且确定。
/// 扩展族包含：
/// * 单项幂：`t * t`、`pow(t, 2)`、`t * t * t`、`pow(t, 3)` 与 `abs(t)`；
/// * 交叉乘积与加法单项式：`l * r`、`l * l * r`、`l*l + r*r`、
///   `pow(l,2) + pow(r,2)`、`l*l + l*r + r*r`；
/// * 分段选择：`max(l, r)`、`min(l, r)`、`abs(l - r)`；
/// * 商式：见下方注释中的量纲分析。
///
/// 所有候选体都按严格升序去重输出，非法秩 / 量纲组合留给 `Library::from_sources`
/// 在定义期具名拒绝（发现回路据此统计 `candidates_rejected`）。
pub fn candidate_bodies() -> Vec<String> {
    let Vocabulary {
        stages,
        reductions,
        elementwise,
    } = expression_vocabulary();
    const OPS: [&str; 4] = ["-", "+", "/", "*"];
    let mut bodies: Vec<String> = Vec::new();
    // 基线形式：保持原样，只把词汇修正为「表达式里真正可调用的名字」。
    for stage in &stages {
        for reduction in &reductions {
            bodies.push(format!("{reduction}({stage}(x))"));
        }
    }
    for element in &elementwise {
        for reduction in &reductions {
            bodies.push(format!("{reduction}({element}(x))"));
        }
    }
    for stage in &stages {
        for left in &reductions {
            for right in &reductions {
                for op in OPS {
                    bodies.push(format!("{left}({stage}(x)) {op} {right}({stage}(x))"));
                }
            }
        }
    }
    bodies.push("sqrt(sum(x .* x))".into());
    bodies.push("sum(x .* x)".into());

    // 二元 `max` / `min` 的标量支持由编译器本身确认；不支持时退回绝对值差，
    // 分段族仍然成立。
    let scalar_selector = probe_compiles("formula __probe_pair_max<u>(x: u, y: u) -> u = max(x, y)")
        && probe_compiles("formula __probe_pair_min<u>(x: u, y: u) -> u = min(x, y)");

    // 扩展族：逐 stage 枚举**目录里全部**归约项，再用编译探针筛出可成立的项。
    // 这一步就是选择规则本身：没有 `take(N)`，也没有按名字长短或字典序截断。
    for stage in &stages {
        let mut terms: Vec<String> = Vec::new();
        for reduction in &reductions {
            let term = format!("{reduction}({stage}(x))");
            if candidate_compiles(&term) {
                terms.push(term);
            }
        }
        if terms.is_empty() {
            continue;
        }
        // 单项幂族：显式重复乘与 `pow(..., 字面量)` 各一份；三次项保证扩展族不只是
        // 基线 `R*R` 的复制品。`abs(t)` 是分段族的最短构件。
        for term in &terms {
            bodies.push(format!("{term} * {term}"));
            bodies.push(format!("abs({term})"));
            bodies.push(format!("pow({term}, 2)"));
            bodies.push(format!("{term} * {term} * {term}"));
            bodies.push(format!("pow({term}, 3)"));
        }
        // 交叉乘积、加法单项式、分段选择与商式：只做 i < j，左右交换交给 BTreeSet 去重。
        for left_index in 0..terms.len() {
            for right_index in (left_index + 1)..terms.len() {
                let left = &terms[left_index];
                let right = &terms[right_index];
                // 交叉乘积与三次交叉。
                bodies.push(format!("{left} * {right}"));
                bodies.push(format!("{left} * {left} * {right}"));
                // 真正的加法单项式（不是基线单乘积的重复）。
                bodies.push(format!("{left} * {left} + {right} * {right}"));
                bodies.push(format!("pow({left}, 2) + pow({right}, 2)"));
                bodies.push(format!(
                    "{left} * {left} + {left} * {right} + {right} * {right}"
                ));
                if scalar_selector {
                    bodies.push(format!("max({left}, {right})"));
                    bodies.push(format!("min({left}, {right})"));
                }
                bodies.push(format!("abs({left} - {right})"));
                // 商式的量纲事实（不假装零保护做到做不到的事）：
                // 1. `(l*r)/(|l|+|r|)`：分子量纲 u²、分母 u，结果仍为 u，是**尺度齐次**
                //    比值；l = r = 0 时分母为 0，语言里没有额外尺度参数把它抬离零。
                // 2. `(l*r)/(|l|+|r|+1.0)`：`1.0` 是量纲 1 的字面量，把 u 约束成无量纲，
                //    因此这是**无量纲 / count 兼容**的零保护商式，只对无量纲读数成立。
                // 3. `(l*r)/(|l|+|r|+sqrt(sum(x .* x)))`：用数据自身的 Frobenius 尺度
                //    补上分母的量纲 u；只有整张矩阵与两侧读数同时为 0 时它才为零。
                //    这是单参数签名下能表达的最强保护式——要「对任意量纲都非零」的
                //    分母，必须有与 l 同量纲的显式尺度参数，当前签名没有；因此不把
                //    `|l|+|r|` 说成非零，只保留上面这三档诚实的类型正确形式。
                bodies.push(format!(
                    "({left} * {right}) / (abs({left}) + abs({right}))"
                ));
                bodies.push(format!(
                    "({left} * {right}) / (abs({left}) + abs({right}) + 1.0)"
                ));
                bodies.push(format!(
                    "({left} * {right}) / (abs({left}) + abs({right}) + sqrt(sum(x .* x)))"
                ));
            }
        }
    }

    let mut seen = BTreeSet::new();
    bodies.retain(|body| seen.insert(body.clone()));
    bodies.sort_unstable();
    bodies
}

/// 发现捕获：dev / sealed 互不重叠的靶子任务族（种植真值）。
fn discovery_families(request: &RsiDiscoveryRequest) -> Result<(RsiTaskFamily, RsiTaskFamily), RsiError> {
    if request.split.dev == 0 || request.split.sealed == 0 {
        return Err(RsiError::Invalid("dev / sealed 都必须非空".into()));
    }
    let dev = generate_family_kinds(
        request.seed ^ 0x0B1C_2D3E_4F50_6172,
        request.difficulty,
        request.split.dev,
        &BTreeSet::new(),
        &DISCOVERY_KINDS,
    );
    let sealed = generate_family_kinds(
        request.seed ^ 0x1C2D_3E4F_5061_7283,
        request.difficulty,
        request.split.sealed,
        &dev.prompts(),
        &DISCOVERY_KINDS,
    );
    Ok((dev, sealed))
}

/// 一条任务是否被公式解出：求值得到有限标量且落在种植真值容差内。
fn task_solved(lib: &Library, name: &str, task: &RsiTask) -> bool {
    let value = Value::Matrix {
        rows: task.tensor.rows,
        cols: task.tensor.cols,
        data: task.tensor.data.clone(),
    };
    matches!(
        lib.eval(name, &[value]),
        Some(Ok(Value::Scalar(scalar))) if scalar.is_finite() && close(scalar, task.truth)
    )
}

/// 在任务族上数一条编译后的公式解出多少题（按单条任务计数），并记录解出的种类。
fn solve_count(lib: &Library, name: &str, tasks: &[RsiTask]) -> (usize, BTreeSet<String>) {
    let mut solved = 0usize;
    let mut kinds = BTreeSet::new();
    for task in tasks {
        if task_solved(lib, name, task) {
            solved += 1;
            kinds.insert(task.kind.clone());
        }
    }
    (solved, kinds)
}

/// 按种类全解判定：`sealed` 的同类子集必须全解，且 `dev` 的同类子集至少解出一题。
///
/// 混合族里没有一条公式能同时解出多种种植真值，所以接纳判据必须逐种类成立；
/// 逐种类的 sealed 全解保留了「不是少数题碰运气」的强度，dev 至少一题则排除只在
/// held-out 上巧合的公式。空子集不计入（没有证据就没有该种类的发现）。
fn solved_kinds(
    dev: &RsiTaskFamily,
    sealed: &RsiTaskFamily,
    lib: &Library,
    name: &str,
) -> Vec<String> {
    let mut kinds = BTreeSet::new();
    for kind in DISCOVERY_KINDS {
        let sealed_k: Vec<&RsiTask> = sealed
            .tasks
            .iter()
            .filter(|task| task.kind.as_str() == kind)
            .collect();
        if sealed_k.is_empty()
            || !sealed_k
                .iter()
                .copied()
                .all(|task| task_solved(lib, name, task))
        {
            continue;
        }
        let dev_solved = dev
            .tasks
            .iter()
            .any(|task| task.kind.as_str() == kind && task_solved(lib, name, task));
        if dev_solved {
            kinds.insert(kind.to_string());
        }
    }
    kinds.into_iter().collect()
}

/// 跑一次公式发现。
pub fn run_discovery(request: &RsiDiscoveryRequest) -> Result<RsiDiscovery, RsiError> {
    let (dev, sealed) = discovery_families(request)?;
    let bodies = candidate_bodies();
    let enumerated = bodies.len();

    // novelty 基线：现有程序空间在靶子上解出多少（应为 0）。
    // 为 0 是**实测**的结果而不是运气：靶子族在种植时就实测这条不变量，真值被程序
    // 空间解出会按格点穷举换一组中心重种（见 `tasks::plant_target`）。
    let programs = atlas_programs();
    let baseline_program_solved = dev
        .tasks
        .iter()
        .chain(sealed.tasks.iter())
        .filter(|task| programs.iter().any(|program| program_solves(program, task)))
        .count();

    let mut compiled = 0usize;
    let mut rejected = 0usize;
    let mut discovered: Vec<DiscoveredFormula> = Vec::new();
    for (index, body) in bodies.iter().enumerate() {
        let name = format!("discovered_{index}");
        let source = format!("formula {name}<u>(x: u[,]) -> u = {body}");
        let lib = match Library::from_sources(&[source.as_str()]) {
            Ok(lib) => lib,
            Err(_) => {
                rejected += 1;
                continue;
            }
        };
        compiled += 1;
        let (dev_solved, _) = solve_count(&lib, &name, &dev.tasks);
        if dev_solved == 0 {
            continue;
        }
        let (sealed_solved, _) = solve_count(&lib, &name, &sealed.tasks);
        // §2 silent_wrong 防线：混合族里任何单条公式都不可能解出全部 sealed 题，
        // 故"通用"按种类判定——每个计入的种类都要求 sealed 同类子集**全解**。部分
        // 解出只是对种植分布的巧合（如 `2·median` 恰好命中约 19% 的 spectral_gap），
        // 逐种类的全解同样挡掉它；`solves_kinds` 为空则整条公式不接纳。
        let solves_kinds = solved_kinds(&dev, &sealed, &lib, &name);
        if solves_kinds.is_empty() {
            continue;
        }
        let (wilson_low, wilson_high) = wilson_interval(sealed_solved, sealed.tasks.len());
        discovered.push(DiscoveredFormula {
            name,
            body_digest: sha256_text(body),
            source,
            dev_solved,
            dev_total: dev.tasks.len(),
            sealed_solved,
            sealed_total: sealed.tasks.len(),
            wilson_low,
            wilson_high,
            solves_kinds,
        });
    }
    discovered.sort_by(|left, right| left.name.cmp(&right.name));
    let mut report = RsiDiscovery {
        schema: SCHEMA_RSI_DISCOVERY.into(),
        request: request.clone(),
        candidates_enumerated: enumerated,
        candidates_compiled: compiled,
        candidates_rejected: rejected,
        baseline_program_solved,
        discovered,
        discovery_digest: String::new(),
    };
    report.discovery_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 复算发现报告并逐字段比对。
pub fn discovery_violations(report: &RsiDiscovery) -> Vec<String> {
    let mut out = Vec::new();
    if report.schema != SCHEMA_RSI_DISCOVERY {
        out.push(format!("契约 id 不是 {SCHEMA_RSI_DISCOVERY}：{}", report.schema));
    }
    if report.candidates_enumerated != report.candidates_compiled + report.candidates_rejected {
        out.push("候选计数不守恒（枚举 ≠ 编译 + 拒绝）".into());
    }
    let recomputed = match run_discovery(&report.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            out.push(format!("重算失败：{}", error.reason()));
            return out;
        }
    };
    if report.request != recomputed.request {
        out.push("内嵌请求与复算请求不一致".into());
    }
    if report.candidates_enumerated != recomputed.candidates_enumerated {
        out.push("候选枚举数与复算不一致".into());
    }
    if report.candidates_compiled != recomputed.candidates_compiled {
        out.push("编译候选数与复算不一致".into());
    }
    if report.candidates_rejected != recomputed.candidates_rejected {
        out.push("拒绝候选数与复算不一致".into());
    }
    if report.baseline_program_solved != recomputed.baseline_program_solved {
        out.push("novelty 基线与复算不一致".into());
    }
    if report.discovered != recomputed.discovered {
        out.push("发现公式与复算不一致".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.discovery_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        out.push("发现摘要与内容不一致".into());
    }
    out
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod expanded_grammar_tests {
    use super::*;
    use crate::rsi::env::RsiSplitSizes;

    /// 用与发现回路相同的包装把候选体编译一次。
    fn expanded_compiles(body: &str) -> bool {
        probe_compiles(&format!(
            "formula __expanded_grammar<u>(x: u[,]) -> u = {body}"
        ))
    }

    /// 该谓词下至少有一条候选体能被与发现回路同形的包装编译。
    fn any_compiles(bodies: &[String], predicate: impl Fn(&str) -> bool) -> bool {
        bodies
            .iter()
            .filter(|body| predicate(body.as_str()))
            .any(|body| expanded_compiles(body))
    }

    #[test]
    fn expanded_grammar_compiles_and_still_discovers_spectral_gap() {
        let bodies = candidate_bodies();

        assert!(
            bodies
                .iter()
                .any(|body| body.split_once(" * ").is_some_and(|(l, r)| l == r)),
            "候选语法应包含平方单项"
        );
        assert!(
            bodies
                .iter()
                .any(|body| body.starts_with("abs(") && !body.contains(" - ") && expanded_compiles(body)),
            "至少一条绝对值单项应通过编译"
        );
        assert!(
            bodies.iter().any(|body| {
                (body.starts_with("max(")
                    || body.starts_with("min(")
                    || (body.starts_with("abs(") && body.contains(" - ")))
                    && expanded_compiles(body)
            }),
            "至少一条分段选择或绝对值差项应通过编译"
        );
        assert!(
            bodies
                .iter()
                .any(|body| body.contains(" / (abs(") && expanded_compiles(body)),
            "至少一条带分母保护或量纲齐次的商式应通过编译"
        );

        let request = RsiDiscoveryRequest {
            seed: 7,
            difficulty: 3,
            split: RsiSplitSizes {
                train: 4,
                dev: 8,
                sealed: 10,
            },
        };
        let report = run_discovery(&request).unwrap();
        assert!(report
            .discovered
            .iter()
            .any(|formula| formula.solves_kinds.iter().any(|kind| kind == "spectral_gap")));
    }

    #[test]
    fn every_expanded_family_has_a_compile_valid_representative() {
        let bodies = candidate_bodies();

        // 基线形式必须仍然在场，并且可编译。
        assert!(bodies.iter().any(|body| body == "sqrt(sum(x .* x))"));
        assert!(bodies.iter().any(|body| body == "sum(x .* x)"));
        assert!(
            any_compiles(&bodies, |body| body.ends_with("(eigvalsh(x))")),
            "基线 R(F(x)) 应有可编译代表"
        );
        assert!(
            any_compiles(&bodies, |body| {
                body.contains("(eigvalsh(x)) ") && body.contains(" - ")
            }),
            "基线 R1(F(x)) OP R2(F(x)) 应有可编译代表"
        );

        // 单项幂族：平方（重复乘）、二次 pow、三次重复乘、三次 pow。
        assert!(any_compiles(&bodies, |body| body
            .split_once(" * ")
            .is_some_and(|(left, right)| left == right)));
        assert!(any_compiles(&bodies, |body| body.contains("pow(") && body.contains(", 2)")));
        assert!(any_compiles(&bodies, |body| body.matches(" * ").count() == 2));
        assert!(any_compiles(&bodies, |body| body.contains("pow(") && body.contains(", 3)")));

        // 交叉乘积与加法单项式（不是基线单乘积的重复）。
        assert!(any_compiles(&bodies, |body| body
            .split_once(" * ")
            .is_some_and(|(left, right)| left != right)));
        assert!(any_compiles(&bodies, |body| body.contains(" * ") && body.contains(" + ")));

        // 分段：max / min 与绝对值差。
        assert!(any_compiles(&bodies, |body| body.starts_with("max(")));
        assert!(any_compiles(&bodies, |body| body.starts_with("min(")));
        assert!(any_compiles(&bodies, |body| body.starts_with("abs(")
            && body.contains(" - ")));

        // 商式三档：尺度齐次、无量纲零保护、数据尺度零保护。
        assert!(any_compiles(&bodies, |body| body.contains(" / (abs(")));
        assert!(any_compiles(&bodies, |body| body.contains("+ 1.0)")
            && body.contains(" / (abs(")));
        assert!(any_compiles(&bodies, |body| body.contains("sqrt(sum(x .* x))")
            && body.contains(" / (abs(")));
    }

    #[test]
    fn invalid_rank_and_unit_candidates_are_rejected_at_definition_time() {
        // 秩不成立：矩阵 * 矩阵不是逐元素乘法。
        assert!(
            Library::from_sources(&["formula __bad_rank<u>(x: u[,]) -> u = x * x"]).is_err(),
            "矩阵 * 矩阵应在定义期按秩拒绝"
        );
        // 单位不成立：count 与量纲 1 字面量相加，没有类型变量可以吸收这个等式。
        assert!(
            Library::from_sources(&["formula __bad_unit<u>(x: u[,]) -> u = size(x) + 1.0"])
                .is_err(),
            "count 与无量纲字面量相加应在定义期按量纲拒绝"
        );
        // 同一包装下的合法对照。
        assert!(Library::from_sources(&[
            "formula __ok<u>(x: u[,]) -> u = abs(sum(x) - mean(x))"
        ])
        .is_ok());
    }

    #[test]
    fn candidate_bodies_are_deterministic_duplicate_free_and_identifier_clean() {
        let first = candidate_bodies();
        let second = candidate_bodies();
        assert_eq!(first, second, "候选枚举必须可复算");
        assert!(!first.is_empty());
        assert!(
            first.windows(2).all(|pair| pair[0] < pair[1]),
            "候选体必须严格升序；严格序同时证明没有重复"
        );
        // 带点号的声明-only 结构 op id（`atlas.length` / `corpus.line_count` …）不是
        // 表达式标识符；候选体里合法的点号只有逐元素乘 `.*` 与小数 `1.0`。
        assert!(
            first.iter().all(|body| body
                .char_indices()
                .filter(|(_, ch)| *ch == '.')
                .all(|(index, _)| {
                    let before = body[..index].chars().next_back();
                    let after = body[index + 1..].chars().next();
                    match (before, after) {
                        (Some(left), Some(right))
                            if left.is_ascii_digit() && right.is_ascii_digit() =>
                        {
                            true
                        }
                        (_, Some('*')) => true,
                        _ => false,
                    }
                })),
            "候选体不得出现带点号的声明-only 算子 id"
        );
    }
}
