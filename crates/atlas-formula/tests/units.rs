//! 定义期泛型单位检查：量纲一致 / 不一致 / 未判定 / 未检查四态，以及登记路径真的在调用它。
//!
//! 语言形态（`crates/atlas-formula/formulas/*.atlas` 的真实写法）：
//!
//! ```text
//! formula numeric_gamma(k: scalar, ur: scalar) -> scalar = (k * ur) / (1 - k * ur)
//! formula numeric_sum_abs_bound<u>(k: scalar, ur: scalar, sum_abs: u) -> u =
//!   numeric_gamma(k, ur) * sum_abs
//! ```
//!
//! 单位声明的位置就是签名里的类型槽（`参数: 类型` 与 `-> 返回类型`），量纲代数是
//! 精确有理指数向量（`UnitExpr`）。**缺单位声明**写作 `unknown`：它与无量纲 `scalar`
//! 是两个不同的事实，检查器不会把它当成一致（见 `src/dimension.rs`）。
//!
//! 本轮只写不跑：所有断言的期望值要么来自手算 oracle（见各测试注释），
//! 要么来自语言已有的代数规则。

use std::collections::BTreeMap;

use atlas_core::Unit;
use atlas_formula::dimension::Verdict;
use atlas_formula::{library, parser, ArgType, Library, UnitExpr, Value};

fn arg(unit: &str, array: bool) -> ArgType {
    ArgType {
        unit: Unit::from_name(unit),
        array,
    }
}

fn scalar(value: f64) -> Value {
    Value::Scalar(value)
}

/// 登记一条公式并取它的定义期量纲报告。
fn report_of(source: &str, name: &str) -> atlas_formula::DimensionReport {
    let lib = Library::from_sources(&[source]).expect("这条公式应当登记成功");
    lib.dimension_report(name)
        .expect("登记后的公式必须带定义期量纲报告")
        .clone()
}

// ---------------------------------------------------------------------------
// 量纲代数：缺声明不是无量纲
// ---------------------------------------------------------------------------

#[test]
fn undeclared_unit_is_not_dimensionless() {
    let unknown = UnitExpr::unknown();
    assert!(unknown.is_unknown());
    // 核心区分：因子表同样是空的，但「没声明」不等于「量纲为 1」。
    assert!(
        !unknown.is_dimensionless(),
        "缺声明若被判成无量纲，log(未声明) 就会冒充通过"
    );
    assert_ne!(unknown, UnitExpr::one());
    assert_eq!(unknown.label(), "unknown");
    assert_eq!(UnitExpr::one().label(), "1");
    // 源里写 `unknown` 与代数里的缺声明是同一个事实（往返稳定）。
    assert_eq!(UnitExpr::of(&Unit::from_name("unknown")), unknown);
    assert!(UnitExpr::of(&Unit::from_name("scalar")).is_dimensionless());
}

#[test]
fn undeclared_unit_propagates_through_the_algebra() {
    let unknown = UnitExpr::unknown();
    let count = UnitExpr::of(&Unit::from_name("count"));
    let seconds = UnitExpr::of(&Unit::from_name("seconds"));
    // 乘除：指数相加 / 相减；任一侧缺声明，结果仍缺声明（不能从一半事实推出整体）。
    assert!(unknown.mul(&count).is_unknown());
    assert!(count.mul(&unknown).is_unknown());
    assert!(count.div(&unknown).is_unknown());
    assert!(unknown.div(&count).is_unknown());
    // 开方折半：缺声明开方仍缺声明。
    assert!(unknown.sqrt().is_unknown());
    // 已声明的一侧照常做代数：count * seconds / seconds = count。
    assert_eq!(count.mul(&seconds).div(&seconds), count);
    // count^2 开方回到 count（指数折半）。
    let squared = UnitExpr::of(&Unit::from_name("count^2"));
    assert_eq!(squared.sqrt(), count);
    assert_eq!(squared.label(), "count^2");
}

// ---------------------------------------------------------------------------
// 一致：加减 / 乘除 / 等式在定义期通过
// ---------------------------------------------------------------------------

#[test]
fn consistent_add_and_sub_register_with_a_consistent_report() {
    let source = "formula ok_add(a: count, b: count) -> count = a + b\n\
                  formula ok_sub(a: count, b: count) -> count = a - b";
    let lib = Library::from_sources(&[source]).expect("同量纲加减应当在定义期通过");
    for name in ["ok_add", "ok_sub"] {
        let report = lib.dimension_report(name).unwrap();
        assert_eq!(
            report.verdict(),
            Verdict::Consistent,
            "{}",
            report.summary()
        );
        // 至少核对了「运算两侧」与「返回类型」两处等式。
        assert!(report.decided_sites() >= 2, "{}", report.summary());
        assert_eq!(report.unknown_sites(), 0);
        assert_eq!(report.unchecked_sites(), 0);
    }
    assert_eq!(
        lib.eval("ok_add", &[scalar(3.0), scalar(4.0)])
            .unwrap()
            .unwrap(),
        scalar(7.0)
    );
    assert_eq!(
        lib.eval("ok_sub", &[scalar(3.0), scalar(4.0)])
            .unwrap()
            .unwrap(),
        scalar(-1.0)
    );
}

#[test]
fn consistent_mul_div_and_sqrt_follow_exponent_algebra() {
    let source = "formula ok_mul(a: count, b: seconds) -> count*seconds = a * b\n\
                  formula ok_div(a: count, b: seconds) -> count/seconds = a / b\n\
                  formula ok_root(x: count) -> count = sqrt(x * x)";
    let lib = Library::from_sources(&[source]).expect("乘除按指数相加相减，开方折半");
    for name in ["ok_mul", "ok_div", "ok_root"] {
        let report = lib.dimension_report(name).unwrap();
        assert_eq!(
            report.verdict(),
            Verdict::Consistent,
            "{}",
            report.summary()
        );
    }
    assert_eq!(
        lib.eval("ok_mul", &[scalar(3.0), scalar(4.0)])
            .unwrap()
            .unwrap(),
        scalar(12.0)
    );
    assert_eq!(
        lib.eval("ok_div", &[scalar(3.0), scalar(4.0)])
            .unwrap()
            .unwrap(),
        scalar(0.75)
    );
    // sqrt(9 * 9) = 9：量纲 count² 折半回到 count。
    assert_eq!(
        lib.eval("ok_root", &[scalar(9.0)]).unwrap().unwrap(),
        scalar(9.0)
    );
    assert_eq!(
        lib.return_unit("ok_mul", &[arg("count", false), arg("seconds", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count*seconds")
    );
}

#[test]
fn consistent_equality_registers() {
    let source = "formula ok_eq(a: count, b: count) -> flag = a == b";
    let lib = Library::from_sources(&[source]).expect("同量纲两侧的比较应当成立");
    let report = lib.dimension_report("ok_eq").unwrap();
    assert_eq!(
        report.verdict(),
        Verdict::Consistent,
        "{}",
        report.summary()
    );
    assert_eq!(
        lib.eval("ok_eq", &[scalar(3.0), scalar(3.0)])
            .unwrap()
            .unwrap(),
        scalar(1.0)
    );
    assert_eq!(
        lib.eval("ok_eq", &[scalar(3.0), scalar(4.0)])
            .unwrap()
            .unwrap(),
        scalar(0.0)
    );
}

// ---------------------------------------------------------------------------
// 不一致：定义期具名拒绝（公式 id + 位置 + 两侧量纲）
// ---------------------------------------------------------------------------

/// 加减两侧量纲不同：错误必须点名公式 id、位置与两侧量纲，而且是**登记时**就报。
const BAD_ADD: &str = "// 前置注释，让位置不是 0\n\
                      formula bad_add(a: count, b: nat) -> count = a + b";

#[test]
fn mismatched_add_is_rejected_at_definition_time_with_id_position_and_both_dimensions() {
    let error = Library::from_sources(&[BAD_ADD])
        .expect_err("count 与 nat 相加必须在定义期被拒绝，而不是等到求值");
    assert_eq!(error.kind, "unit", "应当是单位类错误，实际是 {error:?}");
    assert!(
        error.message.contains("bad_add"),
        "错误必须点名公式 id：{error}"
    );
    assert!(
        error.message.contains("count"),
        "错误必须给出左侧量纲：{error}"
    );
    assert!(
        error.message.contains("nat"),
        "错误必须给出右侧量纲：{error}"
    );
    assert!(
        error.message.contains('+'),
        "错误必须指出是哪一处运算：{error}"
    );
    // 位置是这条定义的起始字节偏移（AST 节点不带 span，粒度是定义）。
    assert_eq!(error.pos, BAD_ADD.find("formula").unwrap());
    assert!(error.pos < usize::MAX);
    assert!(
        error.to_string().contains("位置"),
        "Display 必须带位置：{error}"
    );
}

#[test]
fn mismatched_exponent_vector_is_rejected_by_the_algebra_not_by_a_word_list() {
    // 两侧都是单位**表达式**（没有具名身份可比），拒绝只能来自指数向量代数：
    // count*seconds 与 count 相差一个 seconds 因子。
    let source = "formula bad_expr(a: count*seconds, b: count) -> count = a + b";
    let error = Library::from_sources(&[source]).expect_err("指数向量不同必须拒绝");
    assert_eq!(error.kind, "unit");
    assert!(error.message.contains("bad_expr"), "{error}");
    assert!(error.message.contains("count*seconds"), "左侧量纲：{error}");
    assert!(
        error.message.contains("维度不同"),
        "应当是量纲代数拒绝：{error}"
    );
    assert_eq!(error.pos, source.find("formula").unwrap());
}

#[test]
fn mismatched_return_type_is_rejected_at_definition_time() {
    let source = "formula bad_ret(x: count) -> seconds = x";
    let error = Library::from_sources(&[source]).expect_err("等式两侧量纲必须相同");
    assert_eq!(error.kind, "unit");
    assert!(error.message.contains("bad_ret"), "{error}");
    assert!(error.message.contains("返回类型"), "{error}");
    assert!(
        error.message.contains("count") && error.message.contains("seconds"),
        "{error}"
    );
}

#[test]
fn mismatched_equality_is_rejected_at_definition_time() {
    let source = "formula bad_eq(a: count, b: seconds) -> flag = a == b";
    let error = Library::from_sources(&[source]).expect_err("比较两侧量纲必须相同");
    assert_eq!(error.kind, "unit");
    assert!(error.message.contains("bad_eq"), "{error}");
    assert!(
        error.message.contains("count") && error.message.contains("seconds"),
        "{error}"
    );
}

// ---------------------------------------------------------------------------
// 超越函数：参量必须无量纲
// ---------------------------------------------------------------------------

#[test]
fn transcendental_arguments_with_a_dimension_are_rejected() {
    for (name, source) in [
        ("bad_log", "formula bad_log(x: count) -> scalar = log(x)"),
        ("bad_exp", "formula bad_exp(x: count) -> scalar = exp(x)"),
        ("bad_sin", "formula bad_sin(x: count) -> scalar = sin(x)"),
        ("bad_cos", "formula bad_cos(x: count) -> scalar = cos(x)"),
        (
            "bad_softmax",
            "formula bad_softmax(x: count[v]) -> scalar[v] = softmax(x, v)",
        ),
    ] {
        let error = match Library::from_sources(&[source]) {
            Err(error) => error,
            Ok(_) => panic!("{name} 的有量纲参量必须在定义期被拒绝"),
        };
        assert_eq!(error.kind, "unit", "{name}: {error:?}");
        assert!(
            error.message.contains(name),
            "{name} 的错误必须点名公式 id：{error}"
        );
        assert!(error.message.contains("无量纲"), "{name}: {error}");
        assert!(
            error.message.contains("count"),
            "{name} 的错误必须给出实际量纲：{error}"
        );
    }
}

#[test]
fn transcendental_kernels_accept_dimensionless_and_evaluate() {
    // 与上一个测试成对：同样的调用形状，只把参量单位换成无量纲就通过。
    // 这证明拒绝来自量纲闸，而不是「这个内核不存在」（unknown_name）。
    let source = "formula w_sin(x: scalar) -> scalar = sin(x)\n\
                  formula w_cos(x: scalar) -> scalar = cos(x)\n\
                  formula w_exp(x: scalar) -> scalar = exp(x)\n\
                  formula w_log(x: scalar) -> scalar = log(x)";
    let lib = Library::from_sources(&[source]).expect("无量纲参量应当通过");
    // 手算 oracle：sin(0)=0、cos(0)=1、exp(0)=1、log(1)=0。
    for (name, input, want) in [
        ("w_sin", 0.0, 0.0),
        ("w_cos", 0.0, 1.0),
        ("w_exp", 0.0, 1.0),
        ("w_log", 1.0, 0.0),
    ] {
        assert_eq!(
            lib.eval(name, &[scalar(input)]).unwrap().unwrap(),
            scalar(want),
            "{name}({input}) 应当是 {want}"
        );
        assert_eq!(
            lib.dimension_report(name).unwrap().verdict(),
            Verdict::Consistent
        );
    }
}

// ---------------------------------------------------------------------------
// 缺单位：一侧缺 ⇒ 未判定；两侧缺 ⇒ 未检查。都不冒充一致。
// ---------------------------------------------------------------------------

#[test]
fn one_undeclared_side_is_unknown_not_consistent() {
    let source = "formula half(a: count, b: unknown) -> unknown = a + b";
    let report = report_of(source, "half");
    assert_eq!(
        report.verdict(),
        Verdict::Unknown,
        "一侧缺声明只能是未判定：{}",
        report.summary()
    );
    assert!(report.unknown_sites() >= 1, "{}", report.summary());
    assert_eq!(
        report.decided_sites(),
        0,
        "缺声明时不得有任何一处被判成「已核对一致」：{}",
        report.summary()
    );
    assert!(
        report
            .findings
            .iter()
            .all(|finding| finding.verdict != Verdict::Consistent),
        "逐处判定里也不能出现一致：{report:?}"
    );
    // 诊断里说得出两侧量纲：一侧 count，一侧 unknown。
    let finding = &report.findings[0];
    assert!(finding.site.contains("half"), "{}", finding.summary());
    assert_eq!(finding.left, "count");
    assert_eq!(finding.right, "unknown");
}

#[test]
fn an_undeclared_side_cannot_borrow_the_declared_side_dimension() {
    // 关键负例：返回类型声明成 count。若检查器把「缺声明」当成「与对面一致」，
    // 这条公式就会被判成量纲一致——它必须是未判定。
    let source = "formula leak(a: count, b: unknown) -> count = a + b";
    let report = report_of(source, "leak");
    assert_eq!(report.verdict(), Verdict::Unknown, "{}", report.summary());
    assert_eq!(report.decided_sites(), 0, "{}", report.summary());
    // 乘除同样不能借：count * unknown 的量纲没有事实。
    let mul = report_of(
        "formula leak_mul(a: count, b: unknown) -> count = a * b",
        "leak_mul",
    );
    assert_eq!(mul.verdict(), Verdict::Unknown, "{}", mul.summary());
    assert_eq!(mul.decided_sites(), 0, "{}", mul.summary());
}

#[test]
fn both_undeclared_sides_are_unchecked_not_consistent() {
    let source = "formula blind(a: unknown, b: unknown) -> unknown = a + b";
    let report = report_of(source, "blind");
    assert_eq!(
        report.verdict(),
        Verdict::Unchecked,
        "两侧都缺声明是「未检查」，不是「已一致」：{}",
        report.summary()
    );
    assert_eq!(report.decided_sites(), 0);
    assert_eq!(report.unknown_sites(), 0);
    assert!(report.unchecked_sites() >= 2, "{}", report.summary());
    // 只有一个变量、没有任何运算的公式同样如实记为未检查。
    let identity = report_of("formula ident(x: unknown) -> unknown = x", "ident");
    assert_eq!(
        identity.verdict(),
        Verdict::Unchecked,
        "{}",
        identity.summary()
    );
    assert!(identity.findings.is_empty() || identity.decided_sites() == 0);
}

#[test]
fn undeclared_formulas_still_parse_and_evaluate() {
    // 向后兼容：跳过量纲检查不等于拒绝这条公式，求值照常。
    let source = "formula blind(a: unknown, b: unknown) -> unknown = a + b\n\
                  formula blind_vec(a: unknown[], b: unknown[]) -> unknown[] = a + b";
    let lib = Library::from_sources(&[source]).expect("缺声明的公式必须仍能登记");
    assert_eq!(
        lib.eval("blind", &[scalar(3.0), scalar(4.0)])
            .unwrap()
            .unwrap(),
        scalar(7.0)
    );
    assert_eq!(
        lib.eval(
            "blind_vec",
            &[Value::Vector(vec![1.0, 2.0]), Value::Vector(vec![3.0, 4.0])]
        )
        .unwrap()
        .unwrap(),
        Value::Vector(vec![4.0, 6.0])
    );
    // 缺声明的参数不构成单位约束：调用方给任何单位都成立。
    assert_eq!(
        lib.return_unit("blind", &[arg("count", false), arg("seconds", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("unknown")
    );
}

#[test]
fn report_summary_separates_unchecked_from_consistent() {
    let blind = report_of(
        "formula blind(a: unknown, b: unknown) -> unknown = a + b",
        "blind",
    );
    let text = blind.summary();
    assert!(text.contains("blind"), "{text}");
    assert!(text.contains("未检查"), "{text}");
    assert!(!text.contains("量纲一致"), "未检查不得写成一致：{text}");
    assert!(text.contains("位置"), "摘要必须带位置：{text}");

    let ok = report_of("formula ok(a: count, b: count) -> count = a + b", "ok");
    let text = ok.summary();
    assert!(text.contains("量纲一致"), "{text}");
    assert!(text.contains("未检查 0"), "{text}");
    assert_eq!(ok.unchecked_sites(), 0);

    let half = report_of(
        "formula half(a: count, b: unknown) -> unknown = a + b",
        "half",
    );
    assert!(half.summary().contains("未判定"), "{}", half.summary());
}

// ---------------------------------------------------------------------------
// 泛型（多态单位）仍然在定义期统一
// ---------------------------------------------------------------------------

#[test]
fn generic_unit_variables_still_unify_at_definition_time() {
    let source = "formula same_unit<u>(a: u, b: u) -> u = a + b";
    let lib = Library::from_sources(&[source]).expect("泛型单位公式应当登记");
    assert_eq!(
        lib.dimension_report("same_unit").unwrap().verdict(),
        Verdict::Consistent
    );
    assert_eq!(
        lib.return_unit("same_unit", &[arg("count", false), arg("count", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count")
    );
    // 同一个单位变量必须由同一个实际单位实例化。
    assert!(
        lib.return_unit("same_unit", &[arg("count", false), arg("seconds", false)])
            .unwrap()
            .is_err(),
        "u 不能同时绑定 count 与 seconds"
    );
}

#[test]
fn generic_dimensionless_constraint_propagates_into_the_signature() {
    // 定义期把自由变量 u 约束成无量纲，约束写回签名，调用点因此拒绝有量纲实参。
    let source = "formula log_sum<u>(x: u[]) -> scalar = sum(log(x))";
    let lib = Library::from_sources(&[source]).expect("无量纲约束应当在定义期解出");
    assert_eq!(
        lib.dimension_report("log_sum").unwrap().verdict(),
        Verdict::Consistent
    );
    assert!(lib
        .return_unit("log_sum", &[arg("scalar", true)])
        .unwrap()
        .is_ok());
    assert!(
        lib.return_unit("log_sum", &[arg("count", true)])
            .unwrap()
            .is_err(),
        "定义期解出的无量纲约束必须传到调用点"
    );
}

// ---------------------------------------------------------------------------
// 既有公式回归：无物理量纲声明的公式照常解析求值（手算 oracle）
// ---------------------------------------------------------------------------

#[test]
fn shipped_formulas_without_physical_units_still_parse_and_evaluate() {
    let lib = library();
    // 三条真实公式，oracle 手算：
    //   numeric_depth_serial(n) = n - 1              → 5 - 1 = 4
    //   numeric_gamma(k, ur) = (k*ur)/(1 - k*ur)     → 0.2 / 0.8 = 0.25
    //   fft_dealiasing_modes(n) = 2.0 * n / 3.0      → 18 / 3 = 6
    for (name, args, want) in [
        ("numeric_depth_serial", vec![scalar(5.0)], 4.0),
        ("numeric_gamma", vec![scalar(2.0), scalar(0.1)], 0.25),
        ("fft_dealiasing_modes", vec![scalar(9.0)], 6.0),
    ] {
        assert_eq!(
            lib.eval(name, &args).unwrap().unwrap(),
            scalar(want),
            "{name} 的既有语义不得因为量纲检查而改变"
        );
        let report = lib.dimension_report(name).unwrap();
        assert_eq!(
            report.verdict(),
            Verdict::Consistent,
            "{}",
            report.summary()
        );
        assert_eq!(report.formula, name);
        assert!(report.pos < usize::MAX, " shipped 公式必须带源位置");
    }
}

#[test]
fn every_shipped_formula_carries_a_decided_dimension_report() {
    // 非空转证明（其一）：如果登记路径没有真的调用检查器，报告就会停在初值
    // 「未检查 / 0 处等式」。这里要求每一条既有公式都至少核对过一处等式。
    let lib = library();
    let reports: Vec<_> = lib.dimension_reports().collect();
    assert!(
        reports.len() >= 300,
        "既有公式库应当整体在报告里，实际 {} 条",
        reports.len()
    );
    for report in &reports {
        assert!(
            report.decided_sites() >= 1,
            "这条公式的量纲一处都没核对过：{}",
            report.summary()
        );
        assert_eq!(
            report.verdict(),
            Verdict::Consistent,
            "既有公式不得因为新检查变红：{}",
            report.summary()
        );
    }
}

// ---------------------------------------------------------------------------
// 检查器非空转：摘掉它就会通过的负例
// ---------------------------------------------------------------------------

/// 这一对公式的**体、参数名、返回类型完全相同**，只有参数单位声明不同。
///
/// 为什么它能红：求值端是量纲盲的——`a + b` 在两种声明下都会算出 7。
/// 因此 `KILLER_REJECTED` 被拒绝只可能来自定义期量纲检查；
/// 把检查器摘掉（或忽略它的错误），它就会和 `KILLER_ACCEPTED` 一样登记成功并求值。
const KILLER_REJECTED: &str = "formula killer(a: count*seconds, b: count) -> count = a + b";
const KILLER_ACCEPTED: &str = "formula killer(a: count, b: count) -> count = a + b";

#[test]
fn removing_the_checker_would_let_this_formula_through() {
    let bad = parser::parse_one(KILLER_REJECTED).unwrap();
    let good = parser::parse_one(KILLER_ACCEPTED).unwrap();
    // 先证明两者只差声明：语法、体、参数名、返回类型逐一相等。
    assert_eq!(bad.body, good.body, "两条公式的体必须一模一样");
    assert_eq!(bad.ret, good.ret);
    assert_eq!(bad.name, good.name);
    assert_eq!(
        bad.params
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>(),
        good.params
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>()
    );
    assert_ne!(bad.params[0].ty, good.params[0].ty, "差别只在单位声明");

    // 负例：定义期具名拒绝，错误里有公式 id 与两侧量纲。
    let error = Library::from_sources(&[KILLER_REJECTED])
        .expect_err("count*seconds + count 必须在定义期被拒绝");
    assert_eq!(error.kind, "unit");
    assert!(error.message.contains("killer"), "{error}");
    assert!(error.message.contains("count*seconds"), "{error}");
    assert!(error.message.contains("count"), "{error}");

    // 正例：同一具身体在量纲一致时登记成功并求值 3 + 4 = 7。
    let lib = Library::from_sources(&[KILLER_ACCEPTED]).expect("量纲一致时应当登记");
    assert_eq!(
        lib.eval("killer", &[scalar(3.0), scalar(4.0)])
            .unwrap()
            .unwrap(),
        scalar(7.0)
    );
    assert_eq!(
        lib.dimension_report("killer").unwrap().verdict(),
        Verdict::Consistent
    );
}

#[test]
fn dimension_errors_propagate_through_the_dependency_chain() {
    // 被调用者先检查：约束穿过依赖链，调用者的加法同样在定义期被拒绝。
    let source = "formula callee(x: count) -> count = x\n\
                  formula caller(a: count, b: nat) -> count = callee(a) + b";
    let error = Library::from_sources(&[source]).expect_err("跨公式的量纲不一致必须拒绝");
    assert_eq!(error.kind, "unit");
    assert!(
        error.message.contains("caller"),
        "错误要点名出错的那条公式：{error}"
    );
    assert!(
        error.message.contains("count") && error.message.contains("nat"),
        "{error}"
    );
}

#[test]
fn library_report_is_the_same_checker_as_the_public_entry() {
    // 非空转证明（其二）：登记路径存下来的报告，与公开入口 `check_with_report`
    // 在同一条公式上给出的报告逐字段相等 —— 判定只有一份实现，且真的被登记调用。
    let source = "formula agree(a: count, b: count) -> count = a + b";
    let lib = Library::from_sources(&[source]).unwrap();
    let formula = parser::parse_one(source).unwrap();
    let signatures = BTreeMap::new();
    let (subst, report) = atlas_formula::check::check_with_report(&formula, &signatures).unwrap();
    assert_eq!(&report, lib.dimension_report("agree").unwrap());
    assert_eq!(subst.findings(), report.findings.as_slice());
    assert!(!report.findings.is_empty());
    // 薄包装 `check` 与带报告的入口共用同一次推导。
    let plain = atlas_formula::check::check(&formula, &signatures).unwrap();
    assert_eq!(plain.findings(), subst.findings());
}
