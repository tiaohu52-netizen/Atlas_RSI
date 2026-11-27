//! `normalize` 的行为测试（设计 §4 / §2.3）：摘要只认定义的内容。
//!
//! 这里刻意用「同一条数学换个名字」和「换个名字的同一结构」两类配对来锁行为：
//! 前者必须同摘要（旧实现按名字相等会误判成不可比），后者必须不同摘要
//! （旧实现按名字相等会误判成可比）。

use crate::normalize::{normalize, normalize_sources, NormalizeOptions};
use atlas_core::normalized::NormalizeRequest;

fn digest_of_only(source: &str, name: &str) -> String {
    let document = normalize_sources(
        &[source],
        &[name.to_string()],
        &NormalizeOptions {
            include_shipped: false,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap_or_else(|problem| panic!("规范化失败：{problem}"));
    document
        .get(name)
        .unwrap_or_else(|| panic!("产物里没有 `{name}`"))
        .digest
        .clone()
}

#[test]
fn renaming_the_formula_and_its_bound_names_does_not_change_identity() {
    // 设计 §2.3 的第一侧病：同义不同名被拒。展示名、形参名、单位变量名、命名轴名
    // 都是绑定名，换掉它们不改数学。
    let left = "formula mean_over_rows(rows: count[]) -> count = mean(rows)";
    let right = "formula row_average(values: nat[]) -> nat = mean(values)";
    let left_digest = digest_of_only(left, "mean_over_rows");
    let right_digest = digest_of_only(right, "row_average");
    // 单位标签参与数学：`count[]` 与 `nat[]` 是**不同**的量，所以这里必须不同——
    // 先把这条锁住，免得把「换单位也叫同一定义」误当成规范化正确。
    assert_ne!(left_digest, right_digest);

    let same_algebra = "formula row_average(values: count[]) -> count = mean(values)";
    assert_eq!(left_digest, digest_of_only(same_algebra, "row_average"));
}

#[test]
fn named_axes_are_alpha_renamed_but_their_position_is_identity() {
    let first = "formula e(p: scalar[vocab]) -> scalar = -sum(p, vocab)";
    let renamed = "formula g(q: scalar[tokens]) -> scalar = -sum(q, tokens)";
    let left = digest_of_only(first, "e");
    assert_eq!(left, digest_of_only(renamed, "g"));

    // 秩 2 沿不同轴归约是两个不同的算子：轴名换成规范编号后仍按槽位区分。
    let along_first = "formula r(x: count[a,b]) -> count[a] = sum(x, a)";
    let along_second = "formula r(x: count[a,b]) -> count[a] = sum(x, b)";
    assert_ne!(digest_of_only(along_first, "r"), digest_of_only(along_second, "r"));
}

#[test]
fn any_change_to_the_math_changes_the_digest() {
    let base = digest_of_only("formula f(x: count[]) -> count = mean(x)", "f");
    for variant in [
        "formula f(x: count[]) -> count = median(x)",
        "formula f(x: count[]) -> count = sum(x)",
        "formula f(x: count[]) -> count = (- mean(x))",
        "formula f(x: count[]) -> count = mean(x) * 1.0",
        "formula f(x: count[,]) -> count = mean(x)",
        "formula f(x: count[]) -> count[] = mean(x)",
        "formula f(x: count[]) -> scalar = mean(x)",
    ] {
        assert_ne!(base.clone(), digest_of_only(variant, "f"), "{variant}");
    }
}

#[test]
fn routing_attributes_are_display_only_but_math_attributes_are_not() {
    let plain = "formula f(x: count[]) -> count @op=\"one.mean\" @family=one @level=L2 = mean(x)";
    let other_routing =
        "formula g(x: count[]) -> count @op=\"other.mean\" @family=two @level=L1 = mean(x)";
    assert_eq!(
        digest_of_only(plain, "f"),
        digest_of_only(other_routing, "g")
    );

    let gated = "formula f(x: count[]) -> count @comparability=strict = mean(x)";
    assert_ne!(digest_of_only(plain, "f"), digest_of_only(gated, "f"));

    // 调用方可以扩充「哪些属性只作展示」，但不能反向缩小数学面。
    let strict = "formula a(x: count[]) -> count @comparability=strict = mean(x)";
    let lenient = "formula b(x: count[]) -> count @comparability=lenient = mean(x)";
    let both = &[strict, lenient];
    let wanted: Vec<String> = vec!["a".to_string(), "b".to_string()];
    let displayed = normalize_sources(
        both,
        &wanted,
        &NormalizeOptions {
            include_shipped: false,
            extra_display_attrs: vec!["comparability".to_string()],
        },
    )
    .unwrap();
    assert_eq!(displayed.definitions.len(), 2);
    assert_eq!(
        displayed.definitions[0].digest, displayed.definitions[1].digest,
        "把 comparability 登记成展示属性后，同一条数学必须是同一个身份"
    );
    let not_displayed = normalize_sources(
        both,
        &wanted,
        &NormalizeOptions {
            include_shipped: false,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap();
    assert_ne!(not_displayed.definitions[0].digest, not_displayed.definitions[1].digest);
}

#[test]
fn references_are_addressed_by_the_callee_digest() {
    // 外层公式的名字与参数都一样，只有被调用的子公式换了数学 ⇒ 摘要必须变。
    let inner_mean = "formula inner(x: count[]) -> count = mean(x)\n\
                      formula outer(x: count[]) -> count = inner(x) * 2.0";
    let inner_median = "formula inner(x: count[]) -> count = median(x)\n\
                        formula outer(y: count[]) -> count = inner(y) * 2.0";
    let left = digest_of_only(inner_mean, "outer");
    let right = digest_of_only(inner_median, "outer");
    assert_ne!(left, right);

    // 被引者只是换了名字与形参（同一份数学）⇒ 引用同一摘要，外层身份不变。
    let renamed_callee = "formula helper(v: count[]) -> count = mean(v)\n\
                          formula outer(x: count[]) -> count = helper(x) * 2.0";
    let renamed_inner = "formula helper(v: count[]) -> count = mean(v)\n\
                         formula outer(x: count[]) -> count = helper(x) * 2.0";
    assert_eq!(
        digest_of_only(renamed_inner, "outer"),
        digest_of_only(renamed_callee, "outer")
    );

    // 依赖列出来的是被引者的摘要，不是名字。
    let document = normalize_sources(
        &[inner_mean],
        &["outer".to_string()],
        &NormalizeOptions {
            include_shipped: false,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap();
    let outer = document.get("outer").unwrap();
    assert_eq!(outer.dependencies.len(), 1);
    assert!(outer.dependencies[0].starts_with("sha256:"));
}

#[test]
fn unknown_references_are_reported_not_folded() {
    let problem = normalize_sources(
        &["formula f(x: count[]) -> count = mystery(x)"],
        &["f".to_string()],
        &NormalizeOptions {
            include_shipped: false,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap_err();
    assert_eq!(problem.kind, "unknown_name");
    assert!(problem.message.contains("mystery"), "{problem}");

    // 未绑定的变量（既不是形参也不是命名轴）同样点名报错，不当成 0 或常量。
    let loose = normalize_sources(
        &["formula f(x: count[]) -> count = mean(x) + z"],
        &["f".to_string()],
        &NormalizeOptions {
            include_shipped: false,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap_err();
    assert_eq!(loose.kind, "unknown_name");
    assert!(loose.message.contains('z'), "{loose}");
}

#[test]
fn duplicates_and_primitive_shadowing_are_rejected() {
    let repeated = normalize_sources(
        &[
            "formula f(x: count[]) -> count = mean(x)",
            "formula f(x: count[]) -> count = median(x)",
        ],
        &[],
        &NormalizeOptions::default(),
    )
    .unwrap_err();
    assert_eq!(repeated.kind, "syntax");
    assert!(repeated.message.contains("重复"), "{repeated}");

    let shadow = normalize_sources(
        &["formula mean(x: count[]) -> count = mean(x)"],
        &[],
        &NormalizeOptions {
            include_shipped: false,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap_err();
    assert_eq!(shadow.kind, "syntax");
    assert!(shadow.message.contains("原语"), "{shadow}");
}

#[test]
fn declare_records_are_identified_by_signature_and_implementing_formula() {
    // 声明-only 记录没有体：它的身份 = 签名 + `@formula=` 指向的那条数学。
    let source = "formula impl(x: count[]) -> count = mean(x)\n\
                  declare one(x: count[]) -> count @op=\"one.thing\" @formula=impl @family=one @level=L1\n\
                  declare two(x: count[]) -> count @op=\"two.thing\" @formula=impl @family=two @level=L1";
    let document = normalize_sources(
        &[source],
        &["one".to_string(), "two".to_string()],
        &NormalizeOptions {
            include_shipped: false,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap();
    let one = document.get("one").unwrap();
    let two = document.get("two").unwrap();
    assert_eq!(one.kind, "declare");
    assert_eq!(one.digest, two.digest, "同签名同实现 = 同一定义");
    assert_eq!(one.ops, vec!["one.thing".to_string()]);
    assert_eq!(one.dependencies, vec![two.dependencies[0].clone()]);

    // 换掉指向的公式（哪怕签名一模一样）身份就变。
    let other_impl = "formula other(x: count[]) -> count = median(x)\n\
                      declare one(x: count[]) -> count @formula=other";
    assert_ne!(one.digest, digest_of_only(other_impl, "one"));
}

#[test]
fn shipped_library_normalizes_and_selects_by_name() {
    // 分发的公式库是同一套规范化规则的输入：熵、NLL、KL 都能直接取到定义摘要。
    let request = NormalizeRequest {
        schema: atlas_core::normalized::SCHEMA_NORMALIZE_REQUEST.to_string(),
        sources: Vec::new(),
        select: vec!["entropy".to_string(), "nll_mean".to_string()],
        shipped: true,
        extra_display_attrs: Vec::new(),
    };
    let document = normalize(&request).unwrap_or_else(|problem| panic!("分发库规范化失败：{problem}"));
    assert_eq!(document.format, atlas_core::normalized::NORMALIZE_FORMAT);
    assert_eq!(document.definitions.len(), 2);
    for name in ["entropy", "nll_mean"] {
        let item = document.get(name).unwrap_or_else(|| panic!("缺 `{name}`"));
        assert!(item.digest.starts_with("sha256:") && item.digest.len() == 71, "{name}");
        assert!(item.canonical.starts_with("format=atlas.normalize/1"));
    }
    // 确定性：同一份定义再算一次，摘要逐字符相同。
    let again = normalize(&request).unwrap();
    assert_eq!(again, document);

    // 引用解析用得上分发库本身：`softmax_entropy` 调 `log_softmax`，
    // 这些名字都不在 select 里，但规范形必须能写出来。
    assert!(document
        .get("entropy")
        .unwrap()
        .canonical
        .contains("prim("));
}

#[test]
fn whole_shipped_library_normalizes_without_gaps() {
    // select 为空 = 全量：任何一条分发定义引用不到的名字都会在这里暴露成错误，
    // 而不是被静默跳过（少了就是少了）。
    let document = normalize_sources(
        &[],
        &[],
        &NormalizeOptions {
            include_shipped: true,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap_or_else(|problem| panic!("分发公式库整体规范化失败：{problem}"));
    assert!(document.definitions.len() > 20, "只规范化出 {} 条", document.definitions.len());
    let mut names: Vec<&str> = document.definitions.iter().map(|item| item.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, document.definitions.iter().map(|item| item.name.as_str()).collect::<Vec<_>>());
    assert!(document.shadowed.is_empty());
}

#[test]
fn overriding_a_shipped_definition_is_reported_not_silent() {
    // 调用方重新定义 `entropy`：必须能规范化到**他的**版本，并记下覆盖了分发定义。
    let source = "formula entropy(p: scalar[vocab]) -> scalar = sum(p)";
    let document = normalize(
        &NormalizeRequest {
            schema: atlas_core::normalized::SCHEMA_NORMALIZE_REQUEST.to_string(),
            sources: vec![source.to_string()],
            select: vec!["entropy".to_string()],
            shipped: true,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap();
    assert_eq!(document.shadowed, vec!["entropy".to_string()]);
    assert_eq!(
        document.get("entropy").unwrap().digest,
        digest_of_only(source, "entropy")
    );
}

#[test]
fn selecting_an_unknown_definition_names_it() {
    let problem = normalize(
        &NormalizeRequest {
            schema: atlas_core::normalized::SCHEMA_NORMALIZE_REQUEST.to_string(),
            sources: Vec::new(),
            select: vec!["no_such_estimator".to_string()],
            shipped: true,
            extra_display_attrs: Vec::new(),
        },
    )
    .unwrap_err();
    assert_eq!(problem.kind, "unknown_name");
    assert!(problem.message.contains("no_such_estimator"), "{problem}");
}

#[test]
fn let_bindings_and_indexing_are_alpha_renamed_and_positional() {
    let first = "formula f(x: count[a,b]) -> count[b] = (let row = x[0] in row)";
    let renamed = "formula g(y: count[c,d]) -> count[d] = (let line = y[0] in line)";
    assert_eq!(digest_of_only(first, "f"), digest_of_only(renamed, "g"));

    // 同一条公式里 `let` 绑定的顺序与引用位置都参与摘要。
    let reordered = "formula f(x: count[a,b]) -> count[b] = (let row = x[0] in (let col = row in col))";
    assert_ne!(digest_of_only(first, "f"), digest_of_only(reordered, "f"));
}
