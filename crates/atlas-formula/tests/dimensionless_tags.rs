//! 无量纲结果**打具名标签**（`-> nat` / `-> probability`）：什么时候成立，什么时候仍然要拒。
//!
//! 这条规则的来处：`atlas.declaration` 的 observable 单位写的是 `nat`/`nll`/`probability`/`count`，
//! 而公式只能声明 `scalar`（体在代数里就是无量纲：`log` 只给无量纲结果，
//! `count_true(x)/size(x)` 的 count 上下相消）。两套单位各说各话、也没有规则比对，
//! 比较时只能停在 `undetermined` —— 所以公式语言必须能把「无量纲但有名字」写进签名。
//! 见 `crates/atlas-formula/src/check.rs::ascribe_dimensionless_tag`。

use atlas_core::Unit;
use atlas_formula::{library, Rank, ShapedArg, Library};

/// 一条纯数据公式：体是无量纲的（`x .* log(...)`，`x` 是 `scalar`），但结果值得有名字。
const ENT: &str = "formula ent(x: scalar[vocab], floor: scalar) -> nat = \
                   -sum(x .* log(clamp(x, floor, 1.0)), vocab)";

fn shaped(unit: &str, rank: Rank) -> ShapedArg {
    ShapedArg { unit: Unit::from_name(unit), rank }
}

#[test]
fn a_dimensionless_body_can_carry_a_named_tag() {
    let lib = Library::from_sources(&[ENT]).expect("无量纲的体打 `nat` 标签应当成立");
    assert_eq!(
        lib.return_unit_ranked("ent", &[shaped("scalar", Rank::Vector), shaped("scalar", Rank::Scalar)])
            .unwrap()
            .unwrap(),
        Unit::from_name("nat"),
        "标签必须是这条公式对外的返回单位，不能退回 scalar"
    );
}

#[test]
fn a_dimensioned_body_still_has_to_satisfy_the_algebra() {
    // 体的净量纲是 `count`：打一个无量纲标签不成立。
    let err = Library::from_sources(&[
        "formula borrowed(x: count[], y: count[]) -> probability = sum(x) + sum(y)",
    ])
    .expect_err("有量纲的体不能借一个无量纲标签蒙过去");
    assert_eq!(err.kind, "unit", "报的应当是单位问题，实际是 {err:?}");
}

#[test]
fn the_tag_participates_in_unit_equality_rather_than_waiving_it() {
    // `nat + nat` 成立；`nat + scalar` 不成立 —— 打标签给的是名字，不是免检。
    let ok = format!(
        "{ENT}\nformula two(x: scalar[vocab], floor: scalar) -> nat = ent(x, floor) + ent(x, floor)"
    );
    Library::from_sources(&[ok.as_str()]).expect("同一标签相加应当成立");

    let mixed = format!(
        "{ENT}\nformula plus_one(x: scalar[vocab], floor: scalar) -> nat = ent(x, floor) + 1.0"
    );
    let err = Library::from_sources(&[mixed.as_str()])
        .expect_err("`nat` 与 `scalar` 不是同一个单位身份");
    assert_eq!(err.kind, "unit", "报的应当是单位问题，实际是 {err:?}");
}

#[test]
fn the_shipped_formulas_declare_their_tags() {
    let lib = library();
    let matrix = Rank::Matrix;
    for (formula, args, want) in [
        ("softmax_entropy", vec![shaped("scalar", Rank::Vector)], "nat"),
        (
            "nll",
            vec![shaped("scalar", matrix), shaped("index", Rank::Vector)],
            "nll",
        ),
        (
            "nll_mean",
            vec![shaped("scalar", matrix), shaped("index", Rank::Vector)],
            "nll",
        ),
        (
            "output_entropy",
            vec![shaped("scalar", matrix), shaped("scalar", Rank::Scalar)],
            "nat",
        ),
        (
            "coordinate_energy_effective_count",
            vec![shaped("scalar", matrix), shaped("scalar", Rank::Scalar)],
            "count",
        ),
        (
            "top1_hit",
            vec![shaped("scalar", matrix), shaped("index", Rank::Vector)],
            "probability",
        ),
    ] {
        assert_eq!(
            lib.return_unit_ranked(formula, &args).unwrap().unwrap(),
            Unit::from_name(want),
            "{formula} 的返回单位应当是 `{want}`；声明层与真实产物用的就是这组名字"
        );
    }
}
