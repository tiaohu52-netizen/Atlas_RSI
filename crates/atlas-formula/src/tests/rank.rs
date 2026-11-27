//! Shape-aware formula behavior.
use super::*;

// ---------------------------------------------------------------------------
// 秩（rank）：`u[]` = 秩 1，`u[,]` = 秩 2（DESIGN_INTERNAL_SPACE_20261025 §2.2 / §3.2）
//
// 逐行范数、逐列范数、按轴均值 / 逐位置方差都需要**有形状的载荷**，扁平数组表达不了，
// 所以先把秩放进类型语言，再把轴放进内核。
//
// 轴口径（全仓库唯一权威口径，公式文件与 op_meta 文档同此）：名字里带的是**结果索引的那条轴**，
// 被归约掉的是另一条。秩 2 的 `x`（rows × cols，行主序）：
//
// - `norm_rows(x)` → 长度 rows，第 i 项 = 第 i 行的 Frobenius 范数（沿 axis=1 归约）
// - `norm_cols(x)` → 长度 cols，第 j 项 = 第 j 列的范数（沿 axis=0 归约）
// - `mean_axis0(x)` → 长度 cols，逐列均值（沿 axis=0 归约；axis=0 是栈方向）
// - `var_axis0(x, 0)` → 长度 cols，逐列**总体**方差（ddof 由公式数据显式给出）
//
// 期望值全部由标量算式独立算出（Python `math.sqrt(1+4)` 一类），不复用被测内核。
// ---------------------------------------------------------------------------

use crate::ast::Rank;
use crate::ShapedArg;

fn shaped(unit: &str, rank: Rank) -> ShapedArg {
    ShapedArg {
        unit: Unit::from_name(unit),
        rank,
    }
}

/// 3×2 栈（行主序）：`[[1,2],[3,4],[5,7]]`。
fn stack_3x2() -> Value {
    Value::Matrix {
        rows: 3,
        cols: 2,
        data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 7.0],
    }
}

#[test]
fn the_parser_gives_every_type_annotation_a_rank() {
    let formula = crate::parser::parse_one("formula pending(x: widget[,]) -> widget[] = x")
        .expect("`u[,]` 必须是合法的秩 2 类型标注");
    assert_eq!(formula.params[0].ty.rank, Rank::Matrix);
    assert_eq!(formula.ret.rank, Rank::Vector);
    assert_eq!(formula.params[0].ty.label(), "widget[,]");
    assert_eq!(formula.ret.label(), "widget[]");
    // 一维数组是秩 1，无括号是秩 0：三档都在类型里，不在字符串里。
    let flat = crate::parser::parse_one("formula one(x: widget[]) -> widget = x").unwrap();
    assert_eq!(flat.params[0].ty.rank, Rank::Vector);
    let scalar = crate::parser::parse_one("formula two(x: widget) -> widget = x").unwrap();
    assert_eq!(scalar.params[0].ty.rank, Rank::Scalar);
    assert_eq!(scalar.params[0].ty.label(), "widget");
}

/// 秩 ≥ 3 从语法层解禁（设计 §2.1 的张量化）：`u[,,]` 与 `u[a,b,c]` 都是合法声明，
/// 检查与求值按命名轴进行；被拒绝的只剩「语法写不出来的东西」——畸形括号仍是语法错。
/// 这条测试替换了旧的「秩 ≥ 3 一律拒绝」期望，覆盖没有减少，只是口径推进了一秩。
#[test]
fn rank_three_is_expressed_and_checked_not_rejected_at_the_ceiling() {
    // 匿名秩 3 能解析、能检查、能求值。
    let formula = crate::parser::parse_one(
        "formula third<u>(x: u[,,]) -> u = sqrt(sum(x .* x))",
    )
    .expect("`u[,,]` 必须是合法的秩 3 类型标注");
    assert_eq!(formula.params[0].ty.rank, Rank::Tensor(3));
    assert_eq!(formula.params[0].ty.rank.arity(), 3);
    assert_eq!(formula.params[0].ty.label(), "u[,,]");
    // 命名轴秩 3：`u[a,b,c]`，轴名绑进体内可用。
    let named = crate::parser::parse_one(
        "formula named3<u>(x: u[a,b,c]) -> u[a,b] = sum(x, c)",
    )
    .unwrap();
    assert_eq!(named.params[0].ty.axes, vec!["a", "b", "c"]);
    assert_eq!(named.ret.rank, Rank::Matrix);
    let lib = Library::from_sources(&[
        "formula third<u>(x: u[,,]) -> u = sqrt(sum(x .* x))",
        "formula named3<u>(x: u[a,b,c]) -> u[a,b] = sum(x, c)",
    ])
    .unwrap();
    // 2×2×2 全 1：全体归约 sqrt(8)；沿 c 归约给出 2×2 的全 2。
    let block = crate::Tensor {
        axes: vec![
            crate::Axis::anonymous(2),
            crate::Axis::anonymous(2),
            crate::Axis::anonymous(2),
        ],
        data: vec![1.0; 8],
    };
    assert_eq!(
        lib.eval("third", &[Value::Tensor(block.clone())]).unwrap().unwrap(),
        Value::Scalar(8.0f64.sqrt())
    );
    let named_block = crate::Tensor {
        axes: vec![
            crate::Axis::named("a", 2),
            crate::Axis::named("b", 2),
            crate::Axis::named("c", 2),
        ],
        data: vec![1.0; 8],
    };
    let reduced = lib
        .eval("named3", &[Value::Tensor(named_block)])
        .unwrap()
        .unwrap();
    match reduced {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), vec![2, 2]);
            assert_eq!(
                tensor
                    .axes
                    .iter()
                    .map(|axis| axis.name.clone())
                    .collect::<Vec<_>>(),
                vec![Some("a".to_string()), Some("b".to_string())]
            );
            assert!(tensor.data.iter().all(|item| *item == 2.0));
        }
        other => panic!("命名轴秩 3 沿轴归约应给出带名字的结果，收到 {other:?}"),
    }
    // 语法闸仍然点名畸形写法：轴槽位里不是标识符 / 逗号 / 右括号。
    let error = crate::parser::parse_one("formula bad(x: u[2]) -> scalar = x").unwrap_err();
    assert_eq!(error.kind, "syntax");
    assert!(error.message.contains("轴槽位"), "{}", error.message);
    // 同一类型里命名轴重复仍然是错误（不静默合并两条同名轴）。
    let error = crate::parser::parse_one("formula bad(x: u[t,t]) -> scalar = x").unwrap_err();
    assert_eq!(error.kind, "syntax");
    assert!(error.message.contains("重复声明"), "{}", error.message);
}

#[test]
fn rank_accepts_are_lower_bounds_extended_to_arity_three() {
    // 声明秩是下限的口径延续到秩 3：`u[]` 参数能接秩 3 载荷（全体归约），
    // 反向（秩 3 声明接秩 2 实参）不成立。
    assert!(Rank::Vector.accepts(Rank::Tensor(3)));
    assert!(Rank::Matrix.accepts(Rank::Tensor(3)));
    assert!(!Rank::Tensor(3).accepts(Rank::Matrix));
    assert_eq!(Rank::Tensor(3).suffix(), "[,,]");
    assert_eq!(Rank::Tensor(4).label(), "秩 4 张量");
}

#[test]
fn rank_2_kernels_return_the_axis_readings_computed_independently() {
    let lib = Library::from_sources(&[
        "formula rows<u>(x: u[,]) -> u[] = norm_rows(x)",
        "formula cols<u>(x: u[,]) -> u[] = norm_cols(x)",
        "formula mean0<u>(x: u[,]) -> u[] = mean_axis0(x)",
        "formula var0<u>(x: u[,]) -> u*u[] = var_axis0(x, 0)",
        "formula var1<u>(x: u[,]) -> u*u[] = var_axis0(x, 1)",
    ])
    .unwrap();
    // 独立算出的期望（逐行 / 逐列标量算式）：
    //   行范数 sqrt(1+4)=2.23606797749979、sqrt(9+16)=5、sqrt(25+49)=8.602325267042627
    //   列范数 sqrt(1+9+25)=5.916079783099616、sqrt(4+16+49)=8.306623862918075
    //   逐列均值 (1+3+5)/3=3、(2+4+7)/3=4.333333333333333
    //   逐列总体方差 8/3=2.6666666666666665、((2−13/3)²+(4−13/3)²+(7−13/3)²)/3=4.222222222222222
    assert_eq!(
        lib.eval("rows", &[stack_3x2()]).unwrap().unwrap(),
        Value::Vector(vec![2.23606797749979, 5.0, 8.602325267042627])
    );
    assert_eq!(
        lib.eval("cols", &[stack_3x2()]).unwrap().unwrap(),
        Value::Vector(vec![5.916079783099616, 8.306623862918075])
    );
    assert_eq!(
        lib.eval("mean0", &[stack_3x2()]).unwrap().unwrap(),
        Value::Vector(vec![3.0, 4.333333333333333])
    );
    assert_eq!(
        lib.eval("var0", &[stack_3x2()]).unwrap().unwrap(),
        Value::Vector(vec![2.6666666666666665, 4.222222222222222])
    );
    assert_eq!(
        lib.eval("var1", &[stack_3x2()]).unwrap().unwrap(),
        Value::Vector(vec![4.0, 6.333333333333333])
    );
    // 秩 2 的轴读数单位仍是类型给出的：`var0<u>(x: u[,]) -> u*u[]` 在 count 上是 count^2。
    assert_eq!(
        lib.return_unit_ranked("var0", &[shaped("count", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count^2")
    );
    assert_eq!(
        lib.return_unit_ranked("rows", &[shaped("param_norm", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("param_norm")
    );
}

#[test]
fn count_zero_is_an_element_count_predicate_at_either_rank() {
    let lib = Library::from_sources(&[
        "formula flat_zeros<u>(x: u[]) -> count = count_zero(x)",
        "formula shaped_zeros<u>(x: u[,]) -> count = count_zero(x)",
        "formula share_of_zeros<u>(x: u[,]) -> share = count_zero(x) / size(x)",
    ])
    .unwrap();
    assert_eq!(
        lib.eval("flat_zeros", &[Value::Vector(vec![0.0, 1.0, 0.0, 2.0])])
            .unwrap()
            .unwrap(),
        Value::Scalar(2.0)
    );
    assert_eq!(
        lib.eval(
            "shaped_zeros",
            &[Value::Matrix {
                rows: 2,
                cols: 3,
                data: vec![0.0, 1.0, 0.0, 2.0, 0.0, 3.0],
            }]
        )
        .unwrap()
        .unwrap(),
        Value::Scalar(3.0)
    );
    // 零元素占比：公式给出 `share`，不是 Rust 里的算子常数。
    assert_eq!(
        lib.eval(
            "share_of_zeros",
            &[Value::Matrix {
                rows: 2,
                cols: 3,
                data: vec![0.0, 1.0, 0.0, 2.0, 0.0, 3.0],
            }]
        )
        .unwrap()
        .unwrap(),
        Value::Scalar(0.5)
    );
    assert_eq!(
        lib.return_unit_ranked("shaped_zeros", &[shaped("param_norm", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::Count
    );
}

#[test]
fn sum_size_mean_and_median_on_a_rank_2_value_reduce_every_element() {
    // 已声明的口径：`sum` / `size` / `mean` / `median` 对秩 2 都是**全体元素**归约
    // （`size` 给元素总数，`mean` = 全体和 / 全体数，`median` = 全体元素的中位）。
    // 按轴的归约有各自的名字（`mean_axis0`），不会被这些内核悄悄替代。
    let lib = Library::from_sources(&[
        "formula total<u>(x: u[]) -> u = sum(x)",
        "formula count_all(x: scalar[]) -> count = size(x)",
        "formula frobenius<u>(x: u[]) -> u = sqrt(sum(x .* x))",
        "formula mean_all<u>(x: u[]) -> u = mean(x)",
        "formula median_all<u>(x: u[]) -> u = median(x)",
    ])
    .unwrap();
    let block = Value::Matrix {
        rows: 2,
        cols: 3,
        data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    };
    assert_eq!(
        lib.eval("total", std::slice::from_ref(&block)).unwrap().unwrap(),
        Value::Scalar(21.0)
    );
    assert_eq!(
        lib.eval("count_all", std::slice::from_ref(&block)).unwrap().unwrap(),
        Value::Scalar(6.0)
    );
    // 独立算出：sqrt(1+4+9+16+25+36) = sqrt(91) = 9.539392014169456。
    assert_eq!(
        lib.eval("frobenius", std::slice::from_ref(&block)).unwrap().unwrap(),
        Value::Scalar(9.539392014169456)
    );
    assert_eq!(
        lib.eval("mean_all", std::slice::from_ref(&block)).unwrap().unwrap(),
        Value::Scalar(3.5)
    );
    assert_eq!(
        lib.eval("median_all", std::slice::from_ref(&block)).unwrap().unwrap(),
        Value::Scalar(3.5)
    );
}

#[test]
fn a_rank_2_kernel_refuses_a_rank_1_operand_and_names_formula_kernel_and_both_ranks() {
    for (kernel, source) in [
        (
            "norm_rows",
            "formula bad_rows<u>(x: u[]) -> u[] = norm_rows(x)",
        ),
        (
            "norm_cols",
            "formula bad_cols<u>(x: u[]) -> u[] = norm_cols(x)",
        ),
        (
            "mean_axis0",
            "formula bad_mean<u>(x: u[]) -> u[] = mean_axis0(x)",
        ),
        (
            "var_axis0",
            "formula bad_var<u>(x: u[]) -> u*u[] = var_axis0(x, 0)",
        ),
    ] {
        let error = Library::from_sources(&[source]).unwrap_err();
        assert_eq!(error.kind, "unit", "{kernel}：{}", error.message);
        assert!(error.message.contains("bad_"), "{kernel}：{}", error.message);
        assert!(
            error.message.contains(kernel),
            "必须点名是哪个内核：{}",
            error.message
        );
        assert!(
            error.message.contains("秩 2") && error.message.contains("秩 1"),
            "必须给出需要哪一秩、实参是哪一秩：{}",
            error.message
        );
    }
}

#[test]
fn a_rank_mismatch_between_elementwise_operands_is_a_compile_time_error_naming_both_ranks() {
    for body in ["x .* y", "x + y", "x - y", "x * y", "x / y"] {
        let source = format!("formula bad<u>(x: u[], y: u[,]) -> u[] = {body}");
        let error = Library::from_sources(&[&source]).unwrap_err();
        assert_eq!(error.kind, "unit", "`{body}`：{}", error.message);
        assert!(error.message.contains("bad"), "`{body}`：{}", error.message);
        assert!(
            error.message.contains("秩 1") && error.message.contains("秩 2"),
            "`{body}` 的报错必须两侧秩都给：{}",
            error.message
        );
    }
    // 同秩的两条轴可以逐元素运算；标量在一条侧仍然广播（与今天的 `.*` / `*` 同口径）。
    let lib = Library::from_sources(&[
        "formula scaled<u>(x: u[,]) -> u[,] = x * 2",
        "formula elementwise<u>(x: u[,], y: u[,]) -> u[,] = x .* y",
    ])
    .unwrap();
    let square = || Value::Matrix {
        rows: 2,
        cols: 2,
        data: vec![1.0, 2.0, 3.0, 4.0],
    };
    assert_eq!(
        lib.eval("scaled", &[square()]).unwrap().unwrap(),
        Value::Matrix {
            rows: 2,
            cols: 2,
            data: vec![2.0, 4.0, 6.0, 8.0],
        }
    );
    assert_eq!(
        lib.eval(
            "elementwise",
            &[
                square(),
                Value::Matrix {
                    rows: 2,
                    cols: 2,
                    data: vec![2.0, 2.0, 2.0, 2.0],
                },
            ]
        )
        .unwrap()
        .unwrap(),
        Value::Matrix {
            rows: 2,
            cols: 2,
            data: vec![2.0, 4.0, 6.0, 8.0],
        }
    );
}

#[test]
fn a_call_site_below_the_declared_rank_is_rejected_instead_of_flattened() {
    let lib = Library::from_sources(&[
        "formula rows<u>(x: u[,]) -> u[] = norm_rows(x)",
        "formula frobenius<u>(x: u[]) -> u = sqrt(sum(x .* x))",
    ])
    .unwrap();
    // 秩 1 实参喂 `u[,]` 参数：类型不成立，绝不静默 reshape。
    let error = lib
        .return_unit_ranked("rows", &[shaped("param_norm", Rank::Vector)])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
    assert!(error.message.contains("秩 1"), "{error}");
    assert!(error.message.contains("秩 2"), "{error}");
    // 秩 2 实参喂 `u[]` 参数：合法——体的数学是归约内核（`.*` + `sum` + `sqrt`），
    // 对任意 ≥1 的秩都有定义（全体归约的口径写在 eval 的文档里）。
    assert_eq!(
        lib.return_unit_ranked("frobenius", &[shaped("param_norm", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("param_norm")
    );
}

#[test]
fn mixing_ranks_in_an_elementwise_operation_is_a_structured_value_error() {
    // 声明同秩的两个参数收到不同秩的**实值**（秩闸只看声明，这里锁求值端）：
    // 报错点名两侧秩，绝不展平成 6 个元素相加。
    let lib = Library::from_sources(&["formula both<u>(x: u[], y: u[]) -> u[] = x + y"]).unwrap();
    let error = lib
        .eval(
            "both",
            &[
                Value::Vector(vec![1.0, 2.0]),
                Value::Matrix {
                    rows: 1,
                    cols: 2,
                    data: vec![3.0, 4.0],
                },
            ],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value", "{error}");
    assert!(error.message.contains("秩 1"), "{error}");
    assert!(error.message.contains("秩 2"), "{error}");
}

#[test]
fn binding_a_rank_1_value_to_a_rank_2_parameter_is_a_value_error_naming_both_ranks() {
    let lib = Library::from_sources(&["formula rows<u>(x: u[,]) -> u[] = norm_rows(x)"]).unwrap();
    let error = lib
        .eval("rows", &[Value::Vector(vec![1.0, 2.0, 3.0])])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value", "{error}");
    assert!(error.message.contains("秩 2"), "{error}");
    assert!(error.message.contains("秩 1"), "{error}");
}

#[test]
fn a_scalar_formula_lifts_over_a_rank_2_value_and_keeps_the_dims() {
    // 标量公式的数组提升覆盖秩 2：逐元素求值，形状不变（不是展平）。
    let lib = Library::from_sources(&["formula triple<u>(x: u) -> u = x * 3"]).unwrap();
    assert_eq!(
        lib.eval(
            "triple",
            &[Value::Matrix {
                rows: 2,
                cols: 2,
                data: vec![1.0, 2.0, 3.0, 4.0],
            }]
        )
        .unwrap()
        .unwrap(),
        Value::Matrix {
            rows: 2,
            cols: 2,
            data: vec![3.0, 6.0, 9.0, 12.0],
        }
    );
}

#[test]
fn dot_needs_the_same_rank_and_dims_on_both_sides() {
    let lib = Library::from_sources(&["formula d<u,v>(x: u[], y: v[]) -> u*v = dot(x, y)"]).unwrap();
    // 同形矩阵：逐元素乘后全体求和（与秩 1 同一条归约口径）。
    let square = || Value::Matrix {
        rows: 2,
        cols: 2,
        data: vec![1.0, 2.0, 3.0, 4.0],
    };
    // 独立算出：1*1 + 2*2 + 3*3 + 4*4 = 30。
    assert_eq!(
        lib.eval("d", &[square(), square()]).unwrap().unwrap(),
        Value::Scalar(30.0)
    );
    let error = lib
        .eval(
            "d",
            &[square(), Value::Vector(vec![1.0, 2.0, 3.0, 4.0])],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value", "{error}");
    assert!(error.message.contains("秩 2") && error.message.contains("秩 1"), "{error}");
}

#[test]
fn the_shipped_library_defines_the_shaped_slice_formulas() {
    let lib = library();
    for name in [
        "slice_row_norm",
        "slice_col_norm",
        "slice_norm_ratio",
        "slice_sparsity",
        "slice_stack_mean",
        "slice_stack_variance",
    ] {
        assert!(lib.get(name).is_some(), "工程公式库缺 `{name}`");
    }
    // 单位全部来自类型实例化：秩 2 的 `param_norm` 块给出 `param_norm[]` 的逐行读数。
    assert_eq!(
        lib.return_unit_ranked("slice_row_norm", &[shaped("param_norm", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("param_norm")
    );
    assert_eq!(
        lib.return_unit_ranked("slice_col_norm", &[shaped("param_norm", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("param_norm")
    );
    assert_eq!(
        lib.return_unit_ranked("slice_sparsity", &[shaped("param_norm", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("share")
    );
    assert_eq!(
        lib.return_unit_ranked("slice_stack_mean", &[shaped("vector_norm", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("vector_norm")
    );
    // 设计 §3.2 把 `vector.cov_diag` 的单位写成「专属（variance）」；公式代数把它给出为
    // **操作数单位的平方**（与 `slice_dot -> u*v` 同一口径）。操作数单位本身就叫
    // `variance^(1/2)` 时，读数标签正好是 `variance`。
    assert_eq!(
        lib.return_unit_ranked("slice_stack_variance", &[shaped("vector_norm", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("vector_norm^2")
    );
    assert_eq!(
        lib.return_unit_ranked("slice_stack_variance", &[shaped("variance^(1/2)", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("variance")
    );
    assert_eq!(
        lib.return_unit_ranked(
            "slice_norm_ratio",
            &[shaped("param_norm", Rank::Vector), shaped("param_norm", Rank::Vector)]
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("ratio")
    );
    // 秩闸在类型层：秩 1 的切片喂不进 `slice_row_norm`。
    assert!(lib
        .return_unit_ranked("slice_row_norm", &[shaped("param_norm", Rank::Vector)])
        .unwrap()
        .is_err());
}
