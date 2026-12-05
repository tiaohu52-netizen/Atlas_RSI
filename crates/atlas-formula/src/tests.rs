//! 公式编译器的单元测试：语法 / 单位代数 / 多态 / 求值 / 工程公式库。

use atlas_core::Unit;

use crate::{library, ArgType, Library, Value};

fn arg(unit: &str, array: bool) -> ArgType {
    ArgType {
        unit: Unit::from_name(unit),
        array,
    }
}

#[test]
fn parses_a_formula_and_evaluates_it() {
    let lib = Library::from_sources(&["formula double(x: scalar) -> scalar = x * 2"]).unwrap();
    let value = lib.eval("double", &[Value::Scalar(3.0)]).unwrap().unwrap();
    assert_eq!(value, Value::Scalar(6.0));
}

#[test]
fn syntax_errors_carry_a_position_and_kind() {
    let error = Library::from_sources(&["formula broken(x: scalar) -> scalar = x +"]).unwrap_err();
    assert_eq!(error.kind, "syntax");
    assert!(error.pos < usize::MAX);
}

#[test]
fn undeclared_names_are_open_units_not_type_variables() {
    // 单位词表开放：没在 `formula<...>` 里声明的名字按单位处理，不报错也不猜测。
    let lib = Library::from_sources(&["formula same(x: widget) -> widget = x"]).unwrap();
    assert_eq!(
        lib.return_unit("same", &[arg("widget", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("widget")
    );
}

#[test]
fn dimension_mismatch_is_rejected_at_compile_time() {
    // 不同维度的加法。
    let error =
        Library::from_sources(&["formula bad(x: count, y: ratio) -> count = x + y"]).unwrap_err();
    assert_eq!(error.kind, "unit");

    // 返回类型与体不同维。
    let error = Library::from_sources(&["formula bad(x: count) -> ratio = x"]).unwrap_err();
    assert_eq!(error.kind, "unit");
}

#[test]
fn root_declared_to_return_the_original_unit_requires_dimensionless_input() {
    let lib = Library::from_sources(&[
        "formula root_same<u>(x: u[]) -> u = sqrt(sum(x))",
    ]).unwrap();
    assert!(lib.return_unit("root_same", &[arg("scalar", true)]).unwrap().is_ok());
    assert!(lib.return_unit("root_same", &[arg("count", true)]).unwrap().is_err());
}

#[test]
fn unknown_names_and_arities_are_typed_errors() {
    let error = Library::from_sources(&["formula bad(x: scalar) -> scalar = nope(x)"]).unwrap_err();
    assert_eq!(error.kind, "unknown_name");

    let error = Library::from_sources(&[
        "formula f(x: scalar) -> scalar = x",
        "formula bad(x: scalar) -> scalar = f(x, x)",
    ])
    .unwrap_err();
    assert_eq!(error.kind, "arity");
}

#[test]
fn elementwise_and_reductions_work_on_vectors() {
    let lib = Library::from_sources(&[
        "formula total<u>(x: u[]) -> u = sum(x)",
        "formula square(x: scalar[]) -> scalar[] = x .* x",
        "formula norm_all<u>(x: u[]) -> u = sqrt(sum(x .* x))",
    ])
    .unwrap();
    let vector = Value::Vector(vec![3.0, 4.0]);
    assert_eq!(
        lib.eval("total", std::slice::from_ref(&vector))
            .unwrap()
            .unwrap(),
        Value::Scalar(7.0)
    );
    assert_eq!(
        lib.eval("square", std::slice::from_ref(&vector))
            .unwrap()
            .unwrap(),
        Value::Vector(vec![9.0, 16.0])
    );
    assert_eq!(
        lib.eval("norm_all", &[vector]).unwrap().unwrap(),
        Value::Scalar(5.0)
    );
}

#[test]
fn zero_denominator_and_negative_sqrt_are_errors() {
    let lib = Library::from_sources(&[
        "formula ratio_of<u>(a: u, b: u) -> ratio = a / b",
        "formula root(x: scalar) -> scalar = sqrt(x)",
    ])
    .unwrap();
    let error = lib
        .eval("ratio_of", &[Value::Scalar(1.0), Value::Scalar(0.0)])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value");
    let error = lib
        .eval("root", &[Value::Scalar(-1.0)])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value");
}

/// `eigvalsh` 金标：谱由构造给出（旋转相似变换不改变特征值），不是另一个实现的输出。
#[test]
fn eigvalsh_recovers_a_planted_spectrum() {
    let lib = Library::from_sources(&["formula eigs<u>(x: u[,]) -> u[] = eigvalsh(x)"]).unwrap();
    let n = 4usize;
    let planted = [0.5, 1.5, 2.0, 4.0];
    // Q = 若干 Givens 旋转的乘积（正交矩阵，按构造）。
    let mut q = vec![0.0; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for (p, r, theta) in [(0usize, 2usize, 0.3f64), (1, 3, 0.7), (0, 1, 1.1)] {
        let (c, s) = (theta.cos(), theta.sin());
        for k in 0..n {
            let a = q[k * n + p];
            let b = q[k * n + r];
            q[k * n + p] = c * a - s * b;
            q[k * n + r] = s * a + c * b;
        }
    }
    // A = Q diag(planted) Qᵀ；构造上对称，逐项乘法的舍入在两个下标的和里相同。
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut total = 0.0;
            for k in 0..n {
                total += q[i * n + k] * planted[k] * q[j * n + k];
            }
            a[i * n + j] = total;
        }
    }
    let value = lib
        .eval("eigs", &[Value::Matrix { rows: n, cols: n, data: a }])
        .unwrap()
        .unwrap();
    let Value::Vector(actual) = value else {
        panic!("eigvalsh 应返回向量，得到 {value:?}");
    };
    assert_eq!(actual.len(), n);
    for (got, want) in actual.iter().zip(planted.iter()) {
        assert!(
            (got - want).abs() < 1e-9,
            "谱回收失败：{actual:?} vs 种植 {planted:?}"
        );
    }
}

/// `eigvalsh` 金标：−1/2/−1 三对角（1D Laplacian）的特征值闭式
/// `λ_k = 2 − 2cos(kπ/(n+1))`，与 Jacobi 实现无关。
#[test]
fn eigvalsh_matches_tridiagonal_closed_form() {
    let lib = Library::from_sources(&["formula eigs<u>(x: u[,]) -> u[] = eigvalsh(x)"]).unwrap();
    let n = 5usize;
    let mut data = vec![0.0; n * n];
    for i in 0..n {
        data[i * n + i] = 2.0;
        if i + 1 < n {
            data[i * n + i + 1] = -1.0;
            data[(i + 1) * n + i] = -1.0;
        }
    }
    let expected: Vec<f64> = (1..=n)
        .map(|k| 2.0 - 2.0 * (k as f64 * std::f64::consts::PI / (n as f64 + 1.0)).cos())
        .collect();
    let value = lib
        .eval("eigs", &[Value::Matrix { rows: n, cols: n, data }])
        .unwrap()
        .unwrap();
    let Value::Vector(actual) = value else {
        panic!("eigvalsh 应返回向量，得到 {value:?}");
    };
    for (got, want) in actual.iter().zip(expected.iter()) {
        assert!(
            (got - want).abs() < 1e-9,
            "三对角谱失败：{actual:?} vs 闭式 {expected:?}"
        );
    }
}

/// `eigvalsh` 的诚实边界：不对称输入点名拒，不静默对称化后交结果。
#[test]
fn eigvalsh_rejects_asymmetric_instead_of_symmetrizing() {
    let lib = Library::from_sources(&["formula eigs<u>(x: u[,]) -> u[] = eigvalsh(x)"]).unwrap();
    let error = lib
        .eval(
            "eigs",
            &[Value::Matrix {
                rows: 2,
                cols: 2,
                data: vec![1.0, 2.0, 0.0, 1.0],
            }],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value");
    assert!(error.message.contains("不对称"), "{}", error.message);
}

/// 函数是关系：`norm` 对**所有**单位成立，不是只有 scalar。
#[test]
fn norm_is_polymorphic_over_units() {
    let lib = library();
    assert_eq!(
        lib.return_unit("slice_norm", &[arg("count", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count")
    );
    assert_eq!(
        lib.return_unit("slice_norm", &[arg("scalar", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("scalar")
    );
}

/// 调用方显式把返回声明为无量纲时，约束属于该定义，不影响一般的点积。
#[test]
fn explicitly_dimensionless_dot_is_restricted_by_its_declared_type() {
    let lib =
        Library::from_sources(&["formula scalar_dot<u>(x: u[], y: u[]) -> scalar = dot(x, y)"])
            .unwrap();
    assert!(lib
        .return_unit("scalar_dot", &[arg("scalar", true), arg("scalar", true)])
        .unwrap()
        .is_ok());
    let error = lib
        .return_unit("scalar_dot", &[arg("count", true), arg("count", true)])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit");
}

/// 份额要求两侧同一种量；不同单位不能相除成份额。
#[test]
fn affordance_requires_the_same_kind_on_both_sides() {
    let lib = library();
    assert_eq!(
        lib.return_unit(
            "slice_affordance",
            &[arg("count", false), arg("count", false)]
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("share")
    );
    assert_eq!(
        lib.return_unit(
            "slice_affordance",
            &[arg("scalar", false), arg("scalar", false)]
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("share")
    );
    assert!(lib
        .return_unit(
            "slice_affordance",
            &[arg("count", false), arg("ratio", false)]
        )
        .unwrap()
        .is_err());
}

/// 字面量随上下文取单位：`clamp(x, 0, 1)` 不逼出无量纲。
#[test]
fn literals_adopt_the_neighbouring_unit() {
    let lib = Library::from_sources(&["formula bounded<u>(x: u) -> u = clamp(x, 0, 1)"]).unwrap();
    assert_eq!(
        lib.return_unit("bounded", &[arg("count", false)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count")
    );
}

#[test]
fn the_shipped_library_compiles_and_matches_analytic_values() {
    let lib = library();
    let a = Value::Vector(vec![3.0, 4.0]);
    let b = Value::Vector(vec![-4.0, 3.0]);

    assert_eq!(
        lib.eval("slice_norm", std::slice::from_ref(&a))
            .unwrap()
            .unwrap(),
        Value::Scalar(5.0)
    );
    assert_eq!(
        lib.eval("slice_dot", &[a.clone(), b.clone()])
            .unwrap()
            .unwrap(),
        Value::Scalar(0.0)
    );
    assert_eq!(
        lib.eval("slice_cos", &[a.clone(), b.clone()])
            .unwrap()
            .unwrap(),
        Value::Scalar(0.0)
    );
    let align = lib
        .eval("slice_align", &[a.clone(), b.clone()])
        .unwrap()
        .unwrap();
    match align {
        Value::Scalar(value) => assert!((value - std::f64::consts::SQRT_2).abs() < 1e-12),
        other => panic!("align 应为标量，收到 {other:?}"),
    }
    let projected = lib
        .eval("slice_proj", &[a.clone(), Value::Vector(vec![1.0, 0.0])])
        .unwrap()
        .unwrap();
    assert_eq!(projected, Value::Vector(vec![3.0, 0.0]));
    assert_eq!(
        lib.eval(
            "slice_affordance",
            &[Value::Scalar(10.0), Value::Scalar(5.0)]
        )
        .unwrap()
        .unwrap(),
        Value::Scalar(0.5)
    );
}

#[test]
fn the_library_covers_the_slice_ops_it_replaces() {
    let lib = library();
    for name in [
        "slice_diff",
        "slice_norm",
        "slice_dot",
        "slice_cos",
        "slice_proj",
        "slice_align",
        "slice_affordance",
    ] {
        assert!(lib.get(name).is_some(), "公式库缺 {name}");
    }
    assert_eq!(
        lib.return_unit("slice_cos", &[arg("scalar", true), arg("scalar", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("cosine")
    );
    assert_eq!(
        lib.return_unit("slice_align", &[arg("scalar", true), arg("scalar", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("ratio")
    );
}

/// 标量公式的数组提升：一条 `ratio(x: u, y: u)` 同时覆盖标量与数组。
#[test]
fn scalar_formulas_lift_over_arrays() {
    let lib = library();
    assert_eq!(
        lib.return_unit("ratio", &[arg("count", true), arg("count", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("ratio")
    );
    assert_eq!(
        lib.eval(
            "ratio",
            &[
                Value::Vector(vec![2.0, 4.0]),
                Value::Vector(vec![1.0, 2.0])
            ]
        )
        .unwrap()
        .unwrap(),
        Value::Vector(vec![2.0, 2.0])
    );
    // 标量实参广播。
    assert_eq!(
        lib.eval("ratio", &[Value::Vector(vec![2.0, 4.0]), Value::Scalar(2.0)])
            .unwrap()
            .unwrap(),
        Value::Vector(vec![1.0, 2.0])
    );
    // 逐元素零分母仍然是错误，不是 NaN。
    let error = lib
        .eval(
            "ratio",
            &[Value::Vector(vec![1.0]), Value::Vector(vec![0.0])],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value");
}

/// 用户自定义的标量公式同样自动提升，不需要为数组另写一条。
#[test]
fn user_scalar_formulas_lift_too() {
    let lib = Library::from_sources(&["formula triple<u>(x: u) -> u = x * 3"]).unwrap();
    assert_eq!(
        lib.eval("triple", &[Value::Vector(vec![1.0, 2.0])])
            .unwrap()
            .unwrap(),
        Value::Vector(vec![3.0, 6.0])
    );
    assert_eq!(
        lib.return_unit("triple", &[arg("count", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count")
    );
}

/// mean / median 是与 `sum` 同一条类型规则的内核归约（数组 → 元素单位）；
/// min / max 除二元标量形式外，也接受单数组参数的归约形式。
#[test]
fn reduction_kernels_type_like_sum_and_match_hand_written_values() {
    let lib = Library::from_sources(&[
        "formula mean_of<u>(x: u[]) -> u = mean(x)",
        "formula median_of<u>(x: u[]) -> u = median(x)",
        "formula max_of<u>(x: u[]) -> u = max(x)",
        "formula min_of<u>(x: u[]) -> u = min(x)",
    ])
    .unwrap();
    let four = Value::Vector(vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        lib.eval("mean_of", std::slice::from_ref(&four)).unwrap().unwrap(),
        Value::Scalar(2.5)
    );
    assert_eq!(
        lib.eval("median_of", std::slice::from_ref(&four)).unwrap().unwrap(),
        Value::Scalar(2.5)
    );
    assert_eq!(
        lib.eval("max_of", std::slice::from_ref(&four)).unwrap().unwrap(),
        Value::Scalar(4.0)
    );
    assert_eq!(
        lib.eval("min_of", std::slice::from_ref(&four)).unwrap().unwrap(),
        Value::Scalar(1.0)
    );
    // 与旧手写聚合逐位一致：同样的求和顺序、同样的除数。
    let expected_mean = [0.1, 0.2, 0.3].iter().sum::<f64>() / 3.0;
    assert_eq!(
        lib.eval("mean_of", &[Value::Vector(vec![0.1, 0.2, 0.3])]).unwrap().unwrap(),
        Value::Scalar(expected_mean)
    );
    // 奇数长度取中位元素；排序语义与旧手写实现一致（total_cmp）。
    assert_eq!(
        lib.eval("median_of", &[Value::Vector(vec![5.0, -2.0, 3.0])]).unwrap().unwrap(),
        Value::Scalar(3.0)
    );
    // 单位由类型规则给出，不是白名单：数组归约回到元素单位。
    assert_eq!(
        lib.return_unit("mean_of", &[arg("count", true)]).unwrap().unwrap(),
        Unit::from_name("count")
    );
    assert_eq!(
        lib.return_unit("median_of", &[arg("nat/token", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("nat/token")
    );
    // 空数组没有定义，报 value 错，不补默认值。
    for name in ["mean_of", "median_of", "max_of", "min_of"] {
        let error = lib
            .eval(name, &[Value::Vector(Vec::new())])
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind, "value", "{name} 对空数组必须报 value 错");
    }
}

/// 估计量声明为数据：`observation_fn.estimator` 按名字解析到 `estimator_<名字>` 公式。
#[test]
fn estimator_formulas_ship_in_the_library_as_data() {
    let lib = library();
    for name in [
        "estimator_mean",
        "estimator_sum",
        "estimator_median",
        "estimator_max",
        "estimator_min",
    ] {
        assert!(lib.get(name).is_some(), "公式库缺 {name}");
    }
    let four = Value::Vector(vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        lib.eval("estimator_mean", std::slice::from_ref(&four))
            .unwrap()
            .unwrap(),
        Value::Scalar(2.5)
    );
    assert_eq!(
        lib.eval("estimator_sum", std::slice::from_ref(&four))
            .unwrap()
            .unwrap(),
        Value::Scalar(10.0)
    );
    assert_eq!(
        lib.eval("estimator_median", std::slice::from_ref(&four))
            .unwrap()
            .unwrap(),
        Value::Scalar(2.5)
    );
    assert_eq!(
        lib.eval("estimator_max", std::slice::from_ref(&four)).unwrap().unwrap(),
        Value::Scalar(4.0)
    );
    assert_eq!(
        lib.eval("estimator_min", std::slice::from_ref(&four)).unwrap().unwrap(),
        Value::Scalar(1.0)
    );
    assert_eq!(
        lib.return_unit("estimator_mean", &[arg("nat/token", true)])
            .unwrap()
            .unwrap(),
        Unit::from_name("nat/token")
    );
}

#[test]
fn linear_formula_inversion_is_conservative() {
    use std::collections::BTreeMap;

    use crate::solve::solve_linear;

    let lib = Library::from_sources(&[
        "formula triple(x: scalar) -> scalar = 3 * x",
        "formula affine(a: scalar, x: scalar, b: scalar) -> scalar = a * x + b",
        "formula shifted(x: scalar) -> scalar = x / 4 + 2",
        "formula nonlinear(x: scalar) -> scalar = x * x",
        "formula reciprocal(x: scalar) -> scalar = 1 / x",
    ])
    .unwrap();

    let env = BTreeMap::new();
    let triple = lib.get("triple").unwrap();
    assert_eq!(solve_linear(triple, "x", &env, &lib, 15.0), Some(5.0));

    let mut affine_env = BTreeMap::new();
    affine_env.insert("a".into(), 2.0);
    affine_env.insert("b".into(), 1.0);
    let affine = lib.get("affine").unwrap();
    assert_eq!(
        solve_linear(affine, "x", &affine_env, &lib, 7.0),
        Some(3.0)
    );

    let shifted = lib.get("shifted").unwrap();
    assert_eq!(solve_linear(shifted, "x", &env, &lib, 4.0), Some(8.0));

    // 非线性、除数是变量、缺环境值：返回 None，不猜。
    assert_eq!(
        solve_linear(lib.get("nonlinear").unwrap(), "x", &env, &lib, 9.0),
        None
    );
    assert_eq!(
        solve_linear(lib.get("reciprocal").unwrap(), "x", &env, &lib, 0.5),
        None
    );
    assert_eq!(solve_linear(triple, "x", &env, &lib, f64::NAN), None);
}

#[test]
fn axis_kernels_are_a_subset_of_builtins() {
    use crate::check::AXIS_KERNELS;
    use crate::eval::BUILTINS;
    let unknown: Vec<&str> = AXIS_KERNELS
        .iter()
        .copied()
        .filter(|name| !BUILTINS.contains(name))
        .collect();
    assert!(
        unknown.is_empty(),
        "AXIS_KERNELS 里有不在 BUILTINS 的原语：{unknown:?}；两张表必须同源"
    );
    let mut names = BUILTINS.to_vec();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), BUILTINS.len(), "BUILTINS 有重复项");

    use crate::eval::ARRAY_KERNELS;
    let unknown: Vec<&str> = ARRAY_KERNELS
        .iter()
        .copied()
        .filter(|name| !BUILTINS.contains(name))
        .collect();
    assert!(
        unknown.is_empty(),
        "ARRAY_KERNELS 里有不在 BUILTINS 的原语：{unknown:?}；两张表必须同源"
    );
    let mut array_names = ARRAY_KERNELS.to_vec();
    array_names.sort_unstable();
    array_names.dedup();
    assert_eq!(
        array_names.len(),
        ARRAY_KERNELS.len(),
        "ARRAY_KERNELS 有重复项"
    );
}

mod normalize;
mod rank;
mod tensor;
mod single_source;

/// `svdvals` 金标（闭式）：对角阵的奇异值就是 |对角元|（exact_diagonal 短路）。
#[test]
fn svdvals_diagonal_matrix_exact() {
    let lib = Library::from_sources(&["formula sv<u>(x: u[,]) -> u[] = svdvals(x)"]).unwrap();
    let value = lib
        .eval(
            "sv",
            &[Value::Matrix {
                rows: 3,
                cols: 3,
                data: vec![4.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.5],
            }],
        )
        .unwrap()
        .unwrap();
    let Value::Vector(values) = value else {
        panic!("svdvals 应返回向量，得到 {value:?}");
    };
    assert_eq!(values, vec![4.0, 3.0, 0.5], "降序 |对角元|，符号不进入奇异值");
}

/// `svdvals` 金标（闭式）：非对称 2×2 [[1,1],[0,1]] 的奇异值是
/// √((3±√5)/2)——AᵀA=[[1,1],[1,2]] 的特征值开方，numpy.linalg.svd 同口径。
#[test]
fn svdvals_non_symmetric_2x2_closed_form() {
    let lib = Library::from_sources(&["formula sv<u>(x: u[,]) -> u[] = svdvals(x)"]).unwrap();
    let value = lib
        .eval(
            "sv",
            &[Value::Matrix {
                rows: 2,
                cols: 2,
                data: vec![1.0, 1.0, 0.0, 1.0],
            }],
        )
        .unwrap()
        .unwrap();
    let Value::Vector(values) = value else {
        panic!("svdvals 应返回向量，得到 {value:?}");
    };
    let sqrt5 = 5.0f64.sqrt();
    let expected = [
        ((3.0 + sqrt5) / 2.0).sqrt(),
        ((3.0 - sqrt5) / 2.0).sqrt(),
    ];
    for (got, want) in values.iter().zip(expected.iter()) {
        assert!(
            (got - want).abs() / want < 1e-12,
            "{values:?} vs {expected:?}"
        );
    }
}

#[test]
fn row_span_projection_preserves_query_units_and_axes_and_uses_declared_relative_cutoff() {
    let lib = Library::from_sources(&[
        "formula residual(a: scalar[anchor, feature], x: mass[query, feature], t: scalar) -> mass[query, feature] = row_span_residual(a, x, t)",
    ])
    .unwrap();
    let span = Value::Matrix {
        rows: 3,
        cols: 4,
        data: vec![1.0, 1.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.001, 0.0],
    };
    let queries = Value::Matrix {
        rows: 2,
        cols: 4,
        data: vec![3.0, 1.0, 2.0, 5.0, 7.0, 7.0, 4.0, -3.0],
    };
    for (t, expected_third) in [(1e-2, [2.0, 4.0]), (1e-5, [0.0, 0.0])] {
        let result = lib
            .eval("residual", &[span.clone(), queries.clone(), Value::Scalar(t)])
            .unwrap()
            .unwrap()
            .to_tensor();
        assert_eq!(result.axes[0].name.as_deref(), Some("query"));
        assert_eq!(result.axes[1].name.as_deref(), Some("feature"));
        let expected = [1.0, -1.0, expected_third[0], 5.0, 0.0, 0.0, expected_third[1], -3.0];
        for (actual, expected) in result.data.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{result:?}");
        }
    }
    assert!(Library::from_sources(&[
        "formula bad(a: scalar[anchor, vocabulary], x: scalar[query, feature], t: scalar) -> scalar[query, feature] = row_span_residual(a, x, t)",
    ])
    .is_err());
}

/// `svdvals` 的非有限 / 形状拒绝在参数绑定层与 `Value` 构造层已被引擎级规则拦下
/// （"不能当作读数"），经公式层不可达；内核层的同名错误由 `atlas-nla-core`
/// 直达调用测试保护。
///
/// `effective_rank` 金标（解析）：全部奇异值相等的矩阵，有效秩就是秩本身——
/// p = 1/k 时 H = ln k，exp(H) = k。svdvals → 归一 → 熵的接线错误必然破坏恒等式。
#[test]
fn effective_rank_equals_rank_when_singular_values_are_equal() {
    // effective_rank 住在随二进制分发的 model_math.atlas 里，直接用 shipped 库。
    let lib = library();
    let value = lib
        .eval(
            "effective_rank",
            &[
                Value::Matrix {
                    rows: 3,
                    cols: 3,
                    data: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                },
                Value::Scalar(1e-12),
            ],
        )
        .unwrap()
        .unwrap();
    let Value::Scalar(rank) = value else {
        panic!("effective_rank 应返回标量，得到 {value:?}");
    };
    assert!(
        (rank - 3.0).abs() < 1e-12,
        "3×3 等奇异值 ⇒ 有效秩 3，得到 {rank}"
    );
}
