//! 张量化语言层：命名轴 / 秩 ≥ 3 / let / 索引切片 / 比较与 where / 新内核 / 错误口径。
use super::*;

use crate::ast::Rank;
use crate::{Axis, ShapedArg, Tensor};

fn shaped(unit: &str, rank: Rank) -> ShapedArg {
    ShapedArg {
        unit: Unit::from_name(unit),
        rank,
    }
}

/// 从 `Value` 提取行主序元素（不区分载荷形态；命名轴结果就是 Tensor）。
fn data(value: &Value) -> Vec<f64> {
    value.elements().to_vec()
}

fn approx(left: &[f64], right: &[f64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| (a - b).abs() <= 1e-12 * a.abs().max(1.0))
}

fn named_vector(name: &str, values: Vec<f64>) -> Value {
    Value::Tensor(Tensor {
        axes: vec![Axis::named(name, values.len())],
        data: values,
    })
}

#[test]
fn named_axis_types_parse_and_resolve_axis_arguments() {
    let lib = Library::from_sources(&[
        "formula rowsum<u>(x: u[t,d]) -> u[t] = sum(x, d)",
        "formula frobenius<u>(x: u[,]) -> u = sqrt(sum(x .* x))",
    ])
    .unwrap();
    // `u[t,d]`：秩 2 双命名轴；`sum(x, d)` 沿 d 归约，结果声明 u[t]。
    let matrix = Tensor {
        axes: vec![Axis::named("t", 2), Axis::named("d", 3)],
        data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    };
    let reduced = lib
        .eval("rowsum", &[Value::Tensor(matrix.clone())])
        .unwrap()
        .unwrap();
    match reduced {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.axes, vec![Axis::named("t", 2)]);
            assert_eq!(tensor.data, vec![6.0, 15.0]);
        }
        other => panic!("命名轴归约的结果应保留名字，收到 {other:?}"),
    }
    // 匿名写法保持旧口径：`u[,]` 全匿名。
    assert_eq!(
        lib.eval("frobenius", &[Value::Tensor(matrix)])
            .unwrap()
            .unwrap(),
        Value::Scalar(9.539392014169456)
    );
    // 单位规则：沿轴归约不改变元素单位。
    assert_eq!(
        lib.return_unit_ranked("rowsum", &[shaped("count", Rank::Matrix)])
            .unwrap()
            .unwrap(),
        Unit::from_name("count")
    );
}

#[test]
fn axis_reference_must_be_bound_in_the_signature() {
    // `z` 既不是参数也不是任何声明形状绑定的轴名：拒绝，不猜。
    let error =
        Library::from_sources(&["formula bad<u>(x: u[t,d]) -> u[t] = sum(x, z)"]).unwrap_err();
    assert_eq!(error.kind, "unknown_name", "{error}");
    // 轴名与参数同名冲突：声明期就拒绝（轴名要区别于单位变量）。
    let error = Library::from_sources(&["formula bad<u>(x: u[u,d]) -> u[u] = sum(x, u)"]).unwrap_err();
    assert_eq!(error.kind, "syntax", "{error}");
}

#[test]
fn named_rank_one_stays_a_tensor_and_anonymous_demotes() {
    let lib = Library::from_sources(&["formula total<u>(x: u[vocab]) -> u = sum(x, vocab)"]).unwrap();
    let named = lib
        .eval("total", &[named_vector("vocab", vec![1.0, 2.0])])
        .unwrap()
        .unwrap();
    assert_eq!(named, Value::Scalar(3.0));
    // 结果没有轴：Scalar（旧形态）。而保留命名轴的结果是 Tensor：
    let keep = Library::from_sources(&[
        "formula keep<u>(x: u[vocab], k: scalar) -> u[vocab] = x * k",
    ])
    .unwrap();
    let kept = keep
        .eval("keep", &[named_vector("vocab", vec![1.0, 2.0]), Value::Scalar(3.0)])
        .unwrap()
        .unwrap();
    match kept {
        Value::Tensor(tensor) => assert_eq!(tensor.axes[0].name.as_deref(), Some("vocab")),
        other => panic!("命名轴载荷不应被降级成匿名 Vector，收到 {other:?}"),
    }
    // 命名轴的秩 2 值 `dims()` 给 None（外部旧消费者不认识带名字的矩阵），
    // `shape()` 是新访问器。
    let named_matrix = Value::Tensor(Tensor {
        axes: vec![Axis::named("a", 2), Axis::named("b", 2)],
        data: vec![1.0, 2.0, 3.0, 4.0],
    });
    assert_eq!(named_matrix.dims(), None);
    let (axes, lens) = named_matrix.shape();
    assert_eq!(lens, vec![2, 2]);
    assert_eq!(axes[0].name.as_deref(), Some("a"));
}

#[test]
fn let_binds_for_the_body_only_and_rejects_shadowing() {
    let lib = Library::from_sources(&[
        "formula scaled<u>(x: u[]) -> u = let s = sum(x) in s * 2.0",
        "formula nested(x: scalar) -> scalar = let a = x + 1.0 in let b = a * a in b - a",
    ])
    .unwrap();
    assert_eq!(
        lib.eval("scaled", &[Value::Vector(vec![1.0, 2.0, 3.5])])
            .unwrap()
            .unwrap(),
        Value::Scalar(13.0)
    );
    assert_eq!(
        lib.eval("nested", &[Value::Scalar(2.0)]).unwrap().unwrap(),
        Value::Scalar(6.0)
    );
    // 遮蔽外层名字不是重绑定：检查期拒绝。
    let error = Library::from_sources(&[
        "formula bad(x: scalar) -> scalar = let x = 1 in x",
    ])
    .unwrap_err();
    assert!(error.message.contains("遮蔽"), "{error}");
}

#[test]
fn index_removes_axis_and_range_keeps_it() {
    let lib = Library::from_sources(&[
        "formula head<u>(x: u[t]) -> u = x[0]",
        "formula window<u>(x: u[t]) -> u[t] = x[1:3]",
        "formula row<u>(x: u[t,d]) -> u[d] = x[1]",
        "formula column<u>(x: u[t,d]) -> u[t] = x[:, 1]",
        "formula tail<u>(x: u[t]) -> u = x[2]",
    ])
    .unwrap();
    assert_eq!(
        lib.eval("head", &[Value::Vector(vec![7.0, 8.0])])
            .unwrap()
            .unwrap(),
        Value::Scalar(7.0)
    );
    // 命名轴结果保持 Tensor；用 `data` 比较数值。
    assert_eq!(
        data(
            &lib
                .eval("window", &[Value::Vector(vec![1.0, 2.0, 3.0, 4.0])])
                .unwrap()
                .unwrap()
        ),
        vec![2.0, 3.0]
    );
    // `x[1]` 对秩 2 移除第一条轴取第二行：行主序 [1,2,3,4] → [3,4]。
    assert_eq!(
        data(
            &lib
                .eval(
                    "row",
                    &[Value::Matrix {
                        rows: 2,
                        cols: 2,
                        data: vec![1.0, 2.0, 3.0, 4.0]
                    }]
                )
                .unwrap()
                .unwrap()
        ),
        vec![3.0, 4.0]
    );
    assert_eq!(
        data(
            &lib
                .eval(
                    "column",
                    &[Value::Matrix {
                        rows: 2,
                        cols: 2,
                        data: vec![1.0, 2.0, 3.0, 4.0]
                    }]
                )
                .unwrap()
                .unwrap()
        ),
        vec![2.0, 4.0]
    );
    // 越界是运行时错误，不是钳位。
    let error = lib
        .eval("tail", &[Value::Vector(vec![1.0, 2.0])])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value");
    assert!(error.message.contains("越界"), "{error}");
    // 非整数位置也是错误（检查端只要求标量边界，求值端核对整数）。
    let root = Library::from_sources(&["formula bad(x: scalar[]) -> scalar = x[1.5]"]).unwrap();
    let error = root
        .eval("bad", &[Value::Vector(vec![1.0, 2.0])])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value");
    assert!(error.message.contains("非负整数"), "{error}");
}

#[test]
fn comparisons_produce_flag_and_where_selects_elementwise() {
    let lib = Library::from_sources(&[
        "formula positives(x: scalar[]) -> flag[] = x > 0",
        "formula keep_positive(x: scalar[], y: scalar[]) -> scalar[] = where(x > 0, x, y)",
        "formula eq(x: scalar[], y: scalar[]) -> flag[] = x == y",
        "formula ne(x: scalar[], y: scalar[]) -> flag[] = x != y",
        "formula lt<u>(x: u[], y: u[]) -> flag[] = x < y",
        "formula le<u>(x: u[], y: u[]) -> flag[] = x <= y",
    ])
    .unwrap();
    let values = Value::Vector(vec![-1.0, 2.0, 0.0, 3.0]);
    assert_eq!(
        data(&lib.eval("positives", &[values.clone()]).unwrap().unwrap()),
        vec![0.0, 1.0, 0.0, 1.0]
    );
    assert_eq!(
        data(
            &lib
                .eval(
                    "keep_positive",
                    &[values.clone(), Value::Vector(vec![9.0; 4])]
                )
                .unwrap()
                .unwrap()
        ),
        vec![9.0, 2.0, 9.0, 3.0]
    );
}

#[test]
fn log_exp_softmax_reject_dimensionful_inputs_with_kind_unit() {
    for source in [
        "formula bad_log(x: count[]) -> scalar = sum(log(x))",
        "formula bad_exp(x: count[]) -> scalar = sum(exp(x))",
        "formula bad_softmax(x: count[]) -> scalar = sum(softmax(x))",
        "formula bad_logsoftmax(x: count[]) -> scalar = sum(log_softmax(x))",
    ] {
        let error = Library::from_sources(&[source]).unwrap_err();
        assert_eq!(error.kind, "unit", "{source}：{error}");
        assert!(error.message.contains("无量纲"), "{source}：{error}");
        assert!(error.message.contains("count"), "必须点名有量纲的单位：{error}");
    }
    // 无量纲族（scalar / ratio / share / cosine）按维度成立。
    Library::from_sources(&["formula ok(x: scalar[]) -> scalar = sum(log(x))"]).unwrap();
    // 多态公式在体内就被约束成无量纲：签名里 u 解出为 scalar。
    let lib = Library::from_sources(&["formula lg<u>(x: u[]) -> scalar = sum(log(x))"]).unwrap();
    assert!(lib
        .return_unit("lg", &[crate::ArgType { unit: Unit::from_name("count"), array: true }])
        .unwrap()
        .is_err());
    assert!(lib
        .return_unit("lg", &[crate::ArgType { unit: Unit::from_name("scalar"), array: true }])
        .unwrap()
        .is_ok());
}

#[test]
fn softmax_and_log_softmax_match_hand_computed_values() {
    let lib = Library::from_sources(&[
        "formula sm(x: scalar[vocab]) -> scalar[vocab] = softmax(x, vocab)",
        "formula lsm(x: scalar[vocab]) -> scalar[vocab] = log_softmax(x, vocab)",
    ])
    .unwrap();
    // 独立算例（数学表达式，不复用被测内核）：x = [1, 2, 0]
    //   e^1=2.718281828459045, e^2=7.389056098930650, e^0=1；和=11.107337927389695
    //   softmax = [0.24472847100045327, 0.6652409593418507, 0.09003056965769605]
    //   log_softmax 即其 ln。
    let x = named_vector("vocab", vec![1.0, 2.0, 0.0]);
    let sm = lib.eval("sm", &[x.clone()]).unwrap().unwrap();
    assert!(
        approx(
            &data(&sm),
            &[0.24472847105479764, 0.6652409557748219, 0.09003057317038046]
        ),
        "softmax 数值不符：{:?}",
        data(&sm)
    );
    let lsm = data(&lib.eval("lsm", &[x]).unwrap().unwrap());
    let expected = data(&sm);
    for (l, p) in lsm.iter().zip(&expected) {
        assert!((l - p.ln()).abs() <= 1e-12, "log_softmax 与 ln(softmax) 不符");
    }
    // log-sum-exp 稳定性：整体平移 1e3 不改变 softmax（减最大值是恒等变换）。
    let shifted = named_vector("vocab", vec![1001.0, 1002.0, 1000.0]);
    assert!(approx(
        &data(&lib.eval("sm", &[shifted]).unwrap().unwrap()),
        &expected
    ));
    // softmax 并列轴给出均匀分布。
    let tied = lib
        .eval("sm", &[named_vector("vocab", vec![0.5, 0.5])])
        .unwrap()
        .unwrap();
    assert!(approx(&data(&tied), &[0.5, 0.5]));
}

#[test]
fn contract_reproduces_matmul_numbers_and_rejects_length_mismatch() {
    let lib = Library::from_sources(&[
        "formula nn<u,v,w>(a: u[i,t], b: v[t,j]) -> u*v[i,j] = contract(a, b, t)",
        "formula mm<u,v,w>(a: u[i,t], b: v[t,j]) -> u*v[i,j] = matmul(a, b)",
    ])
    .unwrap();
    // A = [[1,2,0],[3,0,1]]（i=2 条，t=3 条）；B = [[1,0],[0,2],[3,1]]（t=3，j=2）。
    let a = Value::Tensor(Tensor {
        axes: vec![Axis::named("i", 2), Axis::named("t", 3)],
        data: vec![1.0, 2.0, 0.0, 3.0, 0.0, 1.0],
    });
    let b = Value::Tensor(Tensor {
        axes: vec![Axis::named("t", 3), Axis::named("j", 2)],
        data: vec![1.0, 0.0, 0.0, 2.0, 3.0, 1.0],
    });
    // 独立手算 A·B = [[1, 4], [6, 1]]。
    let contracted = data(&lib.eval("nn", &[a.clone(), b.clone()]).unwrap().unwrap());
    assert_eq!(contracted, vec![1.0, 4.0, 6.0, 1.0]);
    let multiplied = data(&lib.eval("mm", &[a.clone(), b.clone()]).unwrap().unwrap());
    assert_eq!(multiplied, contracted, "contract 与 matmul 必须给出同一组数");
    // 共享轴长度不一致：错误，绝不广播。
    let bad_b = Value::Tensor(Tensor {
        axes: vec![Axis::named("t", 2), Axis::named("j", 2)],
        data: vec![1.0, 0.0, 0.0, 2.0],
    });
    let error = lib
        .eval("nn", &[a.clone(), bad_b.clone()])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value", "{error}");
    assert!(error.message.contains("长度不一致"), "{error}");
    // 结果的命名轴：contract(a[i,t], b[t,j], t) -> [i,j]（顺序 = x 去轴 ++ y 去轴）。
    match lib.eval("nn", &[a, b]).unwrap().unwrap() {
        Value::Tensor(tensor) => {
            assert_eq!(
                tensor
                    .axes
                    .iter()
                    .map(|axis| axis.name.clone())
                    .collect::<Vec<_>>(),
                vec![Some("i".to_string()), Some("j".to_string())]
            );
        }
        other => panic!("contract 结果应带命名轴，收到 {other:?}"),
    }
}

#[test]
fn gather_and_argmax_follow_declared_units_and_index_rules() {
    let lib = Library::from_sources(&[
        "formula picked<u>(x: u[pos, vocab], target: index[pos]) -> u[pos] = gather(x, target, vocab)",
        "formula best(x: scalar[vocab]) -> index = argmax(x, vocab)",
    ])
    .unwrap_or_else(|error| panic!("gather/argmax 公式必须通过检查：{error}"));
    let x = Value::Tensor(Tensor {
        axes: vec![Axis::named("pos", 2), Axis::named("vocab", 3)],
        data: vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    });
    // target = [2, 0]（index 单位：外部读数按 `index` 标签传入）。
    let target = Value::Tensor(Tensor {
        axes: vec![Axis::named("pos", 2)],
        data: vec![2.0, 0.0],
    });
    assert_eq!(
        data(&lib.eval("picked", &[x.clone(), target]).unwrap().unwrap()),
        vec![30.0, 40.0]
    );
    // 非整数索引 / 越界索引都是错误。
    for bad in [vec![1.5], vec![3.0], vec![-1.0]] {
        let error = lib
            .eval(
                "picked",
                &[
                    x.clone(),
                    Value::Tensor(Tensor {
                        axes: vec![Axis::named("pos", bad.len())],
                        data: bad.clone(),
                    }),
                ],
            )
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind, "value", "非法索引 {bad:?} 必须报错：{error}");
    }
    // argmax：并列取最小下标。
    assert_eq!(
        lib
            .eval("best", &[named_vector("vocab", vec![3.0, 1.0, 3.0])])
            .unwrap()
            .unwrap(),
        Value::Scalar(0.0)
    );
    // 单位闸：gather 的索引载荷必须是 index；传 count 直接类型不成立。
    // 索引载荷形状必须与被 gather 轴之外的布局一致：单元素 pos 配 1×3 的 x。
    let ok = lib
        .eval(
            "picked",
            &[
                Value::Tensor(Tensor {
                    axes: vec![Axis::named("pos", 1), Axis::named("vocab", 3)],
                    data: vec![10.0, 20.0, 30.0],
                }),
                Value::Tensor(Tensor {
                    axes: vec![Axis::named("pos", 1)],
                    data: vec![0.0],
                }),
            ],
        )
        .unwrap()
        .unwrap();
    assert_eq!(data(&ok), vec![10.0]);
    // 布局不一致（1 个索引对 2 行载荷）是错误，不广播也不重塑。
    let error = lib
        .eval(
            "picked",
            &[
                x,
                Value::Tensor(Tensor {
                    axes: vec![Axis::named("pos", 1)],
                    data: vec![0.0],
                }),
            ],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value", "{error}");
    let err_source =
        Library::from_sources(&["formula bad<u>(x: u[pos, vocab], target: count[pos]) -> u[pos] = gather(x, target, vocab)"]);
    let error = err_source.unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
    assert!(error.message.contains("index"), "{error}");
}

#[test]
fn reduction_axis_errors_are_structured_not_defaulted() {
    let lib = Library::from_sources(&[
        "formula axismean<u>(x: u[t,d]) -> u[t] = mean(x, d)",
        "formula axismax<u>(x: u[t,d]) -> u[t] = max(x, d)",
    ])
    .unwrap();
    // 长度为 0 的命名轴：按轴归约没有定义，报 value 错，不补 0。
    let empty = Value::Tensor(Tensor {
        axes: vec![Axis::named("t", 2), Axis::named("d", 0)],
        data: vec![],
    });
    for name in ["axismean", "axismax"] {
        let error = lib.eval(name, &[empty.clone()]).unwrap().unwrap_err();
        assert_eq!(error.kind, "value", "{name}：空轴归约必须报错");
    }
    // 运行时轴名找不到：`axis` 类错误（不按位置猜）。
    let mismatched = Value::Tensor(Tensor {
        axes: vec![Axis::named("t", 2), Axis::anonymous(2)],
        data: vec![1.0, 2.0, 3.0, 4.0],
    });
    let error = lib
        .eval("axismean", &[mismatched])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "axis", "{error}");
}

#[test]
fn pow_folds_literal_exponents_into_the_unit_algebra() {
    let lib = Library::from_sources(&[
        "formula squared<u>(x: u[]) -> u*u[] = pow(x, 2)",
        "formula cubed<u>(x: u[]) -> u*u*u[] = pow(x, 3)",
    ])
    .unwrap();
    let values = Value::Vector(vec![2.0, 3.0]);
    assert_eq!(
        data(&lib.eval("squared", std::slice::from_ref(&values)).unwrap().unwrap()),
        vec![4.0, 9.0]
    );
    assert_eq!(
        lib.return_unit("squared", &[crate::ArgType { unit: Unit::from_name("count"), array: true }])
            .unwrap()
            .unwrap(),
        Unit::from_name("count^2")
    );
    // 指数不是数字字面量：单位代数无法核对，拒绝而不是约定式放行。
    let error = Library::from_sources(&[
        "formula bad<u>(x: u[], e: scalar) -> u = pow(x, e)",
    ])
    .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
    assert!(error.message.contains("数字字面量"), "{error}");
    // 定义域错误：负底数配非整数指数 → NaN 被读数闸拒绝。
    let root = Library::from_sources(&[
        "formula sqrt_u<u>(x: u[]) -> sqrt(u)[] = pow(x, 0.5)",
    ])
    .unwrap();
    let error = root
        .eval("sqrt_u", &[Value::Vector(vec![-1.0])])
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "value", "{error}");
}

#[test]
fn legacy_syntax_survives_the_new_tokens() {
    // `<` / `>` 仍是类型参数定界符；`->` 与 `,` 的消歧不变。
    crate::parser::parse_one("formula slice_norm<u>(x: u[]) -> u = sqrt(sum(x .* x))")
        .expect("既有写法必须继续能解析");
    crate::parser::parse_one("formula two<u,v>(x: u[], y: v[]) -> u*v = dot(x, y)").unwrap();
    // `<=` / `>=` / `==` / `!=` 作为比较是新增的两字符 token，不影响类型层的 `<u>`。
    crate::parser::parse_one("formula c(x: scalar, y: scalar) -> flag = x <= y").unwrap();
    crate::parser::parse_one("formula d<u>(x: u[]) -> flag[] = x >= 0").unwrap();
}
