//! 设计 §2.1 / §5 阶段 1 验收：熵、NLL、KL、余弦相似度矩阵、注意力分布
//! 全部写成 `.atlas` 公式数据（`formulas/model_math.atlas`），在这里
//! 用可手算的小张量核对数值，并验证类型闸拒绝有量纲输入。
//! 期望值全部由 Python/Rust 的标量算式独立算出（`math.log` / `math.exp` 一类），
//! 不复用被测内核。

use std::f64::consts::E;

use atlas_core::Unit;
use atlas_formula::{library, Rank, ShapedArg, Value};

fn shaped(unit: &str, rank: Rank) -> ShapedArg {
    ShapedArg {
        unit: Unit::from_name(unit),
        rank,
    }
}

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

#[test]
fn entropy_is_a_shipped_formula_and_matches_the_hand_computed_value() {
    let lib = library();
    let floor = Value::Scalar(1e-12);
    // H([0.5, 0.5]) = ln 2（Python: -(0.5*ln0.5 + 0.5*ln0.5)）。
    let uniform = lib
        .eval("entropy", &[Value::Vector(vec![0.5, 0.5]), floor.clone()])
        .unwrap()
        .unwrap();
    assert_eq!(uniform, Value::Scalar(0.6931471805599453));
    let skewed = lib
        .eval(
            "entropy",
            &[Value::Vector(vec![0.25, 0.75]), floor.clone()],
        )
        .unwrap()
        .unwrap();
    assert_eq!(skewed, Value::Scalar(0.5623351446188083));
    // 类型闸：熵的输入必须无量纲——有量纲读数（count）在调用点被直接拒绝。
    let error = lib
        .return_unit_ranked(
            "entropy",
            &[shaped("count", Rank::Vector), shaped("scalar", Rank::Scalar)],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
    assert!(error.message.contains("count"), "{error}");
}

#[test]
fn nll_and_its_mean_match_logsumexp_by_hand() {
    let lib = library();
    // logits = [[1,2],[2,1]]，target = [1,0]（每行取最大 logit 的位置）。
    // 逐位置 NLL = ln(e^a + e^b) - 选中项 = ln(1+E) = 0.3132616875182226（两行相同）。
    let logits = Value::Matrix {
        rows: 2,
        cols: 2,
        data: vec![1.0, 2.0, 2.0, 1.0],
    };
    let target = Value::Vector(vec![1.0, 0.0]);
    let nll = lib
        .eval("nll", &[logits.clone(), target.clone()])
        .unwrap()
        .unwrap();
    assert!(
        approx(&data(&nll), &[0.3132616875182226, 0.3132616875182226]),
        "NLL 数值不符：{:?}",
        data(&nll)
    );
    let mean = lib
        .eval("nll_mean", &[logits, target])
        .unwrap()
        .unwrap();
    assert!(
        approx(&data(&mean), &[0.3132616875182226]),
        "nll_mean 数值不符：{mean:?}"
    );
    // 类型闸：NLL 的 target 必须是 `index` 单位；传 `count` 拒绝。
    let error = lib
        .return_unit_ranked(
            "nll",
            &[shaped("scalar", Rank::Matrix), shaped("count", Rank::Vector)],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
    assert!(error.message.contains("index"), "{error}");
}

#[test]
fn kl_matches_the_hand_computed_divergence_and_guards_are_parameters() {
    let lib = library();
    let floor = Value::Scalar(1e-12);
    // KL([0.5,0.5] || [0.25,0.75]) = 0.5*ln2 + 0.5*ln(2/3) = 0.14384103622589042。
    let value = lib
        .eval(
            "kl",
            &[
                Value::Vector(vec![0.5, 0.5]),
                Value::Vector(vec![0.25, 0.75]),
                floor.clone(),
            ],
        )
        .unwrap()
        .unwrap();
    assert_eq!(value, Value::Scalar(0.14384103622589042));
    // 同一分布 KL = 0。
    let zero = lib
        .eval(
            "kl",
            &[
                Value::Vector(vec![0.25, 0.75]),
                Value::Vector(vec![0.25, 0.75]),
                floor,
            ],
        )
        .unwrap()
        .unwrap();
    assert_eq!(zero, Value::Scalar(0.0));
}

#[test]
fn cos_matrix_produces_a_named_axis_matrix_of_pairwise_cosines() {
    let lib = library();
    // x 两行 [1,2]、[2,1]；y 两行 [1,2]、[2,4]。
    // 手算（独立于被测内核）：
    //   cos(x0,y0)=1, cos(x0,y1)=10/(sqrt5*sqrt20)=1, cos(x1,y0)=4/5, cos(x1,y1)=8/10。
    let x = Value::Matrix {
        rows: 2,
        cols: 2,
        data: vec![1.0, 2.0, 2.0, 1.0],
    };
    let y = Value::Matrix {
        rows: 2,
        cols: 2,
        data: vec![1.0, 2.0, 2.0, 4.0],
    };
    let matrix = lib.eval("cos_matrix", &[x, y]).unwrap().unwrap();
    match matrix {
        Value::Tensor(tensor) => {
            // 结果带两条命名轴 [row, col]（秩 2 命名载荷 = Tensor，不是匿名 Matrix）。
            assert_eq!(
                tensor
                    .axes
                    .iter()
                    .map(|axis| axis.name.clone())
                    .collect::<Vec<_>>(),
                vec![Some("row".to_string()), Some("col".to_string())]
            );
            assert!(
                approx(
                    &tensor.data,
                    &[1.0, 1.0, 0.7999999999999998, 0.7999999999999998]
                ),
                "余弦矩阵数值不符：{:?}",
                tensor.data
            );
        }
        other => panic!("cos_matrix 应给出带命名轴的秩 2 载荷，收到 {other:?}"),
    }
    // 单位由类型给出：无量纲返回（scalar）。
    assert_eq!(
        lib.return_unit_ranked(
            "cos_matrix",
            &[shaped("scalar", Rank::Matrix), shaped("scalar", Rank::Matrix)]
        )
        .unwrap()
        .unwrap(),
        Unit::from_name("scalar")
    );
}

#[test]
fn attention_distribution_is_a_named_axis_softmax() {
    let lib = library();
    // q 单行 [1,0]（query=1, head_dim=2）；k 两行 [1,0]、[0,1]（key=2, head_dim=2）。
    // 缩放点积 scores = q·kᵀ = [[1, 0]]；沿 key 轴 softmax：
    //   [E/(E+1), 1/(E+1)] = [0.7310585786300049, 0.2689414213699951]（E = exp(1)）。
    let q = Value::Matrix {
        rows: 1,
        cols: 2,
        data: vec![1.0, 0.0],
    };
    let k = Value::Matrix {
        rows: 2,
        cols: 2,
        data: vec![1.0, 0.0, 0.0, 1.0],
    };
    let attn = lib
        .eval("attn", &[q, k, Value::Scalar(1.0)])
        .unwrap()
        .unwrap();
    match attn {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), vec![1, 2]);
            assert_eq!(
                tensor
                    .axes
                    .iter()
                    .map(|axis| axis.name.clone())
                    .collect::<Vec<_>>(),
                vec![Some("query".to_string()), Some("key".to_string())]
            );
            let expected = [E / (E + 1.0), 1.0 / (E + 1.0)];
            assert!(
                approx(&tensor.data, &expected),
                "注意力分布数值不符：{:?} vs {expected:?}",
                tensor.data
            );
        }
        other => panic!("attn 应给出 [query, key] 的命名轴载荷，收到 {other:?}"),
    }
}

#[test]
fn mask_and_softmax_entropy_are_formula_data_not_kernels() {
    let lib = library();
    // mask 是公式（where(cond, x, 0)）；cond 来自比较产生的 flag 载荷。
    let x = Value::Matrix {
        rows: 2,
        cols: 2,
        data: vec![1.0, 2.0, 3.0, 4.0],
    };
    let keep = Value::Vector(vec![1.0, 0.0]);
    let masked = lib.eval("mask_row", &[x, keep]).unwrap().unwrap();
    assert_eq!(data(&masked), vec![1.0, 2.0, 0.0, 0.0]);
    // softmax_entropy：对 logits 先 softmax 再算熵，与 Python 直算一致。
    //   logits [1,2,0]：p = softmax；H = -Σ p ln p。
    let logits = Value::Vector(vec![1.0, 2.0, 0.0]);
    let value = lib
        .eval("softmax_entropy", &[logits.clone()])
        .unwrap()
        .unwrap();
    let exps = [
        (1.0f64 - 2.0).exp(),
        (2.0f64 - 2.0).exp(),
        (0.0f64 - 2.0).exp(),
    ];
    let denom: f64 = exps.iter().sum();
    let p: Vec<f64> = exps.iter().map(|x| x / denom).collect();
    let expected: f64 = -p.iter().map(|x| x * x.ln()).sum::<f64>();
    assert_eq!(value, Value::Scalar(expected));
    // 掩码定义是数据不是内核：`mask` 只存在于公式库，不在 BUILTINS 表。
    assert!(lib.get("mask").is_some());
    // 有量纲掩码载荷被公式声明拒绝。
    let error = lib
        .return_unit_ranked(
            "mask",
            &[shaped("count", Rank::Vector), shaped("flag", Rank::Vector)],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
}

#[test]
fn top1_hit_counts_matches_by_hand_and_rejects_a_non_boolean_payload() {
    let lib = library();
    // logits = [[1,2],[3,0],[2,2],[0,5]]，argmax = [1,0,0,1]；target = [1,0,1,1]
    // 逐位置命中 = [真, 真, 假, 真] ⇒ 3/4 = 0.75。
    let logits = Value::Matrix {
        rows: 4,
        cols: 2,
        data: vec![1.0, 2.0, 3.0, 0.0, 2.0, 2.0, 0.0, 5.0],
    };
    let target = Value::Vector(vec![1.0, 0.0, 1.0, 1.0]);
    let hit = lib.eval("top1_hit", &[logits, target]).unwrap().unwrap();
    assert!(approx(&data(&hit), &[0.75]), "命中率数值不符：{hit:?}");

    // 单位闸：target 必须是 index；写成 count 就拒（词表下标不是计数）。
    let error = lib
        .return_unit_ranked(
            "top1_hit",
            &[shaped("scalar", Rank::Matrix), shaped("count", Rank::Vector)],
        )
        .unwrap()
        .unwrap_err();
    assert_eq!(error.kind, "unit", "{error}");
    assert!(error.message.contains("index"), "{error}");

    // 布尔载荷里出现 NaN ⇒ 拒绝，不让它当成「非零 = 命中」抬高比率。
    // `count_true` 是内核而不是公式，`Library::eval` 查不到它：现装一条用到它的公式来验。
    let probe = atlas_formula::Library::from_sources(
        &["formula hit_share<u>(x: u[]) -> share = count_true(x) / size(x)"],
    )
    .expect("count_true 的探针公式必须能编译");
    let error = probe
        .eval("hit_share", &[Value::Vector(vec![f64::NAN, 0.0])])
        .unwrap()
        .unwrap_err();
    assert!(error.message.contains("NaN"), "{error}");
    assert!(
        approx(
            &data(&probe
                .eval("hit_share", &[Value::Vector(vec![1.0, 0.0, 3.0])])
                .unwrap()
                .unwrap()),
            &[2.0 / 3.0]
        ),
        "非零计数的比率不符"
    );
}
