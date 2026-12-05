use super::*;

fn req(matrix: Vec<f64>, rows: usize, cols: usize) -> SpectralRequest {
    SpectralRequest { matrix, rows, cols, relative_tolerance: 1e-12, entropy_floor: 1e-15, top_k: 1 }
}

#[test]
fn diagonal_matrix_spectrum_and_metrics() {
    let out = analyze_spectrum(&req(vec![3.0, 0.0, 0.0, 2.0], 2, 2)).unwrap();
    assert!((out.singular_values[0] - 3.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 2.0).abs() < 1e-12);
    assert_eq!(out.kernel, "exact_diagonal");
    assert!((out.metrics.iter().find(|m| m.name == "frobenius_norm").unwrap().value.unwrap() - 13.0f64.sqrt()).abs() < 1e-12);
}

#[test]
fn pathological_full_rank_2x2_keeps_small_singular_value() {
    // diag(1, 1e-9)：旧闭式 trace²−4det² 灾难性相消会把 σ₂ 抹成 0（静默降秩）；
    // 单侧 Jacobi 不构造 AᵀA，列范数直接给出 [1, 1e-9]，数值秩必须为 2。
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 1e-9], 2, 2)).unwrap();
    assert_eq!(out.kernel, "exact_diagonal");
    assert!((out.singular_values[0] - 1.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 1e-9).abs() < 1e-18);
    assert_eq!(
        out.metrics.iter().find(|m| m.name == "numerical_rank").unwrap().value,
        Some(2.0)
    );
}

#[test]
fn rotated_pathological_2x2_matches_direct_spectrum() {
    // 左右正交旋转夹住病态对角阵：不依赖矩阵已对角化，奇异值与对角情形一致。
    let (c, s) = (0.6f64, 0.8f64);
    let (d0, d1) = (1.0f64, 1e-9f64);
    let a00 = c * c * d0 + s * s * d1;
    let a01 = c * s * d0 - c * s * d1;
    let a10 = c * s * d0 - c * s * d1;
    let a11 = s * s * d0 + c * c * d1;
    let out = analyze_spectrum(&req(vec![a00, a01, a10, a11], 2, 2)).unwrap();
    assert!((out.singular_values[0] - 1.0).abs() < 1e-9);
    assert!((out.singular_values[1] - 1e-9).abs() < 1e-13);
}

#[test]
fn zero_spectrum_is_not_replaced_with_zero_derived_metrics() {
    let out = analyze_spectrum(&req(vec![0.0, 0.0, 0.0, 0.0], 2, 2)).unwrap();
    assert_eq!(out.metrics.iter().find(|m| m.name == "effective_rank").unwrap().value, None);
    assert_eq!(out.metrics.iter().find(|m| m.name == "stable_rank").unwrap().value, None);
    assert_eq!(out.metrics.iter().find(|m| m.name == "numerical_rank").unwrap().value, Some(0.0));
}

#[test]
fn jacobi_matches_closed_form_spectrum() {
    // [[1,2],[2,1]]：AᵀA 的特征值 9,1 ⇒ 奇异值 3,1。
    let out = analyze_spectrum(&req(vec![1.0, 2.0, 2.0, 1.0], 2, 2)).unwrap();
    assert!((out.singular_values[0] - 3.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 1.0).abs() < 1e-12);

    // [[1,1],[0,1]]：奇异值 = sqrt((3±sqrt5)/2)。
    let out = analyze_spectrum(&req(vec![1.0, 1.0, 0.0, 1.0], 2, 2)).unwrap();
    let phi = (3.0 + 5.0f64.sqrt()) / 2.0;
    assert!((out.singular_values[0] - phi.sqrt()).abs() < 1e-12);

    // 3x3 对角：闭式 [5,2,1]。
    let out = analyze_spectrum(&req(vec![5.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0], 3, 3)).unwrap();
    assert_eq!(out.singular_values, vec![5.0, 2.0, 1.0]);
    assert_eq!(out.kernel, "exact_diagonal");
}

#[test]
fn jacobi_handles_rectangular_and_larger_matrices() {
    // 3x2 的单位阵：奇异值 [1,1]。
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 3, 2)).unwrap();
    assert!((out.singular_values[0] - 1.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 1.0).abs() < 1e-12);

    // 2x3（转置路径）：奇异值 [1,1]。
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 2, 3)).unwrap();
    assert!((out.singular_values[0] - 1.0).abs() < 1e-12);
    assert!((out.singular_values[1] - 1.0).abs() < 1e-12);

    // 16x16 对角：奇异值 = 16..1（虚构模型权重的最小尺寸）。
    let mut matrix = vec![0.0; 256];
    for i in 0..16 {
        matrix[i * 16 + i] = (16 - i) as f64;
    }
    let out = analyze_spectrum(&req(matrix, 16, 16)).unwrap();
    for (i, value) in out.singular_values.iter().enumerate() {
        assert!((*value - (16 - i) as f64).abs() < 1e-9, "sigma{}={}", i, value);
    }
}

#[test]
fn oversized_matrices_still_require_an_explicit_backend() {
    let big = MAX_EXACT_SVD_DIM + 1;
    assert!(matches!(
        analyze_spectrum(&req(vec![0.0; big * big], big, big)),
        Err(SpectralError::NeedsBackend { rows, cols }) if rows == big && cols == big
    ));
}

#[test]
fn elongated_matrices_within_the_extent_use_the_exact_kernel() {
    // 虚构模型 down_proj 的形状：96×48（mlp_ratio=2、d_model=48）。
    // 对角嵌入 [3,2] ⇒ 奇异值 [3,2,0,...]，Frobenius = sqrt(13)。
    let (rows, cols) = (96, 48);
    let mut matrix = vec![0.0; rows * cols];
    matrix[0] = 3.0;
    matrix[1 * cols + 1] = 2.0;
    let out = analyze_spectrum(&req(matrix.clone(), rows, cols)).unwrap();
    assert_eq!(out.kernel, "exact_diagonal");
    assert_eq!(out.singular_values.len(), cols);
    assert!((out.singular_values[0] - 3.0).abs() < 1e-9);
    assert!((out.singular_values[1] - 2.0).abs() < 1e-9);
    assert!(out.singular_values[2..].iter().all(|value| value.abs() < 1e-9));
    let frobenius = out.metrics.iter().find(|m| m.name == "frobenius_norm").unwrap().value.unwrap();
    assert!((frobenius - 13.0f64.sqrt()).abs() < 1e-9);

    // 转置路径：48×96 必须给出同一组奇异值。
    let mut transposed = vec![0.0; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            transposed[j * rows + i] = matrix[i * cols + j];
        }
    }
    let out = analyze_spectrum(&req(transposed, cols, rows)).unwrap();
    assert_eq!(out.kernel, "exact_diagonal");
    assert!((out.singular_values[0] - 3.0).abs() < 1e-9);
    assert!((out.singular_values[1] - 2.0).abs() < 1e-9);
}

#[test]
fn extent_beyond_the_long_side_bound_requests_a_backend() {
    let (rows, cols) = (MAX_EXACT_SVD_EXTENT + 1, 8);
    assert!(matches!(
        analyze_spectrum(&req(vec![0.0; rows * cols], rows, cols)),
        Err(SpectralError::NeedsBackend { rows: r, cols: c }) if r == rows && c == cols
    ));
}

/// `diag(1e±200)`：平方会溢出/下溢，对角短路直接取 |对角元|，三个奇异值都必须保留。
#[test]
fn extreme_diagonal_scale_keeps_every_singular_value() {
    let out = analyze_spectrum(&req(
        vec![1e200, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-200],
        3,
        3,
    ))
    .unwrap();
    assert_eq!(out.kernel, "exact_diagonal");
    assert!((out.singular_values[0] - 1e200).abs() / 1e200 < 1e-12);
    assert!((out.singular_values[1] - 1.0).abs() < 1e-12);
    assert!((out.singular_values[2] - 1e-200).abs() / 1e-200 < 1e-12);
}

/// 非对角 1e200 量级：未做尺度预处理时 `alpha += ap*ap` 会溢出，旋转系数变 NaN。
#[test]
fn global_scaling_prevents_overflow_in_the_rotation_path() {
    let big = 1e200f64;
    let out = analyze_spectrum(&req(vec![big, big, 0.0, big], 2, 2)).unwrap();
    assert_eq!(out.kernel, "jacobi");
    let phi = (1.0 + 5.0f64.sqrt()) / 2.0;
    assert!((out.singular_values[0] / big - phi).abs() < 1e-9, "{:?}", out.singular_values);
    assert!(
        (out.singular_values[1] / big - 1.0 / phi).abs() < 1e-9,
        "{:?}",
        out.singular_values
    );
}

#[test]
fn non_finite_matrix_is_rejected_before_any_kernel() {
    let mut request = req(vec![1.0, 0.0, 0.0, 1.0], 2, 2);
    request.matrix[0] = f64::NAN;
    assert!(matches!(analyze_spectrum(&request), Err(SpectralError::NonFinite)));
}

/// 奇异矩阵的条件数是 ∞：不得作为 ready 读数返回，必须是 None + 具名原因。
#[test]
fn infinite_condition_number_is_not_a_ready_reading() {
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 0.0], 2, 2)).unwrap();
    let condition = out
        .metrics
        .iter()
        .find(|metric| metric.name == "condition_number")
        .unwrap();
    assert_eq!(condition.value, None);
    assert_eq!(condition.status, "undetermined");
    assert!(
        condition.reason.as_deref().unwrap_or("").contains("non_finite"),
        "{:?}",
        condition.reason
    );
}

/// 极端尺度下 Frobenius 能量会溢出：同样不得把 inf 标成 ready。
#[test]
fn overflowed_metric_is_not_a_ready_reading() {
    let out = analyze_spectrum(&req(vec![1e200, 0.0, 0.0, 1e200], 2, 2)).unwrap();
    let frobenius = out
        .metrics
        .iter()
        .find(|metric| metric.name == "frobenius_norm")
        .unwrap();
    assert_eq!(frobenius.value, None);
    assert_eq!(frobenius.status, "undetermined");
}

// ---------------------------------------------------------------------------
// `effective_rank` 公式委派契约
// ---------------------------------------------------------------------------
//
// 判别点不是「数值相等」：手写同式在绝大多数谱上给出同样的数。判别点是
// **公式行声明的口径**与**委派链本身**——下面四条分别钉住
// (1) clamp 只护 `log` 的域、权重仍是真概率 p（零奇异值不贡献 floor 伪熵）；
// (2) `exp(ln k) = k` 的恒等式（常数短路 / 尺度错必然红）；
// (3) 生产读数与 `atlas_compute::eval_finite_scalar` 直算一致 + 绑定表存在；
// (4) 公式域外失败具名，不补 0、不丢原因。

/// 契约一：**公式声明的 clamp 口径**。
///
/// 登记行是 `exp(-sum(p .* log(clamp(p, floor, 1.0))))`：clamp 只护 `log` 的域，
/// 权重仍是真实概率 `p`，所以 `p = 0` 的分量按 `0·log(...) = 0` 贡献（与
/// `0 log 0 = 0` 的极限一致）。旧的同式手写算术把**权重也钳成 floor**
/// （`q·log q`，`q = max(p, floor)`），给每个零分量塞进 `floor·|log floor|` 的伪熵：
/// `diag(1, 0)` + `floor = 1e-15` 上旧算术给 `1 + 3.45e-14`，公式给精确 `1.0`。
/// 这条差异就是「真经公式库」与「手写同式」的判别点。
#[test]
fn effective_rank_follows_the_formula_floor_contract_on_a_zero_singular_value() {
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 0.0], 2, 2)).unwrap();
    let metric = out
        .metrics
        .iter()
        .find(|m| m.name == "effective_rank")
        .unwrap();
    assert_eq!(
        metric.value,
        Some(1.0),
        "零奇异值不得经 floor 加权贡献伪熵（那是手写算术口径，不是登记行）：{metric:?}"
    );
    assert_eq!(metric.status, "ready");
}

/// 契约二：等奇异值 ⇒ 有效秩就是秩（`exp(ln k) = k`）。恒等式对「常数短路」与
/// 任何尺度错误都敏感——把 eval 入口短路成常数会在这里红。
#[test]
fn effective_rank_of_a_3x3_identity_is_its_rank() {
    let out = analyze_spectrum(&req(
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        3,
        3,
    ))
    .unwrap();
    let value = out
        .metrics
        .iter()
        .find(|m| m.name == "effective_rank")
        .unwrap()
        .value
        .unwrap();
    assert!(
        (value - 3.0).abs() < 1e-12,
        "3×3 单位阵的奇异值全相等 ⇒ 有效秩 3，得到 {value}"
    );
}

/// 契约三：生产读数与公式库**直接调用**一致，且绑定表把量名指向登记 id。
///
/// 这条不是「再看一眼数值」，而是钉住委派事实：同一对 `(矩阵, floor)` 上，
/// 生产路径与 `atlas_compute::eval_finite_scalar` 必须给同一个数；绑定表则是
/// 清单生成器与审计读到的结构证据（量名 → 公式 id）。
#[test]
fn effective_rank_matches_a_direct_library_call_and_declares_its_binding() {
    let request = req(vec![3.0, 0.0, 0.0, 2.0], 2, 2);
    let out = analyze_spectrum(&request).unwrap();
    let reported = out
        .metrics
        .iter()
        .find(|m| m.name == "effective_rank")
        .unwrap()
        .value
        .unwrap();
    let library = atlas_compute::eval_finite_scalar(
        "effective_rank",
        &[
            atlas_formula::Value::Matrix {
                rows: 2,
                cols: 2,
                data: request.matrix.clone(),
            },
            atlas_formula::Value::Scalar(request.entropy_floor),
        ],
    )
    .expect("公式 effective_rank 必须可求值");
    assert!(
        (reported - library).abs() < 1e-12,
        "生产读数 {reported} 与公式库直算 {library} 不一致"
    );
    let bindings = crate::spectrum::formula_bindings();
    assert_eq!(
        bindings["formula_bindings"]["effective_rank"],
        "effective_rank"
    );
}

/// 契约四：公式域外失败必须具名，不能退化成「零读数」或空 reason。
///
/// 零矩阵让归一化概率未定义（`0/0`），公式层报错；生产路径把失败原文写进
/// `reason`，`value` 保持 `None`（不补 0、不把失败说成 undefined-for-empty）。
#[test]
fn effective_rank_zero_spectrum_failure_is_attributed_to_the_formula() {
    let out = analyze_spectrum(&req(vec![0.0; 4], 2, 2)).unwrap();
    let metric = out
        .metrics
        .iter()
        .find(|m| m.name == "effective_rank")
        .unwrap();
    assert_eq!(metric.value, None);
    let reason = metric.reason.as_deref().unwrap_or("");
    assert!(
        reason.contains("formula_effective_rank"),
        "缺失原因必须点名公式，得到 {reason:?}"
    );
}

// ---------------------------------------------------------------------------
// `matrix_entropy` 公式委派契约
// ---------------------------------------------------------------------------
//
// `matrix_entropy` 与 `effective_rank` 共用同一条内层式子 `-Σ p·log(clamp(p, floor, 1))`，
// 外层只差 `exp`。判别点因此是三条：
// (1) 生产读数与 `atlas_compute::eval_finite_scalar("matrix_entropy", …)` **逐位**相等；
// (2) sub-floor 分量上 `effective_rank == exp(matrix_entropy)` 逐位成立；
// (3) 旧手写算术（把 floor 也当权重：q = max(p, floor) 的 q·log q）在同一谱上给出不同位型，
//     用 `assert_ne!` 钉住生产路径不是手写同式。

/// 合约一：生产读数与公式库直算**逐位**相等（不是近似相等）。
///
/// `diag(1, 1e-16)`：归一谱的第二分量 1e-16 落在 `floor = 1e-15` 以下。
#[test]
fn matrix_entropy_reading_is_bitwise_equal_to_the_library_value() {
    let request = req(vec![1.0, 0.0, 0.0, 1e-16], 2, 2);
    let out = analyze_spectrum(&request).unwrap();
    let metric = out.metrics.iter().find(|m| m.name == "matrix_entropy").unwrap();
    assert_eq!(metric.unit, "nat");
    let reported = metric.value.unwrap();
    let library = atlas_compute::eval_finite_scalar(
        "matrix_entropy",
        &[
            atlas_formula::Value::Matrix {
                rows: 2,
                cols: 2,
                data: request.matrix.clone(),
            },
            atlas_formula::Value::Scalar(request.entropy_floor),
        ],
    )
    .expect("公式 matrix_entropy 必须可求值");
    assert_eq!(
        reported.to_bits(),
        library.to_bits(),
        "生产读数 {reported:?} 与公式库直算 {library:?} 的位型不同"
    );
    let bindings = crate::spectrum::formula_bindings();
    assert_eq!(bindings["formula_bindings"]["matrix_entropy"], "matrix_entropy");
}

/// 合约二（本批核心判据）：sub-floor 分量上 `effective_rank == exp(matrix_entropy)`。
///
/// `diag(1, 1e-16)` 的归一谱是 [1.0, 1e-16]，第二分量低于 `floor = 1e-15`：公式口径把
/// `log` 的域钳到 floor、权重仍取真概率，两条登记行因此共用同一个内层和，外层只差 `exp`。
/// 把 floor 也当权重的手写同式（q·log q）在这里给出 ≈3.45e-14 的伪熵，`exp` 后与
/// `effective_rank` 差 ≈3.45e-14，不是同一个数。
#[test]
fn effective_rank_equals_exp_of_matrix_entropy_on_a_sub_floor_component() {
    let out = analyze_spectrum(&req(vec![1.0, 0.0, 0.0, 1e-16], 2, 2)).unwrap();
    let erank = out.metrics.iter().find(|m| m.name == "effective_rank").unwrap().value.unwrap();
    let entropy = out.metrics.iter().find(|m| m.name == "matrix_entropy").unwrap().value.unwrap();
    assert_eq!(
        erank.to_bits(),
        entropy.exp().to_bits(),
        "effective_rank {erank:?} 必须逐位等于 exp(matrix_entropy) {:?}",
        entropy.exp()
    );
}

/// 合约三：多个 sub-floor 分量（k_sub = 3）上同一条恒等式仍逐位成立。
///
/// `diag(1, 1e-17, 1e-17, 1e-17)`：三个分量都低于 `floor = 1e-15`，每个按真概率
/// `1e-17 × log(1e-15)` 贡献，内层和是 3 × 3.45e-16 量级；两条登记行必须同时看见它。
#[test]
fn effective_rank_equals_exp_of_matrix_entropy_with_several_sub_floor_components() {
    let out = analyze_spectrum(&req(
        vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1e-17, 0.0, 0.0,
            0.0, 0.0, 1e-17, 0.0,
            0.0, 0.0, 0.0, 1e-17,
        ],
        4,
        4,
    ))
    .unwrap();
    let erank = out.metrics.iter().find(|m| m.name == "effective_rank").unwrap().value.unwrap();
    let entropy = out.metrics.iter().find(|m| m.name == "matrix_entropy").unwrap().value.unwrap();
    let reference = 0.0 - 3.0 * 1e-17 * (1e-15f64).ln();
    assert!(
        (entropy - reference).abs() < 1e-29,
        "内层和必须是真概率 × log(clamp(...))（{reference:?}），得到 {entropy:?}"
    );
    assert_eq!(
        erank.to_bits(),
        entropy.exp().to_bits(),
        "effective_rank {erank:?} 必须逐位等于 exp(matrix_entropy) {:?}",
        entropy.exp()
    );
}

/// 合约四（负向）：旧手写算术（`q = max(p, floor)` 连权重一起钳）的位型与生产读数不同。
///
/// 这条不靠「数值差不多」：它按位比较，手写同式复辟即红。
#[test]
fn matrix_entropy_is_not_the_hand_written_clamped_weight_form() {
    let request = req(vec![1.0, 0.0, 0.0, 1e-16], 2, 2);
    let out = analyze_spectrum(&request).unwrap();
    let reading = out.metrics.iter().find(|m| m.name == "matrix_entropy").unwrap().value.unwrap();
    let sum: f64 = out.singular_values.iter().sum();
    let handwritten: f64 = out
        .singular_values
        .iter()
        .map(|x| {
            let q = (x / sum).max(request.entropy_floor);
            -q.ln() * q
        })
        .sum();
    assert_ne!(
        reading.to_bits(),
        handwritten.to_bits(),
        "生产读数与手写 q·log q 同式位型相同：{reading:?} / {handwritten:?}"
    );
    assert_ne!(
        reading.exp().to_bits(),
        handwritten.exp().to_bits(),
        "exp 之后两者仍必须不同：{reading:?} / {handwritten:?}"
    );
}

/// 合约五：H = 0 的读数只有 `+0.0` 一种字节形态。
///
/// 1×1 矩阵的归一谱是 [1.0]；公式按 `0.0 - Σ` 归一，一元负号写法会给出 `-0.0`。
#[test]
fn matrix_entropy_of_a_single_component_is_positive_zero() {
    let out = analyze_spectrum(&req(vec![2.5], 1, 1)).unwrap();
    let metric = out.metrics.iter().find(|m| m.name == "matrix_entropy").unwrap();
    let value = metric.value.unwrap();
    assert_eq!(value.to_bits(), 0, "H = 0 的读数必须是 +0.0，得到 {value:?}");
    assert_eq!(metric.status, "ready");
}

/// 合约六：零能量谱让归一化概率未定义，公式层点名失败；`value` 保持 `None`，
/// 不折成 0，也不被「empty or zero-energy spectrum」的默认文案顶替。
#[test]
fn matrix_entropy_zero_spectrum_failure_is_attributed_to_the_formula() {
    let out = analyze_spectrum(&req(vec![0.0; 4], 2, 2)).unwrap();
    let metric = out.metrics.iter().find(|m| m.name == "matrix_entropy").unwrap();
    assert_eq!(metric.value, None);
    assert_eq!(metric.status, "undetermined");
    let reason = metric.reason.as_deref().unwrap_or("");
    assert!(
        reason.contains("formula_matrix_entropy"),
        "缺失原因必须点名公式，得到 {reason:?}"
    );
}
