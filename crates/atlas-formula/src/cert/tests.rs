//! 证书生成的单元测试：翻译、β 归约、脱糖、导数镜像与采样点。

use num_bigint::BigInt;
use num_rational::BigRational;

use super::{analyze, q_text, sderiv_mirror, sterm_text, translate_closed, STerm};
use crate::Library;

fn rat(n: i64, d: i64) -> BigRational {
    BigRational::new(BigInt::from(n), BigInt::from(d))
}

fn lib() -> Library {
    Library::from_sources(&[
        "formula square(x: scalar) -> scalar = x * x",
        "formula probe(x: scalar) -> scalar = square(x) + 0.1",
    ])
    .unwrap()
}

#[test]
fn literals_translate_with_exact_source_text() {
    let lib = Library::from_sources(&["formula f(x: scalar) -> scalar = 0.1 + x"]).unwrap();
    let formula = lib.get("f").unwrap();
    let term = translate_closed(&formula.formula.body, &lib).unwrap();
    let text = sterm_text(&term);
    assert!(text.contains("(Q.make 1 10)"), "{text}");
}

#[test]
fn calls_inline_and_beta_reduce_away_all_lets() {
    let lib = lib();
    let formula = lib.get("probe").unwrap();
    let term = translate_closed(&formula.formula.body, &lib).unwrap();
    assert!(!sterm_text(&term).contains("letv"), "{}", sterm_text(&term));
    // probe(x) = square(x) + 0.1 = x*x + 1/10
    assert!(sterm_text(&term).contains("(.mul (.var \"x\") (.var \"x\"))"), "{}", sterm_text(&term));
}

#[test]
fn comparison_desugaring_flips_and_negates() {
    let lib = Library::from_sources(&[
        "formula f(x: scalar) -> flag = x > 2",
        "formula g(x: scalar) -> flag = x != 1",
    ])
    .unwrap();
    let mut texts = String::new();
    for name in ["f", "g"] {
        let formula = lib.get(name).unwrap();
        texts.push_str(&sterm_text(&translate_closed(&formula.formula.body, &lib).unwrap()));
    }
    let text = texts;
    // x > 2 → lt 2 x
    assert!(text.contains("(.lt (.lit (Q.ofInt 2)) (.var \"x\"))"), "{text}");
    // x != 1 → 1 - eq x 1
    assert!(text.contains("(.eq (.var \"x\") (.lit (Q.ofInt 1)))"), "{text}");
}

#[test]
fn pow_extracts_the_literal_exponent() {
    let lib = Library::from_sources(&["formula f(x: scalar) -> scalar = pow(x, 2)"]).unwrap();
    let formula = lib.get("f").unwrap();
    let term = translate_closed(&formula.formula.body, &lib).unwrap();
    assert!(sterm_text(&term).contains("(.powr (.var \"x\") (Q.ofInt 2))"), "{}", sterm_text(&term));
}

#[test]
fn beta_substitution_is_capture_avoiding() {
    // let x = y in (let y = x in y)：内层 y 绑定不能捕获外层的 y。
    let inner = STerm::Letv(
        "y".to_string(),
        Box::new(STerm::Var("x".to_string())),
        Box::new(STerm::Var("y".to_string())),
    );
    let outer = STerm::Letv(
        "x".to_string(),
        Box::new(STerm::Var("y".to_string())),
        Box::new(inner),
    );
    let reduced = outer.beta_reduce();
    let text = sterm_text(&reduced);
    // 归约结果必须引用自由变量 y，而不是被内层绑定的 y。
    assert_eq!(reduced, STerm::Var("y".to_string()), "{text}");
}

#[test]
fn sderiv_mirror_matches_the_lean_layout() {
    // d/dx (x * x) = (1 * x) + (x * 1)，结构逐项一致（内核 native_decide 判等）。
    let term = STerm::Mul(
        Box::new(STerm::Var("x".to_string())),
        Box::new(STerm::Var("x".to_string())),
    );
    let deriv = sderiv_mirror(&term, "x").unwrap();
    let text = sterm_text(&deriv);
    assert!(text.contains("(.add (.mul (.lit (Q.ofInt 1)) (.var \"x\"))"), "{text}");
}

#[test]
fn sample_points_use_exact_rational_values() {
    let lib = Library::from_sources(&[
        "formula decay(x: scalar) -> scalar = 1.0 - x",
    ])
    .unwrap();
    let cert = analyze(lib.get("decay").unwrap(), &lib).unwrap();
    assert!(!cert.points.is_empty());
    // 对角点 (1, 1)：1.0 - 1 = 0
    let diagonal = &cert.points[0];
    assert_eq!(diagonal.value, rat(0, 1));
}

#[test]
fn q_text_is_canonical() {
    assert_eq!(q_text(&rat(3, 4)), "(Q.make 3 4)");
    assert_eq!(q_text(&rat(2, 1)), "(Q.ofInt 2)");
    assert_eq!(q_text(&rat(-1, 2)), "(Q.make (-1) 2)");
}

#[test]
fn array_kernels_are_reported_untranslatable() {
    let lib = Library::from_sources(&["formula f(x: scalar) -> scalar = sum(x)"]);
    assert!(lib.is_err() || {
        let lib = Library::from_sources(&[
            "formula f<u>(x: u[]) -> u = sum(x)",
        ])
        .unwrap();
        analyze(lib.get("f").unwrap(), &lib).is_err()
    });
}

// ---- 张量片段（第二期）：翻译、devalT 镜像、inferT 镜像、证人搜索 ----

use super::tensor::{
    analyze_tensor, devalt_mirror, tterm_text, RTVal,
};

fn tensor_lib() -> Library {
    Library::from_sources(&[
        "formula entropy(p: scalar[vocab], floor: scalar) -> scalar = 0.0 - sum(p .* log(clamp(p, floor, 1.0)), vocab)",
        "formula vnorm<u>(x: u[]) -> u = norm(x)",
        "formula half(x: scalar[v]) -> scalar[v] = softmax(x, v)",
        "formula spec<u>(m: u[r, c]) -> u[] = eigvalsh(m)",
        "formula grab(logits: scalar[pos, vocab], target: index[pos]) -> scalar[pos] = gather(logits, target, vocab)",
        "formula pick(x: scalar[], a: scalar[], b: scalar[]) -> scalar[] = where(x < 1, a, b)",
    ])
    .unwrap()
}

fn tv(lens: &[usize], names: &[&str], data: &[(i64, i64)]) -> RTVal {
    RTVal {
        lens: lens.to_vec(),
        names: names.iter().map(|s| s.to_string()).collect(),
        data: data.iter().map(|(n, d)| rat(*n, *d)).collect(),
    }
}


#[test]
fn tensor_translation_resolves_axis_slots() {
    let lib = tensor_lib();
    let formula = lib.get("entropy").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    let text = tterm_text(&cert.term);
    assert!(text.contains("(.sumRA"), "{text}");
    assert!(text.contains("\"vocab\""), "{text}");
    assert!(text.contains("(.elemul"), "{text}");
    assert!(text.contains("(.clampE"), "{text}");
    assert!(!text.contains("letv"), "{text}");
}

#[test]
fn tensor_deval_mirror_vector_arithmetics() {
    let lib = tensor_lib();
    let formula = lib.get("half").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    // softmax([1/2, 1/2], v) = [1/2, 1/2]（均匀切片精确）
    let env = vec![(
        "x".to_string(),
        tv(&[2], &["v"], &[(1, 2), (1, 2)]),
    )];
    let out = devalt_mirror(&cert.term, &env).unwrap();
    assert_eq!(out.data, vec![rat(1, 2), rat(1, 2)]);
}

#[test]
fn tensor_deval_mirror_softmax_nonuniform_is_none() {
    let lib = tensor_lib();
    let formula = lib.get("half").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    let env = vec![("x".to_string(), tv(&[2], &["v"], &[(1, 2), (1, 3)]))];
    assert!(devalt_mirror(&cert.term, &env).is_none());
}

#[test]
fn tensor_deval_mirror_spectral_diagonal_only() {
    let lib = tensor_lib();
    let formula = lib.get("spec").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    let diag = tv(&[2, 2], &["r", "c"], &[(3, 1), (0, 1), (0, 1), (1, 1)]);
    let env = vec![("m".to_string(), diag)];
    let out = devalt_mirror(&cert.term, &env).unwrap();
    // 对角矩阵的特征值 = 对角元升序
    assert_eq!(out.data, vec![rat(1, 1), rat(3, 1)]);
    let dense = tv(&[2, 2], &["r", "c"], &[(3, 1), (1, 1), (1, 1), (1, 1)]);
    let env = vec![("m".to_string(), dense)];
    assert!(devalt_mirror(&cert.term, &env).is_none());
}

#[test]
fn tensor_deval_mirror_gather_block_math() {
    let lib = tensor_lib();
    let formula = lib.get("grab").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    // logits[pos=2, vocab=2] = [[7,8],[9,10]]，target[pos] = [1,0] → [8,9]
    let logits = tv(&[2, 2], &["pos", "vocab"], &[(7, 1), (8, 1), (9, 1), (10, 1)]);
    let target = tv(&[2], &["pos"], &[(1, 1), (0, 1)]);
    let env = vec![
        ("logits".to_string(), logits),
        ("target".to_string(), target),
    ];
    let out = devalt_mirror(&cert.term, &env).unwrap();
    assert_eq!(out.data, vec![rat(8, 1), rat(9, 1)]);
    assert_eq!(out.lens, vec![2]);
}

#[test]
fn tensor_deval_mirror_where_branches_merge_layout() {
    let lib = tensor_lib();
    let formula = lib.get("pick").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    // x = [1/2, 3/2]：x < 1 = [1, 0]；分支 a = [5,5]、b = [7,7] 同形
    let x = tv(&[2], &[""], &[(1, 2), (3, 2)]);
    let env = vec![
        ("x".to_string(), x),
        ("a".to_string(), tv(&[2], &[""], &[(5, 1), (5, 1)])),
        ("b".to_string(), tv(&[2], &[""], &[(7, 1), (7, 1)])),
    ];
    let out = devalt_mirror(&cert.term, &env).unwrap();
    assert_eq!(out.data, vec![rat(5, 1), rat(7, 1)]);
}

#[test]
fn tensor_infer_mirror_entropy_type() {
    let lib = tensor_lib();
    let formula = lib.get("entropy").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    assert!(cert.expectation.is_some(), "{:?}", cert.notes);
    // 结果标量：rank 0、无量纲
    let expectation = cert.expectation.as_ref().unwrap();
    assert!(expectation.contains(", 0, [], "), "{expectation}");
}

#[test]
fn tensor_infer_mirror_norm_carries_half_power_out() {
    let lib = tensor_lib();
    let formula = lib.get("vnorm").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    let expectation = cert.expectation.as_ref().expect("norm 的类型推理应成功");
    // norm(x: u[]) -> u：维度继承 u（指数 1），秩 0
    assert!(expectation.contains("(UKey.var \"u\")"), "{expectation}");
    assert!(expectation.contains(", 0, [], "), "{expectation}");
}

#[test]
fn tensor_witness_search_entropy_len1_config() {
    let lib = tensor_lib();
    let formula = lib.get("entropy").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    // len-1 全零配置：p = [0]，clamp 到 [floor,1] = [1,1] ⇒ log(1) = 0，和为 0，
    // 0 - 0 = 0 ⇒ deval 精确成立（证人梯子第一档）。
    assert!(!cert.points.is_empty(), "{:?}", cert.notes);
}

#[test]
fn tensor_witness_spectral_rows_get_diagonal_witnesses() {
    let lib = tensor_lib();
    let formula = lib.get("spec").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    assert!(!cert.points.is_empty(), "{:?}", cert.notes);
    // len-2 对角证人 diag [2,3] ⇒ 特征值升序 [2,3]（在证人梯子中的某档）
    assert!(cert.points.iter().any(|point| point.value.data == vec![rat(2, 1), rat(3, 1)]),
        "{:?}", cert.points.iter().map(|p| p.value.data.clone()).collect::<Vec<_>>());
    assert!(cert.points.iter().all(|point| point.value.lens.len() == 1));
}

#[test]
fn tensor_infer_envs_use_declared_ranks_and_axes() {
    let lib = tensor_lib();
    let formula = lib.get("grab").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    let entry = cert
        .env_entries
        .iter()
        .find(|(name, _)| name == "logits")
        .expect("logits 的类型条目");
    assert_eq!(entry.1.rank, 2);
    assert_eq!(entry.1.axes, vec!["pos".to_string(), "vocab".to_string()]);
}

#[test]
fn tensor_mirror_and_infer_agree_on_gather_result_rank() {
    let lib = tensor_lib();
    let formula = lib.get("grab").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    let expectation = cert.expectation.as_ref().unwrap();
    // gather(logits[pos,vocab], target[pos], vocab) → 去掉 vocab 轴剩 pos：rank 1
    assert!(expectation.contains(", 1, [\"pos\"], "), "{expectation}");
}

#[test]
fn let_bound_scalars_satisfy_binary_max() {
    // odds 经 let 绑定后是静态标量：max(odds, 0.0) 的二元形必须可翻译
    // （运行时对标量两参执行逐点选择，检查端同一口径）。
    let lib = Library::from_sources(&[
        "formula nllish(bad: scalar[], peak_gap: scalar) -> scalar = let odds = peak_gap + log(sum(exp(bad))) in max(odds, 0.0)",
    ])
    .unwrap();
    let formula = lib.get("nllish").unwrap();
    let cert = analyze_tensor(formula, &lib).unwrap();
    let text = tterm_text(&cert.term);
    assert!(text.contains("(.maxS"), "{text}");
}
