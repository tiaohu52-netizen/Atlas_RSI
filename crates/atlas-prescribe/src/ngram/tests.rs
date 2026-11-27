use super::*;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn known_bigram_probabilities() {
    // 训练流：1,2,1,2 → unigram 1:2, 2:2；bigram (1,2):2, (2,1):1。
    let model = build_model(&[vec![1, 2, 1, 2]], 2);
    let eval = evaluate(&model, &[vec![1, 2]], 8);
    // 位置 0（章节开头只有一阶）：0.5 * 0.4 = 0.2
    // 位置 1（二阶命中）：2/2 * 0.4^0 = 1.0
    let expected = -(0.2f64.ln()) / 2.0;
    assert!(close(eval.nll_per_token, expected));
    assert_eq!(eval.n_tokens, 2);
    assert!(close(eval.per_chapter_nll[0], expected));
}

#[test]
fn unseen_token_probability_is_finite() {
    let model = build_model(&[vec![1, 2, 1, 2]], 4);
    let eval = evaluate(&model, &[vec![3]], 8);
    // 从未出现：0.1 / (4 + 0.1*8) = 0.0208333...
    let expected = -((0.1f64) / 4.8).ln();
    assert!(eval.nll_per_token.is_finite());
    assert!(eval.nll_per_token > 0.0);
    assert!(close(eval.nll_per_token, expected));
}

#[test]
fn coverage_by_order() {
    let train = vec![vec![1, 2, 3]];
    let holdout = vec![vec![2, 3, 4]];
    assert!(close(coverage(&train, &holdout, 1), 2.0 / 3.0));
    assert!(close(coverage(&train, &holdout, 2), 0.5));
    assert!(close(coverage(&train, &holdout, 3), 0.0));
    // 留出 token 少于阶数 → 没有 gram → 视为全覆盖
    assert!(close(coverage(&train, &[vec![2]], 3), 1.0));
}

#[test]
fn self_repeat_counts() {
    assert!(close(self_repeat(&[vec![1, 1, 1]], 2), 0.5));
    assert!(close(self_repeat(&[vec![1, 1, 1]], 1), 2.0 / 3.0));
    assert_eq!(self_repeat(&[vec![]], 1), 0.0);
}
