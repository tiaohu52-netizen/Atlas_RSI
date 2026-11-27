use super::*;

#[test]
fn counts_and_boundaries() {
    let train = vec![vec![1u32, 2, 2, 3], vec![2, 3, 4]];
    let stats = split_stats(&train, 8, 10).expect("stats");
    assert_eq!(stats.files, 2);
    assert_eq!(stats.n_tokens, 7);
    assert_eq!(stats.n_unique, 4);
    assert_eq!(stats.hapax_count, 2);
    assert!((stats.hapax_ratio - 0.5).abs() < 1e-12);
    // 边界 (3,2) 不计：文件 1 的 bigram = (1,2),(2,2),(2,3)；文件 2 = (2,3),(3,4)
    assert_eq!(stats.n_bigrams, 5);
    assert!((stats.top_bigram_share - 0.4).abs() < 1e-12);
    assert_eq!(stats.top_tokens[0], TokenCount { id: 2, count: 3 });
    assert_eq!(
        stats.top_bigrams[0],
        BigramCount {
            a: 2,
            b: 3,
            count: 2
        }
    );
}

#[test]
fn holdout_unseen() {
    let train = vec![vec![1u32, 2]];
    let holdout = vec![vec![2u32, 3, 3]];
    let report = coverage(&train, &holdout, 8, 5).expect("coverage");
    assert_eq!(report.holdout.n_unique, 2);
    assert_eq!(report.comparison.holdout_unseen_in_train, 1);
    assert!((report.comparison.holdout_unseen_rate - 0.5).abs() < 1e-12);
    assert_eq!(report.train.top_tokens[0].id, 1);
}

#[test]
fn out_of_vocab() {
    let train = vec![vec![9u32]];
    match coverage(&train, &[], 8, 5) {
        Err(TokenError::OutOfVocab { id, vocab_size }) => {
            assert_eq!(id, 9);
            assert_eq!(vocab_size, 8);
        }
        other => panic!("应报越界，得到 {:?}", other),
    }
}
