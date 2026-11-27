use super::*;

#[test]
fn runs_are_mean_of_consecutive_ones() {
    let chapters = vec![
        ChapterEval {
            nll: 0.0,
            hit: 0.0,
            n_tokens: 5,
            n_chars: 1,
        },
        ChapterEval {
            nll: 0.0,
            hit: 0.0,
            n_tokens: 4,
            n_chars: 1,
        },
    ];
    // 11100 | 0110 => 两次 run: 3 和 2
    assert!((mean_hit_run("111000110", &chapters) - 2.5).abs() < 1e-12);
}

#[test]
fn set_need_uses_widest_topk_and_is_macro_by_chapter() {
    let chapters = vec![
        ChapterEval {
            nll: 0.0,
            hit: 0.0,
            n_tokens: 2,
            n_chars: 1,
        },
        ChapterEval {
            nll: 0.0,
            hit: 0.0,
            n_tokens: 2,
            n_chars: 1,
        },
    ];
    // top-1: 10 | 00 -> 0.25；top-2: 11 | 01 -> 0.75。
    let rows = vec!["1000".to_string(), "1101".to_string()];
    let need = set_need(Some(&rows), &chapters).expect("应可读数");
    assert!((need - 0.25).abs() < 1e-12);
    assert!(set_need(None, &chapters).is_none());
    assert!(set_need(Some(&vec!["11".to_string()]), &chapters).is_none());
}
