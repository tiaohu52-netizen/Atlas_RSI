use super::*;

#[test]
fn inverse_of_diagonal_is_reciprocal() {
    let g = vec![vec![2.0, 0.0], vec![0.0, 4.0]];
    let inv = invert(&g).unwrap();
    assert!((inv[0][0] - 0.5).abs() < 1e-12);
    assert!((inv[1][1] - 0.25).abs() < 1e-12);
    assert!(inv[0][1].abs() < 1e-12);
}

#[test]
fn singular_matrix_is_rejected() {
    let g = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
    assert!(matches!(invert(&g), Err(LedgerError::Linear(_))));
}

#[test]
fn condition_number_of_diagonal() {
    let g = vec![vec![1.0, 0.0], vec![0.0, 100.0]];
    let cond = condition_number(&g).unwrap();
    assert!((cond - 100.0).abs() < 1e-8);
}

#[test]
fn asymmetric_matrix_is_rejected_for_spectrum() {
    let g = vec![vec![1.0, 2.0], vec![0.0, 1.0]];
    assert!(matches!(
        symmetric_eigenvalues(&g),
        Err(LedgerError::Linear(_))
    ));
}
