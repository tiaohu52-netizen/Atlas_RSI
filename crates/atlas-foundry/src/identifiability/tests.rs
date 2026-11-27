//! 一阶可识别性证书的判定核测试：维度全部手算，独立于被测实现。

use super::*;

fn certificate(
    structure: &str,
    ambient_dim: u64,
    gauge_dim: u64,
    measured_rank: u64,
) -> StructureCertificate {
    StructureCertificate {
        structure: structure.into(),
        kind: "matrix".into(),
        invariant: "spectrum".into(),
        symmetry: "orthogonal".into(),
        ambient_dim,
        gauge_dim,
        measured_rank,
        status: recompute(ambient_dim, gauge_dim, measured_rank),
        rank_source: None,
        rank_tolerance: None,
    }
}

fn recompute(ambient_dim: u64, gauge_dim: u64, measured_rank: u64) -> String {
    let structure = StructureCertificate {
        structure: "probe".into(),
        kind: "matrix".into(),
        invariant: "spectrum".into(),
        symmetry: "orthogonal".into(),
        ambient_dim,
        gauge_dim,
        measured_rank,
        status: STATUS_IDENTIFIABLE.into(),
        rank_source: None,
        rank_tolerance: None,
    };
    structure.recomputed_status().to_string()
}

fn document(structures: Vec<StructureCertificate>) -> Identifiability {
    Identifiability {
        schema: SCHEMA_IDENTIFIABILITY.into(),
        spec_id: "known_spectrum".into(),
        spec_digest: "sha256:spec".into(),
        structures,
    }
}

/// 一般 m×n 矩阵的谱测量：`N = mn`，规范群 `O(m)×O(n)` 在满秩点的轨道维数
/// `m(m−1)/2 + n(n−1)/2 − (m−n)(m−n−1)/2`（m ≥ n），测量秩 `min(m, n)`。
fn matrix_spectrum(m: u64, n: u64) -> StructureCertificate {
    let (long, short) = if m >= n { (m, n) } else { (n, m) };
    let ambient = m * n;
    // 方形矩阵的稳定子是离散的（维数 0）；矩形要减去 `O(m−n)` 的维数。
    let stabilizer = if long > short {
        (long - short) * (long - short - 1) / 2
    } else {
        0
    };
    let gauge = long * (long - 1) / 2 + short * (short - 1) / 2 - stabilizer;
    certificate("planted.spectrum", ambient, gauge, short)
}

#[test]
fn square_spectrum_matches_the_hand_counted_dimensions() {
    // 2×2：N=4，g=1+1=2，r=2 ⇒ 2+2=4。
    let two = matrix_spectrum(2, 2);
    assert_eq!((two.ambient_dim, two.gauge_dim, two.measured_rank), (4, 2, 2));
    assert_eq!(two.invariant_dim(), 2);
    assert_eq!(two.recomputed_status(), STATUS_IDENTIFIABLE);

    // 4×4：N=16，g=6+6=12，r=4 ⇒ 4+12=16。
    let four = matrix_spectrum(4, 4);
    assert_eq!((four.ambient_dim, four.gauge_dim, four.measured_rank), (16, 12, 4));
    assert_eq!(four.recomputed_status(), STATUS_IDENTIFIABLE);
}

#[test]
fn rectangular_spectrum_uses_the_stabilizer_correction() {
    // 3×2：N=6，g=3+1−0=4，r=2 ⇒ 6。
    let three_by_two = matrix_spectrum(3, 2);
    assert_eq!((three_by_two.ambient_dim, three_by_two.gauge_dim, three_by_two.measured_rank), (6, 4, 2));
    assert_eq!(three_by_two.recomputed_status(), STATUS_IDENTIFIABLE);

    // 4×2：N=8，g=6+1−1=6，r=2 ⇒ 8（不减去 O(m−n) 会得到 7，等式就差 1）。
    let four_by_two = matrix_spectrum(4, 2);
    assert_eq!((four_by_two.ambient_dim, four_by_two.gauge_dim, four_by_two.measured_rank), (8, 6, 2));
    assert_eq!(four_by_two.recomputed_status(), STATUS_IDENTIFIABLE);
}

#[test]
fn symmetric_spectrum_counts_the_upper_triangle() {
    // 对称 3×3：N=6，g=3（O(3)），r=3 ⇒ 6。
    let symmetric = certificate("planted.symmetric", 6, 3, 3);
    assert_eq!(symmetric.invariant_dim(), 3);
    assert_eq!(symmetric.recomputed_status(), STATUS_IDENTIFIABLE);
}

#[test]
fn partial_spectrum_is_only_gauge_identifiable() {
    // 4×4 只测顶奇异值：N=16，g=12，r=1 ⇒ 余下 3 维测不到。
    let partial = certificate("planted.spectrum", 16, 12, 1);
    assert_eq!(partial.unidentified_dim(), 3);
    assert_eq!(partial.recomputed_status(), STATUS_GAUGE_ONLY);
    assert!(identifiability_violations(&document(vec![partial])).is_empty());
}

#[test]
fn a_balanced_certificate_has_no_violations() {
    assert!(identifiability_violations(&document(vec![matrix_spectrum(4, 4)])).is_empty());
}

#[test]
fn over_claimed_rank_is_a_violation() {
    // rank + gauge = 17 > 16：规范方向与测量方向不独立。
    let over = certificate("planted.spectrum", 16, 12, 5);
    let violations = identifiability_violations(&document(vec![over]));
    assert!(
        violations.iter().any(|message| message.contains("超过 ambient_dim")),
        "{violations:?}"
    );
}

#[test]
fn declared_status_must_match_the_recomputed_one() {
    let mut lying = matrix_spectrum(4, 4);
    lying.status = STATUS_GAUGE_ONLY.into();
    let violations = identifiability_violations(&document(vec![lying]));
    assert!(
        violations.iter().any(|message| message.contains("重算")),
        "{violations:?}"
    );
}

#[test]
fn duplicate_and_empty_structures_are_rejected() {
    let violations = identifiability_violations(&document(vec![]));
    assert!(violations.iter().any(|message| message.contains("空证书")), "{violations:?}");

    let duplicates = identifiability_violations(&document(vec![
        matrix_spectrum(2, 2),
        matrix_spectrum(2, 2),
    ]));
    assert!(
        duplicates.iter().any(|message| message.contains("重复")),
        "{duplicates:?}"
    );
}

#[test]
fn unknown_schema_and_empty_spec_are_rejected() {
    let mut cert = document(vec![matrix_spectrum(2, 2)]);
    cert.schema = "atlas.identifiability/2".into();
    cert.spec_id = String::new();
    let violations = identifiability_violations(&cert);
    assert!(violations.iter().any(|message| message.contains("schema")), "{violations:?}");
    assert!(violations.iter().any(|message| message.contains("spec_id")), "{violations:?}");
}

#[test]
fn numerical_rank_must_carry_a_positive_tolerance() {
    let mut structure = matrix_spectrum(2, 2);
    structure.rank_source = Some("numerical_svd".into());
    structure.rank_tolerance = Some(0.0);
    let violations = identifiability_violations(&document(vec![structure]));
    assert!(
        violations.iter().any(|message| message.contains("rank_tolerance")),
        "{violations:?}"
    );
}

#[test]
fn shape_hypothesis_cannot_claim_identifiability() {
    let mut structure = matrix_spectrum(2, 2);
    structure.rank_source = Some("shape_hypothesis".into());
    let violations = identifiability_violations(&document(vec![structure]));
    assert!(
        violations.iter().any(|message| message.contains("形状假设")),
        "{violations:?}"
    );
}

#[test]
fn rank_deficient_certificate_is_gauge_only() {
    // 4×4 只测到秩 1：N=16，g=C(4−1,2)+C(4−1,2)=6，r=1 ⇒ 7 ≠ 16。
    let structure = certificate("planted.spectrum", 16, 6, 1);
    assert_eq!(structure.recomputed_status(), STATUS_GAUGE_ONLY);
    assert_eq!(structure.unidentified_dim(), 9);
}
