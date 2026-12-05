//! 公式发现测试：novelty 基线、真实新公式泛化、统计判据、复算。

use atlas_formula::{Library, Value};

use super::{discovery_families, solved_kinds};
use crate::rsi::discovery::*;
use crate::rsi::env::RsiSplitSizes;
use crate::rsi::tasks::{close, generate_family_kinds, DISCOVERY_KINDS};

fn request() -> RsiDiscoveryRequest {
    RsiDiscoveryRequest {
        seed: 7,
        difficulty: 3,
        split: RsiSplitSizes {
            train: 4,
            dev: 8,
            sealed: 10,
        },
    }
}

fn kind_request() -> RsiDiscoveryRequest {
    RsiDiscoveryRequest {
        seed: 7,
        difficulty: 2,
        split: RsiSplitSizes {
            train: 4,
            dev: 8,
            sealed: 8,
        },
    }
}

#[test]
fn discovery_is_sound_and_counts_conserve() {
    let report = run_discovery(&request()).unwrap();
    assert!(discovery_violations(&report).is_empty());
    assert!(report.candidates_enumerated > 0);
    assert_eq!(
        report.candidates_enumerated,
        report.candidates_compiled + report.candidates_rejected
    );
}

#[test]
fn discovery_targets_are_outside_current_program_space() {
    let report = run_discovery(&request()).unwrap();
    // novelty：现有程序空间解不出任何靶子题，发现才有意义。
    assert_eq!(report.baseline_program_solved, 0);
}

#[test]
fn discovers_a_new_formula_that_generalizes() {
    let report = run_discovery(&request()).unwrap();
    assert!(!report.discovered.is_empty(), "应至少发现一条新公式");
    let gap = report
        .discovered
        .iter()
        .find(|formula| formula.solves_kinds.contains(&"spectral_gap".to_string()))
        .expect("应发现解出谱隙的公式");
    assert!(gap.sealed_solved > 0);
    // 公式名是发现命名，不是库里已有公式。
    assert!(gap.name.starts_with("discovered_"));

    // 独立复核：把发现的公式注册到一个新库，在另一颗种子的 held-out 靶子上真跑。
    let lib = Library::from_sources(&[gap.source.as_str()]).unwrap();
    let held_out = generate_family_kinds(
        0xDEAD_BEEF,
        5,
        12,
        &std::collections::BTreeSet::new(),
        &DISCOVERY_KINDS,
    );
    let mut solved_gap = 0usize;
    let mut total_gap = 0usize;
    for task in &held_out.tasks {
        if task.kind != "spectral_gap" {
            continue;
        }
        total_gap += 1;
        let value = Value::Matrix {
            rows: task.tensor.rows,
            cols: task.tensor.cols,
            data: task.tensor.data.clone(),
        };
        if let Some(Ok(Value::Scalar(v))) = lib.eval(&gap.name, &[value]) {
            if close(v, task.truth) {
                solved_gap += 1;
            }
        }
    }
    assert!(total_gap > 0);
    assert_eq!(solved_gap, total_gap, "发现的谱隙公式应在未见张量上全部解出");
}

#[test]
fn tampered_discovery_is_caught() {
    let report = run_discovery(&request()).unwrap();
    let mut tampered = report.clone();
    tampered.discovered.clear();
    assert!(discovery_violations(&tampered).iter().any(|v| v.contains("发现公式")));
    let mut tampered = report.clone();
    tampered.discovery_digest = "sha256:forged".into();
    assert!(discovery_violations(&tampered).iter().any(|v| v.contains("摘要")));
}

#[test]
fn mixed_family_discovers_every_kind_independently() {
    let report = run_discovery(&kind_request()).unwrap();
    for kind in DISCOVERY_KINDS {
        assert!(
            report.discovered.iter().any(|formula| formula
                .solves_kinds
                .iter()
                .any(|solved| solved.as_str() == kind)),
            "混合族应至少发现一条按种类全解 `{kind}` 的公式"
        );
    }

    let quadratic_with_pow = report.discovered.iter().any(|formula| {
        formula
            .solves_kinds
            .iter()
            .any(|kind| kind == "quadratic_response")
            && formula.source.contains("pow(")
    });
    assert!(quadratic_with_pow, "平方响应需要扩展幂族参与发现");

    let polarization_with_abs = report.discovered.iter().any(|formula| {
        formula
            .solves_kinds
            .iter()
            .any(|kind| kind == "polarization")
            && formula.source.contains("abs(")
    });
    assert!(polarization_with_abs, "极化度需要扩展绝对值族参与发现");
}

#[test]
fn kind_admission_is_mutually_exclusive() {
    let request = kind_request();
    let (dev, sealed) = discovery_families(&request).unwrap();
    let source = "formula __gap_only<u>(x: u[,]) -> u = max(eigvalsh(x)) - min(eigvalsh(x))";
    let lib = Library::from_sources(&[source]).unwrap();
    let kinds = solved_kinds(&dev, &sealed, &lib, "__gap_only");
    assert!(
        kinds.iter().any(|kind| kind == "spectral_gap"),
        "谱隙公式应被记入 spectral_gap：{kinds:?}"
    );
    assert!(
        !kinds.iter().any(|kind| kind == "polarization"),
        "只解谱隙的公式不得被记入 polarization：{kinds:?}"
    );
}

/// CLI 端到端守门用的参数化在这里也钉一遍。
///
/// `atlas rsi discovery --seed 7 --difficulty 3 --dev 16 --sealed 16` 是唯一跑完整条
/// 发现回路的端到端守门；Rust 单测原本只用自己更小的一套族（dev 8 / sealed 10），
/// 那套族恰好撞不上种植格点的恒等式，于是 novelty 基线被破坏时单测仍然全绿。
#[test]
fn cli_parameterization_keeps_targets_outside_program_space() {
    let request = RsiDiscoveryRequest {
        seed: 7,
        difficulty: 3,
        split: RsiSplitSizes {
            train: 40,
            dev: 16,
            sealed: 16,
        },
    };
    let report = run_discovery(&request).unwrap();
    assert_eq!(
        report.baseline_program_solved,
        0,
        "CLI 参数化下现有程序空间解出了靶子题：新颖性基线被破坏"
    );
}
