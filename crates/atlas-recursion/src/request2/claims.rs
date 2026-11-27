//! request/2 的能力主张自洽核（attestation 与 closure / 测量基的绑定）。
//!
//! 与 `recursion_violations_2`（`recursion.round_sound_2`）和 `transition_violations_2`
//! （`recursion.transition_sound_2`）共用——**单一实现**，两处规则各自消费。

use std::collections::BTreeSet;

use crate::contract::canonical;
use crate::request2::{is_digest, RecursionRequest2, LAYER_R3};

/// 一份 request/2 的能力主张自洽核：attestation 与 closure / 测量基的绑定。
///
/// 与 `recursion_violations_2` 和 `transition_violations_2` 共用（单一实现）：
/// - 未声明 R3 不得携带 attestation；
/// - 声明 R3 且**有**能力主张（closure 或测量基请求在场）时必须有 attestation，
///   摘要必须是 sha256，且每个在场能力面的 operation projection 都与 attestation 一致；
/// - 声明 R3 但两者皆缺的诚实缺口报告没有可证的主张，缺 attestation 不是违例；
/// - 测量基请求的目标必须与 `measurement_targets` 完全相等；closure 与测量基的
///   operation surface 必须一致（都在场时）。
pub fn capability_claim_violations(request: &RecursionRequest2) -> Vec<String> {
    let mut out = Vec::new();
    let declares_r3 = request.layers.iter().any(|layer| layer == LAYER_R3);
    let claims_capability =
        request.closure.is_some() || request.measurement_basis_request.is_some();
    if !declares_r3 {
        if request.catalog_attestation.is_some() {
            out.push("未声明 R3 的 request 不得携带 Catalog attestation".into());
        }
    } else {
        match &request.catalog_attestation {
            None if claims_capability => out.push("R3 request 缺少 Catalog attestation".into()),
            None => {}
            Some(attestation) => {
                if !is_digest(&attestation.catalog_digest)
                    || !is_digest(&attestation.composition_digest)
                {
                    out.push(
                        "Catalog attestation 的 catalog/composition digest 必须是 sha256".into(),
                    );
                }
                let mut ids = attestation.approved_compositions.clone();
                ids.sort();
                ids.dedup();
                if ids != attestation.approved_compositions {
                    out.push("Catalog attestation approved_compositions 必须排序且无重复".into());
                }
                // 逐主张核对：提供了哪个能力面，就核对哪个面的 operation projection。
                if let Some(closure) = &request.closure {
                    if &closure.request.operations != &attestation.operations {
                        out.push(
                            "Catalog attestation operation surface 必须与 closure request 一致"
                                .into(),
                        );
                    }
                }
                if let Some(basis_request) = &request.measurement_basis_request {
                    if &basis_request.operations != &attestation.operations {
                        out.push(
                            "Catalog attestation operation surface 必须与 measurement_basis request 一致"
                                .into(),
                        );
                    }
                }
            }
        }
    }
    if let Some(basis_request) = &request.measurement_basis_request {
        if basis_request.schema != atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST {
            out.push(format!(
                "measurement_basis_request.schema 必须是 `{}`",
                atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST
            ));
        }
        if basis_request.targets.iter().collect::<BTreeSet<_>>()
            != request.measurement_targets.iter().collect::<BTreeSet<_>>()
        {
            out.push(
                "measurement_basis_request.targets 必须与 measurement_targets 完全相等".into(),
            );
        }
        if let Some(closure) = &request.closure {
            if canonical(&closure.request.operations) != canonical(&basis_request.operations) {
                out.push("closure 与测量基 operation surface 不一致".into());
            }
        }
    }
    out
}
