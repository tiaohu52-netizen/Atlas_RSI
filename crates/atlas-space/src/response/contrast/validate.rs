//! Cross-field validation for contrast reports.
//!
//! The gate recomputes scale and residual from the published points; it does
//! not trust the intermediate values written by the producer.

use std::collections::{BTreeMap, BTreeSet};

use atlas_compute::ContextOrigin;
use atlas_core::{Scope, Unit};

use super::compute::{
    max_relative_residual, outcome_for, scale_of, transfer_outcome,
};
use super::readout::{condition_locator, pathway_locator, SCALE_ESTIMATOR};
use super::{ContrastOutcome, ContrastPair, ResponseContrastReport, SCHEMA_RESPONSE_CONTRAST};

/// Floating point equality at report precision; the gate recomputes rather
/// than trusting a serialized intermediate.
fn same_number(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => (left - right).abs() <= 1e-9,
        (None, None) => true,
        _ => false,
    }
}

impl ResponseContrastReport {
    /// Parse without rejecting unknown open-vocabulary names.
    pub fn from_json_value(value: &serde_json::Value) -> Result<Self, crate::response::ResponseError> {
        Ok(serde_json::from_value(value.clone())?)
    }

    /// Return cross-field violations; the gate recomputes scale and residual.
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_RESPONSE_CONTRAST {
            out.push(format!("schema must be `{SCHEMA_RESPONSE_CONTRAST}`"));
        }
        for (name, value) in [
            ("id", self.id.as_str()),
            ("relation", self.relation.as_str()),
            ("input.path", self.input.path.as_str()),
            ("input.digest", self.input.digest.as_str()),
            ("input.response_id", self.input.response_id.as_str()),
            ("provenance.generator", self.provenance.generator.as_str()),
        ] {
            if value.trim().is_empty() {
                out.push(format!("{name} must not be empty"));
            }
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 || self.tolerance >= 1.0 {
            out.push("tolerance must be finite and in [0, 1)".to_string());
        }
        if self.input.space_a == self.input.space_b {
            out.push("input spaces must be different".to_string());
        }
        for (index, series) in self.series.iter().enumerate() {
            let at = format!("series[{index}]");
            if !matches!(series.status.as_str(), "ready" | "partial") {
                out.push(format!("{at}.status must be `ready` or `partial`"));
            }
            let mut previous = f64::NEG_INFINITY;
            for (point_index, point) in series.points.iter().enumerate() {
                let point_at = format!("{at}.points[{point_index}]");
                if !point.alpha.is_finite() || point.alpha <= 0.0 {
                    out.push(format!("{point_at}.alpha must be positive and finite"));
                }
                if point.alpha <= previous {
                    out.push(format!("{point_at}.alpha must be strictly increasing"));
                }
                previous = point.alpha;
                if !point.delta_nll.is_finite() {
                    out.push(format!("{point_at}.delta_nll must be finite"));
                }
                for (name, value) in [
                    ("forward_kl", point.forward_kl),
                    ("reverse_kl", point.reverse_kl),
                    ("delta_logprob_l2", point.delta_logprob_l2),
                    ("linearized", point.linearized),
                ] {
                    if value.is_some_and(|value| !value.is_finite()) {
                        out.push(format!("{point_at}.{name} must be finite when present"));
                    }
                }
                for (text_index, text) in point.per_text.iter().enumerate() {
                    if !text.delta_nll.is_finite() {
                        out.push(format!(
                            "{point_at}.per_text[{text_index}].delta_nll must be finite"
                        ));
                    }
                }
            }
            if let Some(growth) = &series.growth {
                if !growth.exponent.is_finite() || growth.n < 2 {
                    out.push(format!("{at}.growth is invalid"));
                }
                if growth.r2.is_some_and(|r2| !r2.is_finite()) {
                    out.push(format!("{at}.growth.r2 must be finite when present"));
                }
            }
            if let Some(linearized) = &series.linearized {
                if !linearized.min_ratio.is_finite()
                    || !linearized.max_ratio.is_finite()
                    || !(0.0..=1.0).contains(&linearized.sign_agreement)
                    || linearized.n == 0
                {
                    out.push(format!("{at}.linearized is invalid"));
                }
            }
        }
        for (index, contrast) in self.contrasts.iter().enumerate() {
            let at = format!("contrasts[{index}]");
            if contrast.domain.is_empty() {
                out.push(format!("{at}.domain must not be empty"));
            }
            if contrast.domain.len() != contrast.points.len() {
                out.push(format!("{at}.domain and points must have equal length"));
            }
            for (point_index, point) in contrast.points.iter().enumerate() {
                let point_at = format!("{at}.points[{point_index}]");
                if !point.alpha.is_finite() || !point.a.is_finite() || !point.b.is_finite() {
                    out.push(format!("{point_at} has a non-finite alpha / a / b"));
                }
                if point.alpha.to_bits() != contrast.domain[point_index].to_bits() {
                    out.push(format!("{point_at}.alpha does not match domain[{point_index}]"));
                }
                if point.ratio.is_some_and(|ratio| !ratio.is_finite()) {
                    out.push(format!("{point_at}.ratio must be finite when present"));
                }
                match (contrast.scale, point.residual) {
                    (Some(_), Some(residual)) if !residual.is_finite() => {
                        out.push(format!("{point_at}.residual must be finite"));
                    }
                    (Some(scale), Some(residual)) => {
                        let expected_residual = point.b - scale * point.a;
                        if (residual - expected_residual).abs() > 1e-9 {
                            out.push(format!(
                                "{at}.points[{point_index}].residual does not match scale × a"
                            ));
                        }
                    }
                    (Some(_), None) => {
                        out.push(format!(
                            "{point_at}.residual is missing while a scale is declared"
                        ));
                    }
                    (None, Some(_)) => {
                        out.push(format!(
                            "{point_at}.residual must be absent when no scale was fitted; \
                             a missing scale is not zero"
                        ));
                    }
                    (None, None) => {}
                }
            }
            if let Some(scale) = contrast.scale {
                if !scale.is_finite() {
                    out.push(format!("{at}.scale must be finite"));
                }
            }
            match (contrast.scale, scale_of(&contrast.points)) {
                (Some(reported), Some(recomputed))
                    if (reported - recomputed).abs() > 1e-9 * recomputed.abs().max(1.0) =>
                {
                    out.push(format!("{at}.scale does not match the points"));
                }
                (None, Some(_)) => {
                    out.push(format!("{at} omits a scale that its points define"));
                }
                (Some(_), None) => {
                    out.push(format!(
                        "{at} claims a scale although space A response is zero"
                    ));
                }
                _ => {}
            }
            let (expected, _, recomputed_residual) =
                outcome_for(&contrast.points, contrast.scale, self.tolerance);
            if contrast.relation_outcome != expected {
                out.push(format!(
                    "{at}.relation_outcome `{}` does not follow from its points (expected `{}`)",
                    contrast.relation_outcome.as_str(),
                    expected.as_str()
                ));
            }
            if !same_number(contrast.max_relative_residual, recomputed_residual) {
                out.push(format!(
                    "{at}.max_relative_residual does not match the points"
                ));
            }
        }
        for (index, check) in self.rank_checks.iter().enumerate() {
            let at = format!("rank_checks[{index}]");
            if check.order_a.len() < 2 || check.order_a.len() != check.order_b.len() {
                out.push(format!("{at} needs at least two matched kinds on both sides"));
            }
            if check.agrees != (check.order_a == check.order_b) {
                out.push(format!("{at}.agrees does not match the orders"));
            }
        }
        for (index, transfer) in self.transfers.iter().enumerate() {
            let at = format!("transfers[{index}]");
            if transfer.fit_split == transfer.test_split {
                out.push(format!("{at} must test a different split"));
            }
            if !transfer.scale.is_finite() || transfer.scale <= 0.0 {
                out.push(format!("{at}.scale must be positive and finite"));
            }
            if transfer.points.is_empty() {
                out.push(format!("{at}.points must not be empty"));
            }
            let recomputed = max_relative_residual(&transfer.points, transfer.scale);
            if !same_number(transfer.max_relative_residual, recomputed) {
                out.push(format!(
                    "{at}.max_relative_residual does not match the test points"
                ));
            }
            let (expected, _) =
                transfer_outcome(transfer.fit_n as usize, &transfer.points, transfer.scale, self.tolerance);
            if transfer.relation_outcome != expected {
                out.push(format!(
                    "{at}.relation_outcome `{}` does not follow from the test points \
                     (expected `{}`)",
                    transfer.relation_outcome.as_str(),
                    expected.as_str()
                ));
            }
        }
        for (index, item) in self.incomparable.iter().enumerate() {
            if item.subject.trim().is_empty() || item.reason.trim().is_empty() {
                out.push(format!("incomparable[{index}] must have subject and reason"));
            }
        }
        out.extend(readout_violations(self));
        if self.provenance.recipe_digest.trim().is_empty() {
            out.push("provenance.recipe_digest must not be empty".to_string());
        }
        out
    }
}

/// Published readouts are claims other contracts will compare, so the gate
/// re-derives them: the value must be the fitted scale of a decided contrast,
/// and the identity must be the one this report's own input declares.
fn readout_violations(report: &ResponseContrastReport) -> Vec<String> {
    let mut out = Vec::new();
    let mut ids = BTreeSet::new();
    let condition = condition_locator(&report.input);
    let pathway = pathway_locator(&report.input);
    out.extend(observation_violations(report));
    // 每条 readout 都要找回自己的对照：先建一次索引，避免 O(readouts × contrasts)。
    // 重复的 (kind, split, sign) 保留第一条，与原来 `iter().find` 的语义一致。
    let mut by_key: BTreeMap<(&str, &str, i8), &ContrastPair> = BTreeMap::new();
    for pair in &report.contrasts {
        by_key
            .entry((pair.kind.as_str(), pair.split.as_str(), pair.sign))
            .or_insert(pair);
    }
    // 报告的观测口径是读数的唯一来源；读数不能自己另写一份。
    for (index, readout) in report.readouts.iter().enumerate() {
        let at = format!("readouts[{index}]");
        let selected = report.readout_observations.get(&readout.id).or(report.observation.as_ref());
        let recorded = selected.map(|observation| observation.context_map());
        let recorded_origin = selected.map_or(ContextOrigin::Unknown, |observation| observation.origin);
        if readout.id.trim().is_empty() {
            out.push(format!("{at}.id must not be empty"));
        } else if !ids.insert(readout.id.as_str()) {
            out.push(format!("duplicate readout id `{}`", readout.id));
        }
        if readout.field != "scale" {
            out.push(format!(
                "{at}.field must be `scale`; this contract publishes no other derived readout"
            ));
        }
        if !readout.value.is_finite() {
            out.push(format!("{at}.value must be finite"));
        }
        let Some(source) = by_key
            .get(&(readout.kind.as_str(), readout.split.as_str(), readout.sign))
            .copied()
        else {
            out.push(format!(
                "{at} references no contrast (kind `{}` / split `{}` / sign `{}`)",
                readout.kind, readout.split, readout.sign
            ));
            continue;
        };
        if source.relation_outcome == ContrastOutcome::Undetermined {
            out.push(format!(
                "{at} publishes an undetermined fit; a scale that decided nothing is not a readout"
            ));
        }
        if !source
            .scale
            .is_some_and(|scale| (scale - readout.value).abs() <= 1e-9)
        {
            out.push(format!("{at}.value does not match the fitted scale of its contrast"));
        }
        for (name, declared, actual) in [
            ("model", Some(report.input.model_digest.as_str()), readout.identity.model.as_deref()),
            ("task", Some(report.input.task_objective.as_str()), readout.identity.task.as_deref()),
            ("condition", Some(condition.as_str()), readout.identity.condition.as_deref()),
            ("pathway", Some(pathway.as_str()), Some(readout.identity.pathway.as_str())),
        ] {
            if declared != actual {
                out.push(format!(
                    "{at}.identity.{name} does not match the input batch this report was built from"
                ));
            }
        }
        if readout.identity.estimator != SCALE_ESTIMATOR {
            out.push(format!(
                "{at}.identity.estimator must be `{SCALE_ESTIMATOR}`; the fit rule is not negotiable"
            ));
        }
        if readout.identity.unit != Unit::Ratio {
            out.push(format!(
                "{at}.identity.unit must be `ratio`: b ≈ s × a with both sides in one metric unit"
            ));
        }
        if readout.identity.scope != Scope::from_name(&readout.split) {
            out.push(format!("{at}.identity.scope does not match its split"));
        }
        for name in ["corpus", "variable"] {
            if readout
                .identity
                .reference(name)
                .map_or(true, |locator| locator.trim().is_empty())
            {
                out.push(format!(
                    "{at}.identity.{name} must be a global digest; a readout without it cannot be compared"
                ));
            }
        }
        // 口径出处不能由读数自己升级：报告记的是声明，读数就不能写 witness。
        if readout.context_origin != recorded_origin {
            out.push(format!(
                "{at}.context_origin `{}` does not match the report's recorded origin `{}`; \
                 读数不能把自己升级成上游见证",
                readout.context_origin.as_str(),
                recorded_origin.as_str()
            ));
        }
        // 旧产物可以完全没有口径（空 map = 未声明），但写了一半的口径必须与报告一致：
        // 手改的 eval_pos / samples 过不了第二遍。
        if !readout.measurement_context.is_empty() {
            if let Some(recorded) = &recorded {
                if &readout.measurement_context != recorded {
                    let mut drifted: Vec<&str> = Vec::new();
                    for key in super::observation::CONTEXT_KEYS {
                        if readout.measurement_context.get(key) != recorded.get(key) {
                            drifted.push(key);
                        }
                    }
                    if readout.measurement_context.len() != recorded.len() && drifted.is_empty() {
                        drifted.push("keys");
                    }
                    out.push(format!(
                        "{at}.measurement_context does not match the report's observation ({}); \
                         口径只能来自批次声明，不能手改",
                        drifted.join(" / ")
                    ));
                }
            } else {
                out.push(format!(
                    "{at}.measurement_context is declared although the report records no observation block"
                ));
            }
        }
        out.extend(readout.identity.violations(&format!("{at}.identity")));
    }
    for (id, observation) in &report.readout_observations {
        if !ids.contains(id.as_str()) {
            out.push(format!("readout_observations references unknown readout `{id}`"));
        }
        if observation.origin == ContextOrigin::Witness || observation.witness.is_some() {
            out.push(format!("readout_observations `{id}` is a declaration, not a witness"));
        }
        if observation.origin == ContextOrigin::Declared && !observation.conditions.has_facets() {
            out.push(format!("readout_observations `{id}` has no declared facets"));
        }
        if observation.origin == ContextOrigin::Unknown && observation.conditions.has_facets() {
            out.push(format!("readout_observations `{id}` has facets but unknown origin"));
        }
    }
    out
}

/// 报告级口径出处：`witness` 必须有上游测量记录，`declared` / `unknown` 不能带记录。
fn observation_violations(report: &ResponseContrastReport) -> Vec<String> {
    let mut out = Vec::new();
    let Some(observation) = &report.observation else {
        return out;
    };
    match observation.origin {
        ContextOrigin::Witness => match &observation.witness {
            Some(witness) => {
                for (name, value) in [
                    ("artifact", witness.artifact.as_str()),
                    ("digest", witness.digest.as_str()),
                    ("schema", witness.schema.as_str()),
                ] {
                    if value.trim().is_empty() {
                        out.push(format!(
                            "observation.witness.{name} must not be empty; \
                             见证必须点名它出自哪一份上游产物"
                        ));
                    }
                }
            }
            None => out.push(
                "observation.origin is `witness` but no witness record is given; \
                 a caliber without an upstream measurement record is a declaration"
                    .to_string(),
            ),
        },
        _ => {
            if observation.witness.is_some() {
                out.push(format!(
                    "observation.witness is recorded while origin is `{}`; \
                     有记录却仍声明为声明级，至少一侧在说谎",
                    observation.origin.as_str()
                ));
            }
        }
    }
    if observation.origin != ContextOrigin::Unknown && !observation.conditions.has_facets() {
        out.push(format!(
            "observation.origin is `{}` but no observation facet is recorded",
            observation.origin.as_str()
        ));
    }
    out
}
