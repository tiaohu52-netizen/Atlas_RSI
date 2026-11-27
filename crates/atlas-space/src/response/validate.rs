use super::*;
use std::collections::{BTreeMap, BTreeSet};

impl ResponseBatch {
    /// Parse a response artifact while ignoring unknown fields.
    pub fn from_json_value(value: &Value) -> Result<Self, ResponseError> {
        Ok(serde_json::from_value(value.clone())?)
    }

    /// Return cross-field violations without rejecting open names or partial evidence.
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_RESPONSE {
            out.push(format!("schema must be `{SCHEMA_RESPONSE}`"));
        }
        for (value, name) in [
            (self.id.as_str(), "id"),
            (self.model.architecture.as_str(), "model.architecture"),
            (self.model.revision.as_str(), "model.revision"),
            (self.model.source.as_str(), "model.source"),
            (self.model.digest.as_str(), "model.digest"),
            (self.task.objective.as_str(), "task.objective"),
            (self.task.anchor.as_str(), "task.anchor"),
            (self.task.reduction.as_str(), "task.reduction"),
            (self.task.output_probe.as_str(), "task.output_probe"),
            (self.task.unit.as_str(), "task.unit"),
            (self.condition.dtype.as_str(), "condition.dtype"),
            (self.condition.device.as_str(), "condition.device"),
            (self.condition.log_prob_dtype.as_str(), "condition.log_prob_dtype"),
            (self.condition.repeat_noise_scope.as_str(), "condition.repeat_noise_scope"),
            (self.condition.negative_kl_policy.as_str(), "condition.negative_kl_policy"),
        ] {
            require_text(value, name, &mut out);
        }
        if self.task.metrics.is_empty() {
            out.push("task.metrics must not be empty".to_string());
        }

        let mut ids = BTreeSet::new();
        let mut register = |id: &str, kind: &str, out: &mut Vec<String>| {
            if id.trim().is_empty() {
                out.push(format!("{kind} id must not be empty"));
            } else if !ids.insert(id.to_string()) {
                out.push(format!("duplicate id `{id}` across {kind}"));
            }
        };
        for space in &self.spaces {
            register(&space.id, "space", &mut out);
            require_text(&space.kind, "space.kind", &mut out);
            require_text(&space.target, "space.target", &mut out);
            require_text(&space.frame, "space.frame", &mut out);
        }
        for direction in &self.directions {
            register(&direction.id, "direction", &mut out);
            require_text(&direction.kind, "direction.kind", &mut out);
            require_text(&direction.definition, "direction.definition", &mut out);
            require_text(&direction.definition_split, "direction.definition_split", &mut out);
            require_text(&direction.frame, "direction.frame", &mut out);
            require_text(&direction.digest, "direction.digest", &mut out);
            if direction.norm.is_some_and(|value| !value.is_finite() || value <= 0.0) {
                out.push(format!("direction `{}` norm must be finite and > 0", direction.id));
            }
            if direction.dot_with_task.is_some_and(|value| !value.is_finite()) {
                out.push(format!("direction `{}` dot_with_task must be finite", direction.id));
            }
        }
        for baseline in &self.baselines {
            register(&baseline.id, "baseline", &mut out);
            validate_baseline(baseline, &mut out);
        }
        for measurement in &self.measurements {
            register(&measurement.id, "measurement", &mut out);
        }

        let spaces: BTreeMap<&str, &ResponseSpace> = self
            .spaces
            .iter()
            .map(|space| (space.id.as_str(), space))
            .collect();
        let directions: BTreeMap<&str, &ResponseDirection> = self
            .directions
            .iter()
            .map(|direction| (direction.id.as_str(), direction))
            .collect();
        let baselines: BTreeMap<&str, &ResponseBaseline> = self
            .baselines
            .iter()
            .map(|baseline| (baseline.id.as_str(), baseline))
            .collect();
        for direction in &self.directions {
            if !spaces.contains_key(direction.space.as_str()) {
                out.push(format!("direction `{}` references missing space `{}`", direction.id, direction.space));
            }
        }

        let mut executed_parameter = false;
        for measurement in &self.measurements {
            let Some(baseline) = baselines.get(measurement.baseline.as_str()) else {
                out.push(format!("measurement `{}` references missing baseline `{}`", measurement.id, measurement.baseline));
                continue;
            };
            if measurement.split != baseline.split {
                out.push(format!("measurement `{}` split does not match its baseline", measurement.id));
            }
            let Some(space) = spaces.get(measurement.space.as_str()) else {
                out.push(format!("measurement `{}` references missing space `{}`", measurement.id, measurement.space));
                continue;
            };
            if let Some(direction_id) = &measurement.direction {
                match directions.get(direction_id.as_str()) {
                    Some(direction) if direction.space == measurement.space => {}
                    Some(direction) => out.push(format!(
                        "measurement `{}` direction `{}` belongs to another space",
                        measurement.id, direction.id
                    )),
                    None => out.push(format!(
                        "measurement `{}` references missing direction `{}`",
                        measurement.id, direction_id
                    )),
                }
            }
            if measurement.alpha.is_some_and(|value| !value.is_finite() || value <= 0.0) {
                out.push(format!("measurement `{}` alpha must be finite and > 0", measurement.id));
            }
            if measurement.sign.is_some_and(|value| value != -1 && value != 1) {
                out.push(format!("measurement `{}` sign must be -1 or 1", measurement.id));
            }
            if measurement
                .linearized
                .as_ref()
                .is_some_and(|estimate| estimate.formula.trim().is_empty() || estimate.source.trim().is_empty())
            {
                out.push(format!("measurement `{}` linearized estimate needs formula and source", measurement.id));
            }
            if measurement.values.baseline_nll.zip(baseline.nll).is_some_and(|(left, right)| left != right) {
                out.push(format!("measurement `{}` baseline_nll differs from its baseline", measurement.id));
            }
            validate_measurement(measurement, baseline, &mut out);
            if space.kind == "parameter"
                && matches!(measurement.status, ResponseStatus::Ready | ResponseStatus::Partial)
            {
                executed_parameter = true;
            }
        }

        if !self.measurements.is_empty() {
            require_text(&self.provenance.script, "provenance.script", &mut out);
            require_text(&self.provenance.created_at, "provenance.created_at", &mut out);
            if self.provenance.argv.is_empty() {
                out.push("provenance.argv must not be empty for an executed batch".to_string());
            }
            if self.provenance.forward_count == 0 {
                out.push("provenance.forward_count must be > 0 for an executed batch".to_string());
            }
            if self.provenance.events_digest.as_deref().unwrap_or("").trim().is_empty() {
                out.push("provenance.events_digest is required for an executed batch".to_string());
            }
        }
        if !self.directions.is_empty()
            && self.provenance.directions_digest.as_deref().unwrap_or("").trim().is_empty()
        {
            out.push("provenance.directions_digest is required when directions exist".to_string());
        }
        if executed_parameter && self.provenance.parameter_restored != Some(true) {
            out.push("parameter interventions require provenance.parameter_restored = true".to_string());
        }
        out
    }
}

fn require_text(value: &str, name: &str, out: &mut Vec<String>) {
    if value.trim().is_empty() {
        out.push(format!("{name} must not be empty"));
    }
}

fn validate_baseline(baseline: &ResponseBaseline, out: &mut Vec<String>) {
    require_text(&baseline.split, "baseline.split", out);
    require_text(&baseline.corpus.source, "baseline.corpus.source", out);
    require_text(&baseline.corpus.digest, "baseline.corpus.digest", out);
    require_text(&baseline.corpus.token_ids_digest, "baseline.corpus.token_ids_digest", out);
    if baseline.status != ResponseStatus::Ready {
        if baseline.reason.as_deref().unwrap_or("").trim().is_empty() {
            out.push(format!("baseline `{}` needs a reason when it is not ready", baseline.id));
        }
        return;
    }
    if baseline.nll.is_none() {
        out.push(format!("ready baseline `{}` needs nll", baseline.id));
    }
    if baseline.corpus.rows == 0 {
        out.push(format!("ready baseline `{}` needs at least one text", baseline.id));
    }
    let rows = baseline.corpus.rows as usize;
    if baseline.corpus.positions.len() != rows || baseline.corpus.target_token_ids.len() != rows {
        out.push(format!("ready baseline `{}` positions and targets must match rows", baseline.id));
    }
    let Some(repeat) = &baseline.repeat else {
        out.push(format!("ready baseline `{}` needs repeat evidence or a non-ready status", baseline.id));
        return;
    };
    if repeat.nll.is_none()
        || repeat.nll_abs_noise.is_none()
        || repeat.kl_base_to_repeat.is_none()
        || repeat.kl_repeat_to_base.is_none()
    {
        out.push(format!("ready baseline `{}` has incomplete repeat evidence", baseline.id));
    }
    if repeat.per_text.len() != rows {
        out.push(format!("ready baseline `{}` repeat per_text must match rows", baseline.id));
    }
    let mut indices = BTreeSet::new();
    for text in &repeat.per_text {
        if !indices.insert(text.index) || text.index >= rows {
            out.push(format!("baseline `{}` has invalid per-text index {}", baseline.id, text.index));
        }
        if text.nll.is_none()
            || text.repeat_nll.is_none()
            || text.nll_abs_noise.is_none()
            || text.kl_base_to_repeat.is_none()
            || text.kl_repeat_to_base.is_none()
        {
            out.push(format!("baseline `{}` has incomplete per-text repeat evidence", baseline.id));
        }
    }
}

fn validate_measurement(measurement: &ResponseMeasurement, baseline: &ResponseBaseline, out: &mut Vec<String>) {
    let any = measurement.values.any() || measurement.per_text.iter().any(|text| text.values.any());
    match &measurement.status {
        ResponseStatus::Ready => {
            if baseline.status != ResponseStatus::Ready {
                out.push(format!("ready measurement `{}` requires a ready baseline", measurement.id));
            }
            if !measurement.values.complete() {
                out.push(format!("ready measurement `{}` has incomplete aggregate values", measurement.id));
            }
            let rows = baseline.corpus.rows as usize;
            if measurement.per_text.len() != rows {
                out.push(format!("ready measurement `{}` per_text must match baseline rows", measurement.id));
            }
            let repeat_texts: BTreeMap<usize, &ResponseBaselineText> = baseline
                .repeat
                .as_ref()
                .map(|repeat| repeat.per_text.iter().map(|text| (text.index, text)).collect())
                .unwrap_or_default();
            let mut indices = BTreeSet::new();
            for text in &measurement.per_text {
                if !indices.insert(text.index) || text.index >= rows {
                    out.push(format!("measurement `{}` has invalid per-text index {}", measurement.id, text.index));
                }
                if !text.values.complete() {
                    out.push(format!("ready measurement `{}` has incomplete per-text values", measurement.id));
                }
                if let (Some(actual), Some(expected)) = (
                    text.values.baseline_nll,
                    repeat_texts.get(&text.index).and_then(|text| text.nll),
                ) {
                    if actual != expected {
                        out.push(format!("measurement `{}` per-text baseline_nll differs from baseline", measurement.id));
                    }
                }
            }
        }
        ResponseStatus::Partial => {
            if !any {
                out.push(format!("partial measurement `{}` must preserve at least one measured value", measurement.id));
            }
            require_reason(measurement, out);
        }
        ResponseStatus::Missing
        | ResponseStatus::NeedsBackend
        | ResponseStatus::Undetermined
        | ResponseStatus::Error => require_reason(measurement, out),
        ResponseStatus::Other(_) => {}
    }
    validate_numerical_diagnostics(measurement, out);
}

fn require_reason(measurement: &ResponseMeasurement, out: &mut Vec<String>) {
    if measurement.reason.as_deref().unwrap_or("").trim().is_empty() {
        out.push(format!("measurement `{}` needs a reason for status `{}`", measurement.id, measurement.status.as_str()));
    }
}

fn validate_numerical_diagnostics(measurement: &ResponseMeasurement, out: &mut Vec<String>) {
    let diagnostics = &measurement.numerical_diagnostics;
    if diagnostics.nonfinite && measurement.status == ResponseStatus::Ready {
        out.push(format!("measurement `{}` cannot be ready with nonfinite diagnostics", measurement.id));
    }
    for (indices, aggregate, per_text, name) in [
        (
            &diagnostics.negative_forward_kl_texts,
            measurement.values.kl_base_to_intervention,
            measurement.per_text.iter().map(|text| (text.index, text.values.kl_base_to_intervention)).collect::<Vec<_>>(),
            "forward KL",
        ),
        (
            &diagnostics.negative_reverse_kl_texts,
            measurement.values.kl_intervention_to_base,
            measurement.per_text.iter().map(|text| (text.index, text.values.kl_intervention_to_base)).collect::<Vec<_>>(),
            "reverse KL",
        ),
    ] {
        let unique: BTreeSet<usize> = indices.iter().copied().collect();
        if unique.len() != indices.len() {
            out.push(format!("measurement `{}` has duplicate negative {name} indices", measurement.id));
        }
        if aggregate.is_some_and(|value| value < 0.0) && indices.is_empty() {
            out.push(format!("measurement `{}` has unflagged negative aggregate {name}", measurement.id));
        }
        for (index, value) in per_text {
            if value.is_some_and(|value| value < 0.0) && !unique.contains(&index) {
                out.push(format!("measurement `{}` has unflagged negative {name} at text {index}", measurement.id));
            }
        }
    }
}
