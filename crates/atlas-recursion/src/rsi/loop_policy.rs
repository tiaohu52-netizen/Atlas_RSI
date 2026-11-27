//! Contracts for measured loop allocation. Runtime measurements are supplied by the Worker.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const CAPTURE: &str = "atlas.loop_capture/1";
pub const POLICY: &str = "atlas.loop_policy/1";
pub const AUDIT: &str = "atlas.loop_policy_audit/1";

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Identity {
    pub model: String,
    pub adapter_fingerprint: Option<String>,
    pub implementation: String,
    pub plans: BTreeMap<String, Vec<usize>>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Answer {
    pub correct: bool,
    pub ended: bool,
    pub text: String,
    pub tokens: Vec<u64>,
    pub seconds: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Generation {
    #[serde(flatten)]
    pub answer: Answer,
    pub matrix: [[f64; 4]; 4],
    pub handoff: Handoff,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Handoff {
    pub visits: usize,
    pub entry_exit_cosine: Vec<f64>,
    pub exit_to_next_entry_cosine: Vec<f64>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Example {
    pub id: String,
    pub source: String,
    pub split: String,
    pub group: String,
    pub prompt_digest: String,
    pub prompt_length: usize,
    pub order: Vec<usize>,
    pub arms: BTreeMap<String, Generation>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Capture {
    pub schema: String,
    pub identity: Identity,
    pub counts: Vec<usize>,
    pub cases_digest: String,
    pub compiler: Value,
    pub rows: Vec<Example>,
    pub n_forward: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Formula {
    pub name: String,
    pub source: String,
    pub body_digest: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Selection {
    pub correct: usize,
    pub new_failures: usize,
    pub repeat_token_visits: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Scale {
    pub center: Vec<f64>,
    pub spread: Vec<f64>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Program {
    Static {
        count: usize,
        validation: Selection,
    },
    Readout {
        weights: Vec<Vec<f64>>,
        scale: Scale,
        formulas: Vec<Formula>,
        checkpoint: String,
        frame: String,
        validation: Selection,
    },
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Search {
    pub selected: Program,
    pub best_measured_readout: Option<Program>,
    pub rounds: Vec<Value>,
    pub frame: String,
    pub labeled_fit_cases: usize,
    pub validation_cases: usize,
    pub formula_names: Vec<String>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Policy {
    pub schema: String,
    pub identity: Identity,
    pub counts: Vec<usize>,
    pub development_digest: String,
    pub development_ids: Vec<String>,
    pub development_prompts: Vec<String>,
    pub jump_digest: String,
    pub jump_programs: Vec<Formula>,
    pub builtin: Search,
    pub expanded: Search,
    pub decision: String,
    pub digest: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Execution {
    #[serde(flatten)]
    pub answer: Answer,
    pub count: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct PairedExample {
    pub id: String,
    pub source: String,
    pub group: String,
    pub answers: Vec<String>,
    pub order: Vec<String>,
    pub outputs: BTreeMap<String, Execution>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Comparison {
    pub n: usize,
    pub correct: usize,
    pub reference_correct: usize,
    pub new_correct: usize,
    pub new_failures: usize,
    pub censored: usize,
    pub exact_paired_p: f64,
    pub end_to_end_speed_ratio: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub struct Audit {
    pub schema: String,
    pub identity: Identity,
    pub policy_digest: String,
    pub cases_digest: String,
    pub programs: BTreeMap<String, String>,
    pub rows: Vec<PairedExample>,
    pub groups: BTreeMap<String, BTreeMap<String, Comparison>>,
    pub versus_stock: BTreeMap<String, Comparison>,
    pub versus_without_new_formulas: Comparison,
    pub min_correct_gain: usize,
    pub max_new_failures: usize,
    pub sample_gate_passed: bool,
    pub compiler: Value,
    pub n_forward: usize,
    pub scope: String,
}

fn paired_probability(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    let k = wins.min(losses);
    let log_at_k = (1..=k).fold(-(n as f64) * std::f64::consts::LN_2, |p, i| {
        p + ((n - i + 1) as f64 / i as f64).ln()
    });
    let (mut relative, mut sum) = (1., 1.);
    for i in (1..=k).rev() {
        relative *= i as f64 / (n - i + 1) as f64;
        sum += relative;
    }
    (2. * log_at_k.exp() * sum).min(1.)
}

fn matches_pairs<'a>(
    reference: &str,
    candidate: &str,
    rows: impl Iterator<Item = &'a PairedExample>,
    report: &Comparison,
) -> bool {
    let (mut n, mut correct, mut base, mut wins, mut losses, mut censored) = (0, 0, 0, 0, 0, 0);
    let (mut seconds, mut reference_seconds) = (0., 0.);
    for row in rows {
        let (Some(a), Some(b)) = (row.outputs.get(candidate), row.outputs.get(reference)) else {
            return false;
        };
        let (a, b) = (&a.answer, &b.answer);
        n += 1;
        correct += usize::from(a.correct);
        base += usize::from(b.correct);
        wins += usize::from(a.correct && !b.correct);
        losses += usize::from(!a.correct && b.correct);
        censored += usize::from(!a.ended);
        seconds += a.seconds;
        reference_seconds += b.seconds;
    }
    let speed = reference_seconds / seconds;
    n > 0
        && (n, correct, base, wins, losses, censored)
            == (
                report.n,
                report.correct,
                report.reference_correct,
                report.new_correct,
                report.new_failures,
                report.censored,
            )
        && speed.is_finite()
        && (speed - report.end_to_end_speed_ratio).abs() <= 1e-9 * speed.max(1.)
        && (paired_probability(wins, losses) - report.exact_paired_p).abs() <= 1e-9
}

/// Independently recompute paired counts, time ratios, the exact sign test and the final decision.
pub fn audit_violations(a: &Audit) -> Vec<String> {
    let names: BTreeSet<_> = a.programs.keys().collect();
    let trials: BTreeSet<_> = names
        .iter()
        .copied()
        .filter(|n| n.as_str() != "stock")
        .collect();
    let groups: BTreeSet<_> = a.rows.iter().map(|r| &r.group).collect();
    let mut ids = BTreeSet::new();
    if a.schema != AUDIT
        || a.rows.is_empty()
        || a.n_forward == 0
        || ["stock", "builtin", "expanded"]
            .iter()
            .any(|k| !a.programs.contains_key(*k))
        || a.versus_stock.keys().collect::<BTreeSet<_>>() != trials
        || a.groups.keys().collect::<BTreeSet<_>>() != groups
    {
        return vec!["missing or mismatched audit populations".into()];
    }
    for r in &a.rows {
        if r.id.is_empty()
            || !ids.insert(&r.id)
            || r.source.is_empty()
            || r.answers.is_empty()
            || r.outputs.keys().collect::<BTreeSet<_>>() != names
            || r.order.len() != names.len()
            || r.order.iter().collect::<BTreeSet<_>>() != names
            || r.outputs.values().any(|v| {
                !a.identity.plans.contains_key(&v.count.to_string())
                    || v.answer.tokens.is_empty()
                    || !v.answer.seconds.is_finite()
                    || v.answer.seconds <= 0.
                    || v.answer.correct && !v.answer.ended
            })
        {
            return vec![format!("invalid paired readings at {}", r.id)];
        }
    }
    let mut errors = Vec::new();
    for (n, q) in &a.versus_stock {
        if !matches_pairs("stock", n, a.rows.iter(), q) {
            errors.push(format!("incorrect stock comparison: {n}"));
        }
    }
    for (g, results) in &a.groups {
        if results.keys().collect::<BTreeSet<_>>() != trials
            || results.iter().any(|(n, q)| {
                !matches_pairs("stock", n, a.rows.iter().filter(|r| &r.group == g), q)
            })
        {
            errors.push(format!("incorrect subgroup comparison: {g}"));
        }
    }
    if !matches_pairs(
        "builtin",
        "expanded",
        a.rows.iter(),
        &a.versus_without_new_formulas,
    ) {
        errors.push("incorrect formula ablation".into());
    }
    let q = &a.versus_stock["expanded"];
    let pass = q
        .new_correct
        .checked_sub(q.new_failures)
        .is_some_and(|gain| gain >= a.min_correct_gain)
        && q.new_failures <= a.max_new_failures
        && q.end_to_end_speed_ratio > 1.;
    if pass != a.sample_gate_passed {
        errors.push("incorrect sample decision".into());
    }
    errors
}
