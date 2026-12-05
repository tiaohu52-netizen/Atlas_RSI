//! Contracts for measured loop allocation. Runtime measurements are supplied by the Worker.
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Schema id of the loop capture: every arm measured on every example.
pub const CAPTURE: &str = "atlas.loop_capture/1";
/// Schema id of the selected loop policy.
pub const POLICY: &str = "atlas.loop_policy/1";
/// Schema id of the paired audit of a selected policy against the stock loop.
pub const AUDIT: &str = "atlas.loop_policy_audit/1";

#[derive(Serialize, Deserialize, JsonSchema)]
/// Model, implementation and execution plans that every measurement of this policy was produced under.
pub struct Identity {
    /// Model identifier the measurements were produced on.
    pub model: String,
    /// Fingerprint of the adapter loaded with the model; absent when the model runs unadapted.
    pub adapter_fingerprint: Option<String>,
    /// Name of the loop implementation under test.
    pub implementation: String,
    /// Execution plan per generated-token count, keyed by that count as a string and holding the token-id sequence.
    pub plans: BTreeMap<String, Vec<usize>>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// One measured answer: its verdict, its emitted tokens and the time it took.
pub struct Answer {
    /// Whether the answer matched the expected result of the task.
    pub correct: bool,
    /// Whether generation reached the model's stop condition instead of the token cap.
    pub ended: bool,
    /// Answer text as emitted, before any normalisation.
    pub text: String,
    /// Emitted token ids in emission order.
    pub tokens: Vec<u64>,
    /// Wall time the answer took, in seconds.
    pub seconds: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Full measured generation of one arm on one example, with prefill and decode timing.
pub struct Generation {
    #[serde(flatten)]
    /// The measured answer, flattened into this struct.
    pub answer: Answer,
    /// Cosine matrix over the four boundary states of two consecutive visits, rows and columns in boundary order.
    pub matrix: [[f64; 4]; 4],
    /// Cosine agreement between the states a loop hands from one visit to the next.
    pub handoff: Handoff,
    /// Prefill phase duration, in seconds.
    pub prefill_seconds: f64,
    /// Decode phase duration, in seconds.
    pub decode_seconds: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Cosine agreement between the states a loop hands on between successive visits.
pub struct Handoff {
    /// Number of loop visits these measurements cover.
    pub visits: usize,
    /// Cosine between the entry and the exit state of each visit.
    pub entry_exit_cosine: Vec<f64>,
    /// Cosine between the exit state of one visit and the entry state of the next.
    pub exit_to_next_entry_cosine: Vec<f64>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// One captured example with a measured generation for every arm it was run under.
pub struct Example {
    /// Example identity, unique within one capture.
    pub id: String,
    /// Source the example was drawn from.
    pub source: String,
    /// Split the example belongs to.
    pub split: String,
    /// Grouping key that keeps related examples together across splits.
    pub group: String,
    /// Digest of the prompt every arm was run with.
    pub prompt_digest: String,
    /// Prompt length in tokens.
    pub prompt_length: usize,
    /// Arm indices in execution order, so a positional bias stays separable from an arm effect.
    pub order: Vec<usize>,
    /// Measured generation per arm name.
    pub arms: BTreeMap<String, Generation>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Raw capture of every arm on every example, taken before any policy is selected.
pub struct Capture {
    /// Schema id this capture is written under; equals CAPTURE.
    pub schema: String,
    /// Model, implementation and plans the capture was produced under.
    pub identity: Identity,
    /// Generated-token counts the capture covers.
    pub counts: Vec<usize>,
    /// Digest of the example set the capture was taken on.
    pub cases_digest: String,
    /// Declared compiler settings the plans were produced with.
    pub compiler: Value,
    /// One captured example per row.
    pub rows: Vec<Example>,
    /// Forward passes charged to the capture.
    pub n_forward: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// A named formula available to a readout program.
pub struct Formula {
    /// Formula name, unique within the program.
    pub name: String,
    /// Declared formula source the body was compiled from.
    pub source: String,
    /// Digest of the compiled body.
    pub body_digest: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Validation counts for one candidate program.
pub struct Selection {
    /// Cases the candidate answered correctly.
    pub correct: usize,
    /// Cases the candidate broke that the reference answered correctly.
    pub new_failures: usize,
    /// Loop visits spent repeating an already emitted token.
    pub repeat_token_visits: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Normalisation applied to readout weights before they act as a program.
pub struct Scale {
    /// Per-coordinate centre subtracted from the readout input.
    pub center: Vec<f64>,
    /// Per-coordinate scale the centred input is divided by.
    pub spread: Vec<f64>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
/// Executable loop program: a fixed visit count, or a measured readout.
pub enum Program {
    /// A program that runs a fixed number of visits.
    Static {
        /// Number of visits the program runs.
        count: usize,
        /// Validation counts measured for this program.
        validation: Selection,
    },
    /// A program whose exit is decided by a measured affine readout.
    Readout {
        /// Readout weight matrix, one row per output.
        weights: Vec<Vec<f64>>,
        /// Normalisation applied to the readout input.
        scale: Scale,
        /// Formulas the readout program may evaluate.
        formulas: Vec<Formula>,
        /// Checkpoint the readout was measured at.
        checkpoint: String,
        /// Frame the readout coordinates are expressed in.
        frame: String,
        /// Validation counts measured for this program.
        validation: Selection,
    },
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Search result over the declared program space, with the validation counts it was decided from.
pub struct Search {
    /// Program the search selected.
    pub selected: Program,
    /// Best readout program actually measured; absent when none was measured.
    pub best_measured_readout: Option<Program>,
    /// One row per executed search round.
    pub rounds: Vec<Value>,
    /// Frame the search expressed its readouts in.
    pub frame: String,
    /// Number of labelled cases used to fit the readout.
    pub labeled_fit_cases: usize,
    /// Number of held-out cases used to validate the selection.
    pub validation_cases: usize,
    /// Formula names the search was allowed to use.
    pub formula_names: Vec<String>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Selected loop policy for one model and example set, with both search arms it was decided from.
pub struct Policy {
    /// Schema id this policy is written under; equals POLICY.
    pub schema: String,
    /// Model, implementation and plans the policy applies to.
    pub identity: Identity,
    /// Generated-token counts the policy covers.
    pub counts: Vec<usize>,
    /// Digest of the development example set.
    pub development_digest: String,
    /// Example identities the policy was developed on.
    pub development_ids: Vec<String>,
    /// Prompts the policy was developed on.
    pub development_prompts: Vec<String>,
    /// Digest of the external jump programs the policy was allowed to expand with.
    pub jump_digest: String,
    /// Formula sources contributed by the external jump.
    pub jump_programs: Vec<Formula>,
    /// Search restricted to the built-in formula set.
    pub builtin: Search,
    /// Search allowed to use the external jump formulas as well.
    pub expanded: Search,
    /// Decision word naming which search arm was adopted.
    pub decision: String,
    /// Digest of the selected policy.
    pub digest: String,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// One execution of one program on one paired example.
pub struct Execution {
    #[serde(flatten)]
    /// Measured answer of the execution.
    pub answer: Answer,
    /// Visit count the execution ran.
    pub count: usize,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// One example with every program's execution measured on it, so the comparisons stay paired.
pub struct PairedExample {
    /// Example identity, unique within the audit.
    pub id: String,
    /// Source the example was drawn from.
    pub source: String,
    /// Grouping key used for the subgroup comparisons.
    pub group: String,
    /// Answer texts the example accepts, in declared order.
    pub answers: Vec<String>,
    /// Program names in execution order; the set must equal the measured programs.
    pub order: Vec<String>,
    /// Execution per program name.
    pub outputs: BTreeMap<String, Execution>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Paired comparison of one program against the reference over the same examples.
pub struct Comparison {
    /// Number of paired examples compared.
    pub n: usize,
    /// Examples the compared program answered correctly.
    pub correct: usize,
    /// Examples the reference answered correctly.
    pub reference_correct: usize,
    /// Examples only the compared program answered correctly.
    pub new_correct: usize,
    /// Examples only the reference answered correctly.
    pub new_failures: usize,
    /// Examples whose generation did not end and therefore could not be scored.
    pub censored: usize,
    /// Exact two-sided sign-test probability of the win and loss counts.
    pub exact_paired_p: f64,
    /// Reference wall time divided by the compared program's wall time.
    pub end_to_end_speed_ratio: f64,
}

#[derive(Serialize, Deserialize, JsonSchema)]
/// Paired audit of the selected policy, with every comparison the decision was taken from.
pub struct Audit {
    /// Schema id this audit is written under; equals AUDIT.
    pub schema: String,
    /// Model, implementation and plans the audit was run under.
    pub identity: Identity,
    /// Digest of the policy under audit.
    pub policy_digest: String,
    /// Digest of the example set the audit was run on.
    pub cases_digest: String,
    /// Digest per measured program name; must contain stock, builtin and expanded.
    pub programs: BTreeMap<String, String>,
    /// One paired example per row.
    pub rows: Vec<PairedExample>,
    /// Comparison per subgroup and per program.
    pub groups: BTreeMap<String, BTreeMap<String, Comparison>>,
    /// Comparison per program against the stock loop.
    pub versus_stock: BTreeMap<String, Comparison>,
    /// Ablation of the expanded arm against the builtin arm, leaving the new formulas as the only difference.
    pub versus_without_new_formulas: Comparison,
    /// Smallest correct-minus-new-failures margin the sample gate requires.
    pub min_correct_gain: usize,
    /// Largest number of new failures the sample gate allows.
    pub max_new_failures: usize,
    /// Whether the expanded arm cleared the sample gate.
    pub sample_gate_passed: bool,
    /// Declared compiler settings the programs were produced with.
    pub compiler: Value,
    /// Forward passes charged to the audit.
    pub n_forward: usize,
    /// Scope the audit was run at.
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
