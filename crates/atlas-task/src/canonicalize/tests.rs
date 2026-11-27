use super::*;

fn rule() -> NormalizationRule {
    NormalizationRule {
        id: "kv-choice".into(),
        answer_form: "choice".into(),
        trim: true,
        case_fold: true,
        collapse_whitespace: true,
        strip_chars: vec![".".into(), ",".into()],
        aliases: vec![Alias {
            surfaces: vec!["nyc".into(), "new york".into(), "new york city".into()],
            canonical: "new_york".into(),
        }],
        allowed: vec!["new_york".into(), "boston".into()],
    }
}

fn request(raw: &str) -> CanonicalizeRequest {
    CanonicalizeRequest {
        task: "capital".into(),
        raw_output: raw.into(),
        rule: rule(),
        evidence: None,
    }
}

#[test]
fn tokenizer_and_case_variants_map_to_one_answer() {
    let a = canonicalize(&request("  New York City. "));
    let b = canonicalize(&request("NYC,"));
    assert_eq!(a.status, "ok");
    assert_eq!(a.canonical, vec!["new_york".to_string()]);
    assert_eq!(a.canonical, b.canonical);
}

#[test]
fn raw_output_is_never_lost() {
    let answer = canonicalize(&request("  New York City. "));
    assert_eq!(answer.raw_output, "  New York City. ");
}

#[test]
fn unknown_value_stays_undetermined() {
    let answer = canonicalize(&request("Tokyo"));
    assert_eq!(answer.status, "undetermined");
    assert!(answer.canonical.is_empty());
    assert!(answer.reason.unwrap().contains("答案集"));
}

#[test]
fn multiple_aliases_keep_ambiguity() {
    let mut r = rule();
    r.aliases.push(Alias {
        surfaces: vec!["new york".into()],
        canonical: "ny_state".into(),
    });
    let mut req = request("New York");
    req.rule = r;
    let answer = canonicalize(&req);
    assert_eq!(answer.status, "ambiguous");
    assert_eq!(answer.canonical, vec!["new_york".to_string(), "ny_state".to_string()]);
    assert!(answer.ambiguity.is_some());
}

#[test]
fn number_form_drops_trailing_zero_without_rounding() {
    let mut req = request("1.0");
    req.rule.answer_form = "number".into();
    req.rule.aliases.clear();
    req.rule.allowed.clear();
    let a = canonicalize(&req);
    req.raw_output = "1".into();
    let b = canonicalize(&req);
    assert_eq!(a.canonical, vec!["1".to_string()]);
    assert_eq!(a.canonical, b.canonical);
}

#[test]
fn non_numeric_number_form_is_undetermined() {
    let mut req = request("one");
    req.rule.answer_form = "number".into();
    assert_eq!(canonicalize(&req).status, "undetermined");
}

#[test]
fn rule_without_id_is_undetermined() {
    let mut req = request("NYC");
    req.rule.id = " ".into();
    assert_eq!(canonicalize(&req).status, "undetermined");
}
