use super::*;

impl ModelBinding {
    fn into_binding(self, name: &str) -> SessionBinding {
        SessionBinding {
            name: name.into(),
            model: self,
            view: None,
            condition: None,
            meta: Map::new(),
        }
    }
}

fn binding(name: &str) -> SessionBinding {
    SessionBinding {
        name: name.into(),
        model: ModelBinding {
            model: "synth:dense".into(),
            revision: Some("r0".into()),
            fingerprint: None,
            adapter: None,
        },
        view: None,
        condition: None,
        meta: Map::new(),
    }
}

fn entry(seq: u64, status: &str) -> SessionEntry {
    SessionEntry {
        seq,
        question: "q".into(),
        operation: "readout.nll".into(),
        inputs: BTreeMap::new(),
        result_ref: if status == "ok" {
            Some("sha256:x".into())
        } else {
            None
        },
        status: status.into(),
        evidence: vec!["e1".into()],
        unresolved: if status == "ok" {
            Vec::new()
        } else {
            vec!["missing".into()]
        },
        meta: Map::new(),
    }
}

#[test]
fn session_append_and_report_preserve_unresolved() {
    let mut session = open_session("s", "now", None, vec![binding("main")]);
    append_entry(&mut session, entry(0, "ok")).expect("ok entry");
    append_entry(&mut session, entry(1, "needs_backend")).expect("partial entry");
    let report = report_session(&session);
    assert_eq!(report.status, "partial");
    assert_eq!(report.n_entries, 2);
    assert_eq!(report.unresolved, vec!["missing"]);
    assert_eq!(report.evidence, vec!["e1"]);
}

#[test]
fn session_rejects_bad_sequences_and_missing_reasons() {
    let mut session = open_session("s", "now", None, vec![binding("main")]);
    assert!(append_entry(&mut session, entry(2, "ok")).is_err());
    let mut unexplained = entry(0, "needs_backend");
    unexplained.unresolved.clear();
    assert!(append_entry(&mut session, unexplained).is_err());
    assert!(session.entries.is_empty());

    let duplicate = open_session("s", "now", None, vec![binding("main"), binding("main")]);
    assert!(session_violations(&duplicate)
        .iter()
        .any(|item| item.contains("重复")));
}

#[test]
fn revalidation_distinguishes_unaffected_must_remeasure_and_undetermined() {
    let binding = binding("main");
    let from = binding.model.clone();
    let mut session = open_session("s", "now", None, vec![binding]);
    let mut first = entry(0, "ok");
    first.inputs.insert("model".into(), "binding:main".into());
    append_entry(&mut session, first).expect("entry");

    let same = revalidate_session(&session, "main", from.clone()).expect("same");
    assert_eq!(same.status, "unaffected");
    assert!(same.affected_entries.is_empty());

    let changed = ModelBinding {
        revision: Some("r1".into()),
        ..from.clone()
    };
    let must = revalidate_session(&session, "main", changed).expect("must");
    assert_eq!(must.status, "must_remeasure");
    assert_eq!(must.affected_entries, vec![0]);

    let mut vague = open_session("s", "now", None, vec![from.clone().into_binding("main")]);
    append_entry(&mut vague, entry(0, "ok")).expect("entry");
    let unknown = revalidate_session(
        &vague,
        "main",
        ModelBinding {
            revision: Some("r1".into()),
            ..from
        },
    )
    .expect("unknown");
    assert_eq!(unknown.status, "undetermined");
    assert!(unknown.affected_entries.is_empty());
}

#[test]
fn model_view_requires_a_stable_model_identity() {
    let view = ModelView {
        schema: SCHEMA_MODEL_VIEW.into(),
        id: "v".into(),
        model: ModelBinding {
            model: "synth:dense".into(),
            revision: None,
            fingerprint: None,
            adapter: None,
        },
        kind: "behavior".into(),
        producer: "readout".into(),
        input_schemas: Vec::new(),
        evidence_schemas: Vec::new(),
        availability: "ready".into(),
        domain: None,
        meta: Map::new(),
    };
    assert!(model_view_violations(&view)
        .iter()
        .any(|item| item.contains("revision/fingerprint")));
}
