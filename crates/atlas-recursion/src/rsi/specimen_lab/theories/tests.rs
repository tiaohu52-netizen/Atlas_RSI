use super::*;

fn local_library() -> TheoryLibrary {
    TheoryLibrary {
        sources: vec!["formula residual_delta(a: scalar, b: scalar) -> scalar = a - b".into()],
        definitions: vec![TheoryDefinition {
            theory: "extra_transport".into(),
            target: "edit".into(),
            formula: "residual_delta".into(),
            arguments: vec!["joint".into(), "local".into()],
        }],
    }
}

#[test]
fn supplied_formula_consumes_only_named_public_predictions() {
    let specs = local_library();
    let compiled = specs.compile().unwrap().unwrap();
    let mut q = Question {
        target: "edit".into(),
        hypotheses: vec![
            Hypothesis {
                theory: "joint".into(),
                prediction: Answer::Value(3.0),
            },
            Hypothesis {
                theory: "local".into(),
                prediction: Answer::Value(0.5),
            },
        ],
    };
    let uses = specs.predict(&compiled, &mut q).unwrap();
    assert!(uses[0].evaluated);
    assert_eq!(uses[0].prediction, Answer::Value(2.5));
    assert_eq!(q.hypotheses.last().unwrap().prediction, Answer::Value(2.5));
    assert!(library().get("residual_delta").is_none());
}

#[test]
fn missing_public_argument_keeps_the_hypothesis_as_an_abstention() {
    let specs = local_library();
    let compiled = specs.compile().unwrap().unwrap();
    let mut q = Question {
        target: "edit".into(),
        hypotheses: Vec::new(),
    };
    let uses = specs.predict(&compiled, &mut q).unwrap();
    assert!(!uses[0].evaluated);
    assert_eq!(uses[0].missing.len(), 2);
    assert_eq!(q.hypotheses[0].prediction, Answer::Abstain);
}
