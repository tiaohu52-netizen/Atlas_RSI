use super::*;

fn experiment() -> Transfer {
    let model = digest(&"tiny checkpoint").unwrap();
    Transfer {
        schema: SCHEMA_TRANSFER.into(),
        source: "fixture".into(),
        condition: "V edit".into(),
        model_digest: model.clone(),
        observations: Vec::new(),
        predictions: vec![Prediction {
            coordinate: Coordinate {
                case_id: "s1".into(),
                target: "head.1.delta".into(),
                model_digest: model,
                conditions_digest: digest(&"input and edit").unwrap(),
            },
            theory: "binding_transport".into(),
            value: 1.0,
            tolerance: 0.01,
        }],
    }
}

#[test]
fn observation_never_changes_the_frozen_prediction_digest() {
    let mut input = experiment();
    let prior = compare(&input).unwrap();
    assert_eq!(
        prior.comparisons[0].status,
        TransferStatus::AwaitingObservation
    );
    input.observations.push(Measurement {
        coordinate: input.predictions[0].coordinate.clone(),
        value: 0.0,
    });
    let actual = compare(&input).unwrap();
    assert_eq!(actual.prediction_digest, prior.prediction_digest);
    assert_eq!(actual.comparisons[0].status, TransferStatus::Refuted);
    assert_eq!(actual.comparisons[0].absolute_error, Some(1.0));
    input.observations[0].value = 1.005;
    assert_eq!(
        compare(&input).unwrap().comparisons[0].status,
        TransferStatus::WithinTolerance
    );
}

#[test]
fn differing_input_or_unasked_observation_cannot_award_a_prediction() {
    let mut input = experiment();
    let mut coordinate = input.predictions[0].coordinate.clone();
    coordinate.conditions_digest = digest(&"other input").unwrap();
    input.observations.push(Measurement {
        coordinate,
        value: 1.0,
    });
    let result = compare(&input).unwrap();
    assert_eq!(
        result.comparisons[0].status,
        TransferStatus::AwaitingObservation
    );
    assert_eq!(result.observations_without_predictions.len(), 1);
    input.observations[0].coordinate.model_digest = digest(&"another model").unwrap();
    assert!(compare(&input).is_err());
}
