use super::*;

fn train_items(runs: &[&str]) -> Vec<Fitness> {
    runs.iter()
        .map(|run| {
            let mut item = evaluate(
                &super::tests::measurement(),
                "lora",
                &super::tests::thresholds(),
                &super::tests::registry(),
                run,
                "now",
            )
            .expect("fixture evaluates");
            item.verdict = FitnessStatus::Train;
            item.rank = None;
            item.pareto = None;
            item.missing_measurements.clear();
            item
        })
        .collect()
}

#[test]
fn pareto_marks_non_dominated_train_arms() {
    let mut items = train_items(&["a", "b", "c"]);
    items[0].overall.delta_ce = 0.20;
    items[0].overall.hit_delta = Some(0.010);
    items[1].overall.delta_ce = 0.20;
    items[1].overall.hit_delta = Some(0.005);
    items[2].overall.delta_ce = 0.10;
    items[2].overall.hit_delta = Some(0.030);
    pareto(&mut items);
    assert!(items[0].pareto.as_ref().unwrap().on_front);
    assert!(!items[1].pareto.as_ref().unwrap().on_front);
    assert!(items[2].pareto.as_ref().unwrap().on_front);
    assert_eq!(
        items[0].pareto.as_ref().unwrap().axes,
        vec!["delta_ce(max)".to_string(), "delta_hit(max)".to_string()]
    );
}

#[test]
fn pareto_refuses_partial_measurements() {
    let mut items = train_items(&["a", "b"]);
    items[0].overall.hit_delta = Some(0.0);
    items[1].overall.hit_delta = None;
    pareto(&mut items);
    assert!(items.iter().all(|item| item.pareto.is_none()));
    assert!(items[1]
        .missing_measurements
        .iter()
        .any(|name| name == "hit_delta"));
}

#[test]
fn measurement_rejects_hit_out_of_range_or_unmatched() {
    let mut measurement = super::tests::measurement();
    measurement
        .arms
        .get_mut("lora")
        .unwrap()
        .delta_hit
        .insert("__overall__".to_string(), 1.5);
    let err = measurement.validate().expect_err("越界应失败");
    assert!(err.contains("不在 [-1,1]"), "{err}");

    let mut measurement = super::tests::measurement();
    measurement
        .arms
        .get_mut("lora")
        .unwrap()
        .delta_hit
        .insert("ghost".to_string(), 0.1);
    let err = measurement.validate().expect_err("无 delta_ce 分片应失败");
    assert!(err.contains("delta_ce 没有的分片"), "{err}");
}
