//! 比较契约的单元测试：声明的关系、见证与第二遍复算。

    use super::*;
    use crate::identity::{NullBandEntry, Uncertainty};
    use std::collections::BTreeMap;

    fn operand(estimator: &str, unit: Unit, value: Option<f64>) -> ComparisonOperand {
        ComparisonOperand {
            artifact: "work/x.result.json".to_string(),
            output: "o.q".to_string(),
            identity: identity_of(
                "q".to_string(),
                String::new(),
                Scope::Train,
                unit,
                estimator.to_string(),
                Some("M".to_string()),
                Some("D".to_string()),
                Some("C".to_string()),
                None,
                None,
                None,
            ),
            witnesses: BTreeMap::new(),
            context_origin: ContextOrigin::Witness,
            measurement_context: None,
            value,
        }
    }

    fn with_context(
        mut operand: ComparisonOperand,
        context: serde_json::Value,
        origin: ContextOrigin,
    ) -> ComparisonOperand {
        operand.measurement_context = Some(context.as_object().unwrap().clone());
        operand.context_origin = origin;
        operand
    }

    fn relation(tolerance: Option<f64>, proof: Option<&str>) -> RelationRef {
        RelationRef {
            relation: "equal_within_tolerance".to_string(),
            domain: "同一读数的两条独立路径".to_string(),
            tolerance,
            proof: proof.map(str::to_string),
            meta: Map::new(),
        }
    }

    fn comparison(
        left: ComparisonOperand,
        right: ComparisonOperand,
        relation: RelationRef,
    ) -> Comparison {
        let attempted_operation = format!("atlas.compare.{}", relation.relation);
        Comparison::new(
            "comparison.test".to_string(),
            attempted_operation,
            left,
            right,
            relation,
            TransportCandidateStatus::NotRequired,
            TransportValidationStatus::NotApplicable,
            ComparisonProvenance {
                produced_by: "test".to_string(),
                argv: vec!["atlas compute compare".to_string()],
                generated_at_unix: None,
                meta: Map::new(),
            },
        )
    }

    fn same_estimator() -> ComparisonOperand {
        operand("estimator.a", Unit::Ratio, Some(2.0))
    }

    #[test]
    fn declared_tolerance_decides_the_conclusion() {
        let agreed = comparison(
        operand("estimator.a", Unit::Ratio, Some(std::f64::consts::SQRT_2)),
        operand("estimator.a", Unit::Ratio, Some(std::f64::consts::SQRT_2)),
            relation(Some(0.05), None),
        );
        assert_eq!(agreed.execution_status, BackendStatus::Ok);
        assert_eq!(
            agreed.relation_outcome,
            ComparisonOutcome::ApproximateWithinTolerance
        );
        assert_eq!(agreed.difference, Some(0.0));
        assert!(agreed.violations().is_empty(), "{:?}", agreed.violations());

        // 没有证明定位符时，恰好相等也只到「容差内」。
        let no_proof = comparison(same_estimator(), same_estimator(), relation(Some(0.05), None));
        assert_eq!(
            no_proof.relation_outcome,
            ComparisonOutcome::ApproximateWithinTolerance
        );
        let exact = comparison(
            same_estimator(),
            same_estimator(),
            relation(Some(0.05), Some("data/functions_p2/proof.md")),
        );
        assert_eq!(exact.relation_outcome, ComparisonOutcome::ExactEquivalent);

        let rejected = comparison(
            operand("estimator.a", Unit::Ratio, Some(0.6)),
            operand("estimator.a", Unit::Ratio, Some(0.8)),
            relation(Some(0.05), None),
        );
        assert_eq!(
            rejected.relation_outcome,
            ComparisonOutcome::EquivalenceRejected
        );
        assert!((rejected.difference.unwrap() - 0.2).abs() < 1e-12);
        assert!(rejected.reason.unwrap().contains("超过声明容差"));
    }

    #[test]
    fn conflicting_same_name_witnesses_are_incomparable_without_difference() {
        let mut left = same_estimator();
        let mut right = same_estimator();
        left.artifact = "left.json".into();
        right.artifact = "right.json".into();
        left.witnesses.insert("model".into(), "sha256:left".into());
        right.witnesses.insert("model".into(), "sha256:right".into());
        let result = comparison(left, right, relation(Some(0.05), Some("proof")));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Incomparable);
        assert!(result.difference.is_none());
        assert!(result.reason.unwrap().contains("见证冲突"));
    }

    #[test]
    fn same_name_witnesses_must_both_exist() {
        let mut left = same_estimator();
        let mut right = same_estimator();
        left.artifact = "left.json".into();
        right.artifact = "right.json".into();
        left.witnesses.insert("model".into(), "sha256:same".into());
        let result = comparison(left, right, relation(Some(0.05), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Undetermined);
        assert!(result.difference.is_none());
    }

    #[test]
    fn incomparable_sides_never_carry_a_difference() {
        let different_estimator = comparison(
            operand("estimator.a", Unit::Ratio, Some(2.0)),
            operand("estimator.b", Unit::Ratio, Some(2.0)),
            relation(Some(0.05), None),
        );
        assert_eq!(
            different_estimator.relation_outcome,
            ComparisonOutcome::Incomparable
        );
        assert!(different_estimator.difference.is_none());
        assert!(different_estimator
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("estimator"));
        assert!(different_estimator.violations().is_empty());

        let different_unit = comparison(
            operand("estimator.a", Unit::Cosine, Some(0.0)),
            operand("estimator.a", Unit::Ratio, Some(1.414)),
            relation(Some(0.05), None),
        );
        assert_eq!(
            different_unit.relation_outcome,
            ComparisonOutcome::Incomparable
        );
        assert!(different_unit
            .unexplained
            .iter()
            .any(|item| item.starts_with("unit")));
    }

    #[test]
    fn missing_facts_and_unknown_relations_stay_undetermined() {
        let unknown_relation = comparison(
            same_estimator(),
            same_estimator(),
            RelationRef {
                relation: "procrustes_equivalent".to_string(),
                ..relation(Some(0.05), None)
            },
        );
        assert_eq!(
            unknown_relation.relation_outcome,
            ComparisonOutcome::Undetermined
        );
        assert_eq!(
            unknown_relation.execution_status,
            BackendStatus::Undetermined
        );
        assert!(unknown_relation.reason.unwrap().contains("无法复算"));

        let no_value = comparison(
            operand("estimator.a", Unit::Ratio, None),
            same_estimator(),
            relation(Some(0.05), None),
        );
        assert_eq!(no_value.relation_outcome, ComparisonOutcome::Undetermined);
        assert!(no_value.reason.unwrap().contains("缺值不是零"));

        let no_tolerance = comparison(same_estimator(), same_estimator(), relation(None, None));
        assert_eq!(
            no_tolerance.relation_outcome,
            ComparisonOutcome::Undetermined
        );
        assert_eq!(no_tolerance.difference, Some(0.0), "差值可报，结论不下");
    }

    #[test]
    fn hand_edited_conclusions_fail_the_second_pass() {
        let mut smuggled = comparison(
            operand("estimator.a", Unit::Ratio, Some(0.6)),
            operand("estimator.a", Unit::Ratio, Some(0.8)),
            relation(Some(0.05), None),
        );
        smuggled.relation_outcome = ComparisonOutcome::ApproximateWithinTolerance;
        assert!(smuggled
            .violations()
            .iter()
            .any(|item| item.contains("relation_outcome")));

        let mut subtracted = comparison(
            operand("estimator.a", Unit::Ratio, Some(0.6)),
            operand("estimator.b", Unit::Ratio, Some(0.8)),
            relation(Some(0.05), None),
        );
        subtracted.difference = Some(0.2);
        assert!(subtracted
            .violations()
            .iter()
            .any(|item| item.contains("不可比就不相减")));
    }

    #[test]
    fn statistical_and_transport_claims_need_evidence() {
        let mut statistical = comparison(
            operand("estimator.a", Unit::Ratio, Some(0.6)),
            operand("estimator.a", Unit::Ratio, Some(0.8)),
            relation(Some(0.05), None),
        );
        statistical.relation_outcome = ComparisonOutcome::EmpiricalEquivalenceSupported;
        assert!(statistical
            .violations()
            .iter()
            .any(|item| item.contains("proof_input")));

        statistical.relation.proof = Some("plans/equal_test.md".to_string());
        statistical.relation.meta.insert(
            "proof_input".into(),
            serde_json::json!({
                "argv": ["$ATLAS_PYTHON", "plans/equal_test.py"],
                "dataset": "data/functions_p2/coordinate_change.computation.json"
            }),
        );
        statistical.reference = Some(Reference::NullBand {
            arms: BTreeMap::from([(
                "null".to_string(),
                NullBandEntry {
                    mean: 0.0,
                    sd: 0.01,
                    n: 8,
                    source: "matched null band".to_string(),
                },
            )]),
            unit: Unit::Ratio,
            source: "plans/null_band.md".to_string(),
        });
        statistical.uncertainty = Some(Uncertainty::Sd {
            value: 0.01,
            unit: Unit::Ratio,
            n: 8,
            method: "matched null band".to_string(),
        });
        assert!(
            !statistical
                .violations()
                .iter()
                .any(|item| item.contains("proof_input")),
            "{:?}",
            statistical.violations()
        );

        statistical.transport_validation = TransportValidationStatus::Validated;
        assert!(
            !statistical
                .violations()
                .iter()
                .any(|item| item.contains("held-out")),
            "{:?}",
            statistical.violations()
        );
        statistical.reference = None;
        assert!(statistical
            .violations()
            .iter()
            .any(|item| item.contains("held-out")));
    }

    #[test]
    fn measured_context_prevents_false_same_scope_comparisons() {
        let mut left = same_estimator();
        let mut right = same_estimator();
        left.measurement_context = Some(serde_json::json!({"eval_pos": [0], "samples": ["a"]}).as_object().unwrap().clone());
        right.measurement_context = Some(serde_json::json!({"eval_pos": [1], "samples": ["a"]}).as_object().unwrap().clone());
        left.context_origin = ContextOrigin::Witness;
        right.context_origin = ContextOrigin::Witness;
        let result = comparison(left.clone(), right.clone(), relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Incomparable);
        assert!(result.difference.is_none());
        assert!(result.reason.unwrap().contains("eval_pos"));
        right.measurement_context = Some(serde_json::json!({"eval_pos": [0], "samples": null}).as_object().unwrap().clone());
        let result = comparison(left.clone(), right.clone(), relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Undetermined);
        assert!(result.difference.is_none());
        right.measurement_context = left.measurement_context.clone();
        let result = comparison(left, right, relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::ApproximateWithinTolerance);
    }

    #[test]
    fn a_named_observed_change_can_be_compared_without_hiding_other_gaps() {
        let mut left = same_estimator();
        let mut right = same_estimator();
        left.measurement_context = Some(serde_json::json!({"eval_pos": [0], "samples": ["a"]}).as_object().unwrap().clone());
        right.measurement_context = Some(serde_json::json!({"eval_pos": [1], "samples": ["a"]}).as_object().unwrap().clone());
        left.context_origin = ContextOrigin::Witness;
        right.context_origin = ContextOrigin::Witness;
        let mut rel = relation(Some(0.1), None);
        rel.meta.insert("vary_context".into(), serde_json::json!(["eval_pos"]));
        let result = comparison(left.clone(), right.clone(), rel.clone());
        assert_eq!(result.relation_outcome, ComparisonOutcome::ApproximateWithinTolerance);
        assert_eq!(result.relation.meta["vary_context"], serde_json::json!(["eval_pos"]));
        right.measurement_context.as_mut().unwrap().insert("samples".into(), serde_json::json!(["b"]));
        let result = comparison(left.clone(), right.clone(), rel.clone());
        assert_eq!(result.relation_outcome, ComparisonOutcome::Incomparable);
        right.measurement_context.as_mut().unwrap().insert("eval_pos".into(), Value::Null);
        right.measurement_context.as_mut().unwrap().insert("samples".into(), serde_json::json!(["a"]));
        let result = comparison(left, right, rel);
        assert_eq!(result.relation_outcome, ComparisonOutcome::Undetermined);
        assert!(result.difference.is_none());
    }

    #[test]
    fn nested_unknown_is_not_evidence_of_equal_context() {
        let mut left = same_estimator();
        let mut right = same_estimator();
        let c = serde_json::json!({"nested": {"position": null}}).as_object().unwrap().clone();
        left.measurement_context = Some(c.clone());
        right.measurement_context = Some(c);
        left.context_origin = ContextOrigin::Witness;
        right.context_origin = ContextOrigin::Witness;
        let result = comparison(left, right, relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Undetermined);
        assert!(result.difference.is_none());
    }

    #[test]
    fn a_hand_filled_context_is_a_declaration_not_a_witness() {
        // 两侧手填的 measurement_context 写得完全一样：声明能对齐，但不能证明
        // 两侧观测条件相同 ⇒ 只能 undetermined，且不给差值。
        let context = serde_json::json!({"eval_pos": [0], "samples": ["a"]});
        let left = with_context(same_estimator(), context.clone(), ContextOrigin::Declared);
        let right = with_context(same_estimator(), context, ContextOrigin::Declared);
        let result = comparison(left, right, relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Undetermined);
        assert!(result.difference.is_none());
        assert!(result
            .reason
            .as_deref()
            .unwrap_or_default()
            .contains("不是上游见证"));
        assert!(result
            .unexplained
            .iter()
            .any(|item| item.starts_with("left.measurement_context") && item.contains("declared")));
        assert!(result
            .unexplained
            .iter()
            .any(|item| item.starts_with("right.measurement_context")));

        // 没声明出处（历史形状）同样不能当见证。
        let left = with_context(same_estimator(), serde_json::json!({"eval_pos": [0]}), ContextOrigin::Unknown);
        let right = with_context(same_estimator(), serde_json::json!({"eval_pos": [0]}), ContextOrigin::Unknown);
        let result = comparison(left, right, relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Undetermined);
        assert!(result.difference.is_none());

        // 一侧见证、一侧声明：见证那一侧也不能替另一侧作证。
        let left = with_context(same_estimator(), serde_json::json!({"eval_pos": [0]}), ContextOrigin::Witness);
        let right = with_context(same_estimator(), serde_json::json!({"eval_pos": [0]}), ContextOrigin::Declared);
        let result = comparison(left, right, relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Undetermined);
        assert!(result.difference.is_none());
        assert!(result
            .unexplained
            .iter()
            .any(|item| item.starts_with("right.measurement_context")));
        assert!(!result
            .unexplained
            .iter()
            .any(|item| item.starts_with("left.measurement_context")));
    }

    #[test]
    fn witnessed_identical_contexts_still_compare() {
        let context = serde_json::json!({"eval_pos": [0], "samples": ["a"]});
        let left = with_context(same_estimator(), context.clone(), ContextOrigin::Witness);
        let right = with_context(same_estimator(), context, ContextOrigin::Witness);
        let result = comparison(left, right, relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::ApproximateWithinTolerance);
        assert_eq!(result.difference, Some(0.0));
        assert!(result.violations().is_empty(), "{:?}", result.violations());
    }

    #[test]
    fn a_declared_context_cannot_smuggle_a_numeric_conclusion() {
        // 手改结论过不了第二遍：声明级口径下 verdict 只会给 undetermined。
        let context = serde_json::json!({"eval_pos": [0]});
        let mut smuggled = comparison(
            with_context(same_estimator(), context.clone(), ContextOrigin::Declared),
            with_context(same_estimator(), context, ContextOrigin::Declared),
            relation(Some(0.1), None),
        );
        assert_eq!(smuggled.relation_outcome, ComparisonOutcome::Undetermined);
        smuggled.relation_outcome = ComparisonOutcome::ApproximateWithinTolerance;
        smuggled.difference = Some(0.0);
        assert!(smuggled
            .violations()
            .iter()
            .any(|item| item.contains("relation_outcome")), "{:?}", smuggled.violations());
    }

    #[test]
    fn conflicting_declared_contexts_are_still_incomparable_and_name_the_field() {
        // 声明冲突仍然是冲突：不可比，且理由点名是哪个字段对不上。
        let left = with_context(
            same_estimator(),
            serde_json::json!({"eval_pos": [0], "invocation": {"selection": "unique"}}),
            ContextOrigin::Declared,
        );
        let right = with_context(
            same_estimator(),
            serde_json::json!({"eval_pos": [1], "invocation": {"selection": "unique"}}),
            ContextOrigin::Declared,
        );
        let result = comparison(left, right, relation(Some(0.1), None));
        assert_eq!(result.relation_outcome, ComparisonOutcome::Incomparable);
        assert!(result.difference.is_none());
        assert!(result.reason.unwrap().contains("eval_pos"));
        assert!(result
            .unexplained
            .iter()
            .any(|item| item.starts_with("eval_pos")));
    }
