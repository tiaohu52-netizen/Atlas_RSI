//! 输入闸的 code 级覆盖：每类非法证据都要给出自己的 code，而不是笼统失败。

use std::collections::BTreeMap;

use crate::{project_run, SemanticEvaluationInput, SemanticRun};

use super::{complete_input, fixture_run};

/// 表驱动地逐条钉住输入契约的每个 repair code。
///
/// 这里断言的是**策略**（这一类缺陷必须有自己的 code），不是某一层的实现位置：
/// 同一个 code 可能来自 run 级校验、输入校验或投影算术，任一出现即算覆盖。
#[test]
fn validation_codes_cover_the_declared_input_contract() {
    fn codes(
        run: &SemanticRun,
        inputs: &BTreeMap<String, SemanticEvaluationInput>,
    ) -> Vec<String> {
        let mut found: Vec<String> = crate::semantic_violations(run)
            .into_iter()
            .map(|repair| repair.code)
            .collect();
        if let Err(list) = project_run(run, inputs) {
            found.append(&mut list.into_iter().map(|repair| repair.code).collect());
        }
        found
    }

    let base = fixture_run();
    let base_input = complete_input(&base.observations[0]);

    let check = |label: &str,
                 mutate: &dyn Fn(&mut SemanticRun, &mut SemanticEvaluationInput),
                 expected: &str| {
        let mut run = base.clone();
        let mut input = base_input.clone();
        mutate(&mut run, &mut input);
        let inputs = BTreeMap::from([(run.observations[0].id.clone(), input)]);
        let found = codes(&run, &inputs);
        assert!(
            found.iter().any(|code| code == expected),
            "{label}: 期望 `{expected}`，得到 {found:?}"
        );
    };

    check(
        "方向词表",
        &|run, _| run.observations[0].direction = "increasing".to_string(),
        "direction",
    );
    check(
        "support 计数为零",
        &|run, _| run.observations[0].support_n = 0,
        "support_n",
    );
    check(
        "样本引用多于 support",
        &|run, _| {
            for index in 2..5 {
                run.observations[0].sample_refs.push(format!("sample-{index}"));
            }
        },
        "sample_refs",
    );
    check(
        "候选重名",
        &|run, _| {
            let duplicate = run.observations[0].candidates[0].clone();
            run.observations[0].candidates.push(duplicate);
        },
        "duplicate_candidate",
    );
    check(
        "候选缺共享词表对齐",
        &|run, _| {
            run.observations[0].alignment.remove("planning");
        },
        "alignment",
    );
    check(
        "候选引用未知样本",
        &|run, _| {
            run.observations[0].candidates[0].support_refs = vec!["absent".to_string()];
        },
        "unknown_support_ref",
    );
    check(
        "候选重复引用同一样本",
        &|run, _| {
            run.observations[0].candidates[0].support_refs =
                vec!["sample-0".to_string(), "sample-0".to_string()];
        },
        "duplicate_support_ref",
    );
    check(
        "候选分数非有限",
        &|run, _| run.observations[0].candidates[0].score = f64::NAN,
        "nonfinite",
    );
    check(
        "候选质量总和超过一",
        &|run, _| {
            for candidate in &mut run.observations[0].candidates {
                candidate.probability_mass = Some(0.9);
            }
        },
        "probability_mass_total",
    );
    check(
        "对照自反",
        &|run, _| {
            let left = run.observations[0].contrasts[0].left.clone();
            run.observations[0].contrasts[0].right = left;
        },
        "self_contrast",
    );
    check(
        "对照左侧未知候选",
        &|run, _| run.observations[0].contrasts[0].left = "absent".to_string(),
        "unknown_left",
    );
    check(
        "对照右侧未知候选",
        &|run, _| run.observations[0].contrasts[0].right = "absent".to_string(),
        "unknown_right",
    );
    check(
        "provenance 未回显 run 声明",
        &|run, _| run.observations[0].provenance.model = "other-model".to_string(),
        "provenance_mismatch",
    );
    check(
        "门限越界",
        &|_, input| input.thresholds.coverage_min = Some(1.5),
        "threshold",
    );
    check(
        "residual 越界",
        &|_, input| input.residual_mass = Some(1.5),
        "residual_mass",
    );
    check(
        "replay 为空",
        &|_, input| {
            let replay = input.replay.as_mut().expect("fixture replay");
            replay.scores.clear();
            replay.differences.clear();
        },
        "replay_empty",
    );
    check(
        "replay 容差为负",
        &|_, input| input.replay.as_mut().expect("fixture replay").tolerance = -1.0,
        "replay_tolerance",
    );
    check(
        "replay 分数引用未知候选",
        &|_, input| {
            input
                .replay
                .as_mut()
                .expect("fixture replay")
                .scores
                .insert("absent".to_string(), 0.1);
        },
        "unknown_candidate",
    );
    check(
        "replay 差值键不合法",
        &|_, input| {
            input
                .replay
                .as_mut()
                .expect("fixture replay")
                .differences
                .insert("planning|absent".to_string(), 0.1);
        },
        "unknown_contrast",
    );
    check(
        "反事实两臂不齐",
        &|_, input| {
            input
                .counterfactual
                .as_mut()
                .expect("fixture counterfactual")
                .intervention
                .remove("social");
        },
        "counterfactual_arm",
    );
    check(
        "反事实为空",
        &|_, input| {
            let counterfactual = input.counterfactual.as_mut().expect("fixture counterfactual");
            counterfactual.baseline.clear();
            counterfactual.intervention.clear();
            counterfactual.differences.clear();
        },
        "counterfactual_empty",
    );
    check(
        "family 观测越界",
        &|_, input| {
            input.family.as_mut().expect("fixture family").observed_ids =
                vec!["obs-1".to_string(), "obs-9".to_string()];
        },
        "family_membership",
    );
    check(
        "family 成员为空",
        &|_, input| input.family.as_mut().expect("fixture family").member_ids.clear(),
        "family_empty",
    );
    check(
        "空文本",
        &|_, input| {
            input.expectation.as_mut().expect("fixture expectation").source = "  ".to_string();
        },
        "empty_text",
    );
    check(
        "期望引用未知候选",
        &|_, input| {
            input.expectation.as_mut().expect("fixture expectation").left =
                Some("absent".to_string());
        },
        "expectation_candidate",
    );
    check(
        "身份选择器为空",
        &|run, _| run.observations[0].pathway.clear(),
        "identity",
    );
    check(
        "没有候选",
        &|run, _| run.observations[0].candidates.clear(),
        "candidates",
    );
    check(
        "未知目标种类",
        &|run, _| run.observations[0].target_kind = "hidden_state".to_string(),
        "target_kind",
    );
    check(
        "重复 observation id",
        &|run, _| {
            let duplicate = run.observations[0].clone();
            run.observations.push(duplicate);
        },
        "duplicate_observation",
    );
    check(
        "未评审的 mass_kind",
        &|run, _| run.observations[0].mass_kind = "score_only".to_string(),
        "mass_kind",
    );
}

/// 没有输入证据时也不能凭空给出评估输入。
#[test]
fn unknown_evaluation_input_references_are_reported() {
    let run = fixture_run();
    let input = complete_input(&run.observations[0]);
    let error = project_run(
        &run,
        &BTreeMap::from([("obs-9".to_string(), input)]),
    )
    .expect_err("unknown observation id");
    assert!(error
        .iter()
        .any(|repair| repair.code == "unknown_evaluation_input"));
}
