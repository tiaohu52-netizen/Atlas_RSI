//! 标本理论裁决：把理论预报与 sealed 题面真值比对成绝对误差；不可判定时保留缺失状态。

use super::*;

pub(super) fn arbitration_error(prediction: Answer, truth: Answer) -> (Option<f64>, String, String) {
    match (prediction, truth) {
        (Answer::Value(predicted), Answer::Value(actual))
            if predicted.is_finite() && actual.is_finite() =>
        {
            let error = (predicted - actual).abs();
            if error.is_finite() {
                (
                    Some(error),
                    STATUS_MEASURED.into(),
                    format!("理论预报 {predicted}，sealed 真值 {actual}，绝对误差 {error}"),
                )
            } else {
                (
                    None,
                    STATUS_INVALID.into(),
                    format!("理论预报 {predicted} 与真值 {actual} 的误差非有限"),
                )
            }
        }
        (Answer::Value(_), _) => (
            None,
            STATUS_UNDETERMINED.into(),
            "sealed 题面真值不可判定，不能裁决理论".into(),
        ),
        (Answer::Unidentifiable, _) => (
            None,
            STATUS_UNDETERMINED.into(),
            "理论预报为不可识别，不能参与裁决".into(),
        ),
        (Answer::Abstain, _) => (
            None,
            STATUS_UNDETERMINED.into(),
            "理论预报为弃答，不能参与裁决".into(),
        ),
    }
}
