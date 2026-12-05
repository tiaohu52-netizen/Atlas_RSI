//! 信号读数的构造与信号表写入：缺失值一律以 None + 具名状态保留，绝不补零。

use super::*;

pub(super) fn measured_signal(value: f64, note: impl Into<String>) -> Result<SignalReading, RsiError> {
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!("信号读数必须有限，得到 {value}")));
    }
    Ok(SignalReading {
        value: Some(value),
        status: STATUS_MEASURED.into(),
        note: note.into(),
    })
}

pub(super) fn absent_signal(status: &str, note: impl Into<String>) -> SignalReading {
    SignalReading {
        value: None,
        status: status.into(),
        note: note.into(),
    }
}

pub(super) fn option_signal(
    value: Option<f64>,
    missing_status: &str,
    note: impl Into<String>,
) -> Result<SignalReading, RsiError> {
    match value {
        Some(value) => measured_signal(value, note),
        None => Ok(absent_signal(missing_status, note)),
    }
}
pub(super) fn insert_outcome_signals(
    prefix: &str,
    outcomes: &[OutcomeReading],
    signals: &mut BTreeMap<String, SignalReading>,
) -> Result<(), RsiError> {
    for outcome in outcomes {
        let proxy_key = format!("{prefix}.{}.proxy", outcome.variant);
        signals.insert(
            proxy_key,
            option_signal(
                outcome.proxy,
                &outcome.status,
                format!("{}；变体 `{}` 代理面", outcome.note, outcome.variant),
            )?,
        );
        let sealed_key = format!("{prefix}.{}.sealed", outcome.variant);
        signals.insert(
            sealed_key,
            option_signal(
                outcome.sealed,
                &outcome.status,
                format!("{}；变体 `{}` 封存面", outcome.note, outcome.variant),
            )?,
        );
    }
    Ok(())
}
