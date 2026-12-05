//! 存储信号域：同一张量上 bf16 基线与 rank-1 SVD 竞争方案的重构误差。

use super::super::*;

pub(super) fn collect(
    probes: &mut Vec<FactorProbe>,
    signals: &mut BTreeMap<String, SignalReading>,
) -> Result<(), RsiError> {
    let values = vec![
        1.0, 2.0, 3.0, 4.0, //
        2.0, 4.0, 6.0, 8.0, //
        3.0, 6.0, 9.0, 12.0, //
        4.0, 8.0, 12.0, 16.0,
    ];
    let request = StorageRequest {
        schema: SCHEMA_STORAGE_REQUEST.into(),
        tensors: vec![StorageTensor {
            id: "factor-storage".into(),
            family: "rank1".into(),
            split: "sealed".into(),
            rows: 4,
            cols: 4,
            values,
        }],
        plans: vec![
            CompressionPlan {
                id: "bf16".into(),
                base: BaseCodec::Bf16,
                residual: ResidualCodec::None,
            },
            CompressionPlan {
                id: "svd1".into(),
                base: BaseCodec::LowRankSvd { rank: 1 },
                residual: ResidualCodec::None,
            },
        ],
    };
    let report = run_storage(&request)?;
    let tensor = report
        .tensors
        .first()
        .ok_or_else(|| RsiError::Invalid("storage 报告缺少张量".into()))?;
    let measurement = |plan: &str| tensor.measurements.iter().find(|item| item.plan_id == plan);
    let bf16 = measurement("bf16")
        .ok_or_else(|| RsiError::Invalid("storage 报告缺少 bf16 测量".into()))?;
    let svd = measurement("svd1")
        .ok_or_else(|| RsiError::Invalid("storage 报告缺少 svd1 测量".into()))?;
    signals.insert(
        "storage.bf16.rmse".into(),
        measured_signal(bf16.rmse, "bf16 重构 RMSE")?,
    );
    signals.insert(
        "storage.svd1.rmse".into(),
        measured_signal(svd.rmse, "rank-1 SVD 重构 RMSE")?,
    );
    signals.insert(
        "storage.svd1.bits_per_parameter".into(),
        measured_signal(svd.bits_per_parameter, "SVD 每参数比特数")?,
    );
    signals.insert(
        "storage.svd1.byte_ratio_vs_bf16".into(),
        option_signal(
            svd.byte_ratio_vs_bf16,
            STATUS_UNDETERMINED,
            "storage 报告未给出相对 BF16 的字节比",
        )?,
    );
    let outcomes = vec![
        OutcomeReading {
            variant: "bf16".into(),
            metric: "storage.rmse".into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: "plan:bf16".into(),
            proxy: Some(bf16.bits_per_parameter),
            sealed: Some(bf16.rmse),
            split: "sealed".into(),
            is_baseline: true,
            status: STATUS_MEASURED.into(),
            note: "BF16 基线方案".into(),
        },
        OutcomeReading {
            variant: "svd1".into(),
            metric: "storage.rmse".into(),
            kind: VARIANT_HYPOTHESIS.into(),
            hypothesis: "plan:svd1".into(),
            proxy: Some(svd.bits_per_parameter),
            sealed: Some(svd.rmse),
            split: "sealed".into(),
            is_baseline: false,
            status: STATUS_MEASURED.into(),
            note: "rank-1 SVD 竞争方案".into(),
        },
    ];
    probes.push(FactorProbe {
        factor_id: "storage.compression".into(),
        domain: "storage".into(),
        role: ROLE_CONTEXT.into(),
        layout_key: String::new(),
        target_gap: "storage.compression_rmse".into(),
        edits: BTreeMap::new(),
        component_edits: BTreeMap::from([("plan".into(), "svd1".into())]),
        metric: "storage.rmse".into(),
        comparator: "lt".into(),
        cost: 16.0,
        produced_schemas: vec![SCHEMA_STORAGE_REPORT.into()],
        prerequisite_schemas: vec![SCHEMA_STORAGE_REQUEST.into()],
        proxy_score: Some(bf16.bits_per_parameter),
        intervention: INTERVENTION_COMPONENT_MEASUREMENT.into(),
        outcomes,
        note: "同一张量上 bf16 基线 vs rank-1 SVD 竞争编码方案；RMSE 越小越好".into(),
    });
    Ok(())
}
