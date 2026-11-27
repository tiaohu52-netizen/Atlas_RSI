use super::*;
use crate::schema::CurvePoint;

const LOG: &str = "\
warning: no usable GPU found, --gpu-layers option will be ignored
0.24.858.426 I kl_divergence: computing over 8 chunks, n_ctx=1024, batch_size=1024, n_seq=1
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1       4.9322 ±    0.5553      -0.00176 ±    0.01227       0.03013 ±    0.00232     4.638 ±  0.464 %    94.129 ±  1.041 %
   2       7.7008 ±    0.6444      -0.00969 ±    0.01101       0.05244 ±    0.00275     5.440 ±  0.332 %    90.117 ±  0.934 %
";

#[test]
fn parser_extracts_required_and_optional_columns() {
    let extract = extract_eval_log(LOG, "eval2_q4hq_vs_bf16.log", 4.5).unwrap();
    assert_eq!(extract.n_chunks, 2);
    assert_eq!(extract.chunks[0].index, 1);
    assert!((extract.chunks[0].ppl - 4.9322).abs() < 1e-12);
    assert!((extract.chunks[0].ln_ppl_ratio + 0.00176).abs() < 1e-12);
    assert!((extract.chunks[0].kl.unwrap() - 0.03013).abs() < 1e-12);
    assert!((extract.chunks[0].dp_rms.unwrap() - 4.638).abs() < 1e-12);
    assert!((extract.chunks[0].same_top_p.unwrap() - 94.129).abs() < 1e-12);
    let mean = (-0.00176 + -0.00969) / 2.0;
    assert!((extract.mean_dnll_per_token - mean).abs() < 1e-12);
    let sd = extract.sd_dnll_per_token.unwrap();
    let expected = (((-0.00176 - mean).powi(2) + (-0.00969 - mean).powi(2)) / 1.0).sqrt();
    assert!((sd - expected).abs() < 1e-12);
}

#[test]
fn point_conversion_keeps_source_and_chunk_count() {
    let extract = extract_eval_log(LOG, "eval2_q4hq_vs_bf16.log", 4.5).unwrap();
    let point: CurvePoint = extract.to_point();
    assert_eq!(point.n_chunks, 2);
    assert_eq!(point.source.as_deref(), Some("eval2_q4hq_vs_bf16.log"));
    assert!((point.bits_per_weight - 4.5).abs() < 1e-12);
    assert_eq!(point.sd_delta, extract.sd_dnll_per_token);
}

#[test]
fn base_log_without_table_is_an_explicit_error() {
    let base = "warning: no usable GPU found\nperplexity: calculating perplexity over 8 chunks\nFinal estimate: PPL = 11.5246 +/- 0.52271\n";
    let error = extract_eval_log(base, "eval2_bf16_base.log", 16.0).unwrap_err();
    assert!(matches!(error, CurveError::MissingChunkTable(_)));
    assert!(error.to_string().contains("eval2_bf16_base.log"));
}

#[test]
fn malformed_row_reports_line_number() {
    let log = "chunk PPL ln(PPL(Q)/PPL(base))\n   1       4.9322\n";
    let error = extract_eval_log(log, "bad.log", 4.0).unwrap_err();
    match error {
        CurveError::MalformedChunkRow { line, detail } => {
            assert_eq!(line, 2);
            assert!(detail.contains("列数"));
        }
        other => panic!("expected MalformedChunkRow, got {other:?}"),
    }
}

#[test]
fn optional_columns_may_be_absent() {
    let log = "chunk PPL ln(PPL(Q)/PPL(base))\n 3 5.0 ± 0.1 0.02 ± 0.01\n";
    let extract = extract_eval_log(log, "short.log", 4.0).unwrap();
    assert_eq!(extract.n_chunks, 1);
    assert_eq!(extract.chunks[0].kl, None);
    assert_eq!(extract.chunks[0].dp_rms, None);
    assert_eq!(extract.sd_dnll_per_token, None);
}

#[test]
fn non_positive_bpw_is_rejected_before_parsing() {
    let error = extract_eval_log(LOG, "x.log", 0.0).unwrap_err();
    assert!(matches!(error, CurveError::NonPositiveBpw { .. }));
}
