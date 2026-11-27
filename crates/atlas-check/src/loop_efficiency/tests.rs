use super::*;
use serde_json::json;

#[test]
fn deployment_replays_rows_and_requires_actual_memory_savings() {
    let hash = "a".repeat(64);
    let mut r = json!({
        "action":"quant_deploy", "baseline":{"digest":"parent"},
        "protocol":{"decode_steps":1,"decode_warmup":0,"bound":{"max_mean_nll_delta":0.05,"max_case_nll_delta":0.1}},
        "resources":{"root_forwards":0,"emitted_tokens":0,"windows":1,"decoder_forwards":4},
        "evidence":{"deployment":{"resident_bytes_bf16":200,"resident_bytes_mixed":100,"realized_freed_bytes":100,
            "quantization":{"status":"active","source_weight_digest":"parent","verified_tensors":2,"modules":2},
            "mixed_digest":"mixed","quality_ok":true},
            "rows":[{"id":"one","reference_seconds":[2.],"optimized_seconds":[1.],"mixed_nll_nats":1.02,"reference_nll_nats":1.,
                     "nll_delta":0.02,"max_logit_abs_delta":0.1,"reference_logits_sha256":hash,"mixed_logits_sha256":hash}],
            "mean_nll_delta":0.02,"max_case_nll_delta":0.02,"max_logit_abs_delta":0.1,
            "speed":{"geometric_decode_speedup":2.,"decode_tokens_per_second":{"reference":0.5,"optimized":1.},
                     "timed_decode_positions_per_arm":1}},
        "selection":{"accepted":true}
    });
    assert!(replay(&r).is_ok());
    r["evidence"]["deployment"]["resident_bytes_mixed"] = json!(200);
    r["evidence"]["deployment"]["realized_freed_bytes"] = json!(0);
    assert!(replay(&r).is_err());
    r["selection"]["accepted"] = json!(false);
    assert!(replay(&r).is_ok());
    r["evidence"]["rows"][0]["nll_delta"] = json!(-0.1);
    assert!(replay(&r).is_err());
}

#[test]
fn stored_rows_do_not_require_a_forward_and_cannot_count_a_row_twice() {
    let mut r = json!({"action":"weight_rows","resources":{"root_forwards":0,"emitted_tokens":0,"decoder_forwards":0,"output_head_calls":0,
        "matrices":1,"matrix_rows":4,"matrix_storage_bytes":16},"selection":{"shareable_values":4,"shareable_payload_bytes":8,"actual_parameters_removed":0},
        "evidence":{"tensors":{"x":{"shape":[4,2],"row_bytes":4,"storage_bytes":16,"payload_sha256":"a".repeat(64),
        "positive_zero_bit_rows":[1],"equal_nonzero_rows":[[3,0]],"shareable_values":4,"shareable_payload_bytes":8}}}});
    assert!(replay(&r).is_ok());
    r["evidence"]["tensors"]["x"]["equal_nonzero_rows"] = json!([[1, 0]]);
    assert!(replay(&r).is_err());
}

#[test]
fn complete_reference_rejects_a_different_recurrent_state_at_equal_loss() {
    let h = "a".repeat(64);
    let w = json!({"full_logits_sha256":h,"shape":[2,4],"cache_length":3,"cache_states":[{
        "sha256":h,"virtual_layers":1,"bytes":{"recurrent_states":16},"tensors":{"recurrent_states":1}}]});
    let s = json!({"position_nll_nats":[1.,2.],"sum_nll_nats":3.,"mean_nll_nats":1.5});
    let mut report = json!({"resources":{"target_positions":2,"decoder_forwards":6,"output_head_calls":6},
        "selection":{"accepted":true},"evidence":{"complete_distributions_equal":true,"graph_calls":{"replays":2},
        "rows":[{"panel":"corpus","group":"m","target_tokens":2,"prefix_tokens":2,"scores":{"normal":s,"comparison":s,"selected":s},
        "witnesses":{"normal":w,"comparison":w,"selected":w}}],"loop_contrast":{"corpus":{"delta_nats":0.,"strata":{"m":{"delta_nats":0.}}}}}});
    assert!(execution::reference(&report).is_ok());
    report["evidence"]["rows"][0]["witnesses"]["selected"]["cache_states"][0]["sha256"] =
        json!("b".repeat(64));
    assert!(execution::reference(&report).is_err());
}

#[test]
fn profile_recomputes_the_nested_module_intervals() {
    let mut r = json!({"resources":{"timed_positions_per_arm":1},"evidence":{"normal_ms_per_token":100.,"instrumented_ms_per_token":110.,
        "rows":[{"full_logits_equal":true,"normal":{"decode_seconds":[0.1]},"instrumented":{"decode_seconds":[0.11]},
        "groups":{"ffn":{"milliseconds":15.,"calls":2}}}],"groups":{"ffn":{"milliseconds_per_token":15.,"calls_per_token":2.}}}});
    assert!(handoff::profile(&r).is_ok());
    r["evidence"]["groups"]["ffn"]["milliseconds_per_token"] = json!(11.);
    assert!(handoff::profile(&r).is_err());
}

#[test]
fn whole_logit_witnesses_are_checked_against_each_source() {
    let hash = "a".repeat(64);
    let mut e = json!({"rows":[{"target_tokens":9,"full_logits":{"a":{"sha256":hash},"b":{"sha256":hash}}}],
        "full_logit_agreement":[{"arms":["a","b"],"units":1,"exact_units":1,"target_positions":9,"all_equal":true}]});
    assert!(handoff::full_hashes(&e).is_ok());
    e["rows"][0]["full_logits"]["a"]["sha256"] = json!("b".repeat(64));
    assert!(handoff::full_hashes(&e).is_err());
}

#[test]
fn cached_rate_rejects_a_changed_aggregate() {
    let pair = json!({"slow":{"decode_seconds":[0.4,0.2]},"fast":{"decode_seconds":[0.1,0.2]}});
    let good = json!({"geometric_decode_speedup":2.,"decode_tokens_per_second":{"reference":2./0.6,"optimized":2./0.3},"timed_decode_positions_per_arm":2});
    assert!(speed(std::slice::from_ref(&pair), "slow", "fast", &good).is_ok());
    let mut bad = good;
    bad["geometric_decode_speedup"] = json!(3.);
    assert!(speed(&[pair], "slow", "fast", &bad).is_err());
}

#[test]
fn single_pass_timing_compares_actual_vocabulary_digests() {
    let hash = "a".repeat(64);
    let mut report = json!({"protocol":{"include_single_pass":true},"selection":{"recurrence":null},
        "evidence":{"pairs":[{"order":["parent_one","child_one"], "full_logit_sha256":{"parent_one":hash,"child_one":hash},
        "parent_one":{"decode_seconds":[0.1]}, "child_one":{"decode_seconds":[0.1]}}]}});
    assert!(handoff::timed_hashes(&report).is_ok());
    report["evidence"]["pairs"][0]["full_logit_sha256"]["child_one"] = json!("b".repeat(64));
    assert!(handoff::timed_hashes(&report).is_err());
}
