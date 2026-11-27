//! Pair a resident control receipt with the independently replayed scientific artifact.

use serde_json::Value;
use sha2::{Digest, Sha256};

/// Check the declared prefix length against the actual token vector.
pub fn at_token_boundary(state: &Value) -> bool {
    let (Some(prompt), Some(position), Some(tokens)) = (
        state["prompt_length"].as_u64(),
        state["position"].as_u64(),
        state["tokens"].as_array(),
    ) else {
        return false;
    };
    prompt > 0
        && prompt.checked_add(position) == Some(tokens.len() as u64)
        && tokens.iter().all(Value::is_u64)
        && state["revision"].is_u64()
        && state["model"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
        && state["session"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
        && state["finished"].is_boolean()
}

/// Bind the signed generation-prefix digest, checkpoint history and session to the
/// observed state. The control envelope itself is outside the scientific content hash.
pub fn matches_trial(state: &Value, report: &Value) -> bool {
    let provenance = &report["provenance"];
    if !at_token_boundary(state)
        || [
            "session",
            "model",
            "base_model_digest",
            "weight_digest_kind",
            "weight_chain",
            "position",
            "revision",
        ]
        .iter()
        .any(|&key| state.get(key) != provenance.get(key))
        || [
            "edits",
            "effective_position",
            "adopted_proposal",
            "restored_proposal",
            "restored_patch",
            "patch",
        ]
        .iter()
        .any(|&key| state.get(key).is_some_and(|v| !v.is_null()))
    {
        return false;
    }
    let mut hash = Sha256::new();
    if serde_json::to_writer(&mut hash, &state["tokens"]).is_err() {
        return false;
    }
    let digest = format!("sha256:{}", hex::encode(hash.finalize()));
    provenance["generation_prefix"].as_str() == Some(&digest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn signed_scientific_receipt_binds_tokens_weight_chain_and_read_only_operation() {
        let state = json!({"session":"s","model":"m","position":1,"revision":2,"finished":false,
            "prompt_length":2,"tokens":[1,3,5],"weight_chain":"chain"});
        let report = json!({"provenance":{"session":"s","model":"m","position":1,"revision":2,
            "weight_chain":"chain","generation_prefix":"sha256:cfc87d00440d503b95b27223bdd7c42be2f142aba4da12e534f051c68b843b13"}});
        assert!(matches_trial(&state, &report));
        for (field, value) in [
            ("tokens", json!([9, 3, 5])),
            ("weight_chain", json!("other")),
            ("prompt_length", json!(3)),
            ("edits", json!([{"op":"set"}])),
        ] {
            let mut altered = state.clone();
            altered[field] = value;
            assert!(!matches_trial(&altered, &report), "{field}");
        }
    }
}
