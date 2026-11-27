use super::*;

#[test]
fn alias_roles_map_to_field_buckets() {
    assert_eq!(field_role("attention-like"), "attn");
    assert_eq!(field_role("mlp-like"), "mlp");
    assert_eq!(field_role("embed-like"), "embed");
    assert_eq!(field_role("moe-expert"), "moe-expert");
}
