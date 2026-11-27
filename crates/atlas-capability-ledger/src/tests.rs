use super::*;

#[test]
fn error_messages_name_the_offending_thing() {
    let error = LedgerError::UnknownSchema {
        expected: SCHEMA_ENTRY,
        got: "atlas.ledger_audit/1".into(),
    };
    let text = error.to_string();
    assert!(text.contains(SCHEMA_ENTRY));
    assert!(text.contains("atlas.ledger_audit/1"));
}
