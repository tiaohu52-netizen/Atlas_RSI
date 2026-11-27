"""Contracts for stored responses, fitted controllers, and independent state readouts."""

from atlas_runtime.contract.generated import schema_id

RESPONSE_BANK = schema_id("state_response_bank")
POLICY_FIT = schema_id("state_policy_fit")
POLICY_AUDIT = schema_id("state_policy_audit")
MATERIAL_AUDIT = schema_id("state_material_audit")
POLICY_EXECUTION = schema_id("state_policy_execution")
PRIOR_FIT = schema_id("state_prior_fit")
SEQUENTIAL_DOSE = schema_id("sequential_dose")
FEATURE_OBSERVATION = schema_id("state_feature_observation")
FEATURE_CALIBRATION = schema_id("state_feature_calibration")


def bank_reference(value):
    """Read the persisted NPZ reference from the measurement receipt or its legacy projection."""
    return value["bank"] if value.get("schema") == RESPONSE_BANK else value


def feature_mapping(value):
    """Resolve an observation map or the full receipt that contains it."""
    return value["mapping"] if value is not None and value.get("schema") == FEATURE_CALIBRATION else value

