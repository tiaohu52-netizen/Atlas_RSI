"""Transfer-study values tied to their producing measurements and coordinate checks."""

from atlas_runtime.contract.generated import schema_id

FIT_READINGS = schema_id("transfer_fit_readings")
DIRECTION = schema_id("transfer_direction")
ABLATIONS = schema_id("transfer_gradient_ablations")
CALIBRATION_FIT = schema_id("transfer_calibration_fit")
CALIBRATION = schema_id("transfer_calibration")
EVALUATION = schema_id("transfer_evaluation")
READOUT_SOURCE = schema_id("transport_readout_source")
READOUT_TARGET = schema_id("transport_readout_target")
READOUT_ROLES = schema_id("transport_readout_roles")
READOUT_REPLAY = schema_id("transport_readout_replay")
