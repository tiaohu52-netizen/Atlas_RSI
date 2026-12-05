"""旧下划线名的门面：worker_inputs / worker_protocol / worker_receipts 里同一份实现的别名，不是第二套代码。"""

from __future__ import annotations
from worker_inputs import arm_label, batch_sample_identity, cut_ids, event_status, finite_number, int_ids, intervention_arms, layer_index, load_measure_plan, measure_qty_meta, measure_rows_from_ids, optional_int, read_intervene_request_keys, reject_unsupported_primitives
from worker_protocol import MAX_ROW_ERRORS, OP_MODULE_PREFIX, adapt_stream_row, bundle_to_protocol, digest_json, emit, encode_value, error_line, load_op_module, now, operation_index, plain_bundle, schema_id, worker_ops, wire_value, worker_protocol_version
from worker_receipts import ExecutionCost, ir_reference, ir_root, sha256_of_file, with_done_status

# --------------------------------------------------------------------------- 兼容别名
# 旧测试与外部脚本用下划线名调用 worker 内部的适配函数。拆分（PY-10）之后实现搬到
# worker_inputs / worker_protocol / worker_receipts，这里只保留**同一份实现**的别名，
# 不是第二套代码：改实现只需要改那三个模块。
_batch_sample_identity = batch_sample_identity

_arm_label = arm_label

_bundle_to_protocol = bundle_to_protocol

_cut_ids = cut_ids

_encode_value = encode_value

_event_status = event_status

_finite_number = finite_number

_int_ids = int_ids

_intervention_arms = intervention_arms

_ir_reference = ir_reference

_layer_index = layer_index

_load_measure_plan = load_measure_plan

_measure_qty_meta = measure_qty_meta

_measure_rows_from_ids = measure_rows_from_ids

_now = now

_operation_index = operation_index

_optional_int = optional_int

_plain_bundle = plain_bundle

_reject_unsupported_primitives = reject_unsupported_primitives

_read_intervene_request_keys = read_intervene_request_keys

_sha256_of_file = sha256_of_file

_ir_root = ir_root

_execution_cost = ExecutionCost
