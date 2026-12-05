"""Exact symbolic capture of the graded fictional architecture's continuous interior.

Direction D step 1 (docs/EXACT_CONTINUOUS_EQUIVALENCE.md section 7): the fictional model as an exact
computation graph. The representation is a hash-consed straight-line DAG — nodes are exact rational
constants, knob symbols, and arithmetic/transcendental operations — rather than an expanded expression
tree, so size grows linearly in operation count and evaluation is memoized traversal. This is the
honest exact object: expanded closed forms would be exponentially large, while the DAG is the
computation itself.

Execution is dual — every quantity pairs an mpf numeric shadow with its DAG node. Branch points (hat
clamping, argmax routing) are decided by the shadow, and the DAG records the path actually taken, so
the capture is exact within the region containing the shadow point. Callers choose which knobs carry
symbols. Acceptance: DAG evaluation at exact rational points reproduces the mpf reference forward —
by construction the operation sequence is identical, so agreement must be exact at equal precision;
any gap exposes a structural capture bug, not noise.

Weights convert through float.as_integer_ratio into exact rationals; no approximation enters anywhere.
softmax peak shifting is omitted as mathematically neutral. Richardson's barrier applies to deciding
expression equality; nothing here decides — the graph is the construction.
"""

import sys
from fractions import Fraction
from pathlib import Path
import torch
from mpmath import mp, mpf, exp as mp_exp, erf as mp_erf, sqrt as mp_sqrt
from atlas_runtime.specimens.continuous.panopticon_reference import LAYERNORM_EPS

from atlas_runtime import exact_graph_core as _exact_graph_core
from atlas_runtime import exact_graph_capture as _exact_graph_capture
from atlas_runtime import exact_graph_intervals as _exact_graph_intervals
from atlas_runtime import exact_graph_certification as _exact_graph_certification
from atlas_runtime import exact_graph_sensitivity as _exact_graph_sensitivity
from atlas_runtime import exact_graph_roots as _exact_graph_roots
from atlas_runtime import exact_graph_module_capture as _exact_graph_module_capture

Dag = _exact_graph_core.Dag
Dual = _exact_graph_core.Dual
exact_fraction = _exact_graph_core.exact_fraction
Capture = _exact_graph_core.Capture
_matvec = _exact_graph_capture._matvec
_add = _exact_graph_capture._add
_sum = _exact_graph_capture._sum
_softmax = _exact_graph_capture._softmax
_sigmoid = _exact_graph_capture._sigmoid
_gelu = _exact_graph_capture._gelu
_layernorm = _exact_graph_capture._layernorm
_block = _exact_graph_capture._block
_state = _exact_graph_capture._state
forward = _exact_graph_capture.forward
iv_erf = _exact_graph_intervals.iv_erf
evaluate_iv = _exact_graph_intervals.evaluate_iv
capture_symbolic = _exact_graph_intervals.capture_symbolic
evaluate_box_conditions = _exact_graph_certification.evaluate_box_conditions
certify_box = _exact_graph_certification.certify_box
certify_region_adaptive = _exact_graph_certification.certify_region_adaptive
evaluate_box_conditions_affine = _exact_graph_certification.evaluate_box_conditions_affine
dag_jacobian = _exact_graph_sensitivity.dag_jacobian
dag_all_jacobians = _exact_graph_sensitivity.dag_all_jacobians
region_certificate_narrative = _exact_graph_sensitivity.region_certificate_narrative
certified_sensitivity = _exact_graph_sensitivity.certified_sensitivity
certified_sensitivity_matrix = _exact_graph_sensitivity.certified_sensitivity_matrix
sensitivity_panorama = _exact_graph_sensitivity.sensitivity_panorama
float_pattern_at = _exact_graph_certification.float_pattern_at
shadow_pattern = _exact_graph_certification.shadow_pattern
certify_region_adaptive_fast = _exact_graph_certification.certify_region_adaptive_fast
_WORKER = _exact_graph_certification._WORKER
_cert_worker_init = _exact_graph_certification._cert_worker_init
_corner_patterns = _exact_graph_certification._corner_patterns
_cert_worker_eval = _exact_graph_certification._cert_worker_eval
certify_region_parallel = _exact_graph_certification.certify_region_parallel
dag_support = _exact_graph_roots.dag_support
margin_support_analysis = _exact_graph_roots.margin_support_analysis
isolate_plane_root = _exact_graph_roots.isolate_plane_root
evaluate_float = _exact_graph_roots.evaluate_float
isolate_plane_root_hybrid = _exact_graph_roots.isolate_plane_root_hybrid
_tensor_dual = _exact_graph_module_capture._tensor_dual
_shape = _exact_graph_module_capture._shape
_rows = _exact_graph_module_capture._rows
_elementwise = _exact_graph_module_capture._elementwise
_sum_terms = _exact_graph_module_capture._sum_terms
_linear = _exact_graph_module_capture._linear
_columns = _exact_graph_module_capture._columns
_mean = _exact_graph_module_capture._mean
_sum_all = _exact_graph_module_capture._sum_all
_exp_dual = _exact_graph_module_capture._exp_dual
_sqrt_dual = _exact_graph_module_capture._sqrt_dual
_erf_dual = _exact_graph_module_capture._erf_dual
_module_softmax = _exact_graph_module_capture._module_softmax
_module_relu = _exact_graph_module_capture._module_relu
_module_tanh = _exact_graph_module_capture._module_tanh
_module_sigmoid = _exact_graph_module_capture._module_sigmoid
_module_gelu = _exact_graph_module_capture._module_gelu
_attribute = _exact_graph_module_capture._attribute
_constant = _exact_graph_module_capture._constant
_interpret = _exact_graph_module_capture._interpret
capture_module = _exact_graph_module_capture.capture_module
_capture_bindings = _exact_graph_certification._capture_bindings
evaluate_conditions_affine = _exact_graph_certification.evaluate_conditions_affine
certify_conditions_box = _exact_graph_certification.certify_conditions_box
captured_sensitivity = _exact_graph_sensitivity.captured_sensitivity
dag_constant_value = _exact_graph_core.dag_constant_value
