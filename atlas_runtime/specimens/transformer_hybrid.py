"""Unified end-to-end Micro Transformer hybrid specimen (continuous weights x discrete loop).

Brings the full minimal autoregressive LLM loop under one transparent Atlas specimen:
- Token embedding -> Pre-RMSNorm -> Causal Multi-Head Attention with RoPE & KV cache
- SwiGLU MLP or Top-k Vector MoE Router with explicit capacity overflow tracking
- Hybrid discrete x continuous perturbation certification (exact margin-to-flip gap)
- Same-specimen 4-stage lifecycle evolution (pretrain -> SFT -> DPO-style align -> INT8 deploy)
- Zipf power-law vs uniform token-distribution surface probes
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from atlas_runtime import transformer_hybrid_formats as _transformer_hybrid_formats
from atlas_runtime import transformer_hybrid_numeric as _transformer_hybrid_numeric
from atlas_runtime import transformer_hybrid_model as _transformer_hybrid_model
from atlas_runtime import transformer_hybrid_certify as _transformer_hybrid_certify
from atlas_runtime import transformer_hybrid_studies as _transformer_hybrid_studies

FORMAT_SPECIMEN_TRANSFORMER = _transformer_hybrid_formats.FORMAT_SPECIMEN_TRANSFORMER
FORMAT_ROLLOUT = _transformer_hybrid_formats.FORMAT_ROLLOUT
FORMAT_HYBRID_CERT = _transformer_hybrid_formats.FORMAT_HYBRID_CERT
FORMAT_MOE_ROUTE = _transformer_hybrid_formats.FORMAT_MOE_ROUTE
FORMAT_LIFECYCLE = _transformer_hybrid_formats.FORMAT_LIFECYCLE
FORMAT_ZIPF_PROBE = _transformer_hybrid_formats.FORMAT_ZIPF_PROBE
_dot = _transformer_hybrid_numeric._dot
_vec_add = _transformer_hybrid_numeric._vec_add
_vec_sub = _transformer_hybrid_numeric._vec_sub
_matvec = _transformer_hybrid_numeric._matvec
_l2_norm = _transformer_hybrid_numeric._l2_norm
_fro_norm = _transformer_hybrid_numeric._fro_norm
_softmax = _transformer_hybrid_numeric._softmax
_silu = _transformer_hybrid_numeric._silu
_rmsnorm = _transformer_hybrid_numeric._rmsnorm
_apply_rope = _transformer_hybrid_numeric._apply_rope
_spectral_bound = _transformer_hybrid_numeric._spectral_bound
_rand_mat = _transformer_hybrid_numeric._rand_mat
MicroTransformerConfig = _transformer_hybrid_model.MicroTransformerConfig
MicroTransformerBlock = _transformer_hybrid_model.MicroTransformerBlock
MicroTransformerSpecimen = _transformer_hybrid_model.MicroTransformerSpecimen
_logit_gap = _transformer_hybrid_certify._logit_gap
rollout = _transformer_hybrid_certify.rollout
_block_sensitivity_factor = _transformer_hybrid_certify._block_sensitivity_factor
certify_hybrid_margin = _transformer_hybrid_certify.certify_hybrid_margin
moe_route_audit = _transformer_hybrid_certify.moe_route_audit
_nll = _transformer_hybrid_studies._nll
_mean_panel_nll = _transformer_hybrid_studies._mean_panel_nll
lifecycle_study = _transformer_hybrid_studies.lifecycle_study
zipf_surface_probe = _transformer_hybrid_studies.zipf_surface_probe
four_axis_response_study = _transformer_hybrid_studies.four_axis_response_study

__all__ = [
    "FORMAT_HYBRID_CERT",
    "FORMAT_LIFECYCLE",
    "FORMAT_MOE_ROUTE",
    "FORMAT_ROLLOUT",
    "FORMAT_SPECIMEN_TRANSFORMER",
    "FORMAT_ZIPF_PROBE",
    "MicroTransformerBlock",
    "MicroTransformerConfig",
    "MicroTransformerSpecimen",
    "certify_hybrid_margin",
    "four_axis_response_study",
    "lifecycle_study",
    "moe_route_audit",
    "rollout",
    "zipf_surface_probe",
]
