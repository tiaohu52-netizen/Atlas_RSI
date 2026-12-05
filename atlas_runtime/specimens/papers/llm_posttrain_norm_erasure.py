"""Post-training, normalization, preconditioning, and concept-erasure papers (G6.1–G6.5).

- G6.1: Cunningham et al. (2023) & Bricken et al. (2023) Sparse Autoencoders (SAE)
  & Monosemantic Feature Recovery (with Welch coherence bound alignment).
- G6.2: Ba et al. (2016) LayerNorm & Zhang & Sennrich (2019) RMSNorm positive-scale
  ray invariance and signal propagation stability.
- G6.3: Gupta et al. (2018) Shampoo & Jordan et al. (2024) Muon Newton-Schulz polar
  orthogonalized matrix gradient updates on ill-conditioned objectives.
- G6.4: Rafailov et al. (2023) Direct Preference Optimization (DPO) closed-form
  Bradley-Terry implicit reward margin & KL reference anchoring.
- G6.5: Belrose et al. (2023) LEACE (Least-Squares Concept Erasure) closed-form
  covariance-whitened oblique projection vs naive orthogonal probe erasure.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from atlas_runtime.specimens.papers._linalg import dot, finite, gram, matmul, matvec, solve_linear, sym_eig_jacobi, transpose, validate_matrix, validate_vector
from atlas_runtime.specimens.papers.spec import score_claim_triplet

from atlas_runtime import posttrain_norm_erasure_formats as _posttrain_norm_erasure_formats
from atlas_runtime import posttrain_norm_erasure_sae as _posttrain_norm_erasure_sae
from atlas_runtime import posttrain_norm_erasure_rmsnorm as _posttrain_norm_erasure_rmsnorm
from atlas_runtime import posttrain_norm_erasure_muon as _posttrain_norm_erasure_muon
from atlas_runtime import posttrain_norm_erasure_dpo as _posttrain_norm_erasure_dpo
from atlas_runtime import posttrain_norm_erasure_leace as _posttrain_norm_erasure_leace

FORMAT_SAE = _posttrain_norm_erasure_formats.FORMAT_SAE
FORMAT_RMSNORM = _posttrain_norm_erasure_formats.FORMAT_RMSNORM
FORMAT_MUON = _posttrain_norm_erasure_formats.FORMAT_MUON
FORMAT_DPO = _posttrain_norm_erasure_formats.FORMAT_DPO
FORMAT_LEACE = _posttrain_norm_erasure_formats.FORMAT_LEACE
welch_coherence_bound = _posttrain_norm_erasure_sae.welch_coherence_bound
_normalize_columns = _posttrain_norm_erasure_sae._normalize_columns
_mutual_coherence = _posttrain_norm_erasure_sae._mutual_coherence
_ista_nonneg_batch = _posttrain_norm_erasure_sae._ista_nonneg_batch
sae_recovery = _posttrain_norm_erasure_sae.sae_recovery
_incoherent_dictionary = _posttrain_norm_erasure_sae._incoherent_dictionary
run_g6_1_triplet = _posttrain_norm_erasure_sae.run_g6_1_triplet
_rmsnorm = _posttrain_norm_erasure_rmsnorm._rmsnorm
_layernorm = _posttrain_norm_erasure_rmsnorm._layernorm
rmsnorm_invariance = _posttrain_norm_erasure_rmsnorm.rmsnorm_invariance
run_g6_2_triplet = _posttrain_norm_erasure_rmsnorm.run_g6_2_triplet
_newton_schulz_polar = _posttrain_norm_erasure_muon._newton_schulz_polar
muon_orthogonal = _posttrain_norm_erasure_muon.muon_orthogonal
run_g6_3_triplet = _posttrain_norm_erasure_muon.run_g6_3_triplet
_sigmoid = _posttrain_norm_erasure_dpo._sigmoid
dpo_alignment = _posttrain_norm_erasure_dpo.dpo_alignment
run_g6_4_triplet = _posttrain_norm_erasure_dpo.run_g6_4_triplet
_center_columns = _posttrain_norm_erasure_leace._center_columns
_linear_probe_r2 = _posttrain_norm_erasure_leace._linear_probe_r2
leace_erasure = _posttrain_norm_erasure_leace.leace_erasure
_correlated_concept_dataset = _posttrain_norm_erasure_leace._correlated_concept_dataset
run_g6_5_triplet = _posttrain_norm_erasure_leace.run_g6_5_triplet

__all__ = [
    "FORMAT_DPO",
    "FORMAT_LEACE",
    "FORMAT_MUON",
    "FORMAT_RMSNORM",
    "FORMAT_SAE",
    "dpo_alignment",
    "leace_erasure",
    "muon_orthogonal",
    "rmsnorm_invariance",
    "run_g6_1_triplet",
    "run_g6_2_triplet",
    "run_g6_3_triplet",
    "run_g6_4_triplet",
    "run_g6_5_triplet",
    "sae_recovery",
    "welch_coherence_bound",
]
