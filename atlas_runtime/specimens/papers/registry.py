"""Queryable registry for the twenty-three paper-reproduction groups and twenty-five claim specs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping, Tuple

REGISTRY_FORMAT = "atlas-paper-reproduction-registry-v1"

_Q = (
    {"id": "positive", "role": "pos", "expected": "recover"},
    {"id": "assumption", "role": "neg_assumption", "expected": "reject"},
    {"id": "placebo", "role": "placebo", "expected": "reject"},
)

# (group_id, paper, claim, callable_methods, capability_reuse, depends_on, cases, claim_splits)
_RAW = (
    (
        "G1.1",
        "Rosenblatt (1958) Perceptron; Minsky & Papert (1969) Perceptrons",
        "Single-layer threshold units converge under Novikoff bound on linearly separable data; parity requires higher-order interactions.",
        ("perceptron",),
        ("specimen_operator", "continuous_language", "minimal_language", "interactions"),
        (),
        ("3-bit OR linear gate", "2-bit XOR at degree 1 with quotient obstruction", "structural decoy zero axis"),
        (
            {
                "claim_id": "G1.1",
                "method": "perceptron",
                "title": "Perceptron convergence & XOR parity obstruction",
                "prerequisites": ["binary separable data for order=1", "boolean truth table for algebraic proof"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G1.2",
        "Hoerl & Kennard (1970) Ridge Regression",
        "Ridge regularization controls parameter-space MSE variance explosion under collinearity while rank-deficient OLS returns named undetermined.",
        ("ridge_family",),
        ("atlas-eig", "atlas-weights", "compute.condition_number"),
        (),
        ("planted cosine full-rank spectrum", "rank-deficient OLS returns undetermined", "zero-signal feature axis"),
        (
            {
                "claim_id": "G1.2",
                "method": "ridge_family",
                "title": "Ridge shrinkage parameter-space variance control",
                "prerequisites": ["finite design matrix X", "nonnegative ridge_lambda"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G2.1",
        "Vapnik & Chervonenkis (1971); Valiant (1984) PAC Learning",
        "Finite VC dimension certifies generalization gap only above PAC sample complexity m(eps, delta, d_vc) and realizability.",
        ("vc_pac",),
        ("atlas-learning", "atlas-uncertainty", "math.methods"),
        ("G1.1",),
        ("realizable interval N >= m(eps,delta)", "undersampled N < m even with zero empirical error", "independent coin labels"),
        (
            {
                "claim_id": "G2.1",
                "method": "vc_pac",
                "title": "VC uniform convergence & PAC realizability gate",
                "prerequisites": ["finite d_vc", "sample_size >= m(eps,delta,d_vc)", "realizable hypothesis class"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G2.2",
        "Geman, Bienenstock & Doursat (1992) Bias/Variance Dilemma",
        "Expected prediction error separates bias^2, variance, and irreducible noise; zero-noise resampling retains nonzero variance and source correlation blocks naive shrinkage.",
        ("bias_variance", "bias_variance_resampling"),
        ("atlas-compute", "ArtifactRef lineage"),
        ("G1.2",),
        ("fixed-design + zero-noise training resampling", "reused identical training source rho=1", "fixed-design zero noise"),
        (
            {
                "claim_id": "G2.2",
                "method": "bias_variance",
                "title": "Analytic equicorrelated + resampling bias/variance decomposition",
                "prerequisites": ["full-rank regularized gram or independent training draws", "source_correlation in [-1,1]"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G3.1",
        "Belkin et al. (2019) Double Descent",
        "Minimum-norm interpolators peak near p=n and undergo a second descent for p>>n, refuting universal monotone U-curve laws.",
        ("double_descent",),
        ("atlas-proposition", "rsi loop", "ridge_family"),
        ("G1.2", "G2.2"),
        ("isotropic + Fourier width sweep", "monotone U-shape law falsified", "orthogonal dead zero parameters"),
        (
            {
                "claim_id": "G3.1",
                "method": "double_descent",
                "title": "Double descent sweep & monotone U-curve refutation",
                "prerequisites": ["sweep covering underparameterized, threshold p~n, overparameterized regimes"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G3.2",
        "Jacot et al. (2018) NTK; Frankle & Carbin (2019) Lottery Ticket",
        "Separated claims: (a) wide small-step networks track fixed NTK ODE at P1 vs feature-learning drift; (b) pruned subnetworks rewound to W0 beat random re-initialization.",
        ("ntk", "lottery_ticket"),
        ("atlas-ntk", "evidence_levels", "weights.structure"),
        ("G3.1",),
        ("wide NTK ODE / ticket rewind W0", "large-lr kernel drift / random reinit", "dead neurons / zero-leak mask"),
        (
            {
                "claim_id": "G3.2a",
                "method": "ntk",
                "title": "Neural Tangent Kernel regime vs feature-learning epistemic gate",
                "prerequisites": ["1/sqrt(m) NTK scaling", "bounded relative kernel drift"],
                "placebo_kind": "V3",
            },
            {
                "claim_id": "G3.2b",
                "method": "lottery_ticket",
                "title": "Lottery Ticket sparse mask rewind vs random re-init",
                "prerequisites": ["matched sparse binary mask", "zero leakage on masked coordinates"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G3.3",
        "Cohen et al. (2021) Gradient Descent at the Edge of Stability",
        "Full-batch nonconvex GD sharpens curvature until lambda_max plateaus near 2/eta while decreasing loss; minibatch or missing Hessian refuses deterministic theorem.",
        ("edge_of_stability",),
        ("continuous_equivalence", "atlas-optimizer"),
        ("G3.2",),
        ("full-batch smooth tanh MLP progressive sharpening", "minibatch SGD or missing Hessian oracle", "constant convex quadratic Hessian"),
        (
            {
                "claim_id": "G3.3",
                "method": "edge_of_stability",
                "title": "Progressive sharpening to 2/eta critical Hessian threshold",
                "prerequisites": ["full-batch deterministic gradient descent", "curvature Hessian oracle available"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G3.4",
        "Vovk et al. (2005); Angelopoulos & Bates (2021) Split Conformal Prediction",
        "Under exchangeability without ties, finite-sample (n+1) split conformal bounds marginal coverage in [1-alpha, 1-alpha+1/(n+1)] over repeated draws while separating validity from utility.",
        ("split_conformal",),
        ("atlas-uncertainty", "atlas-entropy"),
        ("G2.1", "G2.2"),
        ("repeated exchangeable splits coverage", "covariate shift drops coverage below 1-alpha", "uninformative random scores pass validity but fail utility"),
        (
            {
                "claim_id": "G3.4",
                "method": "split_conformal",
                "title": "Distribution-free split conformal coverage & utility separation",
                "prerequisites": ["exchangeable calibration/test split", "no ties for upper bound 1-alpha+1/(n+1)"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G4.1",
        "Elhage et al. (2022) Toy Models of Superposition",
        "Sparse features pack beyond hidden dimension M > m into polytope superposition; dense correlated features encounter irreducible linear interference.",
        ("superposition",),
        ("continuous_language", "minimal_language", "linear_equivalence"),
        ("G1.1",),
        ("sparse 5->2 polytope superposition", "dense correlated orthogonal separation claim rejected", "dead zero-importance feature collapses"),
        (
            {
                "claim_id": "G4.1",
                "method": "superposition",
                "title": "Sparse polytope superposition vs dense interference obstruction",
                "prerequisites": ["feature sparsity S close to 1 for M > m compression"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G4.2",
        "Power et al. (2022) Grokking",
        "Regularized training transitions from early memorization to delayed Fourier/group-equivariant generalization, separating memorizers from rule learners.",
        ("grokking",),
        ("specimen_round", "rsi closed_loop", "behavior_contract"),
        ("G3.1", "G3.3"),
        ("mod-p regularized addition delayed phase transition", "zero weight decay / train-loss-only verdict rejected", "lookup-table memorizer"),
        (
            {
                "claim_id": "G4.2",
                "method": "grokking",
                "title": "Grokking phase transition & DFT/cyclic-equivariance verifier",
                "prerequisites": ["weight decay regularization", "held-out modular arithmetic validation"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G4.3",
        "Olsson et al. (2022) Induction Heads; Meng et al. (2022) ROME",
        "Separated claims: (a) two-hop L0 prev-token -> L1 induction copying vs skip-bigram shortcuts; (b) preconditioned rank-1 ROME edit specificity vs naive C=I drift.",
        ("induction_heads", "rome_edit"),
        ("continuous_equivalence", "worker.intervene", "edit_undo_cache"),
        ("G4.1",),
        ("2-hop induction / preconditioned ROME edit", "skip-bigram shortcut / naive C=I neighbor drift", "dead attention head & zero-delta edit"),
        (
            {
                "claim_id": "G4.3a",
                "method": "induction_heads",
                "title": "Two-hop causal induction circuit vs skip-bigram confounder",
                "prerequisites": ["causal composition from L0 prev-token to L1 induction head"],
                "placebo_kind": "V3",
            },
            {
                "claim_id": "G4.3b",
                "method": "rome_edit",
                "title": "Preconditioned rank-one ROME edit with reversibility & specificity audit",
                "prerequisites": ["invertible background key covariance C", "undo/restore invariance"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G4.4",
        "Dettmers et al. (2022) LLM.int8()",
        "Mixed-precision outlier column separation preserves worst-row precision & argmax stability whereas naive INT8 fails under emergent outlier scales.",
        ("llm_int8",),
        ("atlas-weights", "quant_attribution", "bundle_card"),
        ("G4.3",),
        ("outlier-separated mixed precision matmul", "uniform INT8 argmax/tail collapse rejected", "uniform matrix zero outliers"),
        (
            {
                "claim_id": "G4.4",
                "method": "llm_int8",
                "title": "Outlier mixed-precision matmul & tail/argmax quantization gate",
                "prerequisites": ["worst-row error & argmax flip audit rather than mean MSE alone"],
                "placebo_kind": "V1",
            },
        ),
    ),
    (
        "G5.1",
        "Kaplan et al. (2020); Hoffmann et al. (2022, Chinchilla) Scaling Laws",
        "Chinchilla compute-optimal allocation balances N* and D* under C=6ND above irreducible entropy E, beating over-parameterized regimes.",
        ("scaling_laws",),
        ("paper_laws.atlas", "atlas-formula"),
        ("G4.2",),
        ("compute-optimal frontier beats skewed allocation", "below-floor loss or unmatched compute rejected", "zero-scaling entropy ceiling"),
        (
            {
                "claim_id": "G5.1",
                "method": "scaling_laws",
                "title": "Compute-optimal power-law allocation vs irreducible floor",
                "prerequisites": ["matched FLOP budget C=6ND", "loss >= irreducible floor E"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G5.2",
        "Hu et al. (2021) LoRA: Low-Rank Adaptation of Large Language Models",
        "Rank-r adapter DeltaW=BA recovers updates of intrinsic rank<=r while rank>r hits Eckart-Young residual floor.",
        ("lora_adaptation",),
        ("atlas-eig", "G4.3"),
        ("G4.3",),
        ("rank-2 update recovered with param compression", "full-rank > r violates Eckart-Young floor", "zero-delta B=0 stays exact zero"),
        (
            {
                "claim_id": "G5.2",
                "method": "lora_adaptation",
                "title": "Low-rank BA adaptation vs Eckart-Young rank bottleneck",
                "prerequisites": ["target intrinsic rank <= r"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G5.3",
        "Vaswani et al. (2017) Attention; Dao et al. (2022) FlashAttention",
        "Block-tiled online softmax matches materialized 1/sqrt(d_k) attention exactly while preventing dot-product entropy collapse.",
        ("flash_attention",),
        ("attention.atlas", "continuous_equivalence"),
        ("G4.3",),
        ("tiled online softmax equals materialized scaled output", "unscaled d_k collapse or broken rescale rejected", "causal future token zero leakage"),
        (
            {
                "claim_id": "G5.3",
                "method": "flash_attention",
                "title": "Scaled dot-product temperature & FlashAttention online tiling equivalence",
                "prerequisites": ["1/sqrt(d_k) scaling", "exact e^(m_old - m_new) online rescale"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G5.4",
        "Bartlett et al. (2017); Miyato et al. (2018) Spectral Lipschitz & Affine Envelopes",
        "Compositional spectral norms and F1 affine interval bounds bound perturbation shifts on continuous MLPs, failing on discontinuities.",
        ("lipschitz_margin",),
        ("specimens/envelope", "continuous/affine", "extremal_extension.atlas"),
        ("G3.2",),
        ("affine F1 envelope bounds worst perturbation below spectral product", "discontinuous step boundary rejected", "nullspace delta exact zero shift"),
        (
            {
                "claim_id": "G5.4",
                "method": "lipschitz_margin",
                "title": "Spectral Lipschitz bounds tightened by F1 affine intervals",
                "prerequisites": ["continuous activations with bounded slope"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G5.5",
        "Papyan, Han & Donoho (2020) Neural Collapse; Fang et al. (2021) Minority Collapse",
        "Balanced TPT collapses features to Simplex ETF class means with self-dual classifier (NC1-NC4), whereas minority imbalance breaks ETF symmetry.",
        ("neural_collapse",),
        ("atlas-eig", "superposition"),
        ("G4.1",),
        ("balanced Simplex ETF satisfies NC1-NC4", "minority collapse breaks ETF symmetry rejected", "dead padded dims invariant"),
        (
            {
                "claim_id": "G5.5",
                "method": "neural_collapse",
                "title": "Simplex ETF NC1-NC4 geometry vs minority collapse",
                "prerequisites": ["balanced class presence without collapsed minority cosines"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G5.6",
        "Dwork et al. (2006); Abadi et al. (2016) DP-SGD Moments Accountant",
        "Per-sample gradient clipping bounds individual sensitivity <= C and tightens (eps, delta)-DP composition via subsampled RDP.",
        ("dp_sgd",),
        ("dp.atlas", "paper_laws.atlas"),
        ("G2.1",),
        ("per-sample clipped subsampled RDP beats linear bound", "unclipped batch or delta=0 rejected", "zero canary delta exact zero"),
        (
            {
                "claim_id": "G5.6",
                "method": "dp_sgd",
                "title": "Per-sample clipping sensitivity & RDP moments privacy accounting",
                "prerequisites": ["per-sample L2 clip <= C", "delta strictly in (0, 1)"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G6.1",
        "Cunningham et al. (2023); Bricken et al. (2023) Sparse Autoencoders & Monosemanticity",
        "Overcomplete L1 sparse dictionary coding recovers monosemantic features above the Welch coherence floor while dense or undercomplete bottlenecks collapse into polysemantic superposition.",
        ("sae_recovery",),
        ("paper_laws.atlas", "superposition", "interactions"),
        ("G4.1",),
        ("overcomplete L1 ISTA dictionary recovery", "undercomplete or unpenalized dense collapse rejected", "dead inactive atom exact zero attribution"),
        (
            {
                "claim_id": "G6.1",
                "method": "sae_recovery",
                "title": "Overcomplete L1 SAE monosemantic dictionary recovery vs Welch coherence bound",
                "prerequisites": ["overcomplete dictionary dict_size > dim", "nonzero L1 sparsity penalty"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G6.2",
        "Ba et al. (2016) LayerNorm; Zhang & Sennrich (2019) RMSNorm",
        "RMSNorm and LayerNorm enforce exact positive-scale ray invariance and bounded deep residual signal propagation while non-positive scaling or unnormalized amplification fails.",
        ("rmsnorm_invariance",),
        ("continuous/affine", "continuous/exact_graph"),
        ("G5.4",),
        ("positive-scale ray invariance and bounded deep propagation", "negative scale or unnormalized blowup rejected", "radial scaling ray shift exact zero"),
        (
            {
                "claim_id": "G6.2",
                "method": "rmsnorm_invariance",
                "title": "RMSNorm/LayerNorm positive-scale ray invariance & deep norm stability",
                "prerequisites": ["strictly positive scale alpha > 0", "nonnegative epsilon"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G6.3",
        "Gupta et al. (2018) Shampoo; Jordan et al. (2024) Muon Orthogonalized Updates",
        "Newton-Schulz polar orthogonalized gradient updates equalize singular-direction convergence on ill-conditioned matrix objectives where unpreconditioned GD stalls.",
        ("muon_orthogonal",),
        ("paper_laws.atlas", "atlas-eig"),
        ("G1.2", "G3.3"),
        ("Newton-Schulz polar update converges under kappa=45", "vanilla GD stalls along small singular modes", "zero-gradient orthogonal column exact zero update"),
        (
            {
                "claim_id": "G6.3",
                "method": "muon_orthogonal",
                "title": "Muon Newton-Schulz polar orthogonalization vs ill-conditioned GD stall",
                "prerequisites": ["matrix parameter objective", "polar Newton-Schulz orthogonalization"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G6.4",
        "Rafailov et al. (2023) Direct Preference Optimization (DPO)",
        "DPO reparameterizes the KL-constrained reward in closed form via Bradley-Terry log-ratios, recovering chosen-over-rejected margins without a separate reward model.",
        ("dpo_alignment",),
        ("paper_laws.atlas", "atlas-entropy"),
        ("G5.1",),
        ("closed-form Bradley-Terry DPO preference margin recovery", "non-positive beta or missing pi_ref rejected", "tied zero-preference pair exact zero margin"),
        (
            {
                "claim_id": "G6.4",
                "method": "dpo_alignment",
                "title": "DPO closed-form Bradley-Terry reward margin & KL reference anchoring",
                "prerequisites": ["strictly positive temperature beta > 0", "anchored reference policy pi_ref"],
                "placebo_kind": "V3",
            },
        ),
    ),
    (
        "G6.5",
        "Belrose et al. (2023) LEACE: Least-Squares Concept Erasure",
        "Covariance-whitened oblique LEACE projection erases all linear concept predictability with minimal Mahalanobis distortion whereas unwhitened probe-orthogonal projection leaks.",
        ("leace_erasure",),
        ("atlas-eig", "G4.3"),
        ("G4.1", "G4.3"),
        ("LEACE exact zero post-erasure covariance and R2=0", "unwhitened probe-orthogonal projection leaks correlated concept", "uncorrelated nuisance coordinate exact zero distortion"),
        (
            {
                "claim_id": "G6.5",
                "method": "leace_erasure",
                "title": "LEACE whitened oblique concept erasure vs unwhitened probe projection leakage",
                "prerequisites": ["non-degenerate representation covariance Sigma_HH", "covariance whitening W = Sigma_HH^{-1/2}"],
                "placebo_kind": "V3",
            },
        ),
    ),
)


# The class of evidence each paper claim verdict rests on, and the catalogued Lean
# obligation whose decision covers the claim axis (None when the axis has no such
# obligation). theorem marks an assertion that is a closed-form identity, inequality
# or optimum; empirical marks a finite-sample reading (curve shape, accuracy,
# similarity). Every claim id in _RAW carries exactly one entry here.
CLAIM_EVIDENCE: Dict[str, Dict[str, Any]] = {
    "G1.1": {"evidence_class": "theorem", "lean_declaration": None},
    "G1.2": {"evidence_class": "theorem", "lean_declaration": None},
    "G2.1": {"evidence_class": "theorem", "lean_declaration": None},
    "G2.2": {"evidence_class": "theorem", "lean_declaration": None},
    "G3.1": {"evidence_class": "empirical", "lean_declaration": None},
    "G3.2a": {"evidence_class": "empirical", "lean_declaration": None},
    "G3.2b": {"evidence_class": "empirical", "lean_declaration": None},
    "G3.3": {"evidence_class": "empirical", "lean_declaration": None},
    "G3.4": {"evidence_class": "theorem", "lean_declaration": None},
    "G4.1": {"evidence_class": "empirical", "lean_declaration": "Atlas.Specimen.Obligation.g41ResolutionBounded"},
    "G4.2": {"evidence_class": "empirical", "lean_declaration": None},
    "G4.3a": {"evidence_class": "empirical", "lean_declaration": None},
    "G4.3b": {"evidence_class": "theorem", "lean_declaration": None},
    "G4.4": {"evidence_class": "theorem", "lean_declaration": "Atlas.Specimen.Obligation.g44ExactZeroCount"},
    "G5.1": {"evidence_class": "theorem", "lean_declaration": None},
    "G5.2": {"evidence_class": "theorem", "lean_declaration": None},
    "G5.3": {"evidence_class": "theorem", "lean_declaration": None},
    "G5.4": {"evidence_class": "theorem", "lean_declaration": None},
    "G5.5": {"evidence_class": "empirical", "lean_declaration": None},
    "G5.6": {"evidence_class": "theorem", "lean_declaration": None},
    "G6.1": {"evidence_class": "empirical", "lean_declaration": None},
    "G6.2": {"evidence_class": "theorem", "lean_declaration": None},
    "G6.3": {"evidence_class": "empirical", "lean_declaration": None},
    "G6.4": {"evidence_class": "theorem", "lean_declaration": None},
    "G6.5": {"evidence_class": "theorem", "lean_declaration": "Atlas.Specimen.Obligation.g65ResolutionBounded"},
}

EVIDENCE_CLASSES = frozenset(("theorem", "empirical"))


def claim_evidence(claim_id: str) -> Dict[str, Any]:
    """Return the declared evidence class and Lean binding of one claim id."""
    try:
        return dict(CLAIM_EVIDENCE[claim_id])
    except KeyError:
        raise KeyError("no declared evidence class for paper claim %r" % (claim_id,))


def _declared(claim_id: str) -> Dict[str, Any]:
    declared = claim_evidence(claim_id)
    if declared["evidence_class"] not in EVIDENCE_CLASSES:
        raise ValueError("claim %r declares unknown evidence class %r"
                         % (claim_id, declared["evidence_class"]))
    return declared


def _build_group(row: tuple) -> Dict[str, Any]:
    code, paper, claim, callables, reuse, deps, cases, splits = row
    return {
        "group_id": code,
        "paper": paper,
        "claim": claim,
        "method": callables[0],
        "depends_on": list(deps),
        "capability_reuse": list(reuse),
        "pending_methods": [],
        "callable_methods": list(callables),
        "claims": [dict(spec, **_declared(spec["claim_id"])) for spec in splits],
        "gauntlet": [dict(item, purpose=purpose) for item, purpose in zip(_Q, cases)],
        "evidence_receipt": {
            "format": "atlas-paper-benchmark-score-v1",
            "required": [
                "recovery",
                "rejection",
                "false_positive",
                "cross_task_reuse",
                "ArtifactRef",
            ],
            "source": "independent_analytic_truth",
        },
        "independent_task_reuse": {
            "inputs": ["model", "data", "task", "conditions", "budget"],
            "outputs": ["reading", "reference", "uncertainty", "provenance"],
            "replay_key": code,
        },
    }


PAPER_REPRODUCTION_REGISTRY: Tuple[Dict[str, Any], ...] = tuple(map(_build_group, _RAW))


def registry() -> Tuple[Dict[str, Any], ...]:
    return tuple(deepcopy(entry) for entry in PAPER_REPRODUCTION_REGISTRY)


def claim_specs() -> Tuple[Dict[str, Any], ...]:
    """Return all separated claim specifications with parent group metadata."""
    out: List[Dict[str, Any]] = []
    for entry in PAPER_REPRODUCTION_REGISTRY:
        for spec in entry["claims"]:
            out.append(
                {
                    **deepcopy(spec),
                    "group_id": entry["group_id"],
                    "paper": entry["paper"],
                    "depends_on": list(entry["depends_on"]),
                    "capability_reuse": list(entry["capability_reuse"]),
                }
            )
    return tuple(out)


def get_group(group_id: str) -> Dict[str, Any]:
    for entry in PAPER_REPRODUCTION_REGISTRY:
        if entry["group_id"] == group_id:
            return deepcopy(entry)
    raise KeyError(f"unknown paper reproduction group: {group_id}")


def get_claim(claim_id: str) -> Dict[str, Any]:
    for spec in claim_specs():
        if spec["claim_id"] == claim_id:
            return spec
    raise KeyError(f"unknown paper claim id: {claim_id}")


def query_groups(
    *, paper: str | None = None, claim: str | None = None, method: str | None = None, tag: str | None = None
) -> Tuple[Dict[str, Any], ...]:
    def matches(entry: Mapping[str, Any]) -> bool:
        return (
            (paper is None or paper.lower() in entry["paper"].lower())
            and (claim is None or claim.lower() in entry["claim"].lower())
            and (method is None or method in entry["callable_methods"])
            and (tag is None or tag in entry["capability_reuse"] or tag in entry["pending_methods"])
        )

    return tuple(deepcopy(entry) for entry in PAPER_REPRODUCTION_REGISTRY if matches(entry))


def groups_for_worker() -> List[Dict[str, Any]]:
    return list(registry())


def paper_registry() -> Dict[str, Any]:
    claims = list(claim_specs())
    return {
        "format": REGISTRY_FORMAT,
        "count": len(PAPER_REPRODUCTION_REGISTRY),
        "claim_count": len(claims),
        "groups": groups_for_worker(),
        "claims": claims,
    }


def as_payload() -> Dict[str, Any]:
    return paper_registry()


__all__ = [
    "CLAIM_EVIDENCE",
    "EVIDENCE_CLASSES",
    "PAPER_REPRODUCTION_REGISTRY",
    "REGISTRY_FORMAT",
    "as_payload",
    "claim_evidence",
    "claim_specs",
    "get_claim",
    "get_group",
    "groups_for_worker",
    "paper_registry",
    "query_groups",
    "registry",
]
