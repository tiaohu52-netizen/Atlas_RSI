"""First-class executable fictional models, symbolic operators, and epistemic certification.

Organizes F1/F2/F3 functional roles, P0-P4 precision strata (``evidence_levels``),
V1/V2/V3 dummy-variable hierarchies, exact multilinear & parametric-polynomial operators
(``operators``, ``polynomial``, ``polynomial_operators``, ``operator_contract``, ``oracle``,
``bridge``), Gröbner quotient measurement languages & subset-minimality (``continuous_language``,
``minimal_language``), rational equivalence & extensions (``linear_model``, ``monomial_lift``,
``pwl_island``), structural provenance/revision/idempotency/interactions, continuation event
compilers (``counting_events``, ``nested_events``, ``tokenizer_mapping``, ``continuation_porting``),
and active learning/calibration modules (``active``, ``rsi_calibration``, ``intervention_controls``).

Submodules are imported lazily by callers so pure-symbolic components remain usable without
optional tensor/model packages installed.
"""
