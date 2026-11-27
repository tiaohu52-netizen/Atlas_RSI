"""Reset-table experiment protocol validation on known-truth controls."""
import os
from pathlib import Path

import pytest

_WORK = Path(os.environ["ATLAS_WORK"]) if os.environ.get("ATLAS_WORK") else None
ARTIFACT = (_WORK / "graded-architectures-20261125/models/graded.artifact") if _WORK else Path("")
pytestmark = pytest.mark.skipif(not (_WORK and ARTIFACT.is_file()), reason="external graded artifact not supplied via ATLAS_WORK")

KNOBS = [0.33, 0.14, 0.45, 0.4]
SEQUENCES = [[3, 11, 5, 29], [0, 1, 2, 3], [7, 7, 7, 7]]


def test_state_determined_control_bitwise_reproducible():
    """Positive control: the deterministic specimen replays identical sequences bit-exactly —
    state dependence is real but reproducible, which is exactly what distinguishes it from noise."""
    from examples.study_reset_distinguisher import fresh_clone, repetition_test
    result = repetition_test(lambda: fresh_clone(), SEQUENCES, KNOBS)
    assert result["bitwise_identical"] is True
    assert result["first_divergence_step"] is None


def test_noise_control_diverges_and_localizes():
    """Noise control: injected randomness breaks bitwise reproducibility, and the
    first-divergence step localizes where stochasticity entered — the protocol reads
    the injection site back out of the trajectory."""
    from examples.study_reset_distinguisher import fresh_clone, repetition_test
    # noise injected at step 1 (the second sequence) — but each fresh clone resets its own
    # step counter, and noise uses a FIXED seed per step: same noise each repetition!
    # That would be input-determined noise (reproducible). True stochastic noise must differ
    # per repetition: use varying seeds.
    import torch
    from examples.probe_region_decomposition import torch_clone as base_clone
    import torch as _t

    counter = [0]

    def factory():
        rep = counter[0]
        counter[0] += 1
        module = _t.jit.load(str(ARTIFACT)).eval()
        inner = base_clone(module, with_logits=True)

        def noisy(tokens, knobs, _step=[0]):
            decisions, logits = inner(tokens, knobs)
            if _step[0] == 1:
                gen = _t.Generator().manual_seed(1000 + rep)  # different noise per repetition
                logits = logits + _t.randn(logits.shape, generator=gen, dtype=_t.float64) * 1e-3
            _step[0] += 1
            return decisions, logits
        return noisy

    result = repetition_test(factory, SEQUENCES, KNOBS)
    assert result["bitwise_identical"] is False
    assert result["first_divergence_step"] == 1  # injection site localized exactly


def test_input_determined_noise_is_not_randomness():
    """Critical discrimination: noise with a fixed per-step seed is reproducible — the protocol
    correctly classifies it as state-determined, because it IS input-determined. This is the
    discrimination the literature usually fails to make: reproducible pseudo-randomness is
    state, not noise."""
    from examples.study_reset_distinguisher import fresh_clone, repetition_test
    result = repetition_test(lambda: fresh_clone(noise_step=1, seed=42), SEQUENCES, KNOBS)
    assert result["bitwise_identical"] is True  # fixed-seed noise reproduces — correctly NOT noise
