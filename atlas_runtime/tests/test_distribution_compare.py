import numpy as np
import pytest

from atlas_runtime.specimens.distribution_compare import compare_distributions
from atlas_runtime.specimens.evidence_levels import LevelConfusion, convict


def base():
    return np.linspace(-1.0, 1.0, 80).reshape(4, 20)


def test_identical_repetitions_are_reproducible_and_p4_proposes():
    report = compare_distributions([base(), base().copy(), base().copy()])
    assert report["verdict"] == "reproducible"
    assert report["bitwise_identical"] is True
    assert report["evidence_level"] == "P4"
    assert report["proposal"]["status"] == "proposal"
    assert len(report["per_step"]) == 4
    with pytest.raises(LevelConfusion):
        convict(report["evidence"], "P1", "distribution comparison")


def test_fixed_seed_pseudo_randomness_repeats_bitwise():
    rng = np.random.default_rng(41)
    sample = rng.normal(size=(3, 32))
    report = compare_distributions([sample, sample, sample])
    assert report["verdict"] == "reproducible"


def test_float_roundoff_is_separated_from_sampling_spread():
    reference = base()
    jittered = [reference, reference + 1e-12, reference - 1e-12]
    report = compare_distributions(jittered, tolerance=1e-9)
    assert report["verdict"] == "numerical_spread"


def test_shifted_sampling_is_stochastic():
    rng = np.random.default_rng(7)
    repetitions = [rng.normal(0.0, 1.0, size=(3, 200)),
                   rng.normal(0.5, 1.0, size=(3, 200)),
                   rng.normal(0.9, 1.0, size=(3, 200))]
    report = compare_distributions(repetitions, alpha=0.01)
    assert report["verdict"] == "stochastic_spread"
    assert report["corrected_pvalue"] <= 0.01


def test_same_mean_different_variance_is_stochastic():
    rng = np.random.default_rng(19)
    repetitions = [rng.normal(0.0, 0.2, size=(2, 200)),
                   rng.normal(0.0, 3.0, size=(2, 200)),
                   rng.normal(0.0, 5.0, size=(2, 200))]
    report = compare_distributions(repetitions, alpha=0.01)
    assert report["verdict"] == "stochastic_spread"


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        compare_distributions([np.zeros((2, 3)), np.zeros((2, 4))])
    with pytest.raises(ValueError):
        compare_distributions([np.zeros((2, 3))])