"""Resettable-experiment protocol distinguishing hidden state from random noise.

Research design with known-truth controls:
  * state-determined control: the graded specimen — deterministic given inputs, but responses
    depend on accumulated history (the recurrent state matrix). A fresh instance replaying the
    same input sequence reproduces the trajectory BIT-EXACTLY.
  * noise control: same model with injected randomness — repeated identical sequences diverge,
    and reset does not reproduce.

The distinguisher protocol (K repetitions of an identical input sequence on fresh instances):
  * bitwise-identical trajectories across repetitions -> state-determined (history-dependent
    but reproducible; randomness either absent or fully input-determined)
  * divergent trajectories -> noise present, AND the first-divergence step localizes where
    stochasticity enters the computation
Protocol validation here uses torch64 bitwise comparison; distribution-level comparison is
the fallback when bitwise identity fails for numerical rather than stochastic reasons —
the two failure modes are distinguished by the ACROSS-repetition comparison, not tolerance.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "examples")

import torch

from examples.probe_region_decomposition import torch_clone


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()

ARTIFACT = str(WORK / "graded-architectures-20261125" / "models" / "graded.artifact")


def fresh_clone(noise_step=None, seed=0):
    module = torch.jit.load(ARTIFACT).eval()
    clone = torch_clone(module, with_logits=True)
    if noise_step is None:
        return clone

    def noisy(tokens, knobs, _step=[0]):
        decisions, logits = clone(tokens, knobs)
        if _step[0] == noise_step:
            gen = torch.Generator().manual_seed(seed + _step[0])
            logits = logits + torch.randn(logits.shape, generator=gen, dtype=torch.float64) * 1e-3
        _step[0] += 1
        return decisions, logits
    return noisy


def run_sequence(clone, sequences, knobs):
    """Run a sequence of inputs, collecting logits trajectories."""
    trajectory = []
    for tokens in sequences:
        decisions, logits = clone(tokens, torch.tensor(knobs, dtype=torch.float64))
        trajectory.append(logits.clone())
    return trajectory


def repetition_test(clone_factory, sequences, knobs, repetitions=3):
    """The core distinguisher: fresh instances replay the same sequence; compare bitwise."""
    trajectories = []
    for rep in range(repetitions):
        clone = clone_factory() if callable(clone_factory) else clone_factory
        trajectories.append(run_sequence(clone, sequences, knobs))
    bitwise_identical = all(
        torch.equal(trajectories[0][i], trajectories[r][i])
        for r in range(1, repetitions) for i in range(len(sequences))
    )
    first_divergence = None
    if not bitwise_identical:
        for i in range(len(sequences)):
            if any(not torch.equal(trajectories[0][i], trajectories[r][i]) for r in range(1, repetitions)):
                first_divergence = i
                break
    return {"bitwise_identical": bitwise_identical, "first_divergence_step": first_divergence,
            "repetitions": repetitions, "trajectories": trajectories}


def distribution_view(trajectories, alpha=0.01, tolerance=1e-9):
    from atlas_runtime.specimens.distribution_compare import compare_distributions
    arrays = [torch.stack([step.detach().cpu().double() for step in trajectory]).numpy()
              for trajectory in trajectories]
    return compare_distributions(arrays, alpha=alpha, tolerance=tolerance)
