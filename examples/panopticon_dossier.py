"""Build the truth dossier of a total specimen: construction-time answers to what Atlas would measure.

Run from the repository root:
    python -m examples.panopticon_dossier "$ATLAS_WORK/graded-architectures-20261125/models" "$ATLAS_WORK/panopticon-20261125"

The fictional model doctrine says the specimen is equivalent to its source inside a measurement language.
For the graded family that language is: 4 token positions flipped between two bundled rows, 4 continuous
architecture knobs, and 16 readout coordinates sampled across the 4x32 logits. This constructor computes,
at construction time and by an independent high-precision mechanism (`examples/panopticon_reference.py`):

  * the exact readout value at every one of the 256 corners of the boolean part of the language,
  * the exact readout value at seeded interior knob points,
  * the numerical error of the torch float64 measurement chain itself (torch vs mpf, per point),
  * the analytic mechanism truth: which axes can influence which positions at all,
  * provenance: weight digests of every artifact in the family, plus the construction index binding.

Atlas later measures the same surface through its own adapters and fitting code. The dossier is what
"the constructor already dispatched every capability" means in practice: attribution, verification,
envelope audits and numerical-error certificates become lookups into truth that was fixed when the
model was built, instead of fresh measurement spend.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from mpmath import mp, mpf

from examples.panopticon_reference import forward as mpf_forward, load_weights

AXES = ["input_ids[0]", "input_ids[1]", "input_ids[2]", "input_ids[3]",
        "knobs[0]", "knobs[1]", "knobs[2]", "knobs[3]"]
CONTINUOUS = {"knobs[0]", "knobs[1]", "knobs[2]", "knobs[3]"}
# The 16 readout coordinates the research surface measures, as flattened indices into the [1,4,32] logits.
LEAVES = [0, 8, 16, 25, 33, 42, 50, 59, 67, 76, 84, 93, 101, 110, 118, 127]
DIGITS = 40
ARTIFACTS = ("graded.artifact", "graded_trained_75.artifact", "graded_trained_300.artifact", "graded_no_value.artifact")


def leaf_positions():
    """Map every flattened readout index to its (position, vocab) coordinate."""
    return [(index // 32, index % 32) for index in LEAVES]


def mechanism_truth():
    """Analytic dependency truth of the graded architecture, derived from the mechanism, not measured.

    Position 0: causal attention mixes only the position itself (softmax over one score is exactly one),
    and the recurrence decay at t=0 multiplies a zero state, so the state knob cannot act there.
    Tokens at later positions never reach earlier outputs. Positions 1..3: every preceding token and
    every knob is active. The truth rows below are claims about the real-valued mechanism; a correct
    measurement and attribution pipeline must reproduce their zero pattern exactly.
    """
    rows = {}
    for position in range(4):
        active = {f"input_ids[{i}]" for i in range(position + 1)} | {"knobs[0]", "knobs[1]", "knobs[2]"}
        if position >= 1:
            active.add("knobs[3]")
        rows[str(position)] = dict(
            active=sorted(active),
            forced_inactive=sorted(set(AXES) - active),
            reasons={
                "future_tokens": "causal attention and causal recurrence cannot read positions after t",
                "knobs[3]@pos0": "the decay factor at t=0 multiplies an exactly zero initial state",
            })
    return rows


def corner_inputs(tokens, mask):
    """Physical inputs of one boolean corner: token row choice per position, knob endpoints."""
    first, second = tokens["first"], tokens["second"]
    ids = [second[i] if mask >> i & 1 else first[i] for i in range(4)]
    knobs = [float(mask >> (4 + j) & 1) for j in range(4)]
    return ids, knobs


def mpf_readout(weights, ids, knobs):
    logits = forward_logged(weights, ids, knobs)
    flat = [v for row in logits for v in row]
    return [flat[index] for index in LEAVES]


def forward_logged(weights, ids, knobs):
    return mpf_forward(weights, ids, knobs)


def decimal(value, digits=20):
    """Short decimal rendering of an mpf value; 20 significant digits sit far below float64 noise."""
    return mp.nstr(value, digits)


def torch_readout(module, ids, knobs):
    with torch.inference_mode():
        raw = module(torch.tensor([ids]), torch.tensor([knobs], dtype=torch.float64))
    flat = raw.reshape(-1).double().tolist()
    return [flat[index] for index in LEAVES]


def measure_artifact(artifact, tokens, interior, limit_corners=None):
    """The full truth surface of one artifact: mpf and torch at every corner plus interior probes."""
    mp.dps = DIGITS
    weights = load_weights(artifact)
    module = torch.jit.load(str(artifact)).eval()
    corners = []
    error_worst = 0.0
    masks = range(256) if limit_corners is None else range(limit_corners)
    for mask in masks:
        ids, knobs = corner_inputs(tokens, mask)
        truth = mpf_readout(weights, ids, knobs)
        measured = torch_readout(module, ids, knobs)
        gap = max(abs(float(t) - m) for t, m in zip(truth, measured))
        error_worst = max(error_worst, gap)
        corners.append(dict(mask=mask, mpf=[decimal(v) for v in truth], torch64=measured, float64_error=gap))
    interior_rows = []
    interior_worst = 0.0
    for ids, knobs, tag in interior:
        truth = mpf_readout(weights, ids, knobs)
        measured = torch_readout(module, ids, knobs)
        gap = max(abs(float(t) - m) for t, m in zip(truth, measured))
        interior_worst = max(interior_worst, gap)
        interior_rows.append(dict(tag=tag, knobs=knobs, tokens=ids, mpf=[decimal(v) for v in truth],
                                  torch64=measured, float64_error=gap))
    return dict(corners=corners, interior=interior_rows,
                float64_error=dict(max_over_corners=error_worst, max_over_interior=interior_worst))


def weight_digests(artifact):
    module = torch.jit.load(str(artifact)).eval()
    digests = {}
    for name, tensor in module.state_dict().items():
        digests[name] = hashlib.sha256(tensor.detach().double().numpy().tobytes()).hexdigest()[:16]
    return digests


def interior_probes(tokens, count, seed):
    """Seeded interior knob settings; token positions stay boolean because their axes are discrete."""
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        ids = [tokens["second"][i] if rng.getrandbits(1) else tokens["first"][i] for i in range(4)]
        knobs = [round(rng.uniform(0.05, 0.95), 6) for _ in range(4)]
        rows.append((ids, knobs, f"interior-{index}"))
    return rows


def build(models, out, corner_limit=None, interior_count=48):
    started = time.time()
    models, out = Path(models), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads((models / "index.json").read_text(encoding="utf8"))
    tokens = index["tokens"]
    interior = interior_probes(tokens, interior_count, seed=19)
    dossier = dict(
        format="atlas-panopticon-dossier-v1",
        created="2026-11-25",
        semantics="mpf values are the true real-valued readouts of the float64 weights at 40-digit precision; "
                  "torch64 is the measurement chain Atlas uses; float64_error is the numerical error of that chain",
        measurement_language=dict(
            axes=AXES, continuous_axes=sorted(CONTINUOUS), readout_indices=LEAVES,
            readout_coordinates=[list(p) for p in leaf_positions()],
            token_rows=tokens, knob_box=[[0.0, 1.0]] * 4,
            note="corner mask bit i flips input_ids[i] for i<4 and sets knobs[i-4]=1 for i>=4"),
        mechanism=mechanism_truth(),
        construction=dict(index_sha256=hashlib.sha256((models / "index.json").read_bytes()).hexdigest(),
                          seed=index["seed"], training=index.get("training")),
        subjects={},
    )
    for name in ARTIFACTS:
        artifact = models / name
        if not artifact.exists():
            continue
        surface = measure_artifact(artifact, tokens, interior, corner_limit)
        dossier["subjects"][name] = dict(
            artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
            weight_digests=weight_digests(artifact),
            corners_measured=len(surface["corners"]),
            float64_error=surface["float64_error"],
            corners=surface["corners"], interior=surface["interior"])
        print(f"{name}: {len(surface['corners'])} corners, float64 error <= {surface['float64_error']['max_over_corners']:.3e}",
              flush=True)
    dossier["elapsed_s"] = round(time.time() - started, 1)
    target = out / "dossier.json"
    target.write_text(json.dumps(dossier, ensure_ascii=False), encoding="utf8")
    print(f"dossier: {target.stat().st_size} bytes in {dossier['elapsed_s']}s")
    return dossier


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--corners", type=int, default=None, help="limit corner count for a fast pipeline probe")
    parser.add_argument("--interior", type=int, default=48)
    args = parser.parse_args()
    build(args.models, args.out, args.corners, args.interior)
