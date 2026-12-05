"""Compare the graded fiction's corner surface with the binary fiction's shipped artifact, vertex by vertex.

Run from the repository root:
    python -m examples.check_graded_corners
The construction-time self-check only compared the two models in memory, at one token sequence per bundled
example. This one loads the two artifacts Atlas actually reads and walks the full measured surface: every choice
of bundled example per token position crossed with every 0/1 knob corner, which is exactly the 256-vertex corner
set the binary study reported as exhaustive. A nonzero result here would mean the graded family changes
architecture behavior at the settings the earlier round already measured, so every conclusion carried over from
that round would need re-deriving.
"""

import json
import os
from pathlib import Path

import torch


def _atlas_work() -> Path:
    value = os.environ.get("ATLAS_WORK")
    if not value:
        raise RuntimeError("ATLAS_WORK must point at the workspace artifact directory")
    return Path(value)

WORK = _atlas_work()

BINARY = WORK / "experimental-architectures-20261125" / "models" / "switchable.artifact"
GRADED = WORK / "graded-architectures-20261125" / "models" / "graded.artifact"
POSITIONS, KNOBS = 4, 4


def bundled(module):
    """Recover the two bundled example inputs, which define the axis endpoints."""
    inputs = module.get_all_bundled_inputs()
    rows = []
    for example in inputs[:2]:
        pair = example if isinstance(example, (list, tuple)) else list(example.values())
        rows.append((pair[0].reshape(-1).tolist(), pair[1].reshape(-1).tolist()))
    if len(rows) < 2:
        raise ValueError("the artifact needs two bundled examples to define axis endpoints")
    return rows


def main():
    binary = torch.jit.load(str(BINARY)).eval()
    graded = torch.jit.load(str(GRADED)).eval()
    (ids_a, knobs_a), (ids_b, knobs_b) = bundled(binary)
    (gids_a, gknobs_a), (gids_b, gknobs_b) = bundled(graded)
    endpoints = dict(token_examples_match=(ids_a == gids_a and ids_b == gids_b),
                     knob_endpoints_match=([float(v) for v in knobs_a] == [float(v) for v in gknobs_a]
                                           and [float(v) for v in knobs_b] == [float(v) for v in gknobs_b]))
    worst, witness, count = 0., None, 0
    with torch.inference_mode():
        probe = binary(torch.tensor([ids_a]), torch.tensor([knobs_a], dtype=torch.int64))
        for mask in range(1 << POSITIONS):
            ids = [ids_b[i] if (mask >> i) & 1 else ids_a[i] for i in range(POSITIONS)]
            for corner in range(1 << KNOBS):
                level_a, level_b = [float(v) for v in knobs_a], [float(v) for v in knobs_b]
                setting = [level_b[i] if (corner >> i) & 1 else level_a[i] for i in range(KNOBS)]
                left = binary(torch.tensor([ids]), torch.tensor([setting], dtype=torch.int64))
                right = graded(torch.tensor([ids]), torch.tensor([setting], dtype=torch.float64))
                gap = float((left - right).abs().max())
                count += 1
                if gap > worst:
                    worst, witness = gap, dict(tokens=ids, knobs=setting)
    rows = dict(endpoints, vertices_compared=count, max_abs_difference=worst, worst_at=witness,
                readout_elements_per_vertex=int(probe.numel()))
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    verdict = "identical" if worst == 0. else "differences present"
    print(f"verdict: the graded corner surface is {verdict} with the binary artifact over {count} vertices "
          f"(max absolute difference {worst:.3e})")
    return rows


if __name__ == "__main__":
    main()
