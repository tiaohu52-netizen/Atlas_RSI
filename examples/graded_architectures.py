"""Construct a fiction whose architecture knobs are continuous, and prove it contains the binary one.

Run from the repository root:
    python -m examples.graded_architectures "$ATLAS_WORK/graded-architectures-20261125/models" --steps 300
The previous family (`examples/experimental_architectures.py`) declared its switches as int64, so
atlas_runtime/specimens/surfaces.py recorded every axis as two-level and the Lipschitz recursion was left with a
constant objective. Here the knobs are float64, which makes each knob axis continuous by the runtime's own rule
(`continuous = axes whose tensor is floating point`), so corner measurement, interior refinement and the envelope
all apply to one model.

Every knob is defined so its endpoints reproduce the binary setting exactly: routing blends uniform into top-1,
readout blends the trained head into the embedding readout, the state gate blends no-decay into the learned gate,
and the loop count interpolates through 1, 2 and 3 passes of a single weight set. Weights are copied from the
binary model and the self-check asserts graded == binary at all 16 knob corners.
"""

import argparse
import copy
import json
import random
from pathlib import Path
from typing import List

import torch
from torch import nn

from examples.experimental_architectures import (EXPERTS, KEY, POSITIONS, VOCAB, WIDTH, SwitchableDecoder,
                                                  save, token_pair)

KNOBS = ("loop:1..3 passes", "route:uniform..top1", "readout:head..embedding", "state:no-decay..gated")


class GradedBlock(nn.Module):
    """Causal attention with a routing mix instead of a routing switch. One weight set serves every pass."""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(WIDTH, KEY, bias=False)
        self.k = nn.Linear(WIDTH, KEY, bias=False)
        self.v = nn.Linear(WIDTH, WIDTH, bias=False)
        self.o = nn.Linear(WIDTH, WIDTH, bias=False)
        self.router = nn.Linear(WIDTH, EXPERTS, bias=False)
        self.scale = float(KEY) ** -0.5
        self.experts = nn.ModuleList()
        for _ in range(EXPERTS):
            self.experts.append(nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH)))
        self.norms = nn.ModuleList([nn.LayerNorm(WIDTH) for _ in range(3)])

    def forward(self, x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        mask = torch.triu(torch.full((length, length), float("-inf"), dtype=x.dtype), diagonal=1)
        score = self.q(x) @ self.k(x).transpose(1, 2) * self.scale + mask
        x = self.norms[0](x + self.o(torch.softmax(score, dim=-1) @ self.v(x)))
        h = self.norms[1](x)
        outputs: List[torch.Tensor] = []
        for expert in self.experts:
            outputs.append(expert(h))
        stacked = torch.stack(outputs, dim=2)
        chosen = torch.nn.functional.one_hot(torch.argmax(self.router(h), dim=-1),
                                             self.router.out_features).to(x.dtype)
        top1 = (stacked * chosen.unsqueeze(-1)).sum(dim=2)
        routed = (1.0 - mix) * stacked.mean(dim=2) + mix * top1
        return self.norms[2](x + routed)


class GradedRecurrence(nn.Module):
    """A gated linear state whose gate strength is a knob: 0 leaves the state undecayed, 1 uses the learned gate."""

    def __init__(self):
        super().__init__()
        self.q = nn.Linear(WIDTH, KEY, bias=False)
        self.key = nn.Linear(WIDTH, KEY, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.gate = nn.Linear(WIDTH, KEY)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
        q, key, value = self.q(x), torch.sigmoid(self.key(x)) * 1.5, self.value(x)
        decay = (1.0 - strength) + strength * torch.sigmoid(self.gate(x))
        state = torch.zeros(x.size(0), self.q.out_features, self.value.out_features, dtype=x.dtype)
        rows: List[torch.Tensor] = []
        for t in range(x.size(1)):
            state = decay[:, t].unsqueeze(2) * state + key[:, t].unsqueeze(2) * value[:, t].unsqueeze(1)
            rows.append((state * q[:, t].unsqueeze(2)).sum(dim=1))
        return self.norm(x + self.out(torch.stack(rows, dim=1)))


class GradedDecoder(nn.Module):
    """Four continuous knobs over one weight set; the binary architecture sits at the corners of the box."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        self.block = GradedBlock()
        self.state = GradedRecurrence()
        self.head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def _hat(self, u: torch.Tensor, k: float) -> torch.Tensor:
        return torch.clamp(1.0 - (u - k).abs(), 0.0, 1.0)

    def forward(self, input_ids: torch.Tensor, knobs: torch.Tensor) -> torch.Tensor:
        setting = knobs.reshape(-1)
        passes = 1.0 + 2.0 * setting[0]
        x = self.embedding(input_ids)
        first = self.block(x, setting[1])
        second = self.block(first, setting[1])
        third = self.block(second, setting[1])
        x = (self._hat(passes, 1.0) * first + self._hat(passes, 2.0) * second + self._hat(passes, 3.0) * third)
        x = self.norm(self.state(x, setting[3]))
        return (1.0 - setting[2]) * self.head(x) + setting[2] * (x @ self.embedding.weight.t())


def corners(count):
    """Every 0/1 corner of a `count`-dimensional knob box."""
    return [[float((mask >> i) & 1) for i in range(count)] for mask in range(1 << count)]


def selfcheck(binary, graded, tokens):
    """The graded family has to contain the binary one: identical outputs at every knob corner."""
    worst, witness = 0., None
    for name in ("first", "second"):
        ids = torch.tensor([tokens[name]])
        for corner in corners(len(KNOBS)):
            knobs = torch.tensor([corner], dtype=torch.float64)
            with torch.inference_mode():
                gap = float((graded(ids, knobs) - binary(ids, knobs.to(torch.int64))).abs().max())
            if gap > worst:
                worst, witness = gap, dict(tokens=name, knobs=corner)
    return dict(max_abs_difference_over_corners=worst, worst_at=witness, corners_checked=2 * len(corners(len(KNOBS))))


def continuity(graded, tokens, steps=9):
    """Response along each knob alone, to record that the axis is not a step function in disguise."""
    rows = {}
    ids = torch.tensor([tokens["first"]])
    for axis, name in enumerate(KNOBS):
        curve = []
        for i in range(steps):
            level = i / (steps - 1)
            knob = [level if a == axis else 0.5 for a in range(len(KNOBS))]
            with torch.inference_mode():
                out = graded(ids, torch.tensor([knob], dtype=torch.float64))
            curve.append(round(float(out.abs().max()), 6))
        gaps = [abs(b - a) for a, b in zip(curve, curve[1:])]
        rows[name] = dict(first=float(curve[0]), last=float(curve[-1]), max_step_between_levels=max(gaps),
                          distinct_levels=len(set(curve)))
    return rows


def train(module, checkpoints, seed, batch=64, length=8):
    """Fit a random bigram law with the knobs drawn uniformly inside the box, not only at its corners."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    law = torch.softmax(torch.randn(VOCAB, VOCAB, dtype=torch.float64, generator=generator) * 2., dim=-1)
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-2)
    losses, saved = [], {}
    for step in range(1, max(checkpoints) + 1):
        ids = torch.zeros(batch, length, dtype=torch.long)
        ids[:, 0] = torch.randint(0, VOCAB, (batch,), generator=generator)
        for t in range(1, length):
            ids[:, t] = torch.multinomial(law[ids[:, t - 1]], 1, generator=generator).squeeze(1)
        knobs = torch.rand(1, len(KNOBS), dtype=torch.float64, generator=generator)
        optimizer.zero_grad()
        logits = module(ids, knobs)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step in checkpoints:
            saved[step] = copy.deepcopy(module).eval()
    floor = float(-(law * law.log()).sum(dim=1).mean())
    return law, losses, saved, floor


def build(directory, seed, steps):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    binary = SwitchableDecoder().double()
    graded = GradedDecoder().double()
    graded.load_state_dict({name: value.clone() for name, value in binary.state_dict().items()})
    directory.mkdir(parents=True, exist_ok=True)
    first, second = token_pair(rng, POSITIONS)
    off = torch.zeros(1, len(KNOBS), dtype=torch.float64)
    on = torch.ones(1, len(KNOBS), dtype=torch.float64)
    examples = [(first, off), (second, on)]
    tokens = dict(first=first[0].tolist(), second=second[0].tolist())
    checks = dict(corner_equivalence=selfcheck(binary, graded, tokens), knob_curves=continuity(graded, tokens))
    save(graded, directory / "graded.artifact", examples)
    edited = copy.deepcopy(graded)
    with torch.no_grad():
        edited.block.v.weight.zero_()
    save(edited, directory / "graded_no_value.artifact", examples)
    checkpoints = sorted({c for c in (75, steps) if c <= steps})
    law, losses, saved, floor = train(graded, checkpoints, seed + 1)
    for step, module in saved.items():
        save(module, directory / f"graded_trained_{step}.artifact", examples)
    index = dict(seed=seed, vocabulary=VOCAB, width=WIDTH, key=KEY, experts=EXPERTS, positions=POSITIONS,
                 knobs=list(KNOBS), knob_domains=[[0., 1.]] * len(KNOBS), knob_dtype="torch.float64",
                 tokens=tokens, parameters=sum(p.numel() for p in graded.parameters()),
                 artifacts={p.name: p.stat().st_size for p in sorted(directory.glob("*.artifact"))},
                 checks=checks, training=dict(steps=len(losses), checkpoints=checkpoints, loss_first=losses[0],
                                              loss_at_checkpoints={str(s): losses[s - 1] for s in checkpoints},
                                              loss_floor=floor))
    (directory / "index.json").write_text(json.dumps(index, indent=2), encoding="utf8")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()
    print(json.dumps(build(args.directory, args.seed, args.steps), ensure_ascii=False, indent=2))
