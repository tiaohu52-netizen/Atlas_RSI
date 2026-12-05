"""Construct experimental architectures as executable fictional models, then apply training and edit operators.

Run from the repository root:
    python -m examples.experimental_architectures "$ATLAS_WORK/experimental-architectures" --steps 600
Every artifact is a TorchScript module with bundled example inputs, so the public adapter can load it.
The switchable decoder takes its architecture switches as inputs. No Atlas adapter depends on this module.
"""

import argparse
import copy
import io
import json
from pathlib import Path
import random
from typing import List

import torch
from torch import nn
from torch.utils.bundled_inputs import augment_model_with_bundled_inputs

VOCAB, WIDTH, KEY, EXPERTS, POSITIONS = 32, 16, 8, 4, 4
SWITCHES = ("loop:1/3", "route:uniform/top1", "readout:separate/shared", "state:fixed/learned")
TRAINING = ("embedding:untrained/trained", "block:untrained/trained", "state:untrained/trained", "readout:untrained/trained")


class Block(nn.Module):
    """Causal attention and routed experts. One set of weights serves every loop iteration."""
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

    def forward(self, x: torch.Tensor, top1: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        mask = torch.triu(torch.full((length, length), float("-inf"), dtype=x.dtype), diagonal=1)
        score = self.q(x) @ self.k(x).transpose(1, 2) * self.scale + mask
        x = self.norms[0](x + self.o(torch.softmax(score, dim=-1) @ self.v(x)))
        h = self.norms[1](x)
        outputs: List[torch.Tensor] = []
        for expert in self.experts:
            outputs.append(expert(h))
        stacked = torch.stack(outputs, dim=2)
        chosen = torch.nn.functional.one_hot(torch.argmax(self.router(h), dim=-1), self.router.out_features).to(x.dtype)
        routed = (stacked * chosen.unsqueeze(-1)).sum(dim=2)
        return self.norms[2](x + torch.where(top1, routed, stacked.mean(dim=2)))


class Recurrence(nn.Module):
    """A gated linear state carried across positions. Holding the gate at one turns decay off."""
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(WIDTH, KEY, bias=False)
        self.key = nn.Linear(WIDTH, KEY, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.gate = nn.Linear(WIDTH, KEY)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x: torch.Tensor, learned: torch.Tensor) -> torch.Tensor:
        q, key, value = self.q(x), torch.sigmoid(self.key(x)) * 1.5, self.value(x)
        decay = torch.sigmoid(self.gate(x)) if bool(learned) else torch.ones_like(q)
        state = torch.zeros(x.size(0), self.q.out_features, self.value.out_features, dtype=x.dtype)
        rows: List[torch.Tensor] = []
        for t in range(x.size(1)):
            state = decay[:, t].unsqueeze(2) * state + key[:, t].unsqueeze(2) * value[:, t].unsqueeze(1)
            rows.append((state * q[:, t].unsqueeze(2)).sum(dim=1))
        return self.norm(x + self.out(torch.stack(rows, dim=1)))


class SwitchableDecoder(nn.Module):
    """The architecture is part of the input: four switches select loop count, routing, readout and state rule."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        self.block = Block()
        self.state = Recurrence()
        self.head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, input_ids: torch.Tensor, switches: torch.Tensor) -> torch.Tensor:
        setting = switches.reshape(-1)
        x = self.embedding(input_ids)
        top1 = setting[1] > 0
        for _ in range(3 if bool(setting[0] > 0) else 1):
            x = self.block(x, top1)
        x = self.norm(self.state(x, setting[3] > 0))
        return torch.where(setting[2] > 0, x @ self.embedding.weight.t(), self.head(x))


class TrainSwitchDecoder(nn.Module):
    """The training operator becomes an input: each parameter group picks its untrained or trained weights."""
    def __init__(self, untrained, trained, architecture):
        super().__init__()
        self.untrained, self.trained = untrained, trained
        self.register_buffer("architecture", architecture)
        self.normalized = [WIDTH]

    def forward(self, input_ids: torch.Tensor, switches: torch.Tensor) -> torch.Tensor:
        setting, design = switches.reshape(-1), self.architecture.reshape(-1)
        # TorchScript calls modules only along attribute chains, so both weight sets run and the switch selects.
        table = self.trained.embedding.weight if bool(setting[0] > 0) else self.untrained.embedding.weight
        x = torch.nn.functional.embedding(input_ids, table)
        top1 = design[1] > 0
        for _ in range(3 if bool(design[0] > 0) else 1):
            before, after = self.untrained.block(x, top1), self.trained.block(x, top1)
            x = after if bool(setting[1] > 0) else before
        before, after = self.untrained.state(x, design[3] > 0), self.trained.state(x, design[3] > 0)
        x = after if bool(setting[2] > 0) else before
        trained = bool(setting[3] > 0)
        weight = self.trained.norm.weight if trained else self.untrained.norm.weight
        bias = self.trained.norm.bias if trained else self.untrained.norm.bias
        x = torch.nn.functional.layer_norm(x, self.normalized, weight, bias)
        if bool(design[2] > 0):
            return x @ table.t()
        return x @ self.trained.head.weight.t() if trained else x @ self.untrained.head.weight.t()


class LoopDecoder(nn.Module):
    """Three passes through one weight set, no carried state."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        self.block = Block()
        self.head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        on = torch.ones((), dtype=torch.bool)
        for _ in range(3):
            x = self.block(x, on)
        return self.head(self.norm(x))


class StateDecoder(nn.Module):
    """The gated linear state is the only route from earlier positions."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, WIDTH)
        self.state = Recurrence()
        self.head = nn.Linear(WIDTH, VOCAB, bias=False)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(self.state(self.embedding(input_ids), torch.ones((), dtype=torch.bool))))


def save(module, path, examples):
    image = io.BytesIO()
    torch.jit.save(torch.jit.script(module.eval()), image)
    image.seek(0)
    compiled = torch.jit.load(image)
    augment_model_with_bundled_inputs(compiled, examples)
    compiled.save(str(path))


def token_pair(rng, count):
    first = [rng.randrange(VOCAB) for _ in range(count)]
    second = [(a + 1 + rng.randrange(VOCAB - 1)) % VOCAB for a in first]
    return torch.tensor([first]), torch.tensor([second])


def emit(directory, seed):
    """Write the untrained architectures. Every later operator reuses the same bundled inputs."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    directory.mkdir(parents=True, exist_ok=True)
    switchable = SwitchableDecoder().double()
    first, second = token_pair(rng, POSITIONS)
    off, on = torch.zeros(1, len(SWITCHES), dtype=torch.long), torch.ones(1, len(SWITCHES), dtype=torch.long)
    save(switchable, directory / "switchable.artifact", [(first, off), (second, on)])
    pure = {}
    for name, kind in (("loop", LoopDecoder), ("state", StateDecoder)):
        pure[name] = kind().double()
        a, b = token_pair(rng, 5)
        save(pure[name], directory / (name + ".artifact"), [(a,), (b,)])
    examples = [(first, off), (second, on)]
    return dict(switchable=switchable, pure=pure, examples=examples,
                tokens=dict(first=first[0].tolist(), second=second[0].tolist()))


def train(module, checkpoints, seed, batch=64, length=8):
    """Fit a random bigram law. The architecture switches are drawn anew for every batch."""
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
        switches = (torch.rand(1, len(SWITCHES), generator=generator) < .5).long()
        optimizer.zero_grad()
        logits = module(ids, switches)
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step in checkpoints:
            saved[step] = copy.deepcopy(module).eval()
    floor = float(-(law * law.log()).sum(dim=1).mean())
    return law, losses, saved, floor


def edit(module):
    """Attention stops writing: the V projection of the shared block is set to zero."""
    with torch.no_grad():
        module.block.v.weight.zero_()
    return module


def build(directory, seed, steps):
    built = emit(directory, seed)
    base, examples = built["switchable"], built["examples"]
    save(edit(copy.deepcopy(base)), directory / "switchable_no_value.artifact", examples)
    checkpoints = sorted({c for c in (150, 600, steps) if c <= steps})
    fresh = copy.deepcopy(base)
    law, losses, saved, floor = train(base, checkpoints, seed + 1)
    for step, module in saved.items():
        save(module, directory / f"switchable_trained_{step}.artifact", examples)
    design = torch.ones(1, len(SWITCHES), dtype=torch.long)
    save(TrainSwitchDecoder(fresh, saved[max(saved)], design), directory / "training.artifact", examples)
    index = dict(seed=seed, vocabulary=VOCAB, width=WIDTH, key=KEY, experts=EXPERTS, positions=POSITIONS,
                 switches=list(SWITCHES), training_switches=list(TRAINING), training_design="loop3/top1/shared/learned",
                 tokens=built["tokens"],
                 parameters=sum(p.numel() for p in base.parameters()),
                 artifacts={p.name: p.stat().st_size for p in sorted(directory.glob("*.artifact"))},
                 training=dict(steps=len(losses), checkpoints=checkpoints, loss_first=losses[0],
                               loss_at_checkpoints={str(s): losses[s - 1] for s in checkpoints},
                               loss_floor=floor))
    (directory / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=600)
    args = parser.parse_args()
    print(json.dumps(build(args.directory, args.seed, args.steps)))
