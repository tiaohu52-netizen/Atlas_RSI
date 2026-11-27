"""Construct independent study targets. Run as python -m examples.autonomous_models DIRECTORY."""

import argparse
import io
import json
from pathlib import Path
import random

import torch
from safetensors.torch import save_file
from torch import nn
from torch.utils.bundled_inputs import augment_model_with_bundled_inputs


class Product(nn.Module):
    def __init__(self, axes, coefficient):
        super().__init__()
        self.register_buffer("indices", torch.tensor(axes))
        self.coefficient = coefficient

    def forward(self, readings: torch.Tensor):
        x = readings.flatten().double()
        return 2. + x.take(self.indices).prod() * self.coefficient


class NewInstrument(nn.Module):
    def __init__(self, axes, coefficient):
        super().__init__()
        self.register_buffer("selection", torch.tensor(axes))
        self.multiplier = coefficient

    def forward(self, sensors: torch.Tensor):
        v = sensors.flatten().double()
        return -3. + v.sum() + self.multiplier * torch.prod(v.index_select(0, self.selection))


class Additive(nn.Module):
    def forward(self, samples: torch.Tensor):
        return 4. + samples.double().sum()


class Interior(nn.Module):
    def forward(self, point: torch.Tensor):
        x, y = point.flatten()[0], point.flatten()[1]
        return 16. * x * (1.-x) * y * (1.-y)


class WithoutExamples(nn.Module):
    def forward(self, signal: torch.Tensor):
        x = signal.flatten()
        return torch.stack((x[3], x[1] + x[0]))


class Smooth(nn.Module):
    def forward(self, value: torch.Tensor):
        return torch.sin(7 * value)


class Latch(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("seen", torch.zeros(1))

    def forward(self, switch: torch.Tensor):
        if bool(torch.any(switch)):
            self.seen.fill_(1)
        return self.seen.clone()


def emit(directory, seed=41, axes=4, degree=3):
    if not 2 <= degree <= axes:
        raise ValueError("degree must be between two and the number of axes")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    support = sorted(rng.sample(range(axes), degree))
    original, changed = -rng.randint(2, 9), rng.randint(2, 9)
    examples = [(torch.zeros(axes, dtype=torch.int64),), (torch.ones(axes, dtype=torch.int64),)]
    models = [("parent", Product(support, float(original)), examples),
              ("unseen", NewInstrument(support, float(changed)), examples),
              ("additive", Additive(), examples),
              ("interior", Interior(), [(torch.zeros(2, dtype=torch.float64),), (torch.ones(2, dtype=torch.float64),)]),
              ("smooth", Smooth(), [(torch.zeros(1, dtype=torch.float64),), (torch.ones(1, dtype=torch.float64),)]),
              ("latch", Latch(), examples),
              ("no-examples", WithoutExamples(), [])]
    for name, module, inputs in models:
        # Each serialized class has its own compilation unit when attaching examples.
        image = io.BytesIO()
        torch.jit.save(torch.jit.script(module.eval()), image)
        image.seek(0)
        compiled = torch.jit.load(image)
        if inputs:
            augment_model_with_bundled_inputs(compiled, inputs)
        compiled.save(str(directory / (name + ".artifact")))
    save_file({"unnamed.transport": torch.tensor([[2., 1., 5.], [4., 9., 2.]])}, str(directory / "weights.blob"))
    (directory / "opaque.blob").write_bytes(b"an artifact with no executable graph or observations")
    return dict(seed=seed, axes=axes, support=support, parent_coefficient=original, changed_coefficient=changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--axes", type=int, default=4)
    parser.add_argument("--degree", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(emit(args.directory, args.seed, args.axes, args.degree)))
