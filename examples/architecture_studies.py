"""Construct independent, executable study targets. No Atlas adapter depends on this module."""
import argparse
from pathlib import Path

import torch
from torch import nn


class Perceptron(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Linear(width, width + 2)
        self.second = nn.Linear(width + 2, 3)

    def forward(self, samples: torch.Tensor):
        return self.second(torch.relu(self.first(samples)))


class FutureTokens(nn.Module):
    """Each successive horizon uses the preceding representation and a separate vocabulary head."""
    def __init__(self, width, horizons):
        super().__init__()
        self.lookup = nn.Embedding(11, width)
        self.steps = nn.ModuleList([nn.Linear(width, width) for _ in range(horizons)])
        self.heads = nn.ModuleList([nn.Linear(width, 11) for _ in range(horizons)])

    def forward(self, symbols: torch.Tensor):
        x = self.lookup(symbols)
        predictions: dict[str, torch.Tensor] = {}
        for i, (step, head) in enumerate(zip(self.steps, self.heads)):
            x = torch.tanh(x + step(x))
            predictions["offset_" + str(i + 1)] = head(x)
        return predictions


class PatchEncoder(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.stem = nn.Conv2d(channels, width, 2, stride=2)

    def forward(self, plane: torch.Tensor):
        patches = torch.relu(self.stem(plane)).flatten(2).transpose(1, 2)
        return {"patches": patches, "pooled": patches.mean(dim=1)}


class Fusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.left = nn.Embedding(7, 1)
        self.right = nn.Conv2d(channels, 1, 2, bias=False)
        with torch.no_grad():
            self.left.weight.copy_(torch.arange(1., 8.).reshape(-1, 1))
            self.right.weight.fill_(.5)

    def forward(self, codes: torch.Tensor, field: torch.Tensor):
        a = self.left(codes).sum()
        b = self.right(field).mean()
        return {"first": a, "second": b, "joint": a*b}


class MixedPrecision(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("codes", torch.arange(width, dtype=torch.int8) + 1)
        self.register_buffer("scales", torch.full((width,), .125, dtype=torch.bfloat16))
        self.offset = nn.Parameter(torch.tensor(.75, dtype=torch.float64))

    def forward(self, x: torch.Tensor):
        low = x.to(torch.bfloat16) * (self.codes.to(torch.bfloat16)*self.scales)
        return {"products": low, "sum": low.double().sum() + self.offset}


def specimens(seed=23, width=5, horizons=3, channels=3):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return dict(mlp=Perceptron(width), mtp=FutureTokens(width, horizons),
                    vision=PatchEncoder(channels, width), multimodal=Fusion(channels),
                    precision=MixedPrecision(width))


def onnx_mlp(model, directory):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    first, second = model.first, model.second
    initial = [numpy_helper.from_array(t.detach().numpy(), name) for name, t in
               (("w",first.weight.T.contiguous()),("b",first.bias),("v",second.weight.T.contiguous()),("c",second.bias))]
    graph = helper.make_graph([
        helper.make_node("MatMul", ["samples","w"], ["a"]),
        helper.make_node("Add", ["a","b"], ["b1"]),
        helper.make_node("Relu", ["b1"], ["h"]),
        helper.make_node("MatMul", ["h","v"], ["c1"]),
        helper.make_node("Add", ["c1","c"], ["response"])], "perceptron",
        [helper.make_tensor_value_info("samples", TensorProto.FLOAT, [1,first.in_features])],
        [helper.make_tensor_value_info("response", TensorProto.FLOAT, [1,second.out_features])], initial)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save_model(model, directory / "exchange.graph", save_as_external_data=True,
                    all_tensors_to_one_file=True, location="coefficients.data", size_threshold=0)


def emit(destination, seed=23, width=5, horizons=3, channels=3, with_onnx=False):
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    models = specimens(seed, width, horizons, channels)
    for name, model in models.items():
        torch.jit.script(model.eval()).save(str(directory/(name + ".artifact")))
    x = torch.zeros(1, width)
    program = torch.export.export(models["mlp"], (x,))
    with (directory/"portable.graph").open("wb") as dest:
        torch.export.save(program, dest)
    if with_onnx:
        onnx_mlp(models["mlp"], directory)
    return models


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--seed", type=int, default=23)
    p.add_argument("--width", type=int, default=5)
    p.add_argument("--horizons", type=int, default=3)
    p.add_argument("--channels", type=int, default=3)
    p.add_argument("--with-onnx", action="store_true")
    emit(**vars(p.parse_args()))
