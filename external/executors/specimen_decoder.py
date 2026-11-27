"""Transparent causal decoders and an independent prompt interpreter for retention studies."""
from __future__ import annotations

from hashlib import sha256
import random
import time
from types import SimpleNamespace

import torch

from atlas_runtime.synth import dense_toy, moe_toy
from .specimen_trajectory import digest


LAYOUTS = ("ordinary", "repeated_distractor", "mode_decoy")
OLD, NEW, READ = 6, 7, 8
PAYLOAD = (9, 10)
DISTRACTORS = tuple(range(11, 24))
FIT, CALIBRATION, CHALLENGE, SEALED = range(4)
ACTION_COUNT = 8


class RoutedDecoder(torch.nn.Module):
    """A shared encoder feeds a second readout block when a mode cue opens the route."""

    def __init__(self, backbone, decoy_gate):
        super().__init__()
        weight = backbone.lm_head.weight.detach()
        width = weight.shape[-1]
        backbone.lm_head = torch.nn.Identity()
        self.backbone = backbone
        self.decoy_gate = decoy_gate
        self.lm_head = torch.nn.Linear(2 * width, ACTION_COUNT, bias=False, dtype=weight.dtype)
        with torch.no_grad():
            self.lm_head.weight[:, :width].copy_(weight)
            self.lm_head.weight[:, width:].zero_()

    def encode(self, tokens):
        primary = self.backbone.encode(tokens)
        routed = tokens.clone()
        routed[:, 0] = NEW
        auxiliary = self.backbone.encode(routed)
        cues = tokens.eq(NEW)
        visible = cues.cumsum(dim=1) > 0
        gate = torch.where(cues[:, :1], torch.ones_like(visible, dtype=primary.dtype),
                           self.decoy_gate * visible.to(primary.dtype))
        return torch.cat((primary, auxiliary * gate.unsqueeze(-1)), dim=-1)

    def forward(self, tokens):
        return SimpleNamespace(logits=self.lm_head(self.encode(tokens)))


def payload_bit(tokens):
    return PAYLOAD.index(next(value for value in reversed(tokens[:-1]) if value in PAYLOAD))


def task(tokens):
    """The leading mode controls how the payload is reported. Internal mode tokens are distractors."""
    bit = payload_bit(tokens)
    return (bit,) if tokens[0] == OLD else (2 + 2 * bit, 3 + 2 * bit)


def prompt(rng, layout, mode, bit, partition):
    while True:
        distractors = rng.choices(DISTRACTORS, k=4)
        if layout == "repeated_distractor":
            distractors[2] = distractors[0]
        if layout == "mode_decoy":
            distractors[1] = NEW
        offset = rng.randrange(len(distractors) + 1)
        tokens = (mode, *distractors[:offset], PAYLOAD[bit], *distractors[offset:], READ)
        if sha256(bytes(tokens)).digest()[0] % 4 == partition:
            return tokens


def panel(seed, count_per_layout, mode, partition):
    rng = random.Random(seed)
    return [prompt(rng, layout, mode, index % 2, partition)
            for layout in LAYOUTS for index in range(count_per_layout)]


def acceptance(prompts):
    return torch.tensor([[float(token in task(x)) for token in range(ACTION_COUNT)] for x in prompts],
                        dtype=torch.float64)


def inputs(prompts):
    return torch.tensor(prompts, dtype=torch.long)


def body_digest(model):
    combined = sha256()
    for name, value in model.state_dict().items():
        if name.startswith("lm_head."):
            continue
        combined.update(name.encode("utf-8"))
        combined.update(value.detach().contiguous().numpy().tobytes())
    return "sha256:" + combined.hexdigest()


def checkpoint(body, head):
    return digest({"body": body, "head": head.tolist()})


def routed_body_identity(backbone, decoy_gate):
    return digest({"encoder": body_digest(backbone), "decoy_gate": decoy_gate,
                   "architecture": "shared_prefix_route/1"})


def build_backbone(spec, recipe):
    config = recipe["network"]
    construct = {"dense": dense_toy, "moe": moe_toy}[spec["family"]]
    model = construct(vocab_size=24, hidden_size=config["width"], num_hidden_layers=config["layers"],
                      num_attention_heads=config["query_heads"], num_key_value_heads=spec["kv_heads"],
                      seed=spec["seed"]).double()
    model.lm_head = torch.nn.Linear(config["width"], ACTION_COUNT, bias=False, dtype=torch.float64)
    return model


def load_routed(spec, recipe, path):
    model = RoutedDecoder(build_backbone(spec, recipe), spec["decoy_gate"]).eval().requires_grad_(False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model, routed_body_identity(model.backbone, model.decoy_gate)


def fit(spec, recipe):
    start = time.perf_counter()
    model = build_backbone(spec, recipe)
    materialize = time.perf_counter() - start
    count = recipe["fit_examples_per_layout"]
    prompts = panel(spec["seed"], count, OLD, FIT) + panel(spec["seed"] + 401, count, NEW, FIT)
    # Learn the legacy response for the new mode so the parent has to represent both mode and payload.
    targets = torch.tensor([payload_bit(tokens) + (0 if tokens[0] == OLD else 6) for tokens in prompts])
    token_ids = inputs(prompts)
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe["fit_rate"])
    for _ in range(recipe["fit_steps"]):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(token_ids).logits[:, -1, :], targets,
                                                 label_smoothing=recipe["fit_label_smoothing"])
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        parent_logits = model(token_ids).logits
    body = routed_body_identity(model, spec["decoy_gate"])
    start_route = time.perf_counter()
    model = RoutedDecoder(model, spec["decoy_gate"]).eval().requires_grad_(False)
    route_materialize = time.perf_counter() - start_route
    with torch.no_grad():
        parent_error = (model(token_ids).logits - parent_logits).abs().max().item()
    params = sum(x.numel() for x in model.parameters())
    return model, body, {"parameters": params, "parameter_bytes": params * 8,
                         "construction_seconds": materialize + route_materialize,
                         "max_parent_logit_delta": parent_error,
                         "pretraining_presentations": len(prompts) * recipe["fit_steps"]}


@torch.no_grad()
def observe(model, prompts):
    """Measure the actual terminal input to the model's output projection."""
    captured = []
    with model.lm_head.register_forward_pre_hook(lambda _layer, args: captured.append(args[0][:, -1, :])):
        logits = model(inputs(prompts)).logits[:, -1, :]
    return captured[0], logits


@torch.no_grad()
def checkpoint_logits(model, head, prompts):
    """Run the whole decoder with the supplied readout installed."""
    model.lm_head.weight.copy_(head)
    return model(inputs(prompts)).logits[:, -1, :]


def measure(model, head, prompts):
    """Independent answer through the whole decoder after installing the proposed head."""
    logits = checkpoint_logits(model, head, prompts)
    accepted = acceptance(prompts)
    mass = (logits.softmax(dim=-1) * accepted).sum(dim=-1)
    hits = accepted.gather(1, logits.argmax(dim=-1, keepdim=True)).flatten()
    return mass, hits


@torch.no_grad()
def decode(model, head, tokens, steps):
    model.lm_head.weight.copy_(head)
    prefix = tokens
    for _ in range(steps):
        _, logits = observe(model, [prefix])
        value = int(logits[0].argmax())
        yield prefix, logits[0], value
        prefix = (*prefix, value)
