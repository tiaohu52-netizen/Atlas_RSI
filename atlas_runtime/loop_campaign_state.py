"""Byte-exact original, seed and cumulative states of one resident model."""

from __future__ import annotations

from copy import copy
from types import SimpleNamespace

import torch
from .cooperative_lineage import digest
from .cooperative_patch import export_patch, next_chain
from .cooperative_regions import Replacement, resolve_rectangles, transaction
from .model_identity import state_sha256
from .parameter_edit import _digest


def frozen_versions(live, allowed, raw):
    if live.base_model_digest != raw["root_digest"]:
        raise ValueError("loaded model differs from the declared original")
    bank = Weights(live, dict(raw, campaign={"max_regions": raw["max_regions"]}))
    states = {}
    identities = {}
    for v in raw["versions"]:
        states[v["name"]] = bank.load_verified(allowed, v["patch"], v["digest"])
        identities[v["name"]] = dict(digest=v["digest"], patch_id=v["patch"]["id"])
    return states, identities


class Weights:
    def __init__(self, live, config):
        self.live = live
        self.config = config
        self.regions = {}
        self.original = {}
        self.hashes = {}
        self.by_module = dict(live.model.named_modules())

    def remember(self, region):
        key = region.id
        if key not in self.regions:
            self.regions[key] = region
            self.original[key] = region.view.detach().clone()
            self.hashes[key] = _digest(self.original[key])
        elif self.regions[key].descriptor() != region.descriptor():
            raise ValueError("ambiguous physical region identity")

    def seed(self, allowed):
        settings = self.config["campaign"]
        return self.load_verified(
            allowed, settings["initial_patch"], settings["initial_model_digest"]
        )

    def load_verified(self, allowed, patch, model_digest):
        settings = self.config["campaign"]
        blocks = patch["blocks"]
        specs = [{k: b[k] for k in ("id", "parameter", "rows", "cols")} for b in blocks]
        total = sum((b["rows"][1] - b["rows"][0]) * (b["cols"][1] - b["cols"][0]) for b in blocks)
        if len(blocks) > settings["max_regions"] or any(
            (b["rows"][1] - b["rows"][0]) * (b["cols"][1] - b["cols"][0])
            > self.config["max_elements"]
            for b in blocks
        ):
            raise ValueError("initial patch exceeds campaign physical limits")
        regions = resolve_rectangles(self.live.model, specs, total)
        if any(r.module not in allowed for r in regions.values()):
            raise ValueError("initial patch edits a module outside the declared physical loop")
        for r in regions.values():
            self.remember(r)
        undo = [
            Replacement(
                regions[b["id"]],
                b["after_digest"],
                self.original[b["id"]],
                b["before_digest"],
            )
            for b in blocks
        ]
        receiver = copy(self.live)
        receiver.restore(
            patch, sum(r.view.numel() * r.view.element_size() for r in regions.values())
        )
        try:
            if state_sha256(receiver.model, self.config["fingerprint_chunk_bytes"]) != model_digest:
                raise ValueError(
                    "replayed starting model differs from the declared child checkpoint"
                )
            return {
                b["id"]: Replacement(
                    regions[b["id"]],
                    b["before_digest"],
                    regions[b["id"]].view.detach().clone(),
                    b["after_digest"],
                )
                for b in blocks
            }
        finally:
            with transaction(undo, commit=True):
                pass

    def current(self, state, key):
        return state[key].after if key in state else self.original[key]

    def check_radius(self, state):
        for key, edit in state.items():
            origin = self.original[key].double()
            if (edit.after.double() - origin).norm().item() > self.config[
                "relative_radius"
            ] * origin.norm().item():
                raise ValueError("frozen direction exceeds the declared region radius")

    def difference(self, before, after):
        edits = []
        for k in sorted(before.keys() | after.keys()):
            old = before[k].after_digest if k in before else self.hashes[k]
            new = after[k].after_digest if k in after else self.hashes[k]
            if old != new:
                edits.append(Replacement(self.regions[k], old, self.current(after, k), new))
        return edits

    def apply_coefficients(self, state, basis, coefficients):
        deltas = {}
        for coefficient, entry in zip(coefficients, basis, strict=True):
            if coefficient == 0.0:
                continue
            for k, v in entry["delta"].items():
                if k not in deltas:
                    deltas[k] = torch.zeros_like(v)
                deltas[k].add_(v, alpha=coefficient)
        result = dict(state)
        for k, delta in deltas.items():
            original = self.original[k]
            after = (self.current(state, k).to(delta.dtype) + delta).to(original.dtype)
            if not torch.isfinite(after).all().item():
                raise ValueError("nonfinite joint write")
            if (after.double() - original.double()).norm().item() > self.config[
                "relative_radius"
            ] * original.double().norm().item():
                return None
            after_digest = _digest(after)
            if after_digest == self.hashes[k]:
                result.pop(k, None)
            else:
                result[k] = Replacement(self.regions[k], self.hashes[k], after, after_digest)
        if len(result) > self.config["campaign"]["max_regions"]:
            return None
        return result

    def package(self, base, chain, before, after, proposal):
        edits = self.difference(before, after)
        if not edits:
            raise ValueError("cannot export an empty checkpoint")
        parent = SimpleNamespace(
            base_model_digest=base,
            weight_chain=chain,
            weight_digest_kind="torch_state_sha256",
        )
        following = next_chain(chain, [e.receipt() for e in edits])
        program = export_patch(parent, proposal, edits, following)
        parent.weight_chain = following
        undo = self.difference(after, before)
        inverse = export_patch(
            parent, proposal, undo, next_chain(following, [e.receipt() for e in undo])
        )
        return program, inverse

    def state_id(self, state):
        return digest(
            {
                "base": self.live.base_model_digest,
                "blocks": [[k, state[k].after_digest] for k in sorted(state)],
            }
        )

    def from_root(self, state, fraction):
        if not 0 <= fraction <= 1:
            raise ValueError("root interpolation must stay on the observed segment")
        result = {}
        for k, p in state.items():
            origin = self.original[k]
            after = torch.lerp(origin.double(), p.after.double(), fraction).to(origin.dtype)
            h = _digest(after)
            if h != self.hashes[k]:
                result[k] = Replacement(p.region, self.hashes[k], after, h)
        return result
