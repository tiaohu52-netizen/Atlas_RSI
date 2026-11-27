"""Validate a bounded edit study and index the causal prediction edges in each partition."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

from .contract.generated import schema_id


def fields(value, names, where, optional=()):
    if not isinstance(value, dict) or not set(names) <= value.keys() <= set((*names, *optional)):
        raise ValueError(f"invalid {where} fields; required: {', '.join(names)}")
    return value


def text(value, where):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a nonempty string")
    return value


def integer(value, minimum, where):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{where} must be an integer >= {minimum}")
    return value


def number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where} must be finite")
    return value


def items(value, where):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where} must be a nonempty list")
    return value


def interval(value, where):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{where} requires a half-open pair")
    start = integer(value[0], 0, where)
    end = integer(value[1], start + 1, where)
    return start, end


def tokens(value, where):
    return tuple(integer(v, 0, where) for v in items(value, where))


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    role: str
    group: str
    weight: float
    prefix: tuple
    paths: tuple
    reference: tuple | None

    @classmethod
    def read(cls, raw):
        fields(raw, ("id", "split", "role", "group", "weight", "input_ids", "position", "accepted"),
               "case", ("reference_weights",))
        ident = text(raw["id"], "case.id")
        split, role = raw["split"], raw["role"]
        if split not in ("fit", "validation", "audit") or role not in ("goal", "retain"):
            raise ValueError(f"{ident}: unsupported split or role")
        sequence = tokens(raw["input_ids"], "input_ids")
        pos = integer(raw["position"], 0, "position")
        if pos >= len(sequence):
            raise ValueError(f"{ident}: conditioning position outside input")
        paths = tuple(tokens(path, "accepted path") for path in items(raw["accepted"], "accepted"))
        ordered = sorted(paths)
        if any(b[:len(a)] == a for a, b in zip(ordered, ordered[1:])):
            raise ValueError(f"{ident}: accepted trajectories must form a distinct prefix-free set")
        reference = raw.get("reference_weights")
        if reference is not None:
            reference = tuple(number(x, "reference weight") for x in items(reference, "reference_weights"))
            if (len(reference) != len(paths) or min(reference) < 0 or
                    abs(math.fsum(reference) - 1.0) > math.ulp(1.0)):
                raise ValueError(f"{ident}: reference_weights must be a probability per trajectory, summing to one")
        weight = number(raw["weight"], "case.weight")
        if weight <= 0:
            raise ValueError("case.weight must be positive")
        return cls(ident, split, role, text(raw["group"], "case.group"), weight,
                   sequence[:pos + 1], paths, reference)

    def edges(self, path):
        for i, token in enumerate(path):
            yield self.prefix + path[:i], token

    def descriptor(self):
        return {key: getattr(self, key) for key in ("id", "split", "role", "group", "weight")}


class Panel:
    def __init__(self, cases, max_prefixes):
        self.cases = tuple(cases)
        self.edges = {}
        self.fit_anchors = {}
        for case in self.cases:
            for path in case.paths:
                if len(path) > max_prefixes:
                    raise ValueError("trajectory length exceeds max_forwards")
                for prefix, token in case.edges(path):
                    self.edges.setdefault(prefix, set()).add(token)
                    if len(self.edges) > max_prefixes:
                        raise ValueError("distinct trajectories exceed max_forwards")
            if case.split == "fit" and case.role == "retain":
                self.fit_anchors.setdefault(case.prefix, []).append(case.id)


class Study:
    def __init__(self, raw, live):
        fields(raw, ("schema", "id", "source", "regions", "cases", "search", "policy", "budget"),
               "study", ("references", "lineage", "origin_revision"))
        if raw["schema"] != schema_id("cooperative_edit_study"):
            raise ValueError("unsupported cooperative study schema")
        self.id = text(raw["id"], "study.id")
        text(raw["source"], "study.source")
        self.lineage, self.origin_revision = raw.get("lineage"), raw.get("origin_revision")
        if (self.lineage is None) != (self.origin_revision is None):
            raise ValueError("lineage and origin_revision must be supplied together")
        if self.lineage is not None:
            text(self.lineage, "lineage")
            integer(self.origin_revision, 0, "origin_revision")
        self.references = raw.get("references")
        if self.references is not None:
            keys = ("model", "base_model_digest", "tokenizer_id", "corpus_id", "corpus_fingerprint",
                    "stream_sha256", "ideal_digest", "ideal_traj_digest")
            fields(self.references, keys, "references")
            for key in keys:
                text(self.references[key], f"references.{key}")
            if (self.references["model"] != live.spec or not live.base_model_digest or
                    self.references["base_model_digest"] != live.base_model_digest):
                raise ValueError("reference model identity differs from this resident model")
            if live.weight_digest_kind != "torch_state_sha256":
                raise ValueError("reference model identity needs the full fingerprint; open with fingerprint_chunk_bytes")
        self.regions = items(raw["regions"], "regions")
        self.budget = fields(raw["budget"], ("max_forwards", "max_backwards", "max_elements", "max_candidates"), "budget")
        for key, value in self.budget.items():
            integer(value, 1, key)
        self.search = fields(raw["search"], ("scales", "max_order", "rank", "relative_cutoff"),
                             "search", ("direction_operation",))
        self.direction_operation = text(self.search.get("direction_operation", "recursion.edit_direction"),
                                        "search.direction_operation")
        scales = items(self.search["scales"], "scales")
        for s in scales:
            number(s, "scale")
        if len(set(scales)) != len(scales):
            raise ValueError("scales must be distinct")
        self.scales = tuple(scales)
        self.order = integer(self.search["max_order"], 1, "max_order")
        if self.order > len(self.regions):
            raise ValueError("max_order exceeds the number of regions")
        integer(self.search["rank"], 1, "rank")
        if not 0 <= number(self.search["relative_cutoff"], "relative_cutoff") < 1:
            raise ValueError("relative_cutoff must lie in [0,1)")
        self.policy = fields(raw["policy"], ("min_gain", "max_global_regression", "max_group_regression",
                                             "max_case_regression", "numeric_tolerance"), "policy")
        for k, v in self.policy.items():
            if number(v, k) < 0:
                raise ValueError(f"{k} must be nonnegative")
        self.candidates = 0
        for order in range(1, self.order + 1):
            self.candidates += len(scales) * math.comb(len(self.regions), order)
            self.check("max_candidates", self.candidates)
        self.cases = [Case.read(c) for c in items(raw["cases"], "cases")]
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("case ids must be distinct")
        self.panels = {s: Panel((c for c in self.cases if c.split == s), self.budget["max_forwards"])
                       for s in ("fit", "validation", "audit")}
        seen = {}
        for split, panel in self.panels.items():
            if split == "audit" and not panel.cases:
                continue
            if {c.role for c in panel.cases} != {"retain", "goal"}:
                raise ValueError(f"{split} requires both goal and retain cases")
            for prefix, next_tokens in panel.edges.items():
                for token in next_tokens:
                    if (prefix, token) in seen:
                        raise ValueError(f"teacher-forced edge shared between splits {seen[prefix, token]} and {split}")
                    seen[prefix, token] = split
        self.fit_goals = Panel((c for c in self.panels["fit"].cases if c.role == "goal"),
                               self.budget["max_forwards"])
        self.check("max_backwards", len(self.fit_goals.edges))
        # Baseline + gradient replays + baseline and trials + sealed baseline and winner.
        self.planned_forwards = (len(self.panels["fit"].edges) + len(self.fit_goals.edges)
                                 + (1 + self.candidates) * len(self.panels["validation"].edges)
                                 + 2 * len(self.panels["audit"].edges))
        self.check("max_forwards", self.planned_forwards)

    def check(self, key, cost):
        if cost > self.budget[key]:
            raise ValueError(f"study requires {cost}, exceeding {key}={self.budget[key]}")

    def groups(self, names):
        for order in range(1, self.order + 1):
            yield from combinations(names, order)
