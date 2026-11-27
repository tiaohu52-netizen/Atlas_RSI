"""Evidence-led selection of experiments on one resident causal model."""
from __future__ import annotations

from dataclasses import replace
import math
import statistics

from .cooperative_catalog import components, direction_operations
from .cooperative_edit import _arm, _decide, _fit_directions
from .cooperative_lineage import digest
from .cooperative_measure import Measurements, isolate_torch_rng
from .cooperative_regions import materialize, resolve_rectangles, transaction
from .cooperative_study import Case, Panel, fields, integer, items, number, text
from .parameter_edit import _digest
from .research_regions import screen
from .research_timing import HelperProfile, compile_helper, decode, paired


class Exhausted(Exception):
    pass


class Design:
    def __init__(self, raw):
        fields(raw, ("model", "device", "cases", "target_nll", "policy", "limits", "relative_radius"),
               "investigation", ("timing",))
        for key in ("model", "device"):
            text(raw[key], key)
        self.budget = fields(raw["limits"], ("max_forwards", "max_backwards", "max_elements",
                                             "max_candidates"), "limits")
        for key, v in self.budget.items():
            integer(v, 1, key)
        self.radius = number(raw["relative_radius"], "relative_radius")
        if self.radius <= 0:
            raise ValueError("relative_radius must be positive")
        self.policy = fields(raw["policy"], ("min_gain", "max_global_regression", "max_group_regression",
                                             "max_case_regression", "numeric_tolerance"), "policy")
        for key, v in self.policy.items():
            if number(v, key) < 0:
                raise ValueError(f"{key} must be nonnegative")
        self.cases = [Case.read(v) for v in items(raw["cases"], "cases")]
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("case IDs must be unique")
        self.panels = {s: Panel([c for c in self.cases if c.split == s], self.budget["max_forwards"])
                       for s in ("fit", "validation", "audit")}
        seen = set()
        self.targets = raw["target_nll"]
        if not isinstance(self.targets, dict) or any(number(v, "target_nll") <= 0 for v in self.targets.values()):
            raise ValueError("target_nll must map group names to positive mean target NLLs")
        self.timing = raw.get("timing")
        if self.timing is not None:
            fields(self.timing, ("target_seconds", "min_speedup", "max_logit_error", "pairs",
                                 "decode_tokens"), "timing")
            integer(self.timing["pairs"], 2, "timing.pairs")
            integer(self.timing["decode_tokens"], 1, "timing.decode_tokens")
            if (number(self.timing["target_seconds"], "target_seconds") <= 0
                    or number(self.timing["min_speedup"], "min_speedup") <= 1
                    or number(self.timing["max_logit_error"], "max_logit_error") < 0):
                raise ValueError("invalid timing targets")
        if not (self.targets or self.timing) or "decode_latency" in self.targets:
            raise ValueError("supply a goal group or timing; decode_latency is reserved for timing")
        for split, panel in self.panels.items():
            prefixes = set(panel.edges)
            if not panel.cases or seen & prefixes:
                raise ValueError("fit, validation and sealed audit need distinct conditioning prefixes")
            seen |= prefixes
            goals = {c.group for c in panel.cases if c.role == "goal"}
            if not self.targets.keys() <= goals or not any(c.role == "retain" for c in panel.cases):
                raise ValueError(f"{split} lacks a requested goal group or retention case")
        self.reserve = 0

    def check(self, key, cost):
        reserve = self.reserve if key == "max_forwards" else 0
        if cost + reserve > self.budget[key]:
            raise Exhausted(f"{key}={self.budget[key]}, requested {cost} with {reserve} reserved for audit")

    def focus(self, split, group):
        return Panel([c if c.group == group or c.role == "retain" else replace(c, role="retain")
                      for c in self.panels[split].cases], self.budget["max_forwards"])


def priorities(readings, targets, attempts, closed):
    """Relative unmet target with diminishing priority for repeatedly serviced objectives."""
    return sorted(((max(0.0, 1 - targets[g] / value) / (1 + attempts.get(g, 0)), g)
                   for g, value in readings.items() if g not in closed and value > targets[g]),
                  key=lambda pair: (-pair[0], pair[1]))


def _decision(invoke, design, group, split, base, trial, name, scale, region):
    panel = design.focus(split, group)
    arm = _arm(name, [region], scale, panel, trial)
    decision, request = _decide(invoke, split, panel, base, [arm], design.policy)
    return {"eligible": decision["selected"] == name, "decision": decision, "request": request}


class WeightSearch:
    def __init__(self, meter, group, mix, operations):
        self.meter, self.design, self.group, self.mix = meter, meter.study, group, mix
        self.ranked = None
        self.retry = None
        self.operations = operations
        self.reframe = None
        self.used = 0

    def propose(self, invoke, trace):
        import torch

        meter, design = self.meter, self.design
        fit = design.focus("fit", self.group)
        goals = [c for c in fit.cases if c.role == "goal"]
        if self.ranked is None:
            self.ranked, trace["screen"] = screen(meter, goals, self.mix, design.budget["max_elements"])
            self.ranked = list(self.ranked)
        if self.retry:
            patch_data, fraction = self.retry
            self.retry = None
            trace["basis"] = "shrink previous region after measured retention regression"
        else:
            if (not self.ranked and self.reframe is None) or not self.operations:
                return None
            if self.reframe is None:
                entry = self.ranked.pop(0)
                trace["basis"] = "largest remaining measured block bound"
            else:
                entry, previous = self.reframe
                trace["basis"] = "reopen the measured module in a wider input subspace"
                trace["prior_exclusion"] = previous
                self.reframe = None
            region = entry["region"]
            regions = resolve_rectangles(meter.live.model, [region], design.budget["max_elements"])
            key = region["id"]
            trace["address"] = region
            block = regions[key]
            meter.counters["editable_elements"] = max(meter.counters["editable_elements"], block.view.numel())
            scoped = Measurements(meter.live, design, regions)
            scoped.counters = meter.counters
            design.fit_goals = Panel(goals, design.budget["max_forwards"])
            protect = Panel([c for c in fit.cases if c.role == "retain"], design.budget["max_forwards"])
            scoped.panel(protect, anchors=True)
            design.search = {"rank": 1, "relative_cutoff": math.sqrt(math.ulp(1.0))}
            design.direction_operation = self.operations[self.used % len(self.operations)]
            self.used += 1
            parent = _digest(block.view)
            direction = _fit_directions(design, scoped, invoke, {key: parent}, self.mix)[key]
            fitted = direction["result"]
            trace["direction"] = direction
            if not fitted["terms"]:
                trace["reasons"] = ["no_projected_direction"]
                anchors = direction["request"]["preserve_rows"]
                width = region["cols"][1] - region["cols"][0]
                rank = (int(torch.linalg.matrix_rank(torch.tensor(anchors, dtype=torch.float64),
                            rtol=design.search["relative_cutoff"])) if anchors else 0)
                trace["protected_rank"] = rank
                if rank == width:
                    wider = [v for v in entry.get("alternatives", [])
                             if (v["region"]["cols"][1] - v["region"]["cols"][0]) > len(anchors)]
                    if wider:
                        self.reframe = (wider[0], {"address": region, "rank": rank, "anchors": len(anchors)})
                return False
            norm = block.view.detach().float().norm().item()
            if norm == 0:
                trace["reasons"] = ["zero_relative_radius_on_zero_block"]
                return False
            bound = design.radius * norm / math.hypot(*(t["coefficient"] for t in fitted["terms"]))
            patch_data = (block, fitted["terms"], parent, bound)
            fraction = 1.
        block, terms, parent, bound = patch_data
        scale = fraction * bound
        patch = materialize(block, terms, scale, parent)
        meter.counters["factor_materializations"] += 1
        actual = (patch.after.double() - block.view.detach().double()).norm().item()
        allowed = design.radius * block.view.detach().double().norm().item()
        if actual > allowed and actual > 0:
            scale *= 0.5 * allowed / actual
            patch = materialize(block, terms, scale, parent)
            meter.counters["factor_materializations"] += 1
            actual = (patch.after.double() - block.view.detach().double()).norm().item()
        trace.update(address=block.descriptor(), scale=scale, edit=patch.receipt(),
                     rounded_update_norm=actual, norm_limit=allowed)
        if actual > allowed or patch.before_digest == patch.after_digest:
            trace["reasons"] = ["rounded_update_outside_radius_or_identical"]
            return False
        return patch, scale, patch_data, fraction

    def feedback(self, result, data, fraction):
        row = result["decision"]["candidates"][0]
        ratios = [self.design.policy[policy] / row[field] for field, policy in
                  (("global_regression", "max_global_regression"), ("worst_group_regression", "max_group_regression"),
                   ("worst_retention", "max_case_regression"))
                  if row[field] > self.design.policy[policy] + self.design.policy["numeric_tolerance"]]
        if row["gain"] >= self.design.policy["min_gain"] and ratios and fraction == 1.:
            self.retry = (data, max(0.1, min(0.75, min(ratios))))


def investigate(live, design, goal):
    """No candidate modules, methods, ranks of layers or scale grid enter the request."""
    import torch
    meter = Measurements(live, design, {})
    fit, val, audit = (design.panels[s] for s in ("fit", "validation", "audit"))
    observations, rounds, winners, closed, attempts = {}, [], {}, {}, {}
    targets = dict(design.targets)
    reading = {}
    costs = meter.counters
    start_boundary = live.state()
    with isolate_torch_rng(live.model), components() as invoke:
        base, mix = meter.panel(fit)
        observations["fit_parent"] = base
        for g in targets:
            rows = [c for c in fit.cases if c.role == "goal" and c.group == g]
            reading[g] = math.fsum(base[c.id]["loss"] * c.weight for c in rows) / math.fsum(c.weight for c in rows)
        operations = direction_operations() if targets else []
        observations["direction_operations"] = operations
        weights = {g: WeightSearch(meter, g, mix, operations) for g in targets}
        helpers = []
        pair_cost = 0
        if design.timing:
            t = design.timing
            targets["decode_latency"] = t["target_seconds"]
            try:
                profile = HelperProfile(live.model)
                decode(meter, fit.cases[0].prefix, 1, profile)
                _, seconds, _ = decode(meter, fit.cases[0].prefix, t["decode_tokens"])
                reading["decode_latency"] = statistics.median(seconds)
                helpers = profile.ranked()
                observations["decode"] = {"seconds": seconds, "case": fit.cases[0].id,
                                          "profile": [h[0] for h in helpers]}
                pair_cost = 2 * (t["pairs"] + 1) * (1 + t["decode_tokens"])
            except (NotImplementedError, Exhausted) as exc:
                closed["decode_latency"] = str(exc)
        val_base = None
        for i in range(design.budget["max_candidates"]):
            ranking = priorities(reading, targets, attempts, closed)
            if not ranking:
                break
            _, g = ranking[0]
            attempts[g] = attempts.get(g, 0) + 1
            trace = {"round": i + 1, "objective": g, "priorities": dict((g, s) for s, g in ranking)}
            rounds.append(trace)
            name = f"trial-{i+1}"
            try:
                # A winner may be audited only after every next-trial decision is frozen.
                finalists = set(winners) | {g}
                n_weight = len(finalists - {"decode_latency"})
                design.reserve = ((1 + n_weight) * len(audit.edges) if n_weight else 0)
                if "decode_latency" in finalists:
                    design.reserve += pair_cost
                if g == "decode_latency":
                    if not helpers:
                        closed[g] = "no remaining observed model helper"
                        trace["reasons"] = [closed[g]]
                        continue
                    candidate, module, fn = helpers.pop(0)
                    trace["candidate"] = candidate
                    design.check("max_forwards", costs["forwards"] + pair_cost)
                    activate = compile_helper(module, fn)
                    costs["candidates"] += 1
                    try:
                        evidence = paired(meter, val.cases, design.timing, activate)
                    except (torch._dynamo.exc.TorchDynamoException, torch._inductor.exc.InductorError) as exc:
                        trace["reasons"] = ["compiler_unavailable_for_observed_helper"]
                        trace["error"] = str(exc)[:1400]
                        continue
                    winner = (name, activate)
                else:
                    search = weights[g]
                    proposal = search.propose(invoke, trace)
                    if proposal is None:
                        closed[g] = "no remaining writable region with observed sensitivity"
                        trace["reasons"] = [closed[g]]
                        continue
                    if proposal is False:
                        continue
                    patch, scale, data, fraction = proposal
                    if val_base is None:
                        val_base, _ = meter.panel(val)
                        observations["validation_parent"] = val_base
                    costs["candidates"] += 1
                    with transaction([patch]):
                        trial, _ = meter.panel(val)
                    evidence = _decision(invoke, design, g, "validation", val_base, trial, name, scale, patch.region.id)
                    winner = (name, patch, scale)
                    if not evidence["eligible"]:
                        search.feedback(evidence, data, fraction)
                trace["validation"] = evidence
                if evidence["eligible"]:
                    winners[g] = winner
                    closed[g] = "fixed for sealed audit"
            except (Exhausted, NotImplementedError) as exc:
                trace["reasons"] = [str(exc)]
                closed[g] = str(exc)
        pending = {g for _, g in priorities(reading, targets, attempts, closed)}
        closed.update({g: "round budget exhausted" for g in pending})
        design.reserve = 0
        frozen = {g: w[0] for g, w in winners.items()}
        audits = {}
        audit_base = None
        for g, winner in winners.items():
            if g == "decode_latency":
                audits[g] = paired(meter, audit.cases, design.timing, winner[1])
            else:
                name, patch, scale = winner
                if audit_base is None:
                    audit_base, _ = meter.panel(audit)
                    observations["audit_parent"] = audit_base
                with transaction([patch]):
                    trial, _ = meter.panel(audit)
                audits[g] = _decision(invoke, design, g, "audit", audit_base, trial, name, scale, patch.region.id)
    return {"goal": goal, "model": live.spec, "parent": start_boundary, "end": live.state(),
            "behavioral_evidence": "continuation likelihood on the supplied prefixes",
            "free_generation_capability": "undetermined",
            "targets": targets, "fit_readings": reading, "observations": observations,
            "rounds": rounds, "fixed_before_audit": frozen, "sealed_audit": audits,
            "stopped": closed, "counters": costs, "forwards": live.forward_calls,
            "limits": design.budget, "case_digest": digest([c.__dict__ for c in design.cases]),
            "uncertainty": "Finite declared continuations, sampled greedy decode prefixes and aligned tiles."}
