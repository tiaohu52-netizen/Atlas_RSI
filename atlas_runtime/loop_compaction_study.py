"""Select and independently audit physically narrower loop decoders using external targets."""

import hashlib
import inspect
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import combinations
from pathlib import Path

import torch

from .contract.generated import schema_id
from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .cooperative_regions import transaction
from .loop_campaign_state import frozen_versions
from .loop_channels import (
    blocks,
    channel_recipes,
    compact_weights,
    narrowed,
    parameter_ledger,
    partitions,
    profile,
)
from .loop_internal import Boundary
from .loop_kernel import certified_binding
from .loop_layout import FixedLoopPlans
from .loop_reference import reference_logits, score, target_loss
from .loop_reference_stats import position_bins, position_contrasts, summarize
from .model_identity import state_sha256


def read_artifact(ref):
    if "path" not in ref:
        return ref
    data = Path(ref["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("referenced experiment artifact digest differs")
    return json.loads(data)


def kernel_certificate(value):
    if not value:
        return None
    doc = read_artifact(value)
    if doc.get("action") == "routing_kernel":
        return dict(
            accepted=doc["selection"]["accepted"],
            recipe=doc["selection"]["recipe"],
            evidence_sha256=digest(doc).removeprefix("sha256:"),
            anchor=doc["baseline"],
            provenance=doc["provenance"],
            loop_count=doc["protocol"]["loop_count"],
        )
    return doc


def channel_program(value):
    doc = read_artifact(value)
    return (
        doc["selection"]["recipe"]
        if doc.get("action") in ("channel_search", "readout_search", "width_refinement")
        else doc
    )


def check_source_overlap(cases, prior):
    fields = ("id", "unit", "tree", "normalized_prompt_sha256", "content_sha256")

    def keys(rows):
        return {(r["panel"], field, r[field]) for r in rows for field in fields if r.get(field)}

    if keys(prior) & keys(cases) or {(r["file"], r["row"]) for r in prior} & {
        (r["file"], r["row"]) for r in cases
    }:
        raise ValueError(
            "audit case shares an example, source row, prompt, tree or document with selection"
        )
    return 0


def disjoint_audit(cases, earlier, selection, recipe, extra=None):
    report = read_artifact(selection)
    if (
        report.get("action") not in ("channel_search", "readout_search", "width_refinement")
        or report["selection"]["recipe"]["id"] != recipe["id"]
        or report["provenance"]["manifest_sha256"] != earlier["sha256"]
    ):
        raise ValueError(
            "independent audit must identify its selection experiment and original source cohort"
        )
    before = Path(earlier["path"]).read_bytes()
    if hashlib.sha256(before).hexdigest() != earlier["sha256"]:
        raise ValueError("selection cohort bytes differ")
    prior = [json.loads(line) for line in before.splitlines()]
    overlapping = check_source_overlap(cases, prior)
    others = []
    for ref in extra or []:
        previous = read_artifact(ref)
        others.append(
            dict(
                manifest_sha256=ref["sha256"],
                units=len(previous),
                overlap=check_source_overlap(cases, previous),
            )
        )
    return dict(
        previous_units=len(prior),
        audit_units=len(cases),
        previous_token_sha256=earlier["sha256"],
        overlapping_units=overlapping,
        additional_exclusions=others,
    )


def certified_kernel(live, cert):
    if cert is None:
        return nullcontext()
    return certified_binding(live.loaded, live.device, cert, live.loaded.meta.get("loop_execution", {}).get("operators", {}))


class Measurement:
    def __init__(self, live, raw, cert, scope, emit, *, replay_edits=True):
        self.live, self.raw, self.emit = live, raw, emit
        self.boundary = Boundary(live.model, live.device)
        self.plans = FixedLoopPlans(live.model)
        self.layout = blocks(live.model, self.plans.text)
        self.states, self.identities = (
            frozen_versions(live, self.boundary.allowed, raw) if replay_edits else ({}, {})
        )
        self.active = "root"
        self.counts = defaultdict(Counter)
        self.position_bins = 0
        self.hash_arms = set()
        self.handoff_visits = {}
        self.n = 0
        for module, key in (
            (self.plans.text, "decoder_forwards"),
            (live.model.get_output_embeddings(), "output_head_calls"),
            (self.boundary.last, "loop_exit_visits"),
        ):

            def count(module, inputs, key=key):
                self.counts[self.active][key] += 1

            scope.callback(module.register_forward_pre_hook(count).remove)
        self.keep_tail = "logits_to_keep" in inspect.signature(live.model.forward).parameters
        scope.enter_context(isolate_torch_rng(live.model))
        self.kernel = scope.enter_context(certified_kernel(live, cert))

    @contextmanager
    def arm(self, label):
        old = self.active
        self.active = label
        try:
            yield
        finally:
            self.active = old

    def weights(self, name):
        return transaction(list(self.states[name].values()))

    def progress(self, **info):
        self.n += 1
        if self.emit:
            self.emit(self.n, info)

    def measure(self, cases, name, counts, results):
        panels = {}
        for count in counts:
            arm = f"{name}@{count}"
            losses = defaultdict(lambda: defaultdict(list))
            handoff_counter = getattr(self.plans.text, "_atlas_handoff_calls", {})
            # 没装 handoff 插桩 ⇒ 该 decoder 结构上不可能发生 transfer（不是缺测）；
            # 装了插桩时 counts 由 {"transfers": 0} 预置（loop_handoff_core.py 的创建点）。
            start_transfers = handoff_counter["transfers"] if handoff_counter else 0
            with self.arm(arm), self.plans.plan(count):
                for i, case in enumerate(cases):
                    if arm in self.hash_arms:
                        logits = reference_logits(
                            self.live.model,
                            self.live.device,
                            case["prefix_ids"],
                            case["target_ids"],
                            self.keep_tail,
                        )
                        r = target_loss(logits, case["target_ids"], self.raw["position_chunk"])
                        h = hashlib.sha256()
                        for slab in logits.split(self.raw["position_chunk"]):
                            h.update(slab.detach().contiguous().view(torch.uint8).cpu().numpy())
                        results[case["id"]].setdefault("full_logits", {})[arm] = dict(
                            sha256=h.hexdigest(), dtype=str(logits.dtype), shape=list(logits.shape)
                        )
                        del logits, slab
                    else:
                        r, _ = score(
                            self.live.model,
                            self.live.device,
                            case["prefix_ids"],
                            case["target_ids"],
                            self.raw["position_chunk"],
                            self.keep_tail,
                        )
                    per_token = r.pop("position_nll_nats")
                    if self.position_bins and name == "compact":
                        results[case["id"]].setdefault("position_bins", {})[arm] = position_bins(
                            per_token, self.position_bins
                        )
                    results[case["id"]]["scores"][arm] = r
                    losses[case["panel"]][case["group"]].append(r["mean_nll_nats"])
                    if (i + 1) % 32 == 0 or i + 1 == len(cases):
                        self.progress(arm=arm, measured=i + 1, total=len(cases))
            self.handoff_visits[arm] = (
                handoff_counter["transfers"] if handoff_counter else 0
            ) - start_transfers
            expected = Counter(
                decoder_forwards=len(cases),
                output_head_calls=len(cases),
                loop_exit_visits=count * len(cases),
            )
            if self.counts[arm] != expected:
                raise RuntimeError(f"observed decoder/head/loop executions differ in {arm}")
            panels[str(count)] = {
                panel: math.fsum(math.fsum(rows) / len(rows) for rows in strata.values())
                / len(strata)
                for panel, strata in losses.items()
            }
        return panels

    def ledger(self, counts):
        return {
            str(k): parameter_ledger(self.live.model, self.layout, self.plans.plans[k][0])
            for k in counts
        }

    def report(self, action, protocol, evidence, selection, n, cert):
        checksum = state_sha256(self.live.model, self.raw["fingerprint_chunk_bytes"])
        if self.counts["root"] or self.live.position or checksum != self.live.base_model_digest:
            raise RuntimeError("unexpected original-weight forward, emitted token or residual edit")
        return dict(
            schema=schema_id("loop_efficiency"),
            action=action,
            model=self.live.spec,
            baseline=self.identities,
            protocol=protocol,
            evidence=evidence,
            selection=selection,
            resources=dict(
                windows=n,
                decoder_forwards=sum(c["decoder_forwards"] for c in self.counts.values()),
                output_head_calls=sum(c["output_head_calls"] for c in self.counts.values()),
                root_forwards=self.counts["root"]["decoder_forwards"],
                emitted_tokens=self.live.position,
                by_arm=dict(self.counts),
                router_calls=dict(self.kernel["calls"]) if self.kernel else {},
            ),
            provenance=dict(
                restored_root_digest=checksum,
                manifest_sha256=self.raw["reference_corpus"]["sha256"],
                source_sha256=self.raw["sources"],
                tokenizer=self.raw["tokenizer"],
                kernel_evidence_sha256=cert["evidence_sha256"] if cert else None,
            ),
        )


def records(cases):
    return {
        c["id"]: {k: c[k] for k in ("id", "unit", "panel", "group")}
        | dict(target_tokens=len(c["target_ids"]), scores={})
        for c in cases
    }


def selection_key(run, reference):
    observed = run["panels"]
    losses = [
        v - reference[count][panel]
        for count, panels in observed.items()
        for panel, v in panels.items()
    ]
    gain = all(observed["2"][panel] < observed["1"][panel] for panel in observed["1"])
    worst = max(losses)
    eligible = worst <= 0 and gain
    two = math.fsum(observed["2"].values()) / len(observed["2"])
    return (not eligible, -run["drop"] if eligible else worst, two)


@torch.no_grad()
def search(live, raw, cases, protocol, cert, emit=None):
    fit, selected = partitions(cases, protocol)
    results = records(selected)
    ref, anchor, counts = protocol["reference"], protocol["anchor"], protocol["counts"]
    with ExitStack() as scope:
        m = Measurement(live, raw, cert, scope, emit)
        dense = m.ledger(counts)
        with m.weights(ref):
            reference = m.measure(selected, ref, counts, results)
        with m.weights(anchor):
            anchor_panels = m.measure(selected, anchor, counts, results)
            with m.arm("calibration"), m.plans.plan(protocol["fit_loop_count"]):
                features, positions = profile(
                    m.boundary,
                    m.layout,
                    fit,
                    live.device,
                    protocol["activation_positions_per_call"],
                )
            recipes = channel_recipes(m.layout, features, protocol)
            del features
            runs = []
            for drop in protocol["width_drops"]:
                for fold in (False, True):
                    name = f"{'fold' if fold else 'drop'}_{drop}"
                    with narrowed(m.layout, recipes[drop], fold, text_config=m.plans.text.config):
                        ledger = m.ledger(counts)
                        panels = m.measure(selected, name, counts, results)
                    runs.append(dict(name=name, drop=drop, fold=fold, ledger=ledger, panels=panels))
            chosen = min(runs, key=lambda v: selection_key(v, reference))
            layers = recipes[chosen["drop"]]
            program = dict(
                anchor_digest=m.identities[anchor]["digest"], fold=chosen["fold"], layers=layers
            )
            with narrowed(m.layout, layers, chosen["fold"], text_config=m.plans.text.config):
                child = state_sha256(live.model, raw["fingerprint_chunk_bytes"])
            recipe = dict(program, id=digest(program), child_digest=child)
        out = m.report(
            "channel_search",
            protocol,
            dict(
                dense_ledger=dense,
                calibration_units=[c["id"] for c in fit],
                activation_positions=positions,
                selection_units=list(results.values()),
                reference=reference,
                anchor=anchor_panels,
                alternatives=runs,
            ),
            dict(
                eligible=not selection_key(chosen, reference)[0], name=chosen["name"], recipe=recipe
            ),
            len(selected) + len(fit),
            cert,
        )
    return out


def verify_recipe(recipe, anchor):
    program = {k: recipe[k] for k in ("anchor_digest", "fold", "layers")}
    if "readout" in recipe:
        program["readout"] = recipe["readout"]
    if digest(program) != recipe["id"] or recipe["anchor_digest"] != anchor:
        raise ValueError("channel recipe identity or dense parent differs")


def audit_contrasts(rows, reference, anchor, protocol):
    def comparison(a, b):
        return summarize(rows, dict(protocol, reference_version=a, candidate_version=b))

    results = {}
    baselines = [reference, anchor] if anchor else [reference]
    versions = [*baselines, "compact"]
    for a, b in combinations(versions, 2):
        for n in (1, 2):
            results[f"{b}@{n} minus {a}@{n}"] = comparison(f"{a}@{n}", f"{b}@{n}")
    for name in versions:
        results[f"{name}@2 minus {name}@1"] = comparison(f"{name}@1", f"{name}@2")
    for name in baselines:
        results[f"compact@2 minus {name}@1"] = comparison(f"{name}@1", "compact@2")
    # Positive gain means that revisiting the loop lowers external target loss.
    derived = []
    for row in rows:
        gains = {}
        for name in versions:
            once, twice = (row["scores"][f"{name}@{k}"] for k in (1, 2))
            gains[name] = {k: once[k] - twice[k] for k in once}
        derived.append(dict(row, scores=gains))
    for name in reversed(baselines):
        panels = summarize(
            derived, dict(protocol, reference_version=name, candidate_version="compact")
        )
        for panel in panels.values():
            for group in [panel, *panel["strata"].values()]:
                group["mean_gain_nats"] = group.pop("mean_nll_nats")
                if "token_weighted_nll_nats" in group:
                    group["token_weighted_gain_nats"] = group.pop("token_weighted_nll_nats")
                group["candidate_smaller_gain"] = group.pop("candidate_lower")
                interval = group["interval"]
                interval["status"] = {
                    "lower_reference_loss": "smaller_second_pass_gain",
                    "higher_reference_loss": "larger_second_pass_gain",
                }.get(interval["status"], interval["status"])
        results[f"compact loop gain minus {name} loop gain"] = panels
    return results


@torch.no_grad()
def audit(live, raw, cases, protocol, cert, recipe, emit=None, prior=None):
    from .loop_reference_reuse import compact_contrasts, measure_baseline, reusable

    results = records(cases)
    ref, anchor, counts = protocol["reference"], protocol["anchor"], protocol["counts"]
    with ExitStack() as scope:
        m = Measurement(live, raw, cert, scope, emit)
        verify_recipe(recipe, m.identities[anchor]["digest"])
        dense = m.ledger(counts)
        indexed = reusable(prior, raw, m.identities, results)
        m.position_bins = protocol.get("position_bins", 0)
        with m.weights(ref):
            nr, vr = measure_baseline(m, cases, ref, counts, results, indexed)
        with m.weights(anchor):
            na, va = measure_baseline(m, cases, anchor, counts, results, indexed)
            with compact_weights(live.model, m.layout, recipe):
                child = state_sha256(live.model, raw["fingerprint_chunk_bytes"])
                if child != recipe["child_digest"]:
                    raise RuntimeError(
                        "reapplied channel program produced different stored weights"
                    )
                ledger = m.ledger(counts)
                m.measure(cases, "compact", counts, results)
        rows = list(results.values())
        contrasts = audit_contrasts(rows, ref, anchor, raw["protocol"])
        out = m.report(
            "channel_audit",
            protocol,
            dict(dense_ledger=dense, compact_ledger=ledger, rows=rows, contrasts=contrasts),
            dict(recipe_id=recipe["id"], child_digest=child),
            len(cases),
            cert,
        )
        out["resources"].update(reused_score_rows=nr + na, baseline_verification_forwards=vr + va)
        if m.position_bins:
            out["evidence"]["loop_by_reference_position"] = position_contrasts(
                rows, m.position_bins, raw["protocol"]
            )
        if indexed and nr and na:
            out["evidence"]["previous_compact"] = dict(
                child_digest=prior["selection"]["child_digest"],
                recipe_id=prior["selection"]["recipe_id"],
                report_identity=digest(prior),
                contrasts=compact_contrasts(rows, indexed, counts, raw["protocol"]),
            )
        return out
