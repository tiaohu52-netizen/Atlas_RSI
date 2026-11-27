"""Separate physical parameter effects from the numerical effect of resetting decoder state."""
from collections import Counter
import math
import time

import numpy as np
import torch

from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .full_document_likelihood import _documents
from .live_generation import LiveGeneration
from .loop_cache_witness import cache_snapshot
from .state_control import actions
from .state_policy_evaluation import read_bank
from .transfer_fit import fixed_parent
from .weight_coordinates import WeightCoordinates


def _panel(req):
    edit = req["edit"]
    panel = req["documents"]
    with np.load(req["bank"]["path"], allow_pickle=False) as artifact:
        expected = dict(parent_sha256=edit["expected_base_digest"], edit_sha256=edit["expected_candidate_sha256"],
                        panel_sha256=panel["sha256"].removeprefix("sha256:"))
        for name, value in expected.items():
            if artifact[name].item() != value:
                raise ValueError(f"response bank belongs to a different {name}")
    bank = read_bank(req["bank"])
    policy = req["policy"].get("policy", req["policy"])
    levels = actions(policy, bank.names, bank.x)
    names = req["selected_documents"]
    if not names or len(set(names)) != len(names):
        raise ValueError("select distinct complete documents")
    selected = set(names)
    result = []
    for i, (name, tokens) in enumerate(_documents(panel)):
        if i >= len(bank.ids) or bank.ids[i] != name:
            raise ValueError("document order differs from frozen observations")
        if name not in selected:
            continue
        start, stop = bank.offsets[i:i+2]
        schedule = levels[start:stop].tolist()
        if len(schedule) != len(tokens)-1:
            raise ValueError("expected one measured decision per causal boundary")
        columns = [bank.alphas.index(a) for a in schedule]
        old_delta = bank.loss[np.arange(start, stop), columns] - bank.loss[start:stop, bank.alphas.index(0.)]
        result.append((name, tokens, schedule, old_delta))
    if len(result) != len(selected):
        raise ValueError("selected documents absent from registered panel")
    return result, digest(policy)


def _run(loaded, req, device, journal, tokens, schedule, arm, captures, stamps):
    edit = req["edit"]
    live = LiveGeneration("kv-edit-study", req["model"], loaded, device, tokens[:1], None, True,
                          observe={"vocab_chunk_size": req["vocab_block"], "top_k": 0,
                                   "last_position_only": req.get("last_position_only", False)})
    changed_weights = arm in ("edit_reset", "edit_reuse")
    reset = arm in ("edit_reset", "parent_reset")
    nll = []
    observed = {}
    modes = Counter()
    physical = 0
    previous = 0.
    previous_key = stamps[0.]
    started = time.monotonic()
    for pos, (target, level) in enumerate(zip(tokens[1:], schedule, strict=True)):
        if level != previous:
            key = stamps[level]
            if key != previous_key:
                physical += 1
                if changed_weights:
                    journal.apply([level*x for x in edit["candidate_point"]])
                if reset:
                    live.invalidate_predictions()
            previous = level
            previous_key = key
        value = live.step(False, reference_token=target, hash_logits=pos in captures)
        modes[value["forward"]] += 1
        if value["forward"] not in ("decode", "prefill"):
            raise NotImplementedError("needs_backend: model must return verifiable KV in the ordinary live path")
        nll.append(value["reference_nll_nats"])
        if pos in captures:
            cache = cache_snapshot(live._past, require_complete=True)
            observed[str(pos)] = {"cache": cache["sha256"], "structure": cache["metadata_sha256"],
                                  "cache_storage_bytes": cache["unique_storage_bytes"],
                                  "logits": value["full_logits_sha256"], "level": level,
                                  "tensors": sum(cache["tensors"].values())}
    if changed_weights:
        journal.apply([0.]*len(edit["candidate_point"]))
    return np.array(nll), dict(forwards=live.forward_calls, modes=dict(modes), switches=physical,
                               seconds=time.monotonic()-started, samples=observed)


def _contrast(measured, frozen):
    parent, reset, edit, reuse = (measured[s] for s in ("parent", "parent_reset", "edit_reset", "edit_reuse"))
    values = dict(deployment=edit-parent, physical_matched=edit-reset, reset_only=reset-parent,
                  uninterrupted_trial=reuse-parent, fixed_shape=frozen, deployment_minus_fixed=edit-parent-frozen)
    residual = values["deployment"] - (values["physical_matched"] + values["reset_only"])
    return {k:float(v.mean()) for k,v in values.items()}, float(np.abs(residual).max())


@torch.no_grad()
def study(loaded, req, device, on_document=None):
    """The deliberately uninvalidated arm is an isolated research intervention, never a live-session default."""
    panel, policy_hash = _panel(req)
    edit = req["edit"]
    fractions = req["cache_sample_fractions"]
    if (not fractions or any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1 for x in fractions)
            or edit["expected_weight_chain"] != edit["expected_base_digest"]):
        raise ValueError("supply cache probe fractions in [0,1] and a fixed parent chain")
    records = []
    levels = sorted({0., 1.} | {a for _,_,schedule,_ in panel for a in schedule})
    with fixed_parent(loaded, req["fingerprint_chunk_bytes"], edit["expected_base_digest"]), isolate_torch_rng(loaded.model):
        with WeightCoordinates(loaded.model, edit["axes"], req["tile_elements"], req.get("journal","cpu")) as journal:
            stamps = {}
            for a in levels:
                journal.apply([a*x for x in edit["candidate_point"]])
                receipts = journal.receipts()
                stamps[a] = digest(receipts)
                if a==1. and stamps[a]!=edit["expected_candidate_sha256"]:
                    raise ValueError("candidate storage differs from the frozen intervention")
            journal.apply([0.]*len(edit["candidate_point"]))
            for name,tokens,schedule,frozen in panel:
                captures = {int(f*(len(schedule)-1)) for f in fractions}
                measured, traces = {}, {}
                for arm in ("parent", "parent_reset", "edit_reset", "edit_reuse"):
                    measured[arm], traces[arm] = _run(loaded, req, device, journal, tokens, schedule,
                                                       arm, captures, stamps)
                stats, error = _contrast(measured, frozen)
                record = dict(document=name, targets=len(schedule), action_counts=dict(Counter(schedule)),
                              schedule_sha256=digest(schedule), mean_delta_nll=stats,
                              max_decomposition_error=error, executions=traces)
                if req.get("include_token_losses"):
                    record["nll"] = {k:v.tolist() for k,v in measured.items()}
                records.append(record)
                if on_document is not None:
                    on_document(name, len(records), len(schedule))
    return dict(parent_sha256=edit["expected_base_digest"], edit_sha256=edit["expected_candidate_sha256"],
                policy_sha256=policy_hash, bank_sha256=req["bank"]["sha256"], panel_sha256=req["documents"]["sha256"],
                parent_restored=True, emitted_tokens=0, documents=records, amplitude_receipts=stamps)
