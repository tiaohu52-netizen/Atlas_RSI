"""Read complete recorded continuations with bounded logit storage and real growing virtual caches."""

import hashlib
import inspect
import math
from collections import Counter, defaultdict
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from .contract.generated import schema_id
from .cooperative_lineage import digest
from .loop_cache_witness import cache_snapshot
from .loop_graph_profile import graph_engine, implementation_digest, suspend_graph, validate_recipe
from .loop_graph_study import measured_scope
from .loop_handoff_speed import rotate
from .loop_layout import loop_plans
from .loop_reference_stats import summarize
from .nodes.generation import CacheLengthObservation, _split_output


def complete_panel(cases, protocol, timing):
    excluded = {r["unit"] for r in [timing["evidence"]["primer"], *timing["evidence"]["pairs"]]}
    groups = defaultdict(list)
    for c in cases:
        key = (c["panel"], c["group"])
        group = groups[key]
        if c["unit"] not in excluded:
            group.append(c)
    chosen = []
    n = protocol["per_stratum"]
    for key, items in sorted(groups.items()):
        if len(items) < n:
            raise ValueError(f"not enough distinct full-reference sources in {key}")
        chosen.extend(
            sorted(
                items,
                key=lambda c: hashlib.sha256((protocol["seed"] + "|" + c["id"]).encode()).digest(),
            )[:n]
        )
    return chosen


def stream_reference(model, device, case, chunk, fractions, progress=None):
    targets = case["target_ids"]
    if not targets or chunk < 1:
        raise ValueError(
            "full-reference measurement needs target tokens and a positive logit chunk"
        )
    indices = {int((len(targets) - 1) * f) for f in fractions}
    if not indices.issubset(range(len(targets))):
        raise ValueError("cache observations must be within the recorded continuation")
    options = {"use_cache": True, "return_dict": True}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        options["logits_to_keep"] = 1
    prefix = torch.tensor([case["prefix_ids"]], device=device, dtype=torch.long)
    fixed = torch.tensor([targets], device=device, dtype=torch.long)
    h = hashlib.sha256()
    buf, loss, reads = [], [], []
    cache = None
    clock = CacheLengthObservation()
    for i in range(len(targets)):
        inputs = prefix if i == 0 else fixed[:, i - 1 : i]
        result = model(input_ids=inputs, past_key_values=cache, **options)
        logits, cache, _ = _split_output(result)
        if cache is None or not torch.is_tensor(logits):
            raise NotImplementedError(
                "needs_backend: complete causal logits and an actual incremental cache"
            )
        row = logits[0, -1].detach()
        clock.observe(cache, inputs.shape[1])
        buf.append(row.clone() if logits.shape[1] != 1 else row)
        if i in indices:
            reads.append(dict(position=i, **cache_snapshot(cache, require_complete=True)))
        if len(buf) == chunk or i + 1 == len(targets):
            tile = torch.stack(buf)
            h.update(tile.contiguous().view(torch.uint8).cpu().numpy())
            losses = F.cross_entropy(
                tile.float(), fixed[0, i + 1 - len(buf) : i + 1], reduction="none"
            )
            loss.extend(losses.double().cpu().tolist())
            buf.clear()
            del tile, losses
        if progress and ((i + 1) % 128 == 0 or i + 1 == len(targets)):
            progress(i + 1)
    expected = len(case["prefix_ids"]) + len(targets) - 1
    if clock.length is None:
        raise NotImplementedError("needs_backend: observable cache token count or tensor growth")
    if clock.length != expected or not all(math.isfinite(v) for v in loss):
        raise RuntimeError("invalid final cache length or external token probability")
    return (
        dict(
            position_nll_nats=loss,
            sum_nll_nats=math.fsum(loss),
            mean_nll_nats=math.fsum(loss) / len(loss),
        ),
        dict(
            full_logits_sha256=h.hexdigest(),
            dtype=str(row.dtype),
            shape=[len(targets), row.numel()],
            cache_length=clock.length,
            cache_states=reads,
        ),
    )


@torch.no_grad()
def study(worker, raw, cases, protocol, audit, emit=None):
    if (
        audit["action"] != "decode_graph"
        or not audit["selection"]["accepted"]
        or not audit["provenance"]["selected_report"]
    ):
        raise ValueError(
            "complete replay requires a graph chosen and confirmed on separate sources"
        )
    if (
        audit["baseline"]["digest"] != raw["weight_digest"]
        or audit["baseline"]["program_id"] != raw.get("program_id")
        or audit["provenance"]["implementation_sha256"] != implementation_digest(audit["selection"]["recipe"].get("capture_regions"))
    ):
        raise ValueError("graph confirmation differs from these weights, program or implementation")
    recipe = audit["selection"]["recipe"]
    panel = complete_panel(cases, protocol, audit)
    count = protocol["loop_count"]
    other = protocol["comparison_count"]
    if count == other:
        raise ValueError("the loop contrast requires distinct physical execution counts")
    arms = {"normal": (count, False), "selected": (count, True), "comparison": (other, False)}
    loaded = worker.load(raw["model"])
    try:
        model = loaded.model
        plans = loop_plans(model)
        measured_scope(raw, model, plans)
        engine = graph_engine(loaded, plans, recipe["capture_warmups"], recipe.get("capture_regions"), worker.device)
        validate_recipe(model, plans, engine, recipe)
        counts = Counter()
        heads = Counter()
        rows = []
        active = None

        def counted(m, x):
            counts[active] += 1

        def headed(m, x):
            heads[active] += 1

        with ExitStack() as scope:
            scope.enter_context(suspend_graph(loaded))
            scope.enter_context(engine.mount(recipe["regions"]))
            scope.callback(plans.text.register_forward_pre_hook(counted).remove)
            scope.callback(model.get_output_embeddings().register_forward_pre_hook(headed).remove)
            for j, c in enumerate(panel):
                row = {k: c[k] for k in ("id", "unit", "panel", "group", "file", "row")}
                row.update(
                    target_tokens=len(c["target_ids"]),
                    prefix_tokens=len(c["prefix_ids"]),
                    order=rotate(list(arms), j),
                    scores={},
                    witnesses={},
                )
                for active in row["order"]:
                    visits, on = arms[active]
                    engine.active = set(recipe["groups"]) if on else set()
                    with plans.plan(visits):
                        score, witness = stream_reference(
                            model,
                            worker.device,
                            c,
                            protocol["logit_chunk"],
                            protocol["cache_fractions"],
                            (
                                lambda n: emit(
                                    j,
                                    dict(
                                        source_units=j,
                                        case=c["id"],
                                        arm=active,
                                        positions=n,
                                        total=len(c["target_ids"]),
                                    ),
                                )
                            )
                            if emit
                            else None,
                        )
                    row["scores"][active] = score
                    row["witnesses"][active] = witness
                rows.append(row)
            calls = dict(engine.calls)
        exact = all(
            r["witnesses"]["normal"] == r["witnesses"]["selected"]
            and r["scores"]["normal"] == r["scores"]["selected"]
            for r in rows
        )
        contrast = summarize(
            rows, dict(protocol, reference_version="comparison", candidate_version="selected")
        )
        measured_scope(raw, model, plans)
        return dict(
            schema=schema_id("loop_efficiency"),
            action="graph_reference",
            model=raw["model"],
            baseline=audit["baseline"],
            protocol=protocol,
            evidence=dict(
                rows=rows,
                loop_contrast=contrast,
                complete_distributions_equal=exact,
                graph_calls=calls,
            ),
            # engine.calls 是只增的 Counter（loop_cuda_graph 的 counted("replays")）：
            # 缺席 = 一次重放都没发生 ⇒ 不接受，而不是把缺测折成 0。
            selection=dict(accepted=exact and bool(calls.get("replays")), recipe=recipe),
            resources=dict(
                windows=len(rows),
                target_positions=sum(r["target_tokens"] for r in rows),
                decoder_forwards=sum(counts.values()),
                output_head_calls=sum(heads.values()),
                by_arm=dict(counts),
                head_by_arm=dict(heads),
                emitted_tokens=0,
                root_forwards=0,
            ),
            provenance=dict(
                manifest_sha256=raw["reference_corpus"]["sha256"],
                audit_report=digest(audit),
                source_sha256=raw["sources"],
            ),
        )
    finally:
        worker.unload(raw["model"])
