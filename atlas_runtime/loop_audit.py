"""Replay the frozen allocation policies against matched, unseen free responses."""

from __future__ import annotations

import math
import time

import numpy as np
from .cooperative_lineage import digest
from .contract.generated import schema_id
from .loop_benchmark import check_cases, panel_digest, score, station
from .loop_policy import calculators, features, normalize


def predict(decoder, ids, case, program, invoke):
    decoder.sync()
    start = time.perf_counter()
    if program["kind"] == "static":
        count = program["count"]
        response = decoder.measured(case, ids, count, capture=False)
    elif program["kind"] == "readout":
        shortest = decoder.counts[0]
        with decoder.plan(shortest):
            state, matrix, _, _ = decoder.prefill(ids, True)
            x = normalize(features(invoke, matrix, len(ids), program["formulas"]), program["scale"])
            logits = np.asarray(program["weights"]) @ x
            if logits.shape != (len(decoder.counts),) or not np.isfinite(logits).all():
                raise ValueError("readout returned invalid plan logits")
            count = decoder.counts[int(logits.argmax())]
            if count == shortest:
                response = decoder.complete(ids, state, case["max_tokens"])
            del state
        if count != shortest:
            response = decoder.measured(case, ids, count, capture=False)
        response["correct"] = score(case, response["text"], response["ended"])
    else:
        raise ValueError("unknown frozen program")
    decoder.sync()
    return {
        "count": count,
        "seconds": time.perf_counter() - start,
        "correct": response["correct"],
        "ended": response["ended"],
        "text": response["text"],
        "tokens": response["tokens"],
    }


def paired_summary(rows, name, reference):
    rows = [(r["outputs"][name], r["outputs"][reference]) for r in rows]
    gains = sum(a["correct"] and not b["correct"] for a, b in rows)
    losses = sum(b["correct"] and not a["correct"] for a, b in rows)
    discordant = gains + losses
    p = min(
        1.0,
        2 * sum(math.comb(discordant, i) for i in range(min(gains, losses) + 1)) / (2**discordant),
    )
    return {
        "n": len(rows),
        "correct": sum(a["correct"] for a, b in rows),
        "reference_correct": sum(b["correct"] for a, b in rows),
        "new_correct": gains,
        "new_failures": losses,
        "censored": sum(not a["ended"] for a, b in rows),
        "exact_paired_p": p,
        "end_to_end_speed_ratio": sum(b["seconds"] for a, b in rows)
        / sum(a["seconds"] for a, b in rows),
    }


def audit(worker, req, emit=None):
    cases, policy = req["cases"], req["policy"]
    check_cases(cases)
    if (
        policy.get("schema") != schema_id("loop_policy")
        or policy["decision"] != "frozen_before_audit"
        or policy["digest"] != digest({k: v for k, v in policy.items() if k != "digest"})
        or not cases
        or any(c["split"] != "audit" for c in cases)
        or set(c["id"] for c in cases) & set(policy["development_ids"])
        or {digest(c["prompt"].strip()) for c in cases} & set(policy["development_prompts"])
    ):
        raise ValueError("audit needs a frozen policy and fresh prompts")
    if (
        req["calibration"]["id"] not in policy["development_ids"]
        or digest(req["calibration"]["prompt"].strip()) not in policy["development_prompts"]
    ):
        raise ValueError("compiler warmup must use a development prompt")
    rows = []
    with (
        station(
            worker, req["model"], req["calibration"] if req["compile_measured_helper"] else None
        ) as (decoder, ident, compiler),
        calculators() as invoke,
    ):
        if ident != policy["identity"] or decoder.counts != policy["counts"]:
            raise ValueError("model or physical execution plans changed after development")
        programs = {
            "stock": {"kind": "static", "count": decoder.full},
            "builtin": policy["builtin"]["selected"],
            "expanded": policy["expanded"]["selected"],
        }
        # If validation preferred a constant, still evaluate the preselected learned readout
        # as a diagnostic. It can never replace the validation winner on audit.
        learned = policy["expanded"]["best_measured_readout"]
        if programs["expanded"]["kind"] == "static" and learned is not None:
            programs["diagnostic_readout"] = learned
        ids_by_program = {
            k: digest({f: v for f, v in p.items() if f != "validation"})
            for k, p in programs.items()
        }
        warm = decoder.prompt(req["calibration"])
        for p in {v: k for k, v in ids_by_program.items()}.values():
            predict(decoder, warm, {**req["calibration"], "max_tokens": 2}, programs[p], invoke)
        names = list(programs)
        for i, case in enumerate(cases):
            ids = decoder.prompt(case)
            order = names[i % len(names) :] + names[: i % len(names)]
            measured, output = {}, {}
            for name in order:
                signature = ids_by_program[name]
                if signature not in measured:
                    measured[signature] = predict(decoder, ids, case, programs[name], invoke)
                output[name] = measured[signature]
            rows.append(
                {
                    "id": case["id"],
                    "source": case["source"],
                    "group": case["group"],
                    "answers": case["answers"],
                    "order": order,
                    "outputs": output,
                }
            )
            if emit:
                emit(
                    {
                        "observe": {
                            "node": "loop_audit.completed",
                            "status": "ok",
                            "value": len(rows),
                            "unit": "case",
                            "sample_count": len(rows),
                            "meta": {"case_id": case["id"], "forwards": decoder.forwards},
                        }
                    }
                )
        forwards = decoder.forwards
    summaries = {name: paired_summary(rows, name, "stock") for name in names if name != "stock"}
    groups = {
        g: {n: paired_summary([r for r in rows if r["group"] == g], n, "stock") for n in summaries}
        for g in sorted({r["group"] for r in rows})
    }
    comparison = paired_summary(rows, "expanded", "builtin")
    result = summaries["expanded"]
    meets_gate = (
        result["new_correct"] - result["new_failures"] >= req["min_correct_gain"]
        and result["new_failures"] <= req["max_new_failures"]
        and result["end_to_end_speed_ratio"] > 1.0
    )
    return {
        "schema": schema_id("loop_policy_audit"),
        "identity": ident,
        "policy_digest": policy["digest"],
        "cases_digest": panel_digest(cases),
        "programs": ids_by_program,
        "rows": rows,
        "groups": groups,
        "versus_stock": summaries,
        "versus_without_new_formulas": comparison,
        "sample_gate_passed": meets_gate,
        "min_correct_gain": req["min_correct_gain"],
        "max_new_failures": req["max_new_failures"],
        "compiler": compiler,
        "n_forward": forwards,
        "scope": "Single resident checkpoint. Paired free responses and observed latency on this finite panel. The readout selects a loop schedule. Base weights were held fixed.",
    }
