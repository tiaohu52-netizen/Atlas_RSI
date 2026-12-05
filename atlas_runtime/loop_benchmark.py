"""Matched, free-generation measurements on an officially configurable looped decoder."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
from decimal import Decimal
import hashlib
from pathlib import Path
import re
import time

from .adapters import registry
from .cooperative_lineage import digest
from .loop_layout import FixedLoopPlans
from .nodes.cache_length import reported_length
from .nodes.generation import CacheLengthObservation, _call_forward, _last_logits, _split_output


def max_logit_error(a, b):
    """Maximum absolute difference at matching vocabulary and prefix coordinates."""
    if a.shape != b.shape or not a.numel():
        raise ValueError("matched logit tensors require equal nonempty coordinates")
    return (a.float() - b.float()).abs().amax().item()


def score(case, text, ended):
    """Strict final-answer scoring. A truncated or malformed response cannot earn a pass."""
    if not ended or not text.strip():
        return False
    text = text.strip()
    if case["measure"] == "number":
        numeric = r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?"
        if not re.fullmatch(numeric, text):
            return False
        return any(
            Decimal(text.replace(",", "")) == Decimal(a.replace(",", "")) for a in case["answers"]
        )
    if case["measure"] != "tool_presence":
        raise ValueError("unknown response measure")
    from xml.etree.ElementTree import fromstring, ParseError

    if "<tool_call" not in text and "<function" not in text and "</tool_call>" not in text:
        return case["answers"] == ["no_call"]
    names = {f["name"] for f in case["tools"]}
    # Parse the checkpoint's documented XML-like function and parameter tags; never execute a call.
    normalized = re.sub(r"<(function|parameter)=([^<>\s]+)>", r'<\1 name="\2">', text)
    try:
        tree = fromstring("<calls>" + normalized + "</calls>")
    except ParseError:
        return False
    calls = list(tree)
    valid = (
        not (tree.text or "").strip()
        and bool(calls)
        and all(
            c.tag == "tool_call"
            and len(c) == 1
            and c[0].tag == "function"
            and c[0].get("name") in names
            and not (c.tail or "").strip()
            for c in calls
        )
    )
    return valid and case["answers"] == ["call"]


def panel_digest(cases):
    return digest(cases)


def check_cases(cases):
    ids, prompts = set(), set()
    for c in cases:
        prompt = c["prompt"].strip()
        if (
            not prompt
            or not c["id"].strip()
            or c["id"] in ids
            or prompt in prompts
            or not c["source"].strip()
            or c["split"] not in ("fit", "validation", "audit")
            or type(c["max_tokens"]) is not int
            or c["max_tokens"] < 1
        ):
            raise ValueError("overlapping or invalid benchmark examples")
        ids.add(c["id"])
        prompts.add(prompt)
        if c["measure"] == "number":
            if not c["answers"] or not all(
                Decimal(v.replace(",", "")).is_finite() for v in c["answers"]
            ):
                raise ValueError("missing numeric reference")
        elif (
            c["measure"] != "tool_presence"
            or not c["tools"]
            or c["answers"] not in (["call"], ["no_call"])
        ):
            raise ValueError("unsupported benchmark case")


class LoopDecoder(FixedLoopPlans):
    def __init__(self, model, tokenizer, device):
        import torch

        self.model, self.tokenizer, self.device = model.eval(), tokenizer, device
        super().__init__(model)
        eos = model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.sync = (
            (lambda: torch.cuda.synchronize(device))
            if torch.device(device).type == "cuda"
            else (lambda: None)
        )
        self.forwards = 0

    def prompt(self, case):
        content = case["prompt"]
        tools = None
        if case["measure"] == "number":
            content += "\nGive only the final numeric answer."
        else:
            tools = [{"type": "function", "function": f} for f in case["tools"]]
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def forward(self, ids, past=None):
        import torch

        self.forwards += 1
        result = _call_forward(
            self.model, torch.tensor([ids], device=self.device), past=past, use_cache=True
        )
        logits, cache, _ = _split_output(result)
        if cache is None:
            raise NotImplementedError("needs_backend: real incremental decoder cache is required")
        return _last_logits(logits)[0].detach(), cache

    def prefill(self, ids, capture):
        import torch.nn.functional as F

        first, last = [], []

        def bins(x):
            if x.ndim != 3 or x.shape[0] != 1:
                raise ValueError("unsupported loop-boundary activation shape")
            return F.normalize(F.adaptive_avg_pool1d(x[0].float().T[None], 4)[0].T, dim=-1)

        def enter(_module, args):
            first.append(bins(args[0]))

        def leave(_module, _args, value):
            last.append(bins(value))

        self.sync()
        start = time.perf_counter()
        with ExitStack() as stack:
            if capture:
                stack.callback(self.text.layers[self.first].register_forward_pre_hook(enter).remove)
                stack.callback(self.text.layers[self.last].register_forward_hook(leave).remove)
            row, cache = self.forward(ids)
            if reported_length(cache) not in (None, len(ids)):
                raise ValueError("wrong virtual cache length after prefill")
        matrix, handoff = None, None
        if capture:
            if len(first) != len(last) or not first:
                raise ValueError("unpaired loop visits")
            cross = first[0] @ last[0].T
            matrix = ((cross + cross.T) / 2).cpu().tolist()
            handoff = {
                "visits": len(first),
                "entry_exit_cosine": [(a * b).sum(-1).mean().item() for a, b in zip(first, last)],
                "exit_to_next_entry_cosine": [
                    (a * b).sum(-1).mean().item() for a, b in zip(last, first[1:])
                ],
            }
        self.sync()
        return (row, cache), matrix, handoff, time.perf_counter() - start

    def complete(self, ids, state, limit):
        row, cache = state
        clock = CacheLengthObservation()
        clock.observe(cache, len(ids))
        generated = []
        self.sync()
        start = time.perf_counter()
        for _ in range(limit):
            token = int(row.argmax().item())
            generated.append(token)
            if token in self.eos or len(generated) == limit:
                break
            row, cache = self.forward([token], cache)
            if clock.observe(cache, 1) not in (None, len(ids) + len(generated)):
                raise ValueError("wrong virtual cache length during decode")
        self.sync()
        elapsed = time.perf_counter() - start
        if clock.length is None:
            raise NotImplementedError("needs_backend: an observable token count for virtual cache reconciliation")
        ended = generated[-1] in self.eos
        # Tool tags are special tokens on some tokenizers.
        content = self.tokenizer.decode(
            generated[:-1] if ended else generated, skip_special_tokens=False
        )
        return {"tokens": generated, "text": content, "ended": ended, "decode_seconds": elapsed}

    def measured(self, case, ids, count, capture=True):
        with self.plan(count):
            state, matrix, handoff, seconds = self.prefill(ids, capture)
            record = self.complete(ids, state, case["max_tokens"])
        record.update(
            correct=score(case, record["text"], record["ended"]),
            prefill_seconds=seconds,
            seconds=seconds + record["decode_seconds"],
            matrix=matrix,
            handoff=handoff,
        )
        return record


@contextmanager
def station(worker, spec, calibrate=None):
    """One checkpoint per job. Compilation is enabled only after a matched full-logit check."""
    import torch
    from transformers import AutoTokenizer
    from .research_timing import HelperProfile, compile_helper

    loaded = worker.load(spec)
    try:
        tok = AutoTokenizer.from_pretrained(
            registry.declared_location("hf", spec), local_files_only=True, trust_remote_code=True
        )
        decoder = LoopDecoder(loaded.model, tok, worker.device)
        with torch.inference_mode(), ExitStack() as stack:
            evidence = {"status": "eager"}
            if calibrate:
                ids = decoder.prompt(calibrate)
                profile = HelperProfile(loaded.model)
                with profile.observe():
                    base, _ = decoder.forward(ids)
                ranked = profile.ranked()
                if ranked:
                    entry, module, fn = ranked[0]
                    evidence["candidate"] = entry
                    try:
                        trial = compile_helper(module, fn)
                        with trial():
                            changed, _ = decoder.forward(ids)
                    except torch._dynamo.exc.TorchDynamoException as error:
                        evidence["compiler_error"] = str(error)[:1000]
                    else:
                        error = max_logit_error(base, changed)
                        evidence["max_calibration_logit_error"] = error
                        if torch.equal(base, changed) and torch.isfinite(changed).all().item():
                            stack.enter_context(trial())
                            evidence["status"] = "compiled"
                del base
            identity = {
                "model": spec,
                "adapter_fingerprint": loaded.manifest.get("weight_hash"),
                "implementation": hashlib.sha256(
                    Path(decoder.provider.__file__).read_bytes()
                ).hexdigest(),
                "plans": {str(k): list(v[0]) for k, v in decoder.plans.items()},
            }
            yield decoder, identity, evidence
    finally:
        worker.unload(spec)
