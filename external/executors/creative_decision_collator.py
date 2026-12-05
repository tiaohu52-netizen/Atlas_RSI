"""Collate source-backed decision cases into ordinary SFT and paired LM batches."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .creative_decision_study import encoded_prompt
from .creative_state_operator import after_acceptance, discussion


@dataclass(frozen=True)
class DecisionBatches:
    """CPU tensors to move to the training device alongside ordinary LM batches."""

    sft_batch: dict[str, Tensor]
    plan_batch: dict[str, Tensor]
    prose_batch: dict[str, Tensor]
    valid_pairs: Tensor
    observed_choices: Tensor


@dataclass(frozen=True)
class _Example:
    name: str
    prompt: list[int]
    target: list[int]
    payoff: list[bool] | None = None

    @property
    def length(self):
        return len(self.prompt) + len(self.target)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _validate_case(case, name):
    options, sides = case.get("options"), case.get("sides")
    if (not _text(case.get("question")) or not isinstance(options, (list, tuple))
            or len(options) != 2 or not all(map(_text, options)) or options[0] == options[1]):
        raise ValueError(f"{name} must have a nonempty question and two distinct options")
    if not isinstance(sides, (list, tuple)) or len(sides) != 2:
        raise ValueError(f"{name} must have two sides in the intended row order")
    for index, side in enumerate(sides):
        if not isinstance(side, Mapping):
            raise ValueError(f"{name} side {index} must be an object")
        choice, public = side.get("choice"), side.get("public")
        if (type(choice) is not int or choice not in (0, 1) or not isinstance(public, (list, tuple))
                or not public or not all(map(_text, public))
                or not all(_text(side.get(field)) for field in ("chat", "prose", "witness"))):
            raise ValueError(f"{name} side {index} must contain choice, public, chat, prose and witness")


def _prose_target(tokenizer, text, witness, name):
    start = text.find(witness)
    if start < 0 or text.find(witness, start + 1) >= 0:
        raise ValueError(f"{name} witness must identify one exact span in the prose")
    stop = start + len(witness)
    encoded = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    payoff = [left < right and left < stop and right > start for left, right in offsets]
    if not any(payoff):
        raise ValueError(f"{name} witness has no target token offsets")
    return encoded["input_ids"], payoff


def _chat_target(tokenizer, messages, reply, name):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    complete = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": reply}], tokenize=False, add_generation_prompt=False,
    )
    if not complete.startswith(prompt + reply):
        raise ValueError(f"{name} chat template does not preserve the assistant reply after the generation prompt")
    return tokenizer.encode(complete[len(prompt):], add_special_tokens=False, truncation=False)


def _pad(examples, pad_id, with_payoff=False):
    shape = (len(examples), max(example.length for example in examples))
    input_ids = torch.full(shape, pad_id, dtype=torch.long)
    attention_mask = torch.zeros(shape, dtype=torch.long)
    labels = torch.full(shape, -100, dtype=torch.long)
    batch = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
    if with_payoff:
        batch["payoff_mask"] = torch.zeros(shape, dtype=torch.bool)
    for row, example in enumerate(examples):
        target = torch.tensor(example.target, dtype=torch.long)
        prompt_end = len(example.prompt)
        input_ids[row, :prompt_end] = torch.tensor(example.prompt, dtype=torch.long)
        input_ids[row, prompt_end:example.length] = target
        attention_mask[row, :example.length] = 1
        labels[row, prompt_end:example.length] = target
        if with_payoff:
            batch["payoff_mask"][row, prompt_end:example.length] = torch.tensor(example.payoff, dtype=torch.bool)
    return batch


def collate_decision_cases(
    tokenizer, cases: Sequence[Mapping], *, max_length: int | None = None,
    valid_pairs: Sequence[bool] | Tensor | None = None,
) -> DecisionBatches:
    """Build training tensors from cases in ``creative.observed_decisions/1``.

    SFT rows alternate chat and observed-decision prose for each side. Chat
    includes the template's turn ending. Prose is an excerpt and carries no
    added stop token. Pair rows are [00, 01, 10, 11] in input side order.
    Plan columns use the option text, while prose rows use the fixed source
    text and change the accepted option in the prompt. A witness marks each
    whole target token whose fast-tokenizer character offset overlaps its span.

    All batches are right padded. Labels ignore prompts and padding. A
    supplied max_length bounds every unpadded example and raises with the
    required length instead of truncating. The panel's curated cases default
    to valid pairs. Supply a mask to exclude unsupported comparisons while
    keeping the normal SFT positives. Always pass observed_choices to the loss
    when the input labels are repeated or reversed.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("decision collation requires a fast tokenizer with character offsets")
    if max_length is not None and (type(max_length) is not int or max_length < 1):
        raise ValueError("max_length must be a positive integer")
    if not cases:
        raise ValueError("at least one decision case is required")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer must define a pad or EOS token")
    valid = torch.ones(len(cases), dtype=torch.bool) if valid_pairs is None else torch.as_tensor(valid_pairs)
    if valid.dtype != torch.bool or valid.shape != (len(cases),):
        raise ValueError("valid_pairs must contain one boolean per case")

    sft_examples, plan_examples, prose_examples, choices = [], [], [], []
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise ValueError(f"case {index} must be an object")
        name = f"case {case.get('id', index)}"
        _validate_case(case, name)
        options, question = case["options"], case["question"]
        candidates = [tokenizer.encode(option, add_special_tokens=False, truncation=False) for option in options]
        choices.append([side["choice"] for side in case["sides"]])
        for row, side in enumerate(case["sides"]):
            label = f"{name} side {row}"
            messages = discussion(side["public"], question)
            prompt = encoded_prompt(tokenizer, messages)
            chat = _chat_target(tokenizer, messages, side["chat"], label)
            target, payoff = _prose_target(tokenizer, side["prose"], side["witness"], label)
            sft_examples.append(_Example(f"{label} chat", prompt, chat))
            prose_row = []
            for column, option in enumerate(options):
                plan_examples.append(_Example(f"{label} plan {column}", prompt, candidates[column]))
                body_prompt = encoded_prompt(tokenizer, after_acceptance(side["public"], question, option))
                prose_row.append(_Example(f"{label} prose {column}", body_prompt, target, payoff))
            prose_examples.extend(prose_row)
            sft_examples.append(prose_row[side["choice"]])

    examples = sft_examples + plan_examples + prose_examples
    for example in examples:
        if not example.prompt or not example.target:
            raise ValueError(f"{example.name} must tokenize to a nonempty prompt and target")
    largest = max(examples, key=lambda example: example.length)
    if max_length is not None and largest.length > max_length:
        raise ValueError(f"{largest.name} requires {largest.length} tokens, exceeding max_length={max_length}")
    return DecisionBatches(
        sft_batch=_pad(sft_examples, pad_id),
        plan_batch=_pad(plan_examples, pad_id),
        prose_batch=_pad(prose_examples, pad_id, with_payoff=True),
        valid_pairs=valid.cpu(),
        observed_choices=torch.tensor(choices, dtype=torch.long),
    )
