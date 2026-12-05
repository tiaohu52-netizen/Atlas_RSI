import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from external.executors.creative_decision_collator import collate_decision_cases
from external.executors.creative_decision_study import encoded_prompt
from external.executors.creative_state_operator import after_acceptance, discussion


@pytest.fixture
def tokenizer():
    words = ["<pad>", "<unk>", "<start>", "<end>", "user", "assistant", "system", "earlier", "later", "longer",
             "question", "choose", "zero", "one", "reply", "keyhole", "then", "done", "proof"]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<end>",
        additional_special_tokens=["<start>"],
        chat_template=("{% for message in messages %}{{ '<start>' + message['role'] + '\\n' + message['content'] + '<end>' }}"
                       "{% endfor %}{% if add_generation_prompt %}{{ '<start>assistant\\n' }}{% endif %}"),
    )


def _case(choices=(1, 0)):
    return {"id": "numeric", "question": "question", "options": ["choose zero", "one"], "sides": [
        {"choice": choices[0], "public": ["earlier keyhole"], "chat": "reply one",
         "prose": "keyhole then done", "witness": "key"},
        {"choice": choices[1], "public": ["later longer", "proof"], "chat": "reply zero",
         "prose": "done proof", "witness": "proof"},
    ]}


def _targets(batch, row):
    return batch["labels"][row][batch["labels"][row].ne(-100)].tolist()


def test_builds_exact_templates_positives_options_and_timed_witnesses(tokenizer):
    case = _case()
    result = collate_decision_cases(tokenizer, [case])
    assert result.observed_choices.tolist() == [[1, 0]]
    assert result.valid_pairs.tolist() == [True]
    assert "payoff_mask" not in result.sft_batch and "payoff_mask" not in result.plan_batch
    for time, side in enumerate(case["sides"]):
        chat_prompt = encoded_prompt(tokenizer, discussion(side["public"], case["question"]))
        assert _targets(result.sft_batch, 2 * time) == tokenizer.encode(side["chat"]) + [tokenizer.eos_token_id]
        assert _targets(result.sft_batch, 2 * time + 1) == tokenizer.encode(side["prose"])
        assert result.sft_batch["input_ids"][2 * time, :len(chat_prompt)].tolist() == chat_prompt
        for choice, option in enumerate(case["options"]):
            cell = 2 * time + choice
            assert _targets(result.plan_batch, cell) == tokenizer.encode(option)
            assert _targets(result.prose_batch, cell) == tokenizer.encode(side["prose"])
            accepted = encoded_prompt(tokenizer, after_acceptance(side["public"], case["question"], option))
            assert result.prose_batch["input_ids"][cell, :len(accepted)].tolist() == accepted
            payoff = result.prose_batch["payoff_mask"][cell]
            expected = "keyhole" if time == 0 else "proof"
            assert result.prose_batch["labels"][cell][payoff].tolist() == tokenizer.encode(expected)
            if choice == side["choice"]:
                actual = result.sft_batch["input_ids"][2 * time + 1, :len(accepted)].tolist()
                assert actual == accepted
    for batch in (result.sft_batch, result.plan_batch, result.prose_batch):
        pad = batch["attention_mask"].eq(0)
        assert pad.any()
        assert (batch["input_ids"][pad] == tokenizer.pad_token_id).all()
        assert (batch["labels"][pad] == -100).all()
    assert not (result.prose_batch["payoff_mask"] & result.prose_batch["labels"].eq(-100)).any()


def test_reports_exact_length_and_keeps_positives_for_invalid_pairs(tokenizer):
    cases = [_case(), _case((1, 1))]
    result = collate_decision_cases(tokenizer, cases, valid_pairs=[False, True])
    assert result.observed_choices.tolist() == [[1, 0], [1, 1]]
    assert result.valid_pairs.tolist() == [False, True]
    assert [batch["labels"].shape[0] for batch in (result.sft_batch, result.plan_batch, result.prose_batch)] == [8] * 3
    needed = max(batch["input_ids"].shape[1] for batch in (result.sft_batch, result.plan_batch, result.prose_batch))
    with pytest.raises(ValueError, match=rf"case numeric .* requires {needed} tokens, exceeding max_length={needed - 1}"):
        collate_decision_cases(tokenizer, cases, max_length=needed - 1)
    bounded = collate_decision_cases(tokenizer, cases, max_length=needed)
    torch.testing.assert_close(bounded.prose_batch["input_ids"], result.prose_batch["input_ids"])


@pytest.mark.parametrize("witness", ["missing", "e"])
def test_rejects_unlocatable_or_ambiguous_witness(tokenizer, witness):
    case = _case()
    case["sides"][0]["witness"] = witness
    with pytest.raises(ValueError, match="witness must identify one exact span"):
        collate_decision_cases(tokenizer, [case])
