import pytest
import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from external.executors.creative_decision_batch import (
    add_decision_pair_loss,
    add_reason_preference_loss,
    continuation_mean_logp,
    decision_training_loss,
)
from external.executors.creative_state_operator import paired_loss


def test_mixed_payoff_scores_share_full_sequence_and_target_gradients():
    logits = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3).sin().requires_grad_()
    labels = torch.tensor([[-100, 0, 1, 2], [-100, -100, 2, 1]])
    marked = torch.tensor([[False, False, False, True], [False, False, True, False]])
    whole = continuation_mean_logp(logits, labels)
    evidence = continuation_mean_logp(logits, labels, payoff_mask=marked)
    mixed = continuation_mean_logp(logits, labels, payoff_mask=marked, payoff_fraction=0.5)
    torch.testing.assert_close(mixed, (whole + evidence) / 2)
    grad = torch.autograd.grad(mixed.sum(), logits, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(((whole + evidence) / 2).sum(), logits)[0])
    marked[1] = False
    with pytest.raises(ValueError, match="marked next token"):
        continuation_mean_logp(logits, labels, payoff_mask=marked, payoff_fraction=0.5)


def test_reason_supervision_respects_source_scope_and_fixed_choice():
    base = torch.tensor(0.7, requires_grad=True)
    scores = torch.tensor([[0.1, 0.9], [float('nan'), 1.0], [-1.5, -2.0]], requires_grad=True)
    supported = torch.tensor([1, -1, 0])
    valid = torch.tensor([True, False, True])
    kwargs = dict(supported_column=supported, valid_rows=valid, weight=0.6, temperature=0.25)
    actual = add_reason_preference_loss(base, scores, **kwargs)
    gaps = torch.tensor([0.8, 0.5])
    torch.testing.assert_close(actual, base + 0.6 * torch.nn.functional.softplus(-gaps / 0.25).mean())
    actual.backward()
    assert base.grad == 1 and scores.grad[0, 1] < 0 and scores.grad[2, 0] < 0
    assert torch.isfinite(scores.grad).all() and not scores.grad[1].any()
    assert add_reason_preference_loss(base, scores, **(kwargs | {"valid_rows": ~torch.ones_like(valid)})) is base


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mean_logp_shifts_and_masks_variable_length_targets(dtype):
    raw = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)
    logits = (raw.cos() * 10).to(dtype).requires_grad_()
    labels = torch.tensor([[99, -100, 1, 0, 2], [99, 0, -100, -100, -100]])
    payoff = torch.tensor([[True, True, True, False, True], [True] * 5])
    reference = logits.float().log_softmax(dim=-1)
    expected = torch.stack(((reference[0, 1, 1] + reference[0, 3, 2]) / 2, reference[1, 0, 0]))

    actual = continuation_mean_logp(logits, labels, payoff_mask=payoff, token_chunk_size=1)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    used = torch.tensor([[False, True, False, True, False], [True, False, False, False, False]])
    assert torch.equal(logits.grad.ne(0).any(dim=-1), used)

    padded_logits = torch.cat((logits.detach(), torch.full((2, 2, 3), float("nan"), dtype=dtype)), dim=1)
    padded_labels = torch.cat((labels, torch.full((2, 2), -100, dtype=torch.long)), dim=1)
    padded_payoff = torch.cat((payoff, torch.ones((2, 2), dtype=torch.bool)), dim=1)
    torch.testing.assert_close(
        continuation_mean_logp(padded_logits, padded_labels, payoff_mask=padded_payoff), expected,
    )


def test_pair_mask_averages_only_complete_matrices_and_preserves_empty_sft():
    sft = torch.tensor(2.0, requires_grad=True)
    plan = torch.tensor([[[1.0, 0.0], [0.0, 2.0]], [[float("nan"), 0.0], [0.0, 0.0]],
                         [[0.0, 2.0], [1.0, 0.0]]], requires_grad=True)
    prose = torch.nan_to_num(plan.detach()) * 0.3
    valid = torch.tensor([True, False, True])
    total = add_decision_pair_loss(
        sft, plan, prose, valid_pairs=valid, plan_weight=0.3, prose_weight=0.4, temperature=0.7,
    )
    expected = sft + 0.3 * paired_loss(plan[valid], 0.7) + 0.4 * paired_loss(prose[valid], 0.7)
    torch.testing.assert_close(total, expected)
    total.backward()
    assert sft.grad.item() == 1.0
    assert torch.isfinite(plan.grad).all() and not plan.grad[1].any()

    base = sft.square()
    unchanged = decision_training_loss(
        None, base, valid_pairs=torch.zeros_like(valid), plan_weight=1, prose_weight=1, temperature=1,
    )
    assert unchanged is base
    assert torch.autograd.grad(unchanged, sft)[0].item() == 4.0


@pytest.mark.parametrize("choice", [0, 1])
def test_repeated_choices_have_only_row_gradients(choice):
    scores = torch.tensor([[[1.1, -0.2], [0.3, 0.9]]], requires_grad=True)
    temperature = 0.7
    actual = add_decision_pair_loss(
        torch.tensor(0.0), scores, None, valid_pairs=torch.tensor([True]),
        plan_weight=1, prose_weight=0, temperature=temperature, observed_choices=torch.tensor([[choice, choice]]),
    )
    row_margins = scores[..., choice] - scores[..., 1 - choice]
    expected = nn.functional.softplus(-row_margins / temperature).mean()
    actual_grad, = torch.autograd.grad(actual, scores)
    expected_grad, = torch.autograd.grad(expected, scores)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert (actual_grad[..., choice] < 0).all()
    assert (actual_grad[..., 1 - choice] > 0).all()


def test_reverse_order_matches_paired_loss_with_reversed_columns():
    scores = torch.tensor([[[1.1, -0.2], [0.3, 0.9]]], requires_grad=True)
    temperature = 0.7
    actual = add_decision_pair_loss(
        torch.tensor(0.0), scores, None, valid_pairs=torch.tensor([True]), plan_weight=1, prose_weight=0,
        temperature=temperature, observed_choices=torch.tensor([[1, 0]]),
    )
    expected = paired_loss(scores.flip(-1), temperature)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, scores)[0], torch.autograd.grad(expected, scores)[0])


def test_input_validation_rejects_bad_scored_tokens_and_pair_configuration():
    logits = torch.zeros(1, 3, 2)
    with pytest.raises(ValueError, match="at least one scored"):
        continuation_mean_logp(logits, torch.tensor([[0, -100, -100]]))
    with pytest.raises(ValueError, match="vocabulary token IDs"):
        continuation_mean_logp(logits, torch.tensor([[-100, 2, -100]]))
    with pytest.raises(ValueError, match="payoff_mask"):
        continuation_mean_logp(logits, torch.tensor([[-100, 0, 1]]), payoff_mask=torch.ones(1, 3))

    sft, scores, valid = torch.tensor(1.0), torch.zeros(1, 2, 2), torch.tensor([True])
    with pytest.raises(ValueError, match="plan scores must have shape"):
        add_decision_pair_loss(sft, scores[0], None, valid_pairs=valid, plan_weight=1, prose_weight=0, temperature=1)
    with pytest.raises(ValueError, match="finite and positive"):
        add_decision_pair_loss(sft, scores, None, valid_pairs=valid, plan_weight=1, prose_weight=0, temperature=0)


def _prose_batch():
    return {
        "input_ids": torch.tensor([[1, 2, 4, 6, 0], [1, 3, 7, 4, 6], [2, 3, 5, 0, 0], [2, 4, 5, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [1, 1, 1, 0, 0], [1, 1, 1, 0, 0]]),
        "labels": torch.tensor([[-100, -100, 4, 6, -100], [-100, -100, -100, 4, 6],
                                [-100, -100, 5, -100, -100], [-100, -100, 5, -100, -100]]),
        "payoff_mask": torch.tensor([[False, False, False, True, False], [False, False, False, False, True],
                                    [False, False, True, False, False], [False, False, True, False, False]]),
    }


def _plan_batch():
    batch = _prose_batch()
    batch["labels"].fill_(-100)
    candidates = torch.tensor([6, 9, 6, 9])
    for field in ("labels", "input_ids"):
        batch[field][[0, 1, 2, 3], [3, 4, 2, 2]] = candidates
    return batch


@pytest.mark.parametrize("field,index,message", [
    ("labels", (1, 3), "same target tokens"),
    ("payoff_mask", (1, 3), "same payoff positions"),
    ("input_ids", slice(1, None), "one leading row per cell"),
])
def test_malformed_prose_pairs_are_rejected_before_forward(field, index, message):
    batch = _prose_batch()
    if field == "input_ids":
        batch[field] = batch[field][index]
    else:
        batch[field][index] = 1
    with pytest.raises(ValueError, match=message):
        decision_training_loss(
            None, torch.tensor(1.0), prose_batch=batch, valid_pairs=torch.tensor([True]),
            plan_weight=0, prose_weight=1, temperature=1,
        )


@pytest.mark.parametrize("field,value,message", [
    ("labels", 7, "same target tokens"),
    ("payoff_mask", False, "same payoff positions"),
])
def test_inconsistent_plan_candidates_are_rejected_before_forward(field, value, message):
    batch = _plan_batch()
    batch[field][2, 2] = value
    with pytest.raises(ValueError, match=f"plan column must .*{message}"):
        decision_training_loss(
            None, torch.tensor(1.0), plan_batch=batch, valid_pairs=torch.tensor([True]),
            plan_weight=1, prose_weight=0, temperature=1,
        )


class LowRankHead(nn.Module):
    def __init__(self, frozen_head):
        super().__init__()
        self.frozen_head = frozen_head
        self.down = nn.Linear(frozen_head.in_features, 2, bias=False)
        self.up = nn.Linear(2, frozen_head.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        return self.frozen_head(hidden) + self.up(self.down(hidden))


def test_causal_lm_training_step_reaches_low_rank_parameters():
    torch.manual_seed(4)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=11, n_positions=8, n_embd=8, n_head=2, n_layer=1))
    model.eval().requires_grad_(False)
    model.lm_head = head = LowRankHead(model.lm_head)
    prose = _prose_batch()
    plan = _plan_batch()
    sft = model(input_ids=prose["input_ids"][:1], labels=prose["labels"][:1], use_cache=False).loss

    def expected_scores(batch):
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits
            logp = logits.log_softmax(dim=-1)
            return logp[[0, 1, 2, 3], [2, 3, 1, 1], batch["labels"][[0, 1, 2, 3], [3, 4, 2, 2]]].reshape(2, 2)

    expected = sft.detach() + 0.7 * paired_loss(expected_scores(plan), 0.8) + 0.6 * paired_loss(expected_scores(prose), 0.8)
    for batch in (plan, prose):
        # Out-of-vocabulary inputs are safe in the invalid second pair because it is never forwarded.
        for key, value in batch.items():
            dummy = torch.full_like(value, 99) if key == "input_ids" else value
            batch[key] = torch.cat((value, dummy))
    loss = decision_training_loss(
        model, sft, plan_batch=plan, prose_batch=prose, valid_pairs=torch.tensor([True, False]),
        plan_weight=0.7, prose_weight=0.6, temperature=0.8, token_chunk_size=2, model_kwargs={"use_cache": False},
    )
    torch.testing.assert_close(loss, expected)
    pair_gradient, = torch.autograd.grad(loss - sft, head.up.weight, retain_graph=True)
    assert torch.isfinite(pair_gradient).all() and pair_gradient.abs().max() > 0
    before = head.up.weight.detach().clone()
    optimizer = torch.optim.SGD((parameter for parameter in model.parameters() if parameter.requires_grad), lr=0.1)
    loss.backward()
    assert head.frozen_head.weight.grad is None
    optimizer.step()
    assert not torch.equal(head.up.weight.detach(), before)
