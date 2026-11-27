import pytest
import torch
from atlas_runtime.response_sweep import intervention, native_losses


class Residual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))

    def forward(self, hidden, **kw):
        return hidden + self.weight


def test_scaling_restores_exact_values_after_exception():
    model = Residual()
    with pytest.raises(RuntimeError):
        with intervention(model, {"kind": "scale_parameters", "parameters": ["weight"], "factor": 1.5}) as state:
            assert model.weight.item() == 3
            assert state["parameter_count"] == 1
            raise RuntimeError("stop")
    assert model.weight.item() == 2


def test_missing_parameter_does_not_mutate_earlier_parameter():
    model = Residual()
    with pytest.raises(ValueError):
        with intervention(model, {"kind": "scale_parameters", "parameters": ["weight", "bad"], "factor": 2}):
            pass
    assert model.weight.item() == 2


@pytest.mark.parametrize("alpha,expected", [(0, 3), (.25, 3.5), (1, 5)])
def test_repeat_is_extra_residual_step_and_restores_forward(alpha, expected):
    model = torch.nn.Sequential(Residual())
    arm = {"kind": "repeat_residual", "module": "0", "alpha": alpha}
    with intervention(model, arm) as state:
        assert model(torch.tensor(1.)).item() == expected
        assert state["hits"] == 1
    assert model(torch.tensor(1.)).item() == 3
    assert "forward" not in model[0].__dict__


def test_repeat_rejects_cache_and_restores():
    model = torch.nn.Sequential(Residual())
    with pytest.raises(ValueError, match="cache-free"):
        with intervention(model, {"kind": "repeat_residual", "module": "0", "alpha": 1}):
            model[0](torch.tensor(1.), past_key_values=object())
    assert "forward" not in model[0].__dict__


def test_native_loss_respects_caller_label_mask():
    from transformers import GPT2Config, GPT2LMHeadModel
    model = GPT2LMHeadModel(GPT2Config(vocab_size=16, n_layer=1, n_head=1, n_embd=8)).eval()
    case = {"id": "masked", "input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]}
    actual = native_losses(model, [case], "cpu", {"use_cache": False})[0]
    with torch.no_grad():
        logits = model(torch.tensor([case["input_ids"]])).logits
        expected = torch.nn.functional.cross_entropy(logits[:, 1:3].reshape(-1, 16), torch.tensor([3, 4])).item()
    assert actual == pytest.approx(expected)
